"""Isolated worker for GPT-SoVITS V5 (runs under the engine's own Python env).

Protocol:
  GET  /health   -> JSON status
  POST /synth    -> raw PCM16 LE (X-Sample-Rate: 48000); with {"stream": true}
                    framed PCM16 LE: 4-byte BE length + payload per frame, a
                    zero-length frame terminates the stream
  POST /shutdown -> exit
"""
import argparse
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {
    'state': 'loading',
    'engine': 'gsv5',
    'sample_rate': 48000,
    'error': '',
    'device': '',
    'variant': 'v5dev',
    'gpt_weights': '',
    'sovits_weights': '',
    't0': time.time(),
}
TTS_OBJ = None
SYNTH_LOCK = threading.Lock()
_FIXED_SEED = None
LANGS = ['auto', 'auto_yue', 'en', 'zh', 'ja', 'yue', 'ko', 'all_zh', 'all_ja', 'all_yue', 'all_ko']


def log(*args):
    print('[gsv5]', *args, flush=True)


def _load(args):
    global TTS_OBJ
    try:
        src = os.path.abspath(args.src)
        gsv_dir = os.path.join(src, 'GPT_SoVITS')
        for pth in (gsv_dir, src):
            if pth not in sys.path:
                sys.path.insert(0, pth)
        os.chdir(src)
        pre = os.path.join(src, 'GPT_SoVITS', 'pretrained_models')
        bert = os.path.join(pre, 'chinese-roberta-wwm-ext-large')
        hubert = os.path.join(pre, 'chinese-hubert-base')
        os.environ.setdefault('bert_path', bert)
        for cand in (os.path.join(src, 'nltk_data'),):
            if os.path.isdir(cand):
                os.environ.setdefault('NLTK_DATA', cand)
        variant = args.variant if args.variant in ('v5dev', 'v5turbo') else 'v5dev'
        STATE['variant'] = variant

        import torch
        dev_arg = (args.device or 'auto').strip()
        cuda_ok = torch.cuda.is_available() and not getattr(torch.version, 'hip', None)
        if dev_arg in ('', 'auto', 'cuda'):
            device = 'cuda:0' if cuda_ok else 'cpu'
        else:
            device = dev_arg
        if device.startswith('cuda') and not cuda_ok:
            log('CUDA unavailable, falling back to CPU')
            device = 'cpu'
        is_half = device != 'cpu'

        from GPT_SoVITS.TTS_infer_pack.TTS import TTS

        gpt_weights = os.path.abspath(args.gpt_weights) if getattr(args, 'gpt_weights', '') else ''
        sovits_weights = os.path.abspath(args.sovits_weights) if getattr(args, 'sovits_weights', '') else ''
        if gpt_weights and not os.path.isfile(gpt_weights):
            raise RuntimeError('自定义 GPT 权重不存在：' + gpt_weights)
        if sovits_weights and not os.path.isfile(sovits_weights):
            raise RuntimeError('自定义 SoVITS 权重不存在：' + sovits_weights)
        gpt_weights = gpt_weights or os.path.join(pre, 's1v3.ckpt')
        sovits_weights = sovits_weights or os.path.join(pre, 'gsv-v5-pretrained', 's2G{}.pth'.format(variant))

        cfg = {
            'custom': {
                'device': device,
                'is_half': is_half,
                'version': variant,
                't2s_weights_path': gpt_weights,
                'vits_weights_path': sovits_weights,
                'bert_base_path': bert,
                'cnhuhbert_base_path': hubert,
            }
        }
        log('loading model:', variant, 'device=', device, 'is_half=', is_half,
            'gpt=', os.path.basename(gpt_weights), 'sovits=', os.path.basename(sovits_weights))
        tts = TTS(cfg)
        sr = 48000
        try:
            sr = int(getattr(tts, 'vocoder_configs', {}).get('sr') or tts.configs.sampling_rate or 48000)
        except Exception:  # noqa: BLE001
            sr = 48000
        TTS_OBJ = tts
        STATE.update({
            'state': 'ready', 'device': str(tts.configs.device), 'variant': variant,
            'gpt_weights': gpt_weights, 'sovits_weights': sovits_weights,
            'sample_rate': sr, 'error': '',
        })
        log('ready in {:.1f}s sr={}'.format(time.time() - STATE['t0'], sr))
    except Exception as e:  # noqa: BLE001
        STATE['state'] = 'error'
        STATE['error'] = str(e)[:400] or e.__class__.__name__
        traceback.print_exc()
        log('load failed:', repr(e))


def _ref_duration(path):
    try:
        import wave
        with wave.open(path, 'rb') as w:
            rate = w.getframerate() or 0
            frames = w.getnframes() or 0
            if rate and frames:
                return frames / float(rate)
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def _prepare(payload):
    """Validate one request and build TTS.run inputs (no model work)."""
    if STATE['state'] != 'ready' or TTS_OBJ is None:
        raise RuntimeError(STATE.get('error') or 'engine is not ready')
    text = str(payload.get('text') or '').strip()
    if not text:
        raise RuntimeError('text is empty')
    ref = str(payload.get('ref_audio_path') or '')
    if not ref or not os.path.isfile(ref):
        raise RuntimeError('reference audio missing')
    ref_dur = _ref_duration(ref)
    if ref_dur and (ref_dur < 3.0 - 1e-3 or ref_dur > 10.0 + 1e-3):
        raise RuntimeError('参考音频 {:.1f} 秒不符合 GPT-SoVITS V5 的 3~10 秒要求'.format(ref_dur))
    prompt_text = str(payload.get('prompt_text') or '').strip()
    if not prompt_text:
        raise RuntimeError('GPT-SoVITS V5 需要参考文本（请在克隆该音色时填写样本文本）')
    text_lang = str(payload.get('text_lang') or 'auto').lower()
    prompt_lang = str(payload.get('prompt_lang') or 'auto').lower()
    if text_lang not in LANGS:
        text_lang = 'auto'
    if prompt_lang not in LANGS:
        prompt_lang = 'auto'
    try:
        speed = float(payload.get('speed_factor', payload.get('speed', 1.0)))
    except (TypeError, ValueError):
        speed = 1.0
    speed = max(0.5, min(2.0, speed))
    seed = payload.get('seed', 0)
    try:
        seed = int(seed) if seed is not None and seed != '' else -1
    except (TypeError, ValueError):
        seed = -1
    steps = payload.get('sample_steps')
    try:
        steps = None if steps in (None, '', 0, '0') else max(4, min(64, int(steps)))
    except (TypeError, ValueError):
        steps = None
    cfg_rate = payload.get('cfg_rate')
    try:
        cfg_rate = None if cfg_rate in (None, '') else max(0.0, min(3.0, float(cfg_rate)))
    except (TypeError, ValueError):
        cfg_rate = None
    def _f(key, default, lo, hi):
        try:
            v = float(payload.get(key, default))
        except (TypeError, ValueError):
            v = default
        return max(lo, min(hi, v))
    split = str(payload.get('text_split_method') or 'cut1')
    if split not in ('cut0', 'cut1', 'cut2', 'cut3', 'cut4', 'cut5'):
        split = 'cut1'
    fragment_interval = _f('fragment_interval', 0.0, 0.0, 1.0)
    aux_refs = payload.get('aux_ref_audio_paths')
    if isinstance(aux_refs, str):
        aux_refs = [aux_refs]
    aux = [str(p) for p in (aux_refs or []) if str(p).strip() and os.path.isfile(str(p))]
    inputs = {
        'text': text,
        'text_lang': text_lang,
        'ref_audio_path': ref,
        'aux_ref_audio_paths': aux,
        'prompt_text': prompt_text,
        'prompt_lang': prompt_lang,
        'top_k': int(_f('top_k', 15, 1, 100)),
        'top_p': _f('top_p', 1.0, 0.05, 1.0),
        'temperature': _f('temperature', 1.0, 0.05, 2.0),
        'text_split_method': split,
        'batch_size': 1,
        'batch_threshold': 0.75,
        'split_bucket': False,
        'speed_factor': speed,
        'fragment_interval': fragment_interval,
        'seed': seed,
        'parallel_infer': False,
        'use_cuda_graph': False,
        'use_flash_attention': False,
        'repetition_penalty': _f('repetition_penalty', 1.35, 0.5, 3.0),
        'sample_steps': steps,
        'cfg_rate': cfg_rate,
        'cache_dit': 'off',
        'super_sampling': False,
        'streaming_mode': False,
        'return_fragment': False,
    }
    meta = {
        'text': text, 'text_lang': text_lang, 'prompt_lang': prompt_lang,
        'seed': seed,
        'fixed_sentence_seed': bool(payload.get('fixed_sentence_seed', True)),
    }
    return inputs, meta


def _reseed(seed):
    seed = int(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # noqa: BLE001
        pass
    try:
        import random
        random.seed(seed)
    except Exception:  # noqa: BLE001
        pass
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:  # noqa: BLE001
        pass


def _install_fixed_seed_hook():
    t2s_model = getattr(TTS_OBJ, 't2s_model', None)
    decoder = getattr(t2s_model, 'model', None)
    if decoder is None or getattr(decoder, '_studio_fixed_seed_wrapped', False):
        return
    orig = getattr(decoder, 'infer_panel', None)
    if not callable(orig):
        return

    def wrapped(*args, **kwargs):
        seed = _FIXED_SEED
        if seed is not None:
            _reseed(seed)
        out = orig(*args, **kwargs)
        if seed is not None:
            _reseed(seed)
        return out

    try:
        decoder.infer_panel = wrapped
        decoder._studio_fixed_seed_wrapped = True
    except Exception:  # noqa: BLE001
        pass


def _set_fixed_seed(meta):
    global _FIXED_SEED
    if not meta.get('fixed_sentence_seed', True):
        _FIXED_SEED = None
        return
    try:
        seed = int(meta.get('seed', -1))
    except (TypeError, ValueError):
        seed = -1
    _FIXED_SEED = seed if seed >= 0 else None


def _clear_fixed_seed():
    global _FIXED_SEED
    _FIXED_SEED = None


def _synth(payload):
    inputs, meta = _prepare(payload)
    text_lang = meta['text_lang']
    prompt_lang = meta['prompt_lang']
    text = meta['text']
    with SYNTH_LOCK:
        t0 = time.time()
        import numpy as np
        chunks = []
        sr = int(STATE.get('sample_rate') or 48000)
        _install_fixed_seed_hook()
        _set_fixed_seed(meta)
        try:
            for item in TTS_OBJ.run(inputs):
                if not item:
                    continue
                item_sr, chunk = item
                sr = int(item_sr or sr)
                arr = np.asarray(chunk)
                if arr.dtype != np.int16:
                    arr = (np.clip(arr.astype('float32'), -1.0, 1.0) * 32767.0).astype(np.int16)
                arr = np.ascontiguousarray(arr).reshape(-1)
                if arr.size:
                    chunks.append(arr)
        finally:
            _clear_fixed_seed()
        if not chunks:
            raise RuntimeError('model returned no audio')
        out = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        log('synth lang={} prompt_lang={} chars={} sr={} dur={:.2f}s in {:.1f}s'.format(
            text_lang, prompt_lang, len(text), sr, out.size / float(sr), time.time() - t0))
        return sr, out.tobytes()


def _stream_chunks(inputs, meta):
    """Yield raw PCM16 fragment bytes as GPT-SoVITS finishes each fragment."""
    import numpy as np
    with SYNTH_LOCK:
        t0 = time.time()
        sr = int(STATE.get('sample_rate') or 48000)
        total = 0
        _install_fixed_seed_hook()
        _set_fixed_seed(meta)
        try:
            for item in TTS_OBJ.run(inputs):
                if not item:
                    continue
                item_sr, chunk = item
                sr = int(item_sr or sr)
                arr = np.asarray(chunk)
                if arr.dtype != np.int16:
                    arr = (np.clip(arr.astype('float32'), -1.0, 1.0) * 32767.0).astype(np.int16)
                arr = np.ascontiguousarray(arr).reshape(-1)
                if not arr.size:
                    continue
                total += int(arr.size)
                yield arr.tobytes()
            if total <= 0:
                raise RuntimeError('model returned no audio')
            log('stream lang={} prompt_lang={} chars={} sr={} dur={:.2f}s in {:.1f}s'.format(
                meta['text_lang'], meta['prompt_lang'], len(meta['text']), sr,
                total / float(sr), time.time() - t0))
        finally:
            _clear_fixed_seed()


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    server_version = 'CosyVoiceGSV5Worker/1.0'
    disable_nagle_algorithm = True

    def log_message(self, fmt, *args):  # noqa: A003
        sys.stdout.write('[gsv5 http] ' + (fmt % args) + '\n')
        sys.stdout.flush()

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path.split('?')[0] == '/health':
            payload = dict(STATE)
            payload['ok'] = STATE['state'] == 'ready'
            payload['elapsed'] = round(time.time() - STATE['t0'], 1)
            self._json(200, payload)
        else:
            self._json(404, {'error': 'not found'})

    def do_POST(self):  # noqa: N802
        path = self.path.split('?')[0]
        if path == '/shutdown':
            self._json(200, {'ok': True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if path != '/synth':
            self._json(404, {'error': 'not found'})
            return
        headers_sent = False
        try:
            length = int(self.headers.get('Content-Length') or 0)
            payload = json.loads(self.rfile.read(length).decode('utf-8') or '{}')
            if payload.get('stream'):
                # Validation and the first fragment happen before headers, so
                # prompt/reference errors surface as JSON instead of an interrupted stream.
                inputs, meta = _prepare(payload)
                inputs = dict(inputs)
                inputs['streaming_mode'] = False
                inputs['return_fragment'] = True
                sr = int(STATE.get('sample_rate') or 48000)
                gen = _stream_chunks(inputs, meta)
                try:
                    first = next(gen)
                except StopIteration:
                    first = None
                if not first:
                    raise RuntimeError('model returned no audio')
                self.send_response(200)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('X-Sample-Rate', str(sr))
                self.send_header('Connection', 'close')
                self.end_headers()
                headers_sent = True
                self.wfile.write(len(first).to_bytes(4, 'big'))
                self.wfile.write(first)
                self.wfile.flush()
                for pcm in gen:
                    if not pcm:
                        continue
                    self.wfile.write(len(pcm).to_bytes(4, 'big'))
                    self.wfile.write(pcm)
                    self.wfile.flush()
                self.wfile.write(b'\x00\x00\x00\x00')
                self.wfile.flush()
                return
            sr, pcm = _synth(payload)
            self.send_response(200)
            self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('X-Sample-Rate', str(sr))
            self.send_header('Content-Length', str(len(pcm)))
            self.end_headers()
            self.wfile.write(pcm)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            if headers_sent:
                # Mid-stream failures can only close the connection without the
                # zero-length terminator, which the server reports as interrupted.
                self.close_connection = True
                try:
                    self.wfile.flush()
                except Exception:  # noqa: BLE001
                    pass
                return
            self._json(500, {'error': str(e)[:800] or e.__class__.__name__})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--src', required=True)
    ap.add_argument('--models', required=True)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--variant', default='v5dev')
    ap.add_argument('--qwen-emo', default='')
    ap.add_argument('--gpt-weights', default='')
    ap.add_argument('--sovits-weights', default='')
    args = ap.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    server.daemon_threads = True
    threading.Thread(target=_load, args=(args,), daemon=True).start()
    log('http listening on', args.port)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        try:
            server.server_close()
        except Exception:  # noqa: BLE001
            pass
        log('exit')


if __name__ == '__main__':
    main()
