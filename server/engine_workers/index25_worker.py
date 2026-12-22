"""Isolated worker for IndexTTS-2.5 (runs under the engine's own Python env).

Protocol:
  GET  /health   -> JSON status
  POST /synth    -> raw PCM16 LE (X-Sample-Rate: 22050)
  POST /shutdown -> exit
"""
import argparse
import json
import os
import re
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {
    'state': 'loading',
    'engine': 'index25',
    'sample_rate': 22050,
    'error': '',
    'device': '',
    'qwen_emo': False,
    'use_bf16': False,
    't0': time.time(),
}
MODEL = None
SYNTH_LOCK = threading.Lock()
KANA_RE = re.compile(r'[\u3040-\u30ff]')
HAN_RE = re.compile(r'[\u3400-\u9fff]')


def log(*args):
    print('[index25]', *args, flush=True)


def _norm_lang(text, lang):
    lang = str(lang or 'auto').lower()
    if lang in ('zh', 'zhen', 'en', 'ja', 'yue', 'es', 'ar'):
        return lang
    if KANA_RE.search(text or ''):
        return 'ja'
    if HAN_RE.search(text or ''):
        return 'zh'
    return 'en'


def _load(args):
    global MODEL
    try:
        src = os.path.abspath(args.src)
        models = os.path.abspath(args.models)
        if src not in sys.path:
            sys.path.insert(0, src)
        os.chdir(src)
        import torch
        from indextts.infer_v2_5 import IndexTTS2

        dev_arg = (args.device or 'auto').strip()
        device = None if dev_arg in ('', 'auto') else dev_arg
        cuda_ok = torch.cuda.is_available()
        use_cuda = cuda_ok and (device is None or str(device).startswith('cuda'))
        if device is None and not cuda_ok:
            device = None  # let IndexTTS pick cpu/xpu/mps
        use_bf16 = False
        if use_cuda:
            try:
                if torch.cuda.is_bf16_supported():
                    use_bf16 = True
            except Exception:  # noqa: BLE001
                use_bf16 = False
        if os.environ.get('INDEX25_BF16', '') in ('0', 'false', 'False'):
            use_bf16 = False

        qwen_dir = os.path.join(models, 'qwen0.6bemo4-merge')
        qwen_files = os.path.isfile(os.path.join(qwen_dir, 'config.json')) and \
            os.path.isfile(os.path.join(qwen_dir, 'model.safetensors'))
        qarg = str(args.qwen_emo or 'auto').lower()
        if qarg in ('1', 'true', 'yes', 'on'):
            use_qwen = bool(qwen_files)
        elif qarg in ('0', 'false', 'no', 'off'):
            use_qwen = False
        else:
            vram = 0.0
            if use_cuda:
                try:
                    idx = int(str(device or 'cuda:0').split(':')[-1]) if ':' in str(device or '') else 0
                    vram = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
                except Exception:  # noqa: BLE001
                    vram = 0.0
            use_qwen = bool(qwen_files and use_cuda and vram >= 10.0)
        log('loading model:', models, 'device=', device or 'auto', 'bf16=', use_bf16, 'qwen_emo=', use_qwen)
        tts = IndexTTS2(
            cfg_path=os.path.join(models, 'config.yaml'),
            model_dir=models,
            use_bf16=use_bf16,
            device=device,
            use_cuda_kernel=False,
            use_deepspeed=False,
            use_accel=False,
            use_torch_compile=False,
            use_qwen_emo=use_qwen,
        )
        MODEL = tts
        STATE.update({
            'state': 'ready',
            'device': str(getattr(tts, 'device', '') or ''),
            'qwen_emo': bool(getattr(tts, 'qwen_emo', None) is not None),
            'use_bf16': bool(getattr(tts, 'use_bf16', False)),
            'error': '',
        })
        log('ready in {:.1f}s'.format(time.time() - STATE['t0']))
    except Exception as e:  # noqa: BLE001
        STATE['state'] = 'error'
        STATE['error'] = str(e)[:400] or e.__class__.__name__
        traceback.print_exc()
        log('load failed:', repr(e))


def _synth(payload):
    if STATE['state'] != 'ready' or MODEL is None:
        raise RuntimeError(STATE.get('error') or 'engine is not ready')
    text = str(payload.get('text') or '').strip()
    if not text:
        raise RuntimeError('text is empty')
    spk = str(payload.get('spk_audio_prompt') or '')
    if not spk or not os.path.isfile(spk):
        raise RuntimeError('reference audio missing')
    lang = _norm_lang(text, payload.get('lang'))
    emo_vector = payload.get('emo_vector')
    if isinstance(emo_vector, list):
        vals = []
        for i in range(8):
            try:
                v = float(emo_vector[i]) if i < len(emo_vector) else 0.0
            except (TypeError, ValueError):
                v = 0.0
            vals.append(max(0.0, min(1.0, v)))
        emo_vector = vals if any(v > 0 for v in vals) else None
    else:
        emo_vector = None
    use_emo_text = bool(payload.get('use_emo_text')) and bool(emo_vector is None)
    emo_text = str(payload.get('emo_text') or '').strip() or None
    if use_emo_text and getattr(MODEL, 'qwen_emo', None) is None:
        raise RuntimeError('情感文本控制需要加载 QwenEmotion（当前显存不足或未下载 qwen 模型）')
    emo_audio = str(payload.get('emo_audio_prompt') or '').strip()
    if emo_audio and not os.path.isfile(emo_audio):
        raise RuntimeError('emotion reference audio missing')
    # Three emotion modes are mutually exclusive: vector > natural-language text > audio.
    emo_audio_prompt = None if (emo_vector is not None or use_emo_text or not emo_audio) else emo_audio
    try:
        emo_alpha = float(payload.get('emo_alpha', 1.0))
    except (TypeError, ValueError):
        emo_alpha = 1.0
    emo_alpha = max(0.0, min(1.0, emo_alpha))
    try:
        dur = float(payload.get('duration_factor', 1.0))
    except (TypeError, ValueError):
        dur = 1.0
    dur = max(0.5, min(2.0, dur))
    try:
        max_tokens = int(payload.get('max_text_tokens_per_segment', 120))
    except (TypeError, ValueError):
        max_tokens = 120
    max_tokens = max(40, min(220, max_tokens))
    try:
        interval_silence = int(float(payload.get('interval_silence', 0) or 0))
    except (TypeError, ValueError):
        interval_silence = 0
    interval_silence = max(0, min(2000, interval_silence))
    with SYNTH_LOCK:
        t0 = time.time()
        try:
            import torch
            torch.manual_seed(int(payload.get('seed', 0) or 0))
        except Exception:  # noqa: BLE001
            pass
        res = MODEL.infer(
            spk_audio_prompt=spk,
            text=text,
            output_path=None,
            lang=lang,
            emo_audio_prompt=emo_audio_prompt,
            emo_alpha=emo_alpha,
            emo_vector=emo_vector,
            use_emo_text=use_emo_text,
            emo_text=emo_text if use_emo_text else None,
            use_random=False,
            interval_silence=interval_silence,
            verbose=False,
            max_text_tokens_per_segment=max_tokens,
            stream_return=False,
            duration_factor=dur,
            text_normalization=bool(payload.get('text_normalization', True)),
        )
        # stream_return=False returns (sr, wav_data) or None; be tolerant of generators
        if res is not None and hasattr(res, '__next__'):
            res = list(res)[0]
        if res is None:
            raise RuntimeError('model returned no audio')
        sr, data = res
        import numpy as np
        arr = np.asarray(data)
        if arr.dtype != np.int16:
            arr = (np.clip(arr.astype('float32'), -1.0, 1.0) * 32767.0).astype(np.int16)
        arr = np.ascontiguousarray(arr).reshape(-1)
        log('synth lang={} chars={} sr={} dur={:.2f}s in {:.1f}s'.format(
            lang, len(text), sr, len(arr) / float(sr), time.time() - t0))
        return int(sr), arr.tobytes()


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    server_version = 'CosyVoiceIndex25Worker/1.0'

    def log_message(self, fmt, *args):  # noqa: A003
        sys.stdout.write('[index25 http] ' + (fmt % args) + '\n')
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
        try:
            length = int(self.headers.get('Content-Length') or 0)
            payload = json.loads(self.rfile.read(length).decode('utf-8') or '{}')
            sr, pcm = _synth(payload)
            self.send_response(200)
            self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('X-Sample-Rate', str(sr))
            self.send_header('Content-Length', str(len(pcm)))
            self.end_headers()
            self.wfile.write(pcm)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._json(500, {'error': str(e)[:800] or e.__class__.__name__})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--src', required=True)
    ap.add_argument('--models', required=True)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--variant', default='')
    ap.add_argument('--qwen-emo', default='auto')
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
