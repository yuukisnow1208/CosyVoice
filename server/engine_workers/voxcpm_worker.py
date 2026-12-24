"""Isolated worker for VoxCPM2 (runs under the engine's own Python env).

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
    'engine': 'voxcpm',
    'sample_rate': 48000,
    'error': '',
    'device': '',
    'lora_weights': '',
    'load_denoiser': False,
    'streaming': False,
    't0': time.time(),
}
MODEL = None
SYNTH_LOCK = threading.Lock()


def log(*args):
    print('[voxcpm]', *args, flush=True)


def _load(args):
    global MODEL
    try:
        src = os.path.abspath(args.src)
        models = os.path.abspath(args.models)
        if src not in sys.path:
            sys.path.insert(0, src)
        os.chdir(models)
        import torch
        from voxcpm import VoxCPM

        dev_arg = (args.device or 'auto').strip()
        cuda_ok = torch.cuda.is_available() and not getattr(torch.version, 'hip', None)
        if dev_arg in ('', 'auto'):
            device = 'cuda:0' if cuda_ok else None
        elif dev_arg == 'cuda':
            device = 'cuda:0'
        else:
            device = dev_arg
        if device and str(device).startswith('cuda') and not cuda_ok:
            raise RuntimeError('未检测到可用的 NVIDIA CUDA 设备，请改用 CPU 环境或检查显卡驱动')
        lora_weights = ''
        lora_arg = (getattr(args, 'lora_weights', '') or '').strip()
        if lora_arg:
            lora_weights = os.path.abspath(lora_arg)
            if not os.path.isdir(lora_weights):
                raise RuntimeError('LoRA 权重目录不存在：' + lora_weights)
            if not os.path.isfile(os.path.join(lora_weights, 'lora_config.json')):
                raise RuntimeError('LoRA 权重目录缺少 lora_config.json：' + lora_weights)
        load_denoiser = bool(getattr(args, 'load_denoiser', False))
        STATE['load_denoiser'] = load_denoiser
        log('loading model:', models, 'device=', device or 'auto', 'lora=', lora_weights or 'none',
            'denoiser=', load_denoiser)
        with SYNTH_LOCK:
            load_kw = {}
            if lora_weights:
                load_kw['lora_weights_path'] = lora_weights
            tts = VoxCPM.from_pretrained(
                models,
                load_denoiser=load_denoiser,
                optimize=False,
                device=device,
                local_files_only=True,
                **load_kw,
            )
            MODEL = tts
        try:
            sr = int(getattr(tts.tts_model, 'sample_rate', 48000) or 48000)
        except Exception:  # noqa: BLE001
            sr = 48000
        streaming_ok = callable(getattr(tts, 'generate_streaming', None))
        STATE.update({
            'state': 'ready',
            'sample_rate': sr,
            'device': str(getattr(tts.tts_model, 'device', '') or device or 'auto'),
            'lora_weights': lora_weights,
            'load_denoiser': load_denoiser,
            'streaming': streaming_ok,
            'error': '',
        })
        log('ready in {:.1f}s sr={} device={} streaming={} denoiser={}'.format(
            time.time() - STATE['t0'], sr, STATE['device'], streaming_ok, load_denoiser))
    except Exception as e:  # noqa: BLE001
        STATE['state'] = 'error'
        STATE['error'] = str(e)[:500] or e.__class__.__name__
        traceback.print_exc()
        log('load failed:', repr(e))


def _synth_kwargs(payload):
    if STATE['state'] != 'ready' or MODEL is None:
        raise RuntimeError(STATE.get('error') or 'engine is not ready')
    text = str(payload.get('text') or '').strip()
    if not text:
        raise RuntimeError('text is empty')
    mode = str(payload.get('mode') or 'clone').strip().lower()
    if mode not in ('clone', 'design', 'ultimate', 'basic'):
        raise RuntimeError('VoxCPM2 不支持合成模式：{}'.format(mode))
    style = str(payload.get('style') or '').strip()
    if style.startswith('(') and style.endswith(')'):
        style = style[1:-1].strip()
    if mode in ('ultimate', 'basic'):
        style = ''
    if mode == 'design' and not style:
        raise RuntimeError('声音设计需要填写风格或音色描述')
    if style and not text.lstrip().startswith('('):
        text = '({}){}'.format(style, text)
    ref = str(payload.get('ref_audio_path') or payload.get('spk_audio_prompt') or '').strip()
    prompt_text = str(payload.get('prompt_text') or '').strip()
    if mode == 'ultimate':
        if not ref or not os.path.isfile(ref):
            raise RuntimeError('reference audio missing')
        if not prompt_text:
            raise RuntimeError('极致克隆需要参考文本（请在克隆该音色时填写样本文本）')
    elif mode == 'clone':
        if not ref or not os.path.isfile(ref):
            raise RuntimeError('reference audio missing')
    try:
        cfg_value = float(payload.get('cfg_value', 2.0))
    except (TypeError, ValueError):
        cfg_value = 2.0
    cfg_value = max(0.5, min(4.0, cfg_value))
    try:
        steps = int(payload.get('inference_timesteps', 10))
    except (TypeError, ValueError):
        steps = 10
    steps = max(2, min(64, steps))
    try:
        seed = int(payload.get('seed') or 0)
    except (TypeError, ValueError):
        seed = 0
    kwargs = {
        'text': text,
        'cfg_value': cfg_value,
        'inference_timesteps': steps,
        'normalize': bool(payload.get('normalize', False)),
        'denoise': False,
        'retry_badcase': bool(payload.get('retry_badcase', True)),
        'seed': seed,
    }
    if mode == 'ultimate':
        kwargs['reference_wav_path'] = ref
        kwargs['prompt_wav_path'] = ref
        kwargs['prompt_text'] = prompt_text
    elif mode == 'clone':
        kwargs['reference_wav_path'] = ref
    meta = {'mode': mode, 'text': text, 'cfg': cfg_value, 'steps': steps}
    return int(STATE.get('sample_rate') or 48000), meta, kwargs


def _synth(payload):
    sr, meta, kwargs = _synth_kwargs(payload)
    with SYNTH_LOCK:
        t0 = time.time()
        wav = MODEL.generate(**kwargs)
        import numpy as np
        arr = np.asarray(wav, dtype='float32').reshape(-1)
        if arr.size and not np.isfinite(arr).all():
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype('<i2').tobytes()
        log('synth mode={} chars={} sr={} dur={:.2f}s cfg={} steps={} in {:.1f}s'.format(
            meta['mode'], len(meta['text']), sr, len(arr) / float(sr), meta['cfg'], meta['steps'], time.time() - t0))
        return sr, pcm


def _stream_chunks(payload):
    import numpy as np
    sr, meta, kwargs = _synth_kwargs(payload)
    gen_fn = getattr(MODEL, 'generate_streaming', None)
    if not callable(gen_fn):
        raise RuntimeError('当前 VoxCPM2 版本不支持流式合成')
    stream_kwargs = dict(kwargs)
    stream_kwargs['retry_badcase'] = False
    with SYNTH_LOCK:
        t0 = time.time()
        gen = gen_fn(**stream_kwargs)
        if gen is None:
            raise RuntimeError('model returned no audio')
        if not hasattr(gen, '__next__'):
            gen = iter(gen)
        total = 0
        for item in gen:
            arr = np.asarray(item, dtype='float32').reshape(-1)
            if not arr.size:
                continue
            if not np.isfinite(arr).all():
                arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
            pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype('<i2').tobytes()
            if not pcm:
                continue
            total += int(arr.size)
            yield pcm
        if total <= 0:
            raise RuntimeError('model returned no audio')
        log('stream mode={} chars={} sr={} dur={:.2f}s cfg={} steps={} in {:.1f}s'.format(
            meta['mode'], len(meta['text']), sr, total / float(sr), meta['cfg'], meta['steps'], time.time() - t0))


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    server_version = 'CosyVoiceVoxCPMWorker/1.1'
    disable_nagle_algorithm = True

    def log_message(self, fmt, *args):  # noqa: A003
        sys.stdout.write('[voxcpm http] ' + (fmt % args) + '\n')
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
                sr = int(STATE.get('sample_rate') or 48000)
                gen = _stream_chunks(payload)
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
                self.close_connection = True
                try:
                    self.wfile.flush()
                except Exception:  # noqa: BLE001
                    pass
                return
            self._json(500, {'error': str(e)[:800] or e.__class__.__name__})


def _build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--src', required=True)
    ap.add_argument('--models', required=True)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--variant', default='')
    ap.add_argument('--lora-weights', default='')
    ap.add_argument('--load-denoiser', action='store_true', default=False)
    return ap


def main():
    args = _build_parser().parse_args()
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
