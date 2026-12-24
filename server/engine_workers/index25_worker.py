"""Isolated worker for IndexTTS-2.5 (runs under the engine's own Python env).

Protocol:
  GET  /health   -> JSON status
  POST /synth    -> raw PCM16 LE (X-Sample-Rate: 22050); with {"stream": true}
                    framed PCM16 LE: 4-byte BE length + payload per frame, a
                    zero-length frame terminates the stream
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
    'inference_mode': 'default',
    'requested_inference_mode': 'default',
    'vllm': {
        'installed': False, 'compatible': False, 'available': False,
        'reason': '', 'version': '',
    },
    'probe': {},
    'fallbacks': [],
    'last_fallbacks': [],
    'active_options': {'inference_mode': 'default', 'vllm_available': False},
    't0': time.time(),
}
MODEL = None
SYNTH_LOCK = threading.Lock()
_FIXED_SEED = None
KANA_RE = re.compile(r'[\u3040-\u30ff]')
HAN_RE = re.compile(r'[\u3400-\u9fff]')


def log(*args):
    print('[index25]', *args, flush=True)


def evaluate_vllm_compat(installed, version='', torch_version='', cuda_available=False,
                         import_error=''):
    """Pure vLLM install/compat verdict (shared shape with engines.py)."""
    info = {
        'installed': bool(installed),
        'version': str(version or ''),
        'compatible': False,
        'available': False,
        'reason': '',
    }
    if import_error:
        info['reason'] = 'vLLM 导入失败：{}'.format(import_error)
        return info
    if not installed:
        info['reason'] = 'vLLM 未安装'
        return info
    if not cuda_available:
        info['reason'] = 'vLLM 需要可用的 CUDA 设备'
        return info
    try:
        major = int(str(torch_version or '').split('.')[0])
    except (TypeError, ValueError):
        major = None
    if major is not None and major < 2:
        info['reason'] = 'vLLM 与当前 PyTorch 版本不兼容：torch {}'.format(torch_version)
        return info
    info['compatible'] = True
    info['available'] = True
    return info


def _detect_vllm(torch_version='', cuda_available=False):
    installed = False
    version = ''
    error = ''
    try:
        import importlib.util
        spec = importlib.util.find_spec('vllm')
        if spec is not None:
            installed = True
            try:
                import vllm
                version = str(getattr(vllm, '__version__', '') or '')
            except Exception as e:  # noqa: BLE001
                error = str(e)[:200] or e.__class__.__name__
    except Exception as e:  # noqa: BLE001
        error = str(e)[:200] or e.__class__.__name__
    return evaluate_vllm_compat(installed, version, torch_version, cuda_available, error)


def _record_fallbacks(reasons):
    items = [str(x).strip() for x in (reasons or []) if str(x or '').strip()]
    if not items:
        return
    hist = STATE.setdefault('fallbacks', [])
    for reason in items:
        log('fallback:', reason)
        if reason not in hist:
            hist.append(reason)
    del hist[:-20]


def _resolve_mode(payload):
    """Pick the per-request inference mode without ever replacing default silently."""
    raw = payload.get('inference_mode') if isinstance(payload, dict) else None
    if raw is None or str(raw).strip() == '':
        requested = STATE.get('inference_mode') or STATE.get('requested_inference_mode') or 'default'
    else:
        requested = raw
    requested = str(requested).strip().lower()
    if requested not in ('default', 'vllm'):
        requested = 'default'
    vllm = STATE.get('vllm') if isinstance(STATE.get('vllm'), dict) else {}
    available = bool(vllm.get('available'))
    if requested == 'default':
        STATE['active_options'] = {'inference_mode': 'default', 'vllm_available': available}
        return 'default', []
    if not available:
        reason = 'vLLM 不可用（{}），已回退默认推理'.format(vllm.get('reason') or '未知原因')
        STATE['active_options'] = {'inference_mode': 'default', 'vllm_available': False}
        return 'default', [reason]
    accel = getattr(MODEL, 'vllm_infer', None) or getattr(MODEL, 'infer_vllm', None)
    if not callable(accel):
        reason = 'vLLM 已安装但当前 IndexTTS-2.5 未提供 vLLM 推理入口，已回退默认推理'
        STATE['active_options'] = {'inference_mode': 'default', 'vllm_available': True}
        return 'default', [reason]
    STATE['active_options'] = {'inference_mode': 'vllm', 'vllm_available': True}
    return 'vllm', []


def _norm_lang(text, lang):
    lang = str(lang or 'auto').lower()
    if lang in ('zh', 'zhen', 'en', 'ja', 'es', 'ar'):
        return lang
    if lang not in ('auto', ''):
        raise RuntimeError('IndexTTS-2.5 不支持语种：{}'.format(lang))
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
        cuda_ok = torch.cuda.is_available() and not getattr(torch.version, 'hip', None)
        torch_version = str(getattr(torch, '__version__', '') or '')
        vllm_info = _detect_vllm(torch_version, bool(torch.cuda.is_available()))
        STATE['vllm'] = vllm_info
        STATE['probe'] = {
            'torch': torch_version,
            'cuda': bool(torch.cuda.is_available()),
            'cuda_version': str(getattr(torch.version, 'cuda', '') or ''),
            'vllm': dict(vllm_info),
        }
        requested_mode = str(getattr(args, 'inference_mode', 'default') or 'default').strip().lower()
        if requested_mode not in ('default', 'vllm'):
            requested_mode = 'default'
        STATE['requested_inference_mode'] = requested_mode
        log('probe:', 'torch=', torch_version, 'cuda=', bool(torch.cuda.is_available()),
            'vllm=', vllm_info.get('available'), 'reason=', vllm_info.get('reason') or '-')
        if requested_mode == 'vllm':
            if vllm_info.get('available'):
                STATE['inference_mode'] = 'vllm'
                STATE['active_options'] = {'inference_mode': 'vllm', 'vllm_available': True}
                log('inference mode: vllm (experimental opt-in)')
            else:
                reason = 'vLLM 不可用（{}），已回退默认推理'.format(
                    vllm_info.get('reason') or '未知原因')
                STATE['inference_mode'] = 'default'
                STATE['active_options'] = {'inference_mode': 'default', 'vllm_available': False}
                _record_fallbacks([reason])
                log('inference mode vllm requested but unavailable; using default:', reason)
        else:
            STATE['inference_mode'] = 'default'
            STATE['active_options'] = {
                'inference_mode': 'default',
                'vllm_available': bool(vllm_info.get('available')),
            }
        if dev_arg in ('', 'auto', 'cuda'):
            device = 'cuda:0' if cuda_ok else 'cpu'
        else:
            device = dev_arg
        if str(device).startswith('cuda') and not cuda_ok:
            log('CUDA unavailable, falling back to CPU')
            device = 'cpu'
        use_cuda = str(device).startswith('cuda')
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
        if not STATE.get('probe'):
            STATE['probe'] = {
                'torch': '', 'cuda': False, 'cuda_version': '',
                'vllm': dict(STATE.get('vllm') or {}),
            }
        STATE['state'] = 'error'
        STATE['error'] = str(e)[:400] or e.__class__.__name__
        traceback.print_exc()
        log('load failed:', repr(e))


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
    gpt = getattr(MODEL, 'gpt', None)
    if gpt is None or getattr(gpt, '_studio_fixed_seed_wrapped', False):
        return
    orig = getattr(gpt, 'inference_speech', None)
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
        gpt.inference_speech = wrapped
        gpt._studio_fixed_seed_wrapped = True
    except Exception:  # noqa: BLE001
        pass


def _set_fixed_seed(meta):
    global _FIXED_SEED
    if not meta.get('fixed_sentence_seed', True):
        _FIXED_SEED = None
        return
    try:
        seed = int(meta.get('seed', 0))
    except (TypeError, ValueError):
        seed = 0
    _FIXED_SEED = seed if seed >= 0 else None


def _clear_fixed_seed():
    global _FIXED_SEED
    _FIXED_SEED = None


def _infer_args(payload):
    """Validate one request and build MODEL.infer kwargs (no model work)."""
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
    kwargs = {
        'spk_audio_prompt': spk,
        'text': text,
        'output_path': None,
        'lang': lang,
        'emo_audio_prompt': emo_audio_prompt,
        'emo_alpha': emo_alpha,
        'emo_vector': emo_vector,
        'use_emo_text': use_emo_text,
        'emo_text': emo_text if use_emo_text else None,
        'use_random': False,
        'interval_silence': interval_silence,
        'verbose': False,
        'max_text_tokens_per_segment': max_tokens,
        'duration_factor': dur,
        'text_normalization': bool(payload.get('text_normalization', True)),
    }
    meta = {
        'seed': int(payload.get('seed', 0) or 0),
        'fixed_sentence_seed': bool(payload.get('fixed_sentence_seed', True)),
        'text': text,
        'lang': lang,
    }
    mode, fallback_reasons = _resolve_mode(payload)
    meta['inference_mode'] = mode
    meta['fallbacks'] = list(fallback_reasons)
    STATE['last_fallbacks'] = list(fallback_reasons)
    if fallback_reasons:
        _record_fallbacks(fallback_reasons)
    return kwargs, meta


def _infer_call(kwargs, mode, meta, stream=False):
    """Call default infer (unchanged) or the explicit guarded vLLM path."""
    if mode == 'vllm':
        fn = getattr(MODEL, 'vllm_infer', None) or getattr(MODEL, 'infer_vllm', None)
        if callable(fn):
            try:
                return fn(stream_return=stream, **kwargs)
            except Exception as e:  # noqa: BLE001
                reason = 'vLLM 推理失败，已回退默认推理：{}'.format(
                    str(e)[:180] or e.__class__.__name__)
                meta.setdefault('fallbacks', []).append(reason)
                _record_fallbacks([reason])
                STATE['last_fallbacks'] = list(meta['fallbacks'])
                STATE['active_options'] = {
                    'inference_mode': 'default', 'vllm_available': True,
                }
    return MODEL.infer(stream_return=stream, **kwargs)


def _synth(payload):
    kwargs, meta = _infer_args(payload)
    with SYNTH_LOCK:
        t0 = time.time()
        _install_fixed_seed_hook()
        _set_fixed_seed(meta)
        try:
            import torch
            torch.manual_seed(meta['seed'])
        except Exception:  # noqa: BLE001
            pass
        try:
            res = _infer_call(kwargs, meta.get('inference_mode', 'default'), meta, stream=False)
            # stream_return=False returns (sr, wav_data) or None; be tolerant of generators
            if res is not None and hasattr(res, '__next__'):
                res = list(res)[0]
        finally:
            _clear_fixed_seed()
        if res is None:
            raise RuntimeError('model returned no audio')
        sr, data = res
        import numpy as np
        arr = np.asarray(data)
        if arr.dtype != np.int16:
            arr = (np.clip(arr.astype('float32'), -1.0, 1.0) * 32767.0).astype(np.int16)
        arr = np.ascontiguousarray(arr).reshape(-1)
        log('synth lang={} chars={} sr={} dur={:.2f}s in {:.1f}s'.format(
            meta['lang'], len(meta['text']), sr, len(arr) / float(sr), time.time() - t0))
        return int(sr), arr.tobytes()


def _stream_chunks(kwargs, meta):
    """Yield raw PCM16 chunk bytes as the model produces them.

    infer(stream_return=True) yields alternating wav and silence tensors for
    each internal segment, including a trailing silence. Hold one chunk back
    so the last all-zero silence can be dropped instead of adding dead air;
    the final wav chunk itself is still emitted.
    """
    import numpy as np
    import torch
    sr = int(STATE.get('sample_rate') or 22050)
    with SYNTH_LOCK:
        t0 = time.time()
        _install_fixed_seed_hook()
        _set_fixed_seed(meta)
        try:
            try:
                torch.manual_seed(meta['seed'])
            except Exception:  # noqa: BLE001
                pass
            try:
                gen = _infer_call(kwargs, meta.get('inference_mode', 'default'), meta, stream=True)
                if gen is None:
                    raise RuntimeError('model returned no audio')
                if not hasattr(gen, '__next__'):
                    gen = iter(gen)

                def to_pcm(item):
                    if not isinstance(item, torch.Tensor) or item.numel() == 0:
                        return None
                    arr = item.detach().cpu().to(torch.float32).numpy().reshape(-1)
                    # stream_return wavs are already scaled to +/-32767 float.
                    arr = np.clip(arr, -32767.0, 32767.0).astype(np.int16)
                    return np.ascontiguousarray(arr)

                held = None
                total = 0
                for item in gen:
                    chunk = to_pcm(item)
                    if chunk is None:
                        continue
                    if held is not None:
                        total += int(held.size)
                        yield held.tobytes()
                    held = chunk
                if held is not None and bool(held.any()):
                    total += int(held.size)
                    yield held.tobytes()
                if total <= 0:
                    raise RuntimeError('model returned no audio')
                log('stream lang={} chars={} sr={} dur={:.2f}s in {:.1f}s'.format(
                    meta['lang'], len(meta['text']), sr, total / float(sr), time.time() - t0))
            finally:
                _clear_fixed_seed()
        except Exception:
            raise


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    server_version = 'CosyVoiceIndex25Worker/1.0'
    disable_nagle_algorithm = True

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
        headers_sent = False
        try:
            length = int(self.headers.get('Content-Length') or 0)
            payload = json.loads(self.rfile.read(length).decode('utf-8') or '{}')
            if payload.get('stream'):
                # Validation runs before headers so bad requests still get JSON.
                kwargs, meta = _infer_args(payload)
                sr = int(STATE.get('sample_rate') or 22050)
                self.send_response(200)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('X-Sample-Rate', str(sr))
                fallbacks = [str(x) for x in (meta.get('fallbacks') or []) if str(x).strip()]
                if fallbacks:
                    self.send_header('X-Fallbacks', json.dumps(fallbacks, ensure_ascii=True))
                self.send_header('Connection', 'close')
                self.end_headers()
                headers_sent = True
                for pcm in _stream_chunks(kwargs, meta):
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
            fallbacks = [str(x) for x in (STATE.get('last_fallbacks') or []) if str(x).strip()]
            if fallbacks:
                self.send_header('X-Fallbacks', json.dumps(fallbacks, ensure_ascii=True))
            self.send_header('Content-Length', str(len(pcm)))
            self.end_headers()
            self.wfile.write(pcm)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            if headers_sent:
                # No status line is possible mid-stream; closing without the
                # zero-length terminator tells the client the stream broke.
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
    ap.add_argument('--qwen-emo', default='auto')
    ap.add_argument('--inference-mode', dest='inference_mode', default='default',
                    choices=('default', 'vllm'))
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
