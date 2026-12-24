"""CosyVoice Studio backend server.

FastAPI service wrapping the CosyVoice3 AutoModel (RL weights):
  GET  /api/health              liveness + model/device info
  GET  /api/voices              preset + user voice registry
  GET  /api/voices/{id}/sample  audition wav for a voice
  POST /api/tts                 non-streaming synthesis -> wav bytes
  POST /api/vc/source           upload a source clip for voice conversion
  POST /api/vc                  short (<=30 s) voice conversion -> wav bytes
  WS   /api/ws                  streaming synthesis / voice conversion -> pcm16 + events
  POST /api/clone               upload prompt wav + text -> new user voice
  POST /api/voices/{id}         update user voice meta (rename / tags / favorite)
  POST /api/decode              transcode an exotic upload (wma…) -> mono wav

Run:  python server/app.py  (from repo root, inside the project venv)
"""
import asyncio
import hashlib
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid

import numpy as np
import torch
import torchaudio
import uvicorn
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

import auth_guard
import jsonio
import voice_hash

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'third_party', 'Matcha-TTS'))

# stdio self-defense: when stdout is a pipe (Electron spawn, CI) Python uses
# the ANSI code page on Windows — GBK on zh-CN — and any emoji print (the OV
# engine logs ✅/⌛) raises UnicodeEncodeError before inference even starts.
# Reconfigure to utf-8 with errors=replace so a glyph can never kill the
# server, whatever code page the parent process uses.
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, 'reconfigure'):
        try:
            _stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E402
import engine as eng  # noqa: E402  # the torch/OpenVINO facade
import engines as ext  # noqa: E402  # external local TTS engines (IndexTTS-2.5 / GPT-SoVITS V5)
import engine_ops  # noqa: E402  # GPT-SoVITS training jobs + VoxCPM LoRA manifest validation
import training_ops  # noqa: E402  # unified local training hub (CosyVoice3 / GSV5 / VoxCPM2)
import vc_segment  # noqa: E402  # silence-aware long-source splitter
from synth_profiles import (  # noqa: E402
    get_synth_profile,
    is_native_long_text,
    is_worker_streaming,
    native_pause_params,
    sanitize_markup_for_engine,
)

gsv_training = engine_ops.GsvTraining()

MODEL_DIR_NAMES = ('Fun-CosyVoice3-0.5B-2512', 'Fun-CosyVoice3-0.5B')


def find_model_dir() -> str:
    """Locate the CV3 model directory (models stay external to the app bundle).

    The 2512 refresh ships the same cosyvoice3.yaml and the same llm tensor
    layout as the original drop, so it can simply win when both are present.
    The old folder is left untouched, which makes going back a rename (or a
    COSYVOICE_MODEL_DIR override) rather than a re-download.
    """
    env = os.environ.get('COSYVOICE_MODEL_DIR')
    if env == 'none':  # explicit opt-out: used to smoke-test the model-less boot
        raise RuntimeError('模型尚未下载（COSYVOICE_MODEL_DIR=none）')
    if env and os.path.isfile(os.path.join(env, 'cosyvoice3.yaml')):
        return env
    roots = [
        os.path.join(ROOT, 'pretrained_models'),
        os.path.join(os.environ.get('LOCALAPPDATA') or os.path.expanduser('~'), 'CosyVoiceStudio', 'models'),
    ]
    for name in MODEL_DIR_NAMES:
        for root in roots:
            cand = os.path.join(root, name) if root else ''
            if cand and os.path.isfile(os.path.join(cand, 'cosyvoice3.yaml')):
                return cand
    raise RuntimeError(
        '未找到 CosyVoice3 模型目录（需包含 cosyvoice3.yaml）。'
        '可选位置：安装目录 resources/backend/pretrained_models/、'
        '代码目录 pretrained_models/、'
        '或 %%LOCALAPPDATA%%/CosyVoiceStudio/models/ 下的 '
        + ' 或 '.join(MODEL_DIR_NAMES)
        + '，也可用环境变量 COSYVOICE_MODEL_DIR 指定。')


class ModelUnavailable(RuntimeError):
    """Raised when no weights are on disk.

    The app ships without models now (they are downloaded on first run), so a
    missing model dir must NOT be fatal at import time — otherwise uvicorn dies
    before it binds the port and the UI only ever sees "后端离线", with no way
    to reach the downloader that would fix it.
    """


try:
    MODEL_DIR = find_model_dir()
    MODEL_ERROR = ''
except RuntimeError as _e:  # noqa: BLE001
    MODEL_DIR = ''
    MODEL_ERROR = str(_e)
    print('[model] not found, server starts in model-less mode:', _e, flush=True)
training_hub = training_ops.TrainingHub(MODEL_DIR, ROOT, sys.executable, gsv=gsv_training)
VOICE_DIR = os.environ.get('COSYVOICE_VOICE_DIR') or os.path.normpath(
    os.path.join(ROOT, '..', 'studio', 'resources', 'voices'))
USER_DIR = os.environ.get('COSYVOICE_USER_DIR') or os.path.normpath(
    os.path.join(ROOT, '..', 'studio', 'data'))
PORT = int(os.environ.get('COSYVOICE_PORT', '51701'))
# Per-install nonce shared with the Electron shell (settings-independent so a
# reused backend process keeps accepting the renderer after an app restart).
CLIENT_TOKEN = os.environ.get('COSYVOICE_CLIENT_TOKEN', '').strip()

SYS_PROMPT = 'You are a helpful assistant.'
EOP = '<|endofprompt|>'
MAX_TEXT_LEN = 500

# Voice-conversion source cache. Sources are temporary (the output is what the
# user keeps) and are refreshed/cleaned whenever a new one is uploaded.
VC_SOURCE_TTL = 60 * 60
VC_SOURCES: dict = {}
VC_TMP_DIR = os.path.join(tempfile.gettempdir(), 'cosyvoice-studio-vc')

app = FastAPI(title='CosyVoice Studio Server')
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'], allow_methods=['*'], allow_headers=['*'],
)


@app.exception_handler(ModelUnavailable)
async def _model_unavailable(_req: Request, exc: ModelUnavailable):
    """503 + a machine-readable code so the UI can offer the downloader."""
    from fastapi.responses import JSONResponse
    return JSONResponse(
        status_code=503,
        content={'detail': {'code': 'model_missing', 'message': str(exc)}},
    )


@app.exception_handler(ext.EngineUnavailable)
async def _engine_unavailable(_req: Request, exc: ext.EngineUnavailable):
    from fastapi.responses import JSONResponse
    return JSONResponse(
        status_code=503,
        content={'detail': {'code': 'engine_unavailable', 'message': str(exc)}},
    )


model: AutoModel = None
# The facade owns the model reference; `model` stays as a shorthand because the
# rest of this file (and the ws loop) reads model.sample_rate and friends.
engine = eng.Engine('torch')
infer_lock = asyncio.Lock()  # the model is single-tenant
local_engine = 'cosyvoice'  # active local TTS engine: cosyvoice | index25 | gsv5
LAZY = os.environ.get('COSYVOICE_LAZY', '0') == '1'
current_model_id = 'llm.rl.pt'

# --- warm-up telemetry ---------------------------------------------------------
# Loading the model blocks for 15–60 s. It used to run inside the startup hook,
# which meant uvicorn did not even bind the port until the weights were in VRAM
# — the desktop app showed a dead "离线" for a minute. The port now opens first
# and the load runs in the background; /api/health reports this state so the UI
# can show a progress ring instead of a red dot.
warmup = {'state': 'idle', 't0': 0.0, 'secs': 0.0, 'error': ''}

# --- VRAM residency: always | idle (unload after N min idle) | on_use (unload after each use)
keep_mode = 'always'
IDLE_UNLOAD_SEC = 5 * 60
last_used = time.time()
resident = 'cuda'

# --- service config (API exposure for other apps / LAN / public)
# One switch rules exposure: tts_enabled=True binds 0.0.0.0 (needs app restart,
# binding happens at process start), False binds 127.0.0.1. The per-request
# guard below additionally rejects non-local callers while disabled, so turning
# it off takes effect immediately even before a restart.
service_cfg = {
    'tts_enabled': False,
    'api_key': '',
    'auth_enabled': False,
    'default_voice_id': '',
    'port': PORT,
    'gen_defaults': {
        'stream': True, 'speed': 1.0, 'top_k': 25, 'flow_steps': 10,
        'max_ratio': 20, 'min_ratio': 2, 'sent_min_len': 18, 'text_frontend': True,
        'sentence_pause': 0.0, 'fixed_sentence_seed': True,
    },
}


def load_service_cfg() -> None:
    s = jsonio.read_json(settings_path(), None)
    if not isinstance(s, dict):
        return
    # migrate pre-0.3.45 configs: the old `listen` switch folded into
    # tts_enabled (open to LAN meant listen=lan AND tts_enabled on)
    if 'listen' in s:
        service_cfg['tts_enabled'] = bool(s.get('tts_enabled', False)) and s['listen'] == 'lan'
    else:
        service_cfg['tts_enabled'] = bool(s.get('tts_enabled', False))
    service_cfg['api_key'] = str(s.get('api_key', '') or '').strip()
    service_cfg['auth_enabled'] = bool(s.get('auth_enabled', False)) and bool(service_cfg['api_key'])
    service_cfg['default_voice_id'] = s.get('default_voice_id', '')
    try:
        p = int(s.get('port', PORT))
        if 1024 <= p <= 65535:
            service_cfg['port'] = p
    except (TypeError, ValueError):
        pass
    gd = s.get('gen_defaults')
    if isinstance(gd, dict):
        service_cfg['gen_defaults'].update(gd)


def save_service_cfg() -> None:
    existing = jsonio.read_json(settings_path(), {})
    if not isinstance(existing, dict):
        existing = {}
    existing.pop('listen', None)  # retired key: keep migrating only once
    existing.update({
        'tts_enabled': service_cfg['tts_enabled'],
        'api_key': service_cfg['api_key'],
        'auth_enabled': service_cfg['auth_enabled'],
        'default_voice_id': service_cfg['default_voice_id'],
        'port': service_cfg['port'],
        'gen_defaults': service_cfg['gen_defaults'],
    })
    jsonio.write_json_atomic(settings_path(), existing, indent=2)


# synthesis log (external + local requests), newest first, in-memory
synth_log = []
SYNTH_LOG_MAX = 200
# bounded recent-task ring buffer for /api/diagnostics (no telemetry upload)
RECENT_TASKS_MAX = 50
recent_tasks = []
FALLBACK_LOG_MAX = 100
fallback_log = []
_diag_lock = threading.Lock()


def _record_fallback(engine_id: str, reason: str) -> None:
    reason = str(reason or '').strip()
    if not reason:
        return
    with _diag_lock:
        fallback_log.insert(0, {
            'ts': time.time(), 'engine': str(engine_id or ''), 'reason': reason,
        })
        del fallback_log[FALLBACK_LOG_MAX:]


def record_task(engine_id: str, text_len: int, duration=None, total_ms=None,
                ok: bool = True, error: str = '', fallbacks=None) -> dict:
    dur = None
    try:
        if duration is not None:
            dur = round(float(duration), 3)
    except (TypeError, ValueError):
        dur = None
    tms = None
    try:
        if total_ms is not None:
            tms = round(float(total_ms), 1)
    except (TypeError, ValueError):
        tms = None
    rtf = None
    if dur and dur > 0 and tms is not None:
        rtf = round((tms / 1000.0) / dur, 3)
    entry = {
        'ts': time.time(),
        'engine': str(engine_id or ''),
        'text_len': int(text_len or 0),
        'duration': dur,
        'total_ms': tms,
        'rtf': rtf,
        'ok': bool(ok),
        'error': str(error or '')[:300],
        'fallbacks': [str(x) for x in (fallbacks or []) if str(x or '').strip()],
    }
    with _diag_lock:
        recent_tasks.insert(0, entry)
        del recent_tasks[RECENT_TASKS_MAX:]
    return entry


def _task_fallbacks(eid: str, extra=None) -> list:
    out = [str(x) for x in (extra or []) if str(x or '').strip()]
    try:
        if eid in getattr(ext, 'SPEC_BY_ID', {}) and not ext.SPEC_BY_ID[eid].get('builtin'):
            for reason in ext.worker_last_fallbacks(eid) or []:
                if reason not in out:
                    out.append(reason)
    except Exception:  # noqa: BLE001
        pass
    return out


def is_local_ip(ip: str) -> bool:
    """Requests coming from this machine (the Studio app itself, local tools)."""
    return auth_guard.is_loopback(ip)


@app.middleware('http')
async def auth_middleware(request, call_next):
    headers = request.headers
    client = getattr(request.client, 'host', '') if request.client else ''
    decision = auth_guard.http_decision(
        client_ip=client,
        host=headers.get('host', ''),
        origin=headers.get('origin', ''),
        method=request.method,
        path=request.url.path,
        app_token_ok=auth_guard.tokens_match(headers.get(auth_guard.CLIENT_HEADER, ''), CLIENT_TOKEN),
        auth_enabled=service_cfg['auth_enabled'],
        api_key_configured=bool(service_cfg['api_key']),
        api_key_ok=auth_guard.request_key_ok(
            headers.get('authorization', ''),
            request.query_params.get('token', ''),
            service_cfg['api_key'],
        ),
    )
    if decision is not None:
        status, detail = decision
        return JSONResponse({'detail': detail}, status_code=status)
    return await call_next(request)


def log_synth_start(ip: str, voice_name: str, text: str) -> dict:
    src = 'local' if is_local_ip(ip) else 'external'
    entry = {'id': uuid.uuid4().hex[:10], 'ts': time.time(), 'source': src, 'ip': ip,
             'voice': voice_name, 'text': text[:160], 'duration': None, 'ok': None}
    synth_log.insert(0, entry)
    if len(synth_log) > SYNTH_LOG_MAX:
        synth_log.pop()
    return entry


def lan_ip() -> str:
    import socket as _sock
    try:
        s = _sock.socket(_sock.AF_INET, _sock.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:  # noqa: BLE001
        try:
            return _sock.gethostbyname(_sock.gethostname())
        except Exception:  # noqa: BLE001
            return '127.0.0.1'


@app.get('/api/service')
def get_service():
    ip = lan_ip()
    return {
        'tts_enabled': service_cfg['tts_enabled'],
        'listen': 'lan' if service_cfg['tts_enabled'] else 'local',
        'port': PORT,
        'configured_port': service_cfg['port'],
        'restart_required': None,
        'urls': {
            'local': 'http://127.0.0.1:{}'.format(PORT),
            'lan': 'http://{}:{}'.format(ip, PORT) if service_cfg['tts_enabled'] else None,
            'lan_ip': ip,
        },
        'auth_enabled': service_cfg['auth_enabled'],
        'api_key_set': bool(service_cfg['api_key']),
        'default_voice_id': service_cfg['default_voice_id'],
        'gen_defaults': dict(service_cfg['gen_defaults']),
    }


@app.post('/api/service')
async def set_service(body: dict):
    try:
        new_key, new_auth = auth_guard.resolve_service_auth(
            service_cfg['api_key'], service_cfg['auth_enabled'], body,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    restart = False
    if 'tts_enabled' in body:
        val = bool(body['tts_enabled'])
        if val != service_cfg['tts_enabled']:
            restart = True  # binding address changes only on process start
            service_cfg['tts_enabled'] = val
    if 'listen' in body:  # legacy clients; fold into tts_enabled
        if body['listen'] not in ('local', 'lan'):
            raise HTTPException(400, 'listen must be local | lan')
        val = body['listen'] == 'lan'
        if val != service_cfg['tts_enabled']:
            restart = True
            service_cfg['tts_enabled'] = val
    if 'api_key' in body:
        service_cfg['api_key'] = new_key
    if 'auth_enabled' in body:
        service_cfg['auth_enabled'] = new_auth
    if 'default_voice_id' in body:
        service_cfg['default_voice_id'] = str(body['default_voice_id'] or '')
    if 'port' in body:
        try:
            p = int(body['port'])
        except (TypeError, ValueError):
            raise HTTPException(400, '端口必须是数字')
        if not (1024 <= p <= 65535):
            raise HTTPException(400, '端口须在 1024 - 65535 之间')
        if p != service_cfg['port']:
            service_cfg['port'] = p
            save_service_cfg()
            result = get_service()
            result['restart_required'] = True
            return result
    if 'gen_defaults' in body:
        gd = body['gen_defaults']
        if not isinstance(gd, dict):
            raise HTTPException(400, 'gen_defaults must be an object')
        base = service_cfg['gen_defaults']
        for k in ('stream', 'speed', 'top_k', 'flow_steps', 'max_ratio', 'min_ratio',
                  'sent_min_len', 'text_frontend', 'sentence_pause', 'fixed_sentence_seed'):
            if k in gd:
                base[k] = gd[k]
    save_service_cfg()
    result = get_service()
    result['restart_required'] = restart
    return result
device_pref = 'auto'


def cuda_supported() -> bool:
    """True when GPU inference can actually run.

    Only the CUDA/NVIDIA stack is supported. A ROCm (HIP) build of PyTorch
    answers torch.cuda.is_available() too, but this product does not support
    AMD/Intel GPU acceleration, so those machines fall back to CPU.
    """
    return torch.cuda.is_available() and not getattr(torch.version, 'hip', None)


def device_backend_label() -> str:
    return 'CUDA' if cuda_supported() else 'CPU'


def _gpu_driver() -> str:
    try:
        import subprocess as sp
        out = sp.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                     capture_output=True, text=True, timeout=6).stdout.strip().splitlines()
        return out[0] if out else ''
    except Exception:  # noqa: BLE001
        return ''


def _gpu_live() -> dict:
    """Live per-GPU stats from nvidia-smi: {index: {used_mb, total_mb, util_pct}}."""
    out = {}
    try:
        import subprocess as sp
        r = sp.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
                    '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=6).stdout.strip()
        for line in r.splitlines():
            parts = [p.strip() for p in line.split(',')]
            if len(parts) == 4:
                out[int(parts[0])] = {'used_mb': int(parts[1]), 'total_mb': int(parts[2]), 'util_pct': int(parts[3])}
    except Exception:  # noqa: BLE001
        pass
    return out


def list_gpus() -> list:
    gpus = []
    if torch.cuda.is_available():
        driver = _gpu_driver()
        live = _gpu_live()
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            st = live.get(i)
            if st is None:
                try:
                    free, total = torch.cuda.mem_get_info(torch.device('cuda:{}'.format(i)))
                    st = {'used_mb': (total - free) // 1024 ** 2, 'total_mb': total // 1024 ** 2, 'util_pct': -1}
                except Exception:  # noqa: BLE001
                    st = {'used_mb': -1, 'total_mb': -1, 'util_pct': -1}
            gpus.append({
                'index': i,
                'name': p.name,
                'vram_gb': round(p.total_memory / 1024 ** 3, 1),
                'driver': driver,
                'vram_used_gb': round(st['used_mb'] / 1024, 1),
                'vram_total_gb': round(st['total_mb'] / 1024, 1),
                'util_pct': st['util_pct'],
            })
    return gpus


def available_devices() -> list:
    devs = []
    has_cuda = cuda_supported()
    for g in (list_gpus() if has_cuda else []):
        devs.append({
            'id': 'cuda:{}'.format(g['index']),
            'label': 'CUDA · {} GB'.format(g['vram_gb']),
            'name': g['name'],
            'available': has_cuda,
        })
    devs.append({'id': 'cuda:0', 'label': 'CUDA', 'available': has_cuda, 'hidden': True})
    devs.append({'id': 'cpu', 'label': 'CPU', 'available': True})
    devs.append({'id': 'auto', 'label': '自动', 'available': True})
    return [d for d in devs if not d.get('hidden')]


def resolve_device(pref: str) -> torch.device:
    import re as _re
    if pref == 'cpu' or not cuda_supported():
        return torch.device('cpu')
    if pref in ('auto', 'cuda'):
        return torch.device('cuda')
    if _re.match(r'^cuda:\d+$', pref):
        idx = int(pref.split(':')[1])
        if idx < torch.cuda.device_count():
            return torch.device(pref)
    return torch.device('cuda')


def apply_device(pref: str) -> str:
    """Move model modules to the resolved device. Returns active type."""
    global device_pref, resident
    if engine.is_ov:
        # OpenVINO devices are chosen at graph-compile time; there is nothing to
        # move. Report the active one so the UI does not show a stale CUDA label.
        return 'ov'
    if pref in ('auto', 'cuda'):
        pref = 'cuda:0' if cuda_supported() else 'cpu'
    resolve_device(pref)  # raises nothing, falls back; validate explicitly below
    device_pref = pref
    dev = resolve_device(pref)
    m = model.model
    m.llm.to(dev)
    m.flow.to(dev)
    m.hift.to(dev)
    m.device = dev
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    resident = dev.type
    save_settings()
    return dev.type


def settings_path() -> str:
    os.makedirs(USER_DIR, exist_ok=True)
    return os.path.join(USER_DIR, 'settings.json')


auto_load = True
# Where the user last synthesized: 'local' or a cloud engine id. Used only to
# decide whether startup should warm the last local model.
last_transport = 'local'
# Measured on an RTX 4070: fp16 autocast is 7% *slower* than fp32 here, because a
# 0.5B model is launch-bound rather than math-bound. Kept as an opt-in for cards
# where the trade-off may differ, but off by default.
torch_fp16 = False
# False until the user actually picks an engine; lets startup choose a sane
# default instead of freezing on whatever the last build happened to prefer.
engine_explicit = False
# Remember the last OpenVINO backend so choosing the OV model does not force
# the user back through Settings when they previously used NPU or CPU.
last_ov_kind = 'ov-igpu'


def load_settings() -> None:
    global keep_mode, device_pref, auto_load, torch_fp16, engine_explicit, local_engine, last_ov_kind, last_transport
    s = jsonio.read_json(settings_path(), None)
    if not isinstance(s, dict):
        return
    if s.get('keep_mode') in ('always', 'idle', 'on_use'):
        keep_mode = s['keep_mode']
    if s.get('device') in ('auto', 'cuda', 'cpu'):
        device_pref = s['device']
    if s.get('engine') in eng.ENGINE_KINDS:
        engine.kind = s['engine']
        engine_explicit = True
    if s.get('last_ov_kind') in eng.ENGINE_KINDS and eng.is_ov(s.get('last_ov_kind')):
        last_ov_kind = s['last_ov_kind']
    torch_fp16 = bool(s.get('torch_fp16', False))
    auto_load = bool(s.get('auto_load', True))
    lt = s.get('last_transport')
    if lt in ('local', 'volc', 'ali', 'minimax'):
        last_transport = lt
    le = s.get('local_engine')
    if isinstance(le, str) and le in ext.SPEC_BY_ID:
        local_engine = le


def save_settings() -> None:
    existing = jsonio.read_json(settings_path(), {})
    if not isinstance(existing, dict):
        existing = {}
    existing['keep_mode'] = keep_mode
    existing['device'] = device_pref
    existing['engine'] = engine.kind
    existing['last_ov_kind'] = last_ov_kind
    existing['torch_fp16'] = torch_fp16
    existing['auto_load'] = auto_load
    existing['last_transport'] = last_transport
    existing['local_engine'] = local_engine
    jsonio.write_json_atomic(settings_path(), existing)



def offload_model() -> None:
    """Move weights GPU -> CPU RAM to free VRAM (fast reload, no disk read)."""
    global resident
    if model is None or resident != 'cuda':
        return
    m = model.model
    m.llm.to('cpu')
    m.flow.to('cpu')
    m.hift.to('cpu')
    m.device = torch.device('cpu')
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    resident = 'cpu'
    print('[residency] offloaded to CPU RAM (VRAM freed)', flush=True)


def load_model_to_gpu() -> None:
    """Restore weights onto the resolved active device."""
    global resident
    if model is None or engine.is_ov:
        return
    dev = resolve_device(device_pref)
    m = model.model
    m.llm.to(dev)
    m.flow.to(dev)
    m.hift.to(dev)
    m.device = dev
    if dev.type == 'cuda' and torch.cuda.is_available():
        torch.cuda.synchronize()
    resident = dev.type
    if dev.type == 'cuda':
        print('[residency] loaded back to GPU', flush=True)


def ensure_resident() -> None:
    if resident != 'cuda':
        load_model_to_gpu()


async def residency_task() -> None:
    while True:
        await asyncio.sleep(15)
        if model is None:
            continue
        want = (keep_mode == 'on_use') or (
            keep_mode == 'idle' and time.time() - last_used > IDLE_UNLOAD_SEC)
        if want and resident == 'cuda' and not infer_lock.locked():
            async with infer_lock:
                want = (keep_mode == 'on_use') or (
                    keep_mode == 'idle' and time.time() - last_used > IDLE_UNLOAD_SEC)
                if want and resident == 'cuda':
                    await asyncio.get_running_loop().run_in_executor(None, offload_model)

MODEL_LABELS = {
    'llm.rl.pt': 'RL（推荐）',
    'llm.pt': 'Base 基础版',
}


def model_state_path() -> str:
    os.makedirs(USER_DIR, exist_ok=True)
    return os.path.join(USER_DIR, 'model_state.json')


def _write_model_state(mid: str) -> None:
    jsonio.write_json_atomic(model_state_path(), {'model_id': mid})


def list_llm_files() -> list:
    """Scan model dir for any llm* weights the user dropped in."""
    entries = []
    seen = set()
    if os.path.isdir(MODEL_DIR):
        for name in sorted(os.listdir(MODEL_DIR)):
            if not name.startswith('llm') or not name.endswith(('.pt', '.pth', '.safetensors')):
                continue
            path = os.path.join(MODEL_DIR, name)
            entries.append({
                'id': name,
                'label': MODEL_LABELS.get(name, name.replace('llm.', '').replace('.pt', '').replace('.pth', '').replace('.safetensors', '')),
                'file': name,
                'size_gb': round(os.path.getsize(path) / 1024 ** 3, 2),
            })
    return entries


def _load_state(path: str) -> dict:
    if path.endswith('.safetensors'):
        from safetensors.torch import load_file
        return load_file(path)
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except Exception:
        return torch.load(path, map_location='cpu', weights_only=False)


def apply_model(mid: str) -> str:
    """Rebuild the llm module and load the given weights. Returns label."""
    global current_model_id
    if engine.is_ov:
        raise HTTPException(409, 'OpenVINO 引擎使用转换后的固定权重，不能热切换 llm 权重')
    if not MODEL_DIR:
        raise ModelUnavailable(MODEL_ERROR or '模型尚未下载')
    path = os.path.join(MODEL_DIR, mid)
    if not os.path.isfile(path):
        raise FileNotFoundError(mid)
    from hyperpyyaml import load_hyperpyyaml
    with open(os.path.join(MODEL_DIR, 'cosyvoice3.yaml')) as f:
        configs = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': os.path.join(MODEL_DIR, 'CosyVoice-BlankEN')})
    new_llm = configs['llm']
    sd = _load_state(path)
    new_llm.load_state_dict(sd, strict=True)
    new_llm.to(model.model.device).eval()
    old = model.model.llm
    model.model.llm = new_llm
    del old, sd, configs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    current_model_id = mid
    install_param_hooks()
    _write_model_state(mid)
    label = MODEL_LABELS.get(mid, mid)
    return label


def user_voice_dir() -> str:
    d = os.path.join(USER_DIR, 'voices')
    os.makedirs(d, exist_ok=True)
    return d


def favorites_path() -> str:
    os.makedirs(USER_DIR, exist_ok=True)
    return os.path.join(USER_DIR, 'favorites.json')


def load_favorites() -> dict:
    data = jsonio.read_json(favorites_path(), {})
    return data if isinstance(data, dict) else {}


def save_favorites(favs: dict) -> None:
    jsonio.write_json_atomic(favorites_path(), favs, indent=2)


def hidden_path() -> str:
    os.makedirs(USER_DIR, exist_ok=True)
    return os.path.join(USER_DIR, 'hidden_voices.json')


def load_hidden() -> list:
    """Preset ids the user removed from the library.

    Presets ship inside the install directory, so "delete" means hide: the
    files stay put and the id can be restored later, which also keeps a
    clipboard of the shipped assets intact for upgrades.
    """
    data = jsonio.read_json(hidden_path(), [])
    if not isinstance(data, list):
        return []
    return [x for x in data if isinstance(x, str) and x]


def save_hidden(ids) -> None:
    jsonio.write_json_atomic(hidden_path(), sorted({x for x in ids if isinstance(x, str) and x}), indent=2)


def load_registry() -> list:
    voices = []
    favs = load_favorites()
    hidden = set(load_hidden())
    for base, source in ((VOICE_DIR, 'preset'), (user_voice_dir(), 'user')):
        if not os.path.isdir(base):
            continue
        for vid in sorted(os.listdir(base)):
            if vid in hidden:
                continue
            meta_path = os.path.join(base, vid, 'meta.json')
            wav_path = os.path.join(base, vid, 'prompt.wav')
            if not (os.path.isfile(meta_path) and os.path.isfile(wav_path)):
                continue
            meta = jsonio.read_json(meta_path, None)
            if not isinstance(meta, dict):
                continue
            meta['source'] = source
            meta['dir'] = os.path.join(base, vid)
            meta['favorite'] = bool(favs.get(vid, meta.get('favorite', False)))
            voices.append(meta)
    return voices


def find_voice(vid: str) -> dict:
    for v in load_registry():
        if v['id'] == vid:
            return v
    raise HTTPException(404, 'voice not found: {}'.format(vid))


def resolve_voice(vid: str) -> dict:
    """find_voice, but a stale/absent id falls back to the first available voice.

    The service default can point at a preset the user has since removed; that
    must degrade to "some voice" instead of failing the request.
    """
    try:
        return find_voice(vid) if vid else load_registry()[0]
    except (HTTPException, IndexError):
        voices = load_registry()
        if not voices:
            raise HTTPException(400, '音色库为空，先在声音广场保留至少一个音色')
        return voices[0]


def build_model(preferred_model: str = '') -> None:
    """Construct modules and load weights (blocking, call under infer_lock).

    preferred_model lets an explicit model choice load the requested llm file
    in the initial pass, so Base/RL/OV selection rebuilds the model only once.
    Without it, the last saved torch weight preference is restored.
    """
    global model, current_model_id, resident
    if model is not None:
        return
    ext.stop_all()  # only one heavy local engine may sit in VRAM at once
    if engine.is_ov:
        ov_dir = eng.ov_model_dir(MODEL_DIR)
        if not ov_dir:
            raise ModelUnavailable(
                'OpenVINO 模型尚未下载（约 2.7 GB）。请先在设置里下载，'
                '或把推理引擎切回 PyTorch。')
        t0 = time.time()
        engine.load_ov(ov_dir, engine.kind)
        model = engine.model
        current_model_id = 'openvino-fp16'
        resident = 'ov'
        install_param_hooks()
        print('ov model ready in {:.0f}s ({} / {})'.format(
            time.time() - t0, engine.kind, engine.device), flush=True)
        return
    if not MODEL_DIR:
        raise ModelUnavailable(MODEL_ERROR or '模型尚未下载')
    if preferred_model and not os.path.isfile(os.path.join(MODEL_DIR, preferred_model)):
        raise ModelUnavailable('模型权重未安装：{}'.format(preferred_model))
    t0 = time.time()
    # load_torch moves the modules to the resolved device before we touch weights
    engine.load_torch(MODEL_DIR, device_pref, resolve_device, fp16=torch_fp16)
    model = engine.model
    saved = ''
    if not preferred_model:
        try:
            saved_state = jsonio.read_json(model_state_path(), {})
            saved = (saved_state.get('model_id') or '') if isinstance(saved_state, dict) else ''
        except Exception:  # noqa: BLE001
            saved = ''
    target = preferred_model or saved or 'llm.rl.pt'
    if not os.path.isfile(os.path.join(MODEL_DIR, target)):
        for fallback in ('llm.rl.pt', 'llm.pt'):
            if os.path.isfile(os.path.join(MODEL_DIR, fallback)):
                target = fallback
                break
        else:
            target = ''
    if target:
        sd = _load_state(os.path.join(MODEL_DIR, target))
        model.model.llm.load_state_dict(sd, strict=True)
        model.model.llm.to(model.model.device).eval()
        del sd
        current_model_id = target
        if preferred_model:
            _write_model_state(target)
        elif saved and target == saved:
            print('restored model:', saved, flush=True)
    else:
        # Preserve the old fallback label when no llm weights are on disk.
        current_model_id = 'llm.rl.pt'
    resident = model.model.device.type
    install_param_hooks()
    print('model ready in {:.0f}s (model={})'.format(time.time() - t0, current_model_id), flush=True)


build_lock = threading.Lock()


def _drop_model(stop_ext: bool = False) -> None:
    """Release the loaded weights so the next build starts from a clean slate."""
    global model, resident
    if stop_ext:
        ext.stop_all()
    old = engine.model
    engine.model = None
    model = None
    resident = 'none'
    del old
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def switch_engine(kind: str) -> str:
    """Drop the loaded model and rebuild it on another engine.

    Both paths hold 1–3 GB of weights, so the outgoing one has to go before the
    incoming one arrives — otherwise a 16 GB box starts swapping mid-switch.
    """
    global last_ov_kind
    if kind not in eng.ENGINE_KINDS:
        raise HTTPException(400, 'unknown engine: {}'.format(kind))
    if kind == engine.kind and model is not None:
        if eng.is_ov(kind) and last_ov_kind != kind:
            last_ov_kind = kind
            save_settings()
        return kind
    if eng.is_ov(kind):
        last_ov_kind = kind
    _drop_model(stop_ext=True)
    engine.kind = kind
    save_settings()
    if local_engine == 'cosyvoice':
        build_model()
    return kind


def reload_engine() -> str:
    """Rebuild on the same engine (used when a load-time flag changes)."""
    _drop_model(stop_ext=True)
    if local_engine == 'cosyvoice':
        build_model()
    return engine.kind


def _available_ov_kinds() -> list:
    opts = eng.engine_options(MODEL_DIR)
    return [
        o.get('id') for o in opts
        if isinstance(o, dict) and o.get('available') and eng.is_ov(o.get('id') or '')
    ]


def _pick_ov_kind(requested_engine: str = '') -> str:
    available = _available_ov_kinds()
    if requested_engine and requested_engine in available:
        return requested_engine
    if last_ov_kind in available:
        return last_ov_kind
    for kind in eng.ENGINE_KINDS:
        if kind in available:
            return kind
    raise HTTPException(400, '当前设备没有可用的 OpenVINO 引擎')


def choose_cosyvoice_model(choice: str, requested_engine: str = '') -> dict:
    """Atomically pick a unified CosyVoice3 model: Base / RL / OV.

    OV is a model choice, not a separate engine in the UI: it always runs on an
    available OpenVINO backend and never touches model_state.json, so Base/RL
    preference survives a detour through OV. Everything runs under infer_lock
    from the HTTP endpoint and rebuilds at most once.
    """
    global local_engine, last_ov_kind
    choice = (choice or '').strip().lower()
    if choice not in ('base', 'rl', 'ov'):
        raise HTTPException(400, 'choice must be base | rl | ov')
    if choice == 'ov':
        if not eng.ov_model_dir(MODEL_DIR):
            raise HTTPException(404, 'OpenVINO 模型尚未下载（约 2.7 GB），请前往 设置 → 下载管理')
        target_engine = _pick_ov_kind(requested_engine)
        target_model = ''
    else:
        target_model = 'llm.pt' if choice == 'base' else 'llm.rl.pt'
        if not MODEL_DIR or not os.path.isfile(os.path.join(MODEL_DIR, target_model)):
            raise HTTPException(404, '模型权重未安装：{}'.format(target_model))
        target_engine = 'torch'

    switching_ext = local_engine != 'cosyvoice'
    flow_restored = False
    if target_model and MODEL_DIR:
        state = training_ops.get_active_state('cosyvoice') or {}
        prev_targets = state.get('targets') or []
        should_restore = (
            'flow' in prev_targets or 'hifigan' in prev_targets
            or (not state and any(
                os.path.isfile(os.path.join(MODEL_DIR, n + '.orig.bak'))
                for n in ('flow.pt', 'hift.pt')
            ))
        )
        if should_restore:
            for dest_name in ('flow.pt', 'hift.pt'):
                bak = os.path.join(MODEL_DIR, dest_name + '.orig.bak')
                if os.path.isfile(bak):
                    shutil.copy2(bak, os.path.join(MODEL_DIR, dest_name))
                    flow_restored = True
    needs_build = (
        switching_ext
        or engine.kind != target_engine
        or model is None
        or flow_restored
        or (bool(target_model) and current_model_id != target_model)
    )
    if switching_ext:
        local_engine = 'cosyvoice'
        warmup.update({'state': 'idle', 'error': '', 'secs': 0.0, 't0': 0.0})
    if needs_build:
        _drop_model(stop_ext=True)
        engine.kind = target_engine
        if eng.is_ov(target_engine):
            last_ov_kind = target_engine
        save_settings()
        build_model(preferred_model=target_model)
    else:
        if eng.is_ov(target_engine):
            if last_ov_kind != target_engine:
                last_ov_kind = target_engine
                save_settings()
        if target_model:
            _write_model_state(target_model)
    if target_model:
        training_ops.set_active_state('cosyvoice', {
            'asset_id': '', 'targets': [], 'base_llm': target_model, 'updated_at': time.time(),
        })
    return {
        'choice': choice,
        'local_engine': local_engine,
        'engine': engine.kind,
        'current': current_model_id,
        'ov_model_dir': eng.ov_model_dir(MODEL_DIR),
        'active_device': engine.device if engine.is_ov else resolve_device(device_pref).type,
        'resident': resident,
        'local_engines': ext.status_by_id(),
        'engines': eng.engine_options(MODEL_DIR),
    }


def get_model():
    """Lazy model singleton; blocks until constructed+loaded on first call.
    Uses a thread lock (callers already hold infer_lock on the event loop)."""
    if model is None:
        with build_lock:
            if model is None:
                build_model()
    return model


def prepare_external(eid: str) -> None:
    """Free CosyVoice VRAM, stop other workers and bring `eid` online."""
    if eid not in ext.SPEC_BY_ID or eid == 'cosyvoice':
        return
    _drop_model(stop_ext=False)
    ext.stop_others(eid)
    ext.ensure_worker(eid)


def _auto_load_target(auto: bool, lazy: bool, transport: str, eid: str) -> str:
    """What startup should warm: '' when disabled or last used cloud, else engine id."""
    if not auto or lazy:
        return ''
    if str(transport or 'local') != 'local':
        return ''
    return eid if eid in ext.SPEC_BY_ID else ''


async def warm_external_engine(eid: str) -> None:
    """Warm the last selected external engine in the background without fallback."""
    try:
        loop = asyncio.get_running_loop()
        st = await loop.run_in_executor(None, ext.status, eid)
        if not (st.get('installed') and not st.get('needs_env')):
            print('auto-load skipped: {} is not installed'.format(eid), flush=True)
            return
        if local_engine != eid:
            return
        print('auto-loading local engine:', eid, flush=True)
        await loop.run_in_executor(None, prepare_external, eid)
    except Exception as e:  # noqa: BLE001
        print('auto-load failed for {}: {}'.format(eid, e), flush=True)


def resolve_engine(p: dict, v: dict = None) -> str:
    """Pick the local engine for one request: explicit > voice > selected default."""
    eid = (p or {}).get('engine') or ''
    if not eid and v:
        eid = v.get('engine') or ''
    if not eid:
        eid = local_engine
    if eid not in ext.SPEC_BY_ID:
        raise HTTPException(400, 'unknown local engine: {}'.format(eid))
    return eid


async def warm_model() -> None:
    """Load the model in the background so the port is usable immediately."""
    ready_on_disk = (eng.ov_model_dir(MODEL_DIR) if engine.is_ov else MODEL_DIR)
    if not ready_on_disk:
        warmup['state'] = 'missing'
        warmup['error'] = (MODEL_ERROR or '模型尚未下载') if not engine.is_ov else \
            'OpenVINO 模型尚未下载（约 2.7 GB）'
        return
    warmup['state'] = 'loading'
    warmup['t0'] = time.time()
    warmup['error'] = ''
    try:
        async with infer_lock:
            await asyncio.get_running_loop().run_in_executor(None, build_model)
        warmup['state'] = 'ready'
        print('warmup ready in {:.0f}s'.format(time.time() - warmup['t0']), flush=True)
    except Exception as e:  # noqa: BLE001
        warmup['state'] = 'error'
        warmup['error'] = str(e)[:400] or e.__class__.__name__
        print('warmup failed:', repr(e), flush=True)
        import traceback
        traceback.print_exc()
    finally:
        warmup['secs'] = round(time.time() - warmup['t0'], 1)


@app.on_event('startup')
async def startup():
    global device_pref
    load_settings()
    load_service_cfg()
    if device_pref in ('auto', 'cuda'):
        device_pref = 'cuda:0' if cuda_supported() else 'cpu'
    elif device_pref.startswith('cuda:') and not cuda_supported():
        device_pref = 'cpu'
    # Only an IR-only install needs OpenVINO as the default: the .pt path stays
    # on torch, which measured the same speed on CPU and never emitted the
    # stretched take the OV graphs occasionally produce. An explicit choice in
    # settings.json always wins.
    if (not engine_explicit and not cuda_supported()
            and not MODEL_DIR and eng.ov_model_dir('')):
        engine.kind = 'ov-cpu'
        print('default engine: ov-cpu (no CUDA, no .pt weights, IR drop found)', flush=True)
    target = _auto_load_target(auto_load, LAZY, last_transport, local_engine)
    if not auto_load or LAZY:
        print('lazy mode: model will load on first use / explicit request', flush=True)
    elif not target:
        print('last used cloud engine ({}); local warm-up skipped'.format(last_transport), flush=True)
    elif target == 'cosyvoice':
        # fire and forget: uvicorn binds and /api/health answers right away
        asyncio.get_running_loop().create_task(warm_model())
    else:
        asyncio.get_running_loop().create_task(warm_external_engine(target))
    asyncio.get_running_loop().create_task(residency_task())


def _cpu_name() -> str:
    import platform as _pl
    import subprocess as sp
    try:
        out = sp.run(['powershell', '-NoProfile', '-Command',
                      '(Get-CimInstance Win32_Processor).Name'],
                     capture_output=True, text=True, timeout=8).stdout.strip()
        if out:
            return out
    except Exception:  # noqa: BLE001
        pass
    try:
        out = sp.run(['wmic', 'cpu', 'get', 'name'], capture_output=True, text=True, timeout=8).stdout
        lines = [l.strip() for l in out.splitlines() if l.strip() and l.strip() != 'Name']
        if lines:
            return lines[0]
    except Exception:  # noqa: BLE001
        pass
    return _pl.processor() or '未知 CPU'


def _total_ram_gb() -> float:
    import sys as _sys
    if _sys.platform == 'win32':
        import ctypes
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                        ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                        ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                        ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                        ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return round(st.ullTotalPhys / 1024 ** 3, 1)
    import os as _os
    try:
        return round(_os.sysconf('SC_PAGE_SIZE') * _os.sysconf('SC_PHYS_PAGES') / 1024 ** 3, 1)
    except Exception:  # noqa: BLE001
        return 0


@app.get('/api/system')
def system_info():
    import platform as _pl
    try:
        import onnxruntime as _ort
        ort_ver = _ort.__version__
    except Exception:  # noqa: BLE001
        ort_ver = ''
    gpus = list_gpus()
    torch_alloc_gb = 0
    if torch.cuda.is_available():
        try:
            torch_alloc_gb = round(sum(
                torch.cuda.memory_allocated(torch.device('cuda:{}'.format(i))) for i in range(torch.cuda.device_count())
            ) / 1024 ** 3, 1)
        except Exception:  # noqa: BLE001
            torch_alloc_gb = 0
    return {
        'os': '{} {}'.format(_pl.system(), _pl.release()),
        'cpu': {'name': _cpu_name(), 'cores': os.cpu_count()},
        'ram_gb': _total_ram_gb(),
        'python': _pl.python_version(),
        'pytorch': torch.__version__,
        'cuda_runtime': torch.version.cuda or '',
        'driver': gpus[0]['driver'] if gpus else '',
        'onnxruntime': ort_ver,
        'gpus': gpus,
        'torch_alloc_gb': torch_alloc_gb,
        'ov_devices': eng.ov_devices(),
        **engine.describe(),
    }


@app.get('/api/diagnostics')
def diagnostics():
    """Local-only performance/diagnostics snapshot (never uploaded)."""
    gpus = list_gpus()
    torch_alloc_gb = 0
    if torch.cuda.is_available():
        try:
            torch_alloc_gb = round(sum(
                torch.cuda.memory_allocated(torch.device('cuda:{}'.format(i)))
                for i in range(torch.cuda.device_count())
            ) / 1024 ** 3, 1)
        except Exception:  # noqa: BLE001
            torch_alloc_gb = 0
    try:
        active_device = engine.device if engine.is_ov else resolve_device(device_pref).type
    except Exception:  # noqa: BLE001
        active_device = ''
    try:
        engine_desc = engine.describe()
    except Exception:  # noqa: BLE001
        engine_desc = {}
    workers = {}
    for eid in ext.EXTERNAL_IDS:
        try:
            workers[eid] = ext.worker_diag(eid)
        except Exception as e:  # noqa: BLE001
            workers[eid] = {'id': eid, 'state': 'error', 'error': str(e)[:200]}
    try:
        engines_status = ext.all_status()
    except Exception:  # noqa: BLE001
        engines_status = []
    active_status = next((s for s in engines_status if s.get('id') == local_engine), None)
    index_vllm = {}
    if 'index25' in ext.SPEC_BY_ID:
        try:
            index_vllm = ext.detect_index25_vllm()
        except Exception as e:  # noqa: BLE001
            index_vllm = {'installed': False, 'compatible': False, 'available': False,
                          'reason': str(e)[:200], 'version': ''}
    log_dir = os.path.join(ext.user_dir(), 'logs')
    return {
        'ts': time.time(),
        'device': {
            'active': active_device,
            'pref': device_pref,
            'cuda_supported': cuda_supported(),
            'torch': torch.__version__,
            'cuda_runtime': torch.version.cuda or '',
            'engine': engine_desc,
        },
        'gpus': gpus,
        'torch_alloc_gb': torch_alloc_gb,
        'resident': resident,
        'keep_mode': keep_mode,
        'warmup': dict(warmup),
        'model': {
            'id': current_model_id if model is not None else 'not_loaded',
            'loaded': model is not None,
        },
        'local_engine': local_engine,
        'local_engine_status': active_status,
        'engines': engines_status,
        'workers': workers,
        'index25_vllm': index_vllm,
        'recent_tasks': list(recent_tasks),
        'fallbacks': list(fallback_log),
        'logs': {
            'dir': log_dir,
            'engine_workers': {
                eid: (workers.get(eid) or {}).get('log') or ext.worker_log_path(eid)
                for eid in ext.EXTERNAL_IDS
            },
        },
        'telemetry': False,
    }


@app.get('/api/synth-log')
def get_synth_log():
    return list(synth_log)


@app.get('/api/health')
def health():
    local_status = ext.status_by_id()
    active_status = local_status.get(local_engine)
    sample_rate = model.sample_rate if model else None
    if local_engine != 'cosyvoice':
        sample_rate = (active_status or {}).get('sample_rate') or ext.SPEC_BY_ID[local_engine]['sample_rate']
    return {
        'status': 'ok',
        'model': current_model_id if model is not None else 'not_loaded',
        # which drop is on disk: the llm filenames are identical across versions
        'model_version': os.path.basename(MODEL_DIR) if MODEL_DIR else None,
        'model_dir': MODEL_DIR,
        'model_missing': not (eng.ov_model_dir(MODEL_DIR) if engine.is_ov else MODEL_DIR),
        'model_error': '' if (eng.ov_model_dir(MODEL_DIR) if engine.is_ov else MODEL_DIR) else (
            MODEL_ERROR or ('OpenVINO 模型尚未下载' if engine.is_ov else '')),
        'loaded': model is not None,
        'warmup': warmup['state'],
        'warmup_secs': warmup['secs'],
        'warmup_error': warmup['error'],
        'device': engine.device if engine.is_ov else resolve_device(device_pref).type,
        'device_label': (engine.describe()['engine_label'] if engine.is_ov
                         else (device_backend_label() if resolve_device(device_pref).type == 'cuda' else 'CPU')),
        'sample_rate': sample_rate,
        'resident': resident,
        'keep_mode': keep_mode,
        'local_engine': local_engine,
        'local_engines': local_status,
        'local_engine_status': active_status,
        **engine.describe(),
    }


@app.get('/api/engines')
def get_engines():
    return {'current': local_engine, 'engines': ext.all_status()}


@app.get('/api/providers')
def providers():
    return ext.MANIFEST


@app.post('/api/engines/reload')
async def reload_external_engine(body: dict = None):
    eid = (body or {}).get('id')
    if eid not in ext.EXTERNAL_IDS:
        raise HTTPException(400, 'id must be one of {}'.format(' | '.join(ext.EXTERNAL_IDS)))

    def run():
        st = ext.status(eid)
        should_run = (
            st.get('installed') and not st.get('needs_env')
            and st.get('state') in ('ready', 'loading')
        ) or (
            local_engine == eid and st.get('installed') and not st.get('needs_env')
            and st.get('state') in ('ready', 'loading', 'error')
        )
        ext.stop_worker(eid)
        if should_run:
            ext.ensure_worker(eid)

    async with infer_lock:
        try:
            await asyncio.get_running_loop().run_in_executor(None, run)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(500, str(e)[:500] or e.__class__.__name__)
    return {'ok': True, 'engines': ext.status_by_id()}


@app.api_route('/api/engines/{eid}/options', methods=['POST', 'PATCH'])
async def set_engine_options(eid: str, body: dict = None):
    """Persist a static worker launch option and restart the live worker."""
    if eid not in ext.EXTERNAL_IDS:
        raise HTTPException(400, 'id must be one of {}'.format(' | '.join(ext.EXTERNAL_IDS)))
    payload = body if isinstance(body, dict) else {}
    allowed = ext.WORKER_OPTION_SPECS.get(eid) or {}
    if 'key' in payload:
        if 'value' not in payload:
            raise HTTPException(400, 'value is required with key')
        changes = {str(payload.get('key')): payload.get('value')}
    else:
        changes = {str(k): v for k, v in payload.items() if k not in ('id', 'engine')}
    if not changes:
        raise HTTPException(400, 'no options supplied')
    for key in changes:
        if key not in allowed:
            raise HTTPException(400, '{} 不支持选项 {}'.format(eid, key))
    try:
        for key, val in changes.items():
            ext.set_worker_option(eid, key, val)
    except ValueError as e:
        raise HTTPException(400, str(e))

    def apply_restart():
        st = ext.status(eid)
        running = st.get('state') in ('ready', 'loading')
        t0 = time.time()
        if running:
            ext.stop_worker(eid)
            ext.ensure_worker(eid)
        return running, round(time.time() - t0, 2)

    async with infer_lock:
        try:
            restarted, restart_secs = await asyncio.get_running_loop().run_in_executor(
                None, apply_restart)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(500, str(e)[:500] or e.__class__.__name__)
    try:
        engine_status = ext.status(eid)
    except Exception:  # noqa: BLE001
        engine_status = {}
    return {
        'ok': True,
        'id': eid,
        'options': ext.get_worker_options(eid),
        'restarted': bool(restarted),
        'restart_secs': restart_secs,
        'restart_cost': 'worker_restart',
        'restart_required': False,
        'note': '重启 worker 后生效' if restarted else '下次启动 worker 时生效',
        'engine': engine_status,
    }


@app.post('/api/engines/gsv5/train')
async def gsv5_train_start(body: dict = None):
    payload = body or {}
    try:
        if not payload.get('dry_run'):
            training_hub.preflight('gsv5', payload)
            async with infer_lock:
                _drop_model(stop_ext=True)
                return training_hub.start('gsv5', payload)
        return training_hub.start('gsv5', payload)
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, str(e)[:500] or e.__class__.__name__)


@app.get('/api/engines/gsv5/train')
def gsv5_train_latest():
    return {'job': gsv_training.get()}


@app.get('/api/engines/gsv5/train/{job_id}')
def gsv5_train_get(job_id: str):
    job = gsv_training.get(job_id)
    if not job:
        raise HTTPException(404, '训练任务不存在')
    return job


@app.post('/api/engines/gsv5/train/{job_id}/cancel')
def gsv5_train_cancel(job_id: str):
    job = gsv_training.cancel(job_id)
    if not job:
        raise HTTPException(404, '训练任务不存在')
    return job


@app.post('/api/engines/voxcpm/validate-manifest')
def voxcpm_validate_manifest(body: dict = None):
    try:
        return engine_ops.validate_vox_manifest((body or {}).get('path'))
    except ValueError as e:
        raise HTTPException(400, str(e))


# ---------------------------------------------------------------- training assets

def _cosy_asset_token(asset: dict) -> str:
    rid = str(asset.get('id') or '')
    if rid.startswith('llm-'):
        return rid[len('llm-'):]
    fp = (asset.get('files') or {}).get('llm') or ''
    bn = os.path.basename(fp)
    if bn.startswith('llm.trained-') and bn.endswith('.pt'):
        return bn[len('llm.trained-'):-len('.pt')]
    return rid[:8]


def _cosy_base_llm(state=None, prefer: str = '') -> str:
    state = state if isinstance(state, dict) else training_ops.get_active_state('cosyvoice')
    cands = []
    for cand in (prefer, state.get('base_llm'), 'llm.rl.pt', 'llm.pt'):
        if cand and cand not in cands:
            cands.append(cand)
    if not MODEL_DIR:
        return ''
    for cand in cands:
        if cand in ('llm.rl.pt', 'llm.pt') and os.path.isfile(os.path.join(MODEL_DIR, cand)):
            return cand
    return ''


def _cosy_model_key(cur: str = '') -> str:
    """Which base LLM the selected CosyVoice3 model uses (Base/RL/OV)."""
    if engine.is_ov:
        return 'ov'
    cur = str(cur if cur else globals().get('current_model_id', '') or '')
    state = training_ops.get_active_state('cosyvoice') or {}
    if cur in ('llm.pt', 'llm.rl.pt'):
        return cur
    assets = training_ops.list_assets('cosyvoice', MODEL_DIR) if MODEL_DIR else []
    if cur.startswith('llm.trained-'):
        tok = cur[len('llm.trained-'):-len('.pt')]
        asset = next((a for a in assets if _cosy_asset_token(a) == tok), None)
        if asset:
            key = training_ops.asset_model_key(asset)
            if key in ('llm.pt', 'llm.rl.pt'):
                return key
        base = str(state.get('base_llm') or '')
        if base in ('llm.pt', 'llm.rl.pt'):
            return base
    if not cur:
        saved_state = jsonio.read_json(model_state_path(), {})
        saved = str((saved_state.get('model_id') or '') if isinstance(saved_state, dict) else '')
        if saved in ('llm.pt', 'llm.rl.pt'):
            return saved
        if saved.startswith('llm.trained-'):
            tok = saved[len('llm.trained-'):-len('.pt')]
            asset = next((a for a in assets if _cosy_asset_token(a) == tok), None)
            if asset:
                key = training_ops.asset_model_key(asset)
                if key in ('llm.pt', 'llm.rl.pt'):
                    return key
        base = str(state.get('base_llm') or '')
        if base in ('llm.pt', 'llm.rl.pt'):
            return base
        return 'llm.rl.pt'
    base = str(state.get('base_llm') or '')
    return base if base in ('llm.pt', 'llm.rl.pt') else 'llm.pt'


def _current_model_key(eid: str) -> str:
    if eid == 'cosyvoice':
        return _cosy_model_key()
    if eid == 'gsv5':
        try:
            cfg = ext.resolve_config('gsv5')
            return str(cfg.get('variant') or (ext.SPEC_BY_ID.get('gsv5', {}).get('default_variant') or ''))
        except Exception:  # noqa: BLE001
            return ''
    if eid == 'voxcpm':
        return 'voxcpm2'
    return ''


def _cosy_active() -> dict:
    cur = globals().get('current_model_id', '')
    assets = training_ops.list_assets('cosyvoice', MODEL_DIR)
    state = training_ops.get_active_state('cosyvoice')
    base = {
        'engine': 'cosyvoice', 'kind': 'base', 'asset_id': '', 'name': '原始权重',
        'targets': [], 'detail': 'Base / RL 基线', 'variant': engine.kind,
        'model_key': _cosy_model_key(cur),
    }
    if engine.is_ov:
        return {**base, 'kind': 'base', 'name': 'OpenVINO 固定权重', 'detail': 'OpenVINO 引擎不支持训练权重',
                'variant': engine.kind, 'model_key': 'ov'}
    aid = str(state.get('asset_id') or '')
    targets = [t for t in (state.get('targets') or []) if t in ('llm', 'flow', 'hifigan')]
    if aid and targets:
        asset = next((a for a in assets if str(a.get('id')) == aid), None)
        if asset:
            tok = _cosy_asset_token(asset)
            if 'llm' not in targets or cur == f'llm.trained-{tok}.pt':
                full = set(asset.get('targets') or [])
                partial = bool(full - set(targets))
                return {
                    'engine': 'cosyvoice', 'kind': 'partial' if partial else 'trained',
                    'asset_id': aid, 'name': asset.get('name') or aid,
                    'targets': targets, 'detail': '部分模块' if partial else '全套权重',
                    'variant': engine.kind,
                }
    if not state:
        backups = []
        if MODEL_DIR:
            for key, name in (('flow', 'flow.pt.orig.bak'), ('hifigan', 'hift.pt.orig.bak')):
                if os.path.isfile(os.path.join(MODEL_DIR, name)):
                    backups.append(key)
        if cur.startswith('llm.trained-'):
            tok = cur[len('llm.trained-'):-len('.pt')]
            asset = next((a for a in assets if _cosy_asset_token(a) == tok), None)
            return {
                'engine': 'cosyvoice', 'kind': 'trained', 'asset_id': asset.get('id') if asset else '',
                'name': asset.get('name') if asset else cur, 'targets': ['llm'],
                'detail': 'LLM 权重', 'variant': engine.kind,
            }
        if backups:
            return {
                'engine': 'cosyvoice', 'kind': 'custom', 'asset_id': '',
                'name': '自定义权重', 'targets': backups,
                'detail': 'Flow / HiFi-GAN 已被替换', 'variant': engine.kind,
            }
    return base


def _external_active(eid: str) -> dict:
    try:
        cfg = ext.resolve_config(eid)
    except Exception:  # noqa: BLE001
        return {'engine': eid, 'kind': 'base', 'asset_id': '', 'name': '原始权重', 'detail': ''}
    assets = training_ops.list_assets(eid)
    if eid == 'gsv5':
        g = str(cfg.get('gpt_weights') or '')
        s = str(cfg.get('sovits_weights') or '')
        if g and s:
            ng, ns = training_ops._norm_path(g), training_ops._norm_path(s)
            for a in assets:
                files = a.get('files') or {}
                if (training_ops._norm_path(str(files.get('gpt') or '')) == ng
                        and training_ops._norm_path(str(files.get('sovits') or '')) == ns):
                    return {
                        'engine': eid, 'kind': 'trained', 'asset_id': a.get('id'),
                        'name': a.get('name'), 'variant': a.get('variant') or cfg.get('variant') or '',
                        'detail': os.path.basename(s), 'targets': ['gpt', 'sovits'],
                    }
        if g or s:
            return {
                'engine': eid, 'kind': 'custom', 'asset_id': '', 'name': '自定义权重',
                'variant': cfg.get('variant') or '',
                'detail': os.path.basename(s or g), 'targets': ['gpt' if g else '', 'sovits' if s else ''],
            }
        return {'engine': eid, 'kind': 'base', 'asset_id': '', 'name': '原始权重',
                'variant': cfg.get('variant') or '', 'detail': '默认 GPT / SoVITS 权重', 'targets': []}
    if eid == 'voxcpm':
        lora = str(cfg.get('lora_weights') or '')
        if lora:
            nl = training_ops._norm_path(lora)
            for a in assets:
                files = a.get('files') or {}
                if training_ops._norm_path(str(files.get('lora') or '')) == nl:
                    return {
                        'engine': eid, 'kind': 'trained', 'asset_id': a.get('id'),
                        'name': a.get('name'), 'detail': os.path.basename(lora), 'targets': ['lora'],
                    }
            return {
                'engine': eid, 'kind': 'custom', 'asset_id': '', 'name': '自定义权重',
                'detail': os.path.basename(lora), 'targets': ['lora'],
            }
        return {'engine': eid, 'kind': 'base', 'asset_id': '', 'name': '原始权重',
                'detail': '默认模型权重', 'targets': []}
    return {'engine': eid, 'kind': 'base', 'asset_id': '', 'name': '原始权重', 'detail': '', 'targets': []}


def _active_for_engine(eid: str) -> dict:
    if eid == 'cosyvoice':
        return _cosy_active()
    return _external_active(eid)


def _engines_doc_path() -> str:
    return os.path.join(ext.user_dir(), 'engines.json')


def _read_engines_doc() -> dict:
    data = jsonio.read_json(_engines_doc_path(), {})
    return data if isinstance(data, dict) else {}


def _write_engines_doc(doc: dict) -> None:
    jsonio.write_json_atomic(_engines_doc_path(), doc, indent=2)


def _patch_engine_doc(doc: dict, eid: str, patch: dict) -> None:
    entry = doc.get(eid)
    entry = dict(entry) if isinstance(entry, dict) else {}
    for key, val in patch.items():
        if val is None or val == '':
            entry.pop(key, None)
        else:
            entry[key] = val
    if entry:
        doc[eid] = entry
    else:
        doc.pop(eid, None)


def _cosy_apply_core(asset_id):
    """Activate a full Cosy training profile, or restore the base weights."""
    if engine.is_ov:
        raise HTTPException(409, 'OpenVINO 引擎使用转换后的固定权重，不能应用训练权重')
    if not MODEL_DIR:
        raise HTTPException(503, MODEL_ERROR or '模型尚未下载')
    state = training_ops.get_active_state('cosyvoice') or {}
    prev_targets = [t for t in (state.get('targets') or []) if t in ('llm', 'flow', 'hifigan')]
    cur = globals().get('current_model_id', '')
    base_llm = _cosy_base_llm(state, cur if cur in ('llm.rl.pt', 'llm.pt') else '')

    if not asset_id:
        restored, reload_required = _cosy_restore_files(base_llm)
        training_ops.set_active_state('cosyvoice', {
            'asset_id': '', 'targets': [], 'base_llm': base_llm, 'restored_at': time.time(),
        })
        return {
            'ok': True, 'engine': 'cosyvoice', 'applied': [], 'restored': restored,
            'reload_required': reload_required, 'model_dir': MODEL_DIR,
            'active': _cosy_active(),
        }

    rec = training_ops.get_asset('cosyvoice', asset_id)
    if not rec:
        raise HTTPException(404, '训练资产不存在')
    asset = training_ops.describe_asset(rec, MODEL_DIR)
    if not asset.get('ready'):
        raise HTTPException(400, '训练权重文件缺失：{}'.format('、'.join(asset.get('missing') or [])))
    cur_key = _cosy_model_key(cur)
    asset_key = training_ops.asset_model_key(asset)
    if asset_key != cur_key:
        raise HTTPException(409, '权重与当前模型不匹配：该训练权重适用于 {}，当前为 {}'.format(
            'Base' if asset_key == 'llm.pt' else 'RL', 'Base' if cur_key == 'llm.pt' else 'RL'))
    files = asset.get('resolved_files') or {}
    targets = [t for t in ('llm', 'flow', 'hifigan') if t in (asset.get('targets') or [])]

    applied = []
    restored = []
    reload_required = False
    for t, dest_name in (('flow', 'flow.pt'), ('hifigan', 'hift.pt')):
        dest = os.path.join(MODEL_DIR, dest_name)
        bak = dest + '.orig.bak'
        if t in targets:
            src = files.get(t) or ''
            if not src or not os.path.isfile(src):
                raise HTTPException(400, f'训练产物缺失：{t}')
            if training_ops._norm_path(src) != training_ops._norm_path(dest):
                if not os.path.isfile(bak) and os.path.isfile(dest):
                    shutil.copy2(dest, bak)
                shutil.copy2(src, dest)
            applied.append(t)
            reload_required = True
        else:
            should_restore = (t in prev_targets) or (not state and os.path.isfile(bak))
            if should_restore and os.path.isfile(bak):
                shutil.copy2(bak, dest)
                restored.append(t)
                reload_required = True

    if reload_required:
        _drop_model(stop_ext=False)

    if 'llm' in targets:
        src = files.get('llm') or ''
        if not src or not os.path.isfile(src):
            raise HTTPException(400, '训练产物缺失：llm')
        tok = _cosy_asset_token(asset)
        name = f'llm.trained-{tok}.pt'
        dest = os.path.join(MODEL_DIR, name)
        if training_ops._norm_path(src) != training_ops._norm_path(dest):
            sd = torch.load(src, map_location='cpu', weights_only=False)
            clean = {k: v for k, v in sd.items() if torch.is_tensor(v)}
            if not clean:
                raise HTTPException(400, 'LLM 权重文件为空')
            torch.save(clean, dest)
        if model is not None:
            if globals().get('current_model_id', '') != name:
                apply_model(name)
        else:
            _write_model_state(name)
        applied.append('llm')
    elif base_llm and globals().get('current_model_id', '') != base_llm:
        if model is not None:
            apply_model(base_llm)
        else:
            _write_model_state(base_llm)
        restored.append('llm')

    training_ops.set_active_state('cosyvoice', {
        'asset_id': asset_id, 'targets': targets, 'base_llm': base_llm, 'updated_at': time.time(),
    })
    return {
        'ok': True, 'engine': 'cosyvoice', 'applied': applied, 'restored': restored,
        'reload_required': reload_required, 'model_dir': MODEL_DIR,
        'active': _cosy_active(),
    }


def _cosy_restore_files(base_llm: str):
    restored = []
    reload_required = False
    for key, dest_name in (('flow', 'flow.pt'), ('hifigan', 'hift.pt')):
        dest = os.path.join(MODEL_DIR, dest_name)
        bak = dest + '.orig.bak'
        if os.path.isfile(bak):
            shutil.copy2(bak, dest)
            restored.append(key)
            reload_required = True
    if reload_required:
        _drop_model(stop_ext=False)
    if base_llm:
        if model is not None:
            if globals().get('current_model_id', '') != base_llm:
                apply_model(base_llm)
        else:
            _write_model_state(base_llm)
        restored.append('llm')
    return restored, reload_required


def _external_activate_core(eid: str, asset_id):
    prev_doc = _read_engines_doc()
    doc = json.loads(json.dumps(prev_doc))
    if asset_id:
        rec = training_ops.get_asset(eid, asset_id)
        if not rec:
            raise HTTPException(404, '训练资产不存在')
        asset = training_ops.describe_asset(rec)
        if not asset.get('ready'):
            raise HTTPException(400, '训练权重文件缺失：{}'.format('、'.join(asset.get('missing') or [])))
        files = asset.get('files') or {}
        if eid == 'gsv5':
            if not files.get('gpt') or not files.get('sovits'):
                raise HTTPException(400, '训练资产缺少 GPT 或 SoVITS 权重')
            spec = ext.SPEC_BY_ID.get(eid) or {}
            asset_variant = training_ops.asset_model_key(asset)
            if not asset_variant:
                raise HTTPException(400, '训练资产的底模版本未标注，无法确认对应的 GPT-SoVITS V5 模型')
            if asset_variant not in (spec.get('variants') or []):
                raise HTTPException(400, '训练资产的底模版本无效：{}'.format(asset_variant))
            cur_variant = _current_model_key(eid)
            if asset_variant != cur_variant:
                labels = {v.get('id'): v.get('label') or v.get('id') for v in (spec.get('variant_options') or [])}
                raise HTTPException(409, '权重与当前模型不匹配：该训练权重适用于 {}，当前为 {}'.format(
                    labels.get(asset_variant, asset_variant), labels.get(cur_variant, cur_variant)))
            patch = {'gpt_weights': files['gpt'], 'sovits_weights': files['sovits']}
        elif eid == 'voxcpm':
            if not files.get('lora'):
                raise HTTPException(400, '训练资产缺少 LoRA 目录')
            patch = {'lora_weights': files['lora']}
        else:
            raise HTTPException(400, '该引擎不支持训练权重')
    else:
        if eid == 'gsv5':
            patch = {'gpt_weights': '', 'sovits_weights': ''}
        elif eid == 'voxcpm':
            patch = {'lora_weights': ''}
        else:
            raise HTTPException(400, '该引擎不支持训练权重')

    _patch_engine_doc(doc, eid, patch)
    _write_engines_doc(doc)

    st = ext.status(eid)
    active = local_engine == eid
    installed_ok = bool(st.get('installed')) and not st.get('needs_env')
    should_run = installed_ok and (
        st.get('state') in ('ready', 'loading')
        or (active and st.get('state') in ('ready', 'loading', 'error'))
    )
    ext.stop_worker(eid)
    if should_run:
        try:
            ext.ensure_worker(eid)
        except Exception as e:  # noqa: BLE001
            _write_engines_doc(prev_doc)
            try:
                ext.stop_worker(eid)
                if st.get('state') in ('ready', 'loading', 'error'):
                    ext.ensure_worker(eid)
            except Exception:  # noqa: BLE001
                pass
            msg = str(e)[:400] or e.__class__.__name__
            raise HTTPException(400, '权重加载失败，已恢复原配置：{}'.format(msg))
    return {
        'ok': True, 'engine': eid, 'reload_required': should_run,
        'active': _active_for_engine(eid), 'engines': ext.status_by_id(),
    }


# ---------------------------------------------------------------- unified training

@app.get('/api/training/assets')
def training_assets(engine_id: str = ''):
    eid = str(engine_id or '').strip()
    if eid and eid not in ('cosyvoice', 'gsv5', 'voxcpm', 'index25'):
        raise HTTPException(400, '不支持的引擎')
    training_ops.sync_hub_assets(training_hub, MODEL_DIR)
    if eid:
        assets = [] if eid == 'index25' else training_ops.list_assets(eid, MODEL_DIR)
        cur_key = _current_model_key(eid) if eid != 'index25' else ''
        for a in assets:
            a['compatible'] = bool(cur_key) and training_ops.asset_model_key(a) == cur_key
        return {'assets': assets, 'active': _active_for_engine(eid) if eid != 'index25' else {
            'engine': eid, 'kind': 'base', 'asset_id': '', 'name': '原始权重', 'detail': '', 'targets': [],
        }, 'current_model_key': cur_key}
    assets = training_ops.list_assets('', MODEL_DIR)
    keys = {e: _current_model_key(e) for e in ('cosyvoice', 'gsv5', 'voxcpm')}
    for a in assets:
        key = keys.get(a.get('engine'), '')
        a['compatible'] = bool(key) and training_ops.asset_model_key(a) == key
    active = {e: _active_for_engine(e) for e in ('cosyvoice', 'gsv5', 'voxcpm')}
    return {'assets': assets, 'active': active, 'current_model_keys': keys}


@app.post('/api/training/{engine_id}/activate')
async def training_activate(engine_id: str, body: dict = None):
    eid = str(engine_id or '').strip()
    if eid in ('index25', 'indextts'):
        raise HTTPException(400, 'IndexTTS-2.5 不支持训练权重')
    if eid not in ('cosyvoice', 'gsv5', 'voxcpm'):
        raise HTTPException(400, '不支持的引擎')
    if training_hub.active():
        raise HTTPException(409, '训练进行中，暂不能切换权重')
    if local_engine != eid:
        name = (ext.SPEC_BY_ID.get(eid) or {}).get('name') or eid
        raise HTTPException(409, '请先切换到 {} 后再使用该模型的权重'.format(name))
    training_ops.sync_hub_assets(training_hub, MODEL_DIR)
    payload = body if isinstance(body, dict) else {}
    raw = payload.get('asset_id')
    asset_id = str(raw).strip() if raw is not None else ''
    try:
        async with infer_lock:
            if eid == 'cosyvoice':
                return await asyncio.get_running_loop().run_in_executor(None, _cosy_apply_core, asset_id or None)
            return await asyncio.get_running_loop().run_in_executor(None, _external_activate_core, eid, asset_id or None)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, str(e)[:500] or e.__class__.__name__)


@app.get('/api/training/engines')
def training_engines():
    return {'engines': training_ops.engines_meta(), 'active': training_hub.active()}


@app.post('/api/training/{engine_id}/start')
async def training_start(engine_id: str, body: dict = None):
    payload = body or {}
    try:
        if not payload.get('dry_run'):
            training_hub.preflight(engine_id, payload)
            async with infer_lock:
                _drop_model(stop_ext=True)
                return training_hub.start(engine_id, payload)
        return training_hub.start(engine_id, payload)
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, str(e)[:500] or e.__class__.__name__)


@app.get('/api/training/{engine_id}/latest')
def training_latest(engine_id: str):
    return {'job': training_hub.latest(engine_id)}


@app.get('/api/training/jobs/{job_id}')
def training_job_get(job_id: str):
    job = training_hub.get(job_id)
    if not job:
        raise HTTPException(404, '训练任务不存在')
    return job


@app.post('/api/training/jobs/{job_id}/cancel')
def training_job_cancel(job_id: str):
    job = training_hub.cancel(job_id)
    if not job:
        raise HTTPException(404, '训练任务不存在')
    return job


@app.get('/api/training/cosyvoice/weights')
def cosyvoice_training_weights():
    backups = {}
    trained_llm = []
    if MODEL_DIR and os.path.isdir(MODEL_DIR):
        backups = {
            'flow': os.path.isfile(os.path.join(MODEL_DIR, 'flow.pt.orig.bak')),
            'hifigan': os.path.isfile(os.path.join(MODEL_DIR, 'hift.pt.orig.bak')),
        }
        trained_llm = sorted(
            n for n in os.listdir(MODEL_DIR)
            if n.startswith('llm.trained-') and n.endswith('.pt')
        )
    return {
        'model_dir': MODEL_DIR,
        'backups': backups,
        'trained_llm': trained_llm,
        'current_llm': globals().get('current_model_id', ''),
        'engine_kind': engine.kind,
        'fixed': bool(engine.is_ov),
    }


@app.post('/api/training/cosyvoice/apply')
async def cosyvoice_training_apply(body: dict = None):
    payload = body or {}
    raw_targets = payload.get('targets')
    if isinstance(raw_targets, str):
        raw_targets = [raw_targets]
    targets = [t for t in ('llm', 'flow', 'hifigan') if t in [str(x).strip().lower() for x in (raw_targets or [])]]
    if not targets:
        raise HTTPException(400, '请选择要应用的权重')
    if local_engine != 'cosyvoice':
        raise HTTPException(409, '请先切换到 CosyVoice3 后再使用该模型的权重')
    if engine.is_ov:
        raise HTTPException(409, 'OpenVINO 引擎使用转换后的固定权重，不能应用训练权重')
    if not MODEL_DIR:
        raise HTTPException(503, MODEL_ERROR or '模型尚未下载')
    job_id = str(payload.get('job_id') or '').strip()
    job = training_hub.get(job_id) if job_id else None
    if job is None:
        job = training_hub.latest('cosyvoice')
    if not job or job.get('state') != 'done':
        raise HTTPException(409, '训练任务尚未完成')
    params = job.get('params') if isinstance(job.get('params'), dict) else {}
    job_base = str(job.get('base_llm') or params.get('base_llm') or 'llm.pt')
    if job_base not in training_ops.COSY_BASE_IDS:
        job_base = 'llm.pt'
    cur_key = _cosy_model_key()
    if job_base != cur_key:
        raise HTTPException(409, '权重与当前模型不匹配：该训练任务基于 {}，当前为 {}'.format(
            'Base' if job_base == 'llm.pt' else 'RL', 'Base' if cur_key == 'llm.pt' else 'RL'))
    training_ops.record_asset('cosyvoice', job)
    artifacts = job.get('artifacts') or {}
    job_id = str(job.get('id') or 'job')

    def run():
        state = training_ops.get_active_state('cosyvoice') or {}
        base_llm = _cosy_base_llm(
            state,
            globals().get('current_model_id', '') if globals().get('current_model_id', '') in ('llm.pt', 'llm.rl.pt') else '',
        )
        applied = []
        reload_required = False
        for t in targets:
            src = artifacts.get(t) or (artifacts.get('hift') if t == 'hifigan' else '')
            if not src or not os.path.isfile(src):
                raise HTTPException(400, f'训练产物缺失：{t}')
            if t == 'llm':
                sd = torch.load(src, map_location='cpu', weights_only=False)
                clean = {k: v for k, v in sd.items() if torch.is_tensor(v)}
                if not clean:
                    raise HTTPException(400, 'LLM 权重文件为空')
                name = f'llm.trained-{job_id[:8]}.pt'
                dest = os.path.join(MODEL_DIR, name)
                if training_ops._norm_path(src) != training_ops._norm_path(dest):
                    torch.save(clean, dest)
                if model is not None:
                    if globals().get('current_model_id', '') != name:
                        apply_model(name)
                else:
                    _write_model_state(name)
                applied.append('llm')
            else:
                dest_name = 'hift.pt' if t == 'hifigan' else 'flow.pt'
                dest = os.path.join(MODEL_DIR, dest_name)
                bak = dest + '.orig.bak'
                if not os.path.isfile(bak) and os.path.isfile(dest):
                    shutil.copy2(dest, bak)
                shutil.copy2(src, dest)
                applied.append(t)
                reload_required = True
        if reload_required:
            _drop_model(stop_ext=False)
        prev_targets = list(state.get('targets') or []) if str(state.get('asset_id') or '') == job_id else []
        merged = [t for t in ('llm', 'flow', 'hifigan') if t in set(prev_targets) | set(applied)]
        training_ops.set_active_state('cosyvoice', {
            'asset_id': job_id, 'targets': merged, 'base_llm': base_llm, 'updated_at': time.time(),
        })
        return {
            'ok': True,
            'applied': applied,
            'reload_required': reload_required,
            'model_dir': MODEL_DIR,
        }

    async with infer_lock:
        try:
            return await asyncio.get_running_loop().run_in_executor(None, run)
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            raise HTTPException(500, str(e)[:500] or e.__class__.__name__)


@app.post('/api/training/cosyvoice/restore')
async def cosyvoice_training_restore():
    if local_engine != 'cosyvoice':
        raise HTTPException(409, '请先切换到 CosyVoice3 后再使用该模型的权重')
    if engine.is_ov:
        raise HTTPException(409, 'OpenVINO 引擎使用转换后的固定权重')
    if not MODEL_DIR:
        raise HTTPException(503, MODEL_ERROR or '模型尚未下载')
    async with infer_lock:
        try:
            r = await asyncio.get_running_loop().run_in_executor(None, _cosy_apply_core, None)
            return {
                'ok': True, 'restored': r.get('restored') or [],
                'reload_required': bool(r.get('reload_required')),
                'model_dir': MODEL_DIR, 'active': r.get('active'),
            }
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            raise HTTPException(500, str(e)[:500] or e.__class__.__name__)


@app.get('/api/settings')
def get_settings():
    return {
        'keep_mode': keep_mode,
        'idle_minutes': IDLE_UNLOAD_SEC // 60,
        'resident': resident,
        'device': device_pref,
        'active_device': engine.device if engine.is_ov else resolve_device(device_pref).type,
        'devices': available_devices(),
        'auto_load': auto_load,
        'last_transport': last_transport,
        'model_loaded': model is not None,
        # engine selection: what is running, and what this box can actually run
        'engine': engine.kind,
        'engines': eng.engine_options(MODEL_DIR),
        'ov_devices': eng.ov_devices(),
        'ov_model_dir': eng.ov_model_dir(MODEL_DIR),
        'torch_fp16': torch_fp16,
        'local_engine': local_engine,
        'local_engines': ext.status_by_id(),
        **engine.describe(),
    }


@app.post('/api/settings')
async def set_settings(body: dict):
    global keep_mode, auto_load, local_engine, warmup, last_transport
    if 'auto_load' in body:
        auto_load = bool(body['auto_load'])
        save_settings()
    if 'last_transport' in body:
        lt = str(body.get('last_transport') or '')
        if lt not in ('local', 'volc', 'ali', 'minimax'):
            raise HTTPException(400, 'last_transport must be local | volc | ali | minimax')
        if lt != last_transport:
            last_transport = lt
            save_settings()
    mode = body.get('keep_mode')
    device = body.get('device')
    wanted_engine = body.get('engine')
    wanted_local = body.get('local_engine')
    async with infer_lock:
        if wanted_local is not None:
            if wanted_local not in ext.SPEC_BY_ID:
                raise HTTPException(400, 'local_engine must be one of {}'.format(
                    ' | '.join(ext.SPEC_BY_ID)))
            if wanted_local != local_engine:
                if wanted_local == 'cosyvoice':
                    ext.stop_all()
                    local_engine = 'cosyvoice'
                    warmup.update({'state': 'idle', 'error': '', 'secs': 0.0, 't0': 0.0})
                    save_settings()
                    if auto_load and not LAZY and model is None:
                        asyncio.get_running_loop().create_task(warm_model())
                else:
                    await asyncio.get_running_loop().run_in_executor(None, _drop_model, False)
                    await asyncio.get_running_loop().run_in_executor(None, ext.stop_others, wanted_local)
                    local_engine = wanted_local
                    save_settings()
        if wanted_engine is not None:
            if wanted_engine not in eng.ENGINE_KINDS:
                raise HTTPException(400, 'engine must be one of {}'.format(
                    ' | '.join(eng.ENGINE_KINDS)))
            await asyncio.get_running_loop().run_in_executor(None, switch_engine, wanted_engine)
        if 'torch_fp16' in body:
            global torch_fp16
            new_fp16 = bool(body['torch_fp16'])
            if new_fp16 != torch_fp16:
                torch_fp16 = new_fp16
                save_settings()
                if engine.kind == 'torch' and model is not None:
                    await asyncio.get_running_loop().run_in_executor(None, reload_engine)
        if mode is not None:
            if mode not in ('always', 'idle', 'on_use'):
                raise HTTPException(400, 'keep_mode must be always | idle | on_use')
            keep_mode = mode
            save_settings()
            if mode == 'always' and resident != resolve_device(device_pref).type:
                await asyncio.get_running_loop().run_in_executor(None, load_model_to_gpu)
            elif mode == 'on_use' and resident == 'cuda':
                await asyncio.get_running_loop().run_in_executor(None, offload_model)
        if device is not None:
            import re as _re
            if device == 'cuda':
                device = 'cuda:0'
            valid = device in ('auto', 'cpu') or _re.match(r'^cuda:\d+$', device)
            if not valid:
                raise HTTPException(400, 'device must be auto | cuda:N | cpu')
            if device.startswith('cuda:'):
                idx = int(device.split(':')[1])
                if not cuda_supported() or idx >= torch.cuda.device_count():
                    raise HTTPException(400, 'CUDA 设备不可用（GPU 加速仅支持 NVIDIA 显卡）')
            await asyncio.get_running_loop().run_in_executor(None, apply_device, device)
    return {'keep_mode': keep_mode, 'resident': resident, 'device': device_pref,
            'active_device': engine.device if engine.is_ov else resolve_device(device_pref).type,
            'auto_load': auto_load, 'last_transport': last_transport,
            'local_engine': local_engine, 'local_engines': ext.status_by_id(),
            **engine.describe()}


@app.get('/api/models')
def models():
    return {
        'current': current_model_id,
        'models': list_llm_files(),
        'fixed': engine.is_ov,
        'engine': engine.kind,
        'ov_installed': bool(eng.ov_model_dir(MODEL_DIR)),
    }


@app.post('/api/cosyvoice/model')
async def select_cosyvoice_model(body: dict):
    payload = body if isinstance(body, dict) else {}
    choice = str(payload.get('choice') or '').strip().lower()
    requested = str(payload.get('engine') or '').strip()
    if choice not in ('base', 'rl', 'ov'):
        raise HTTPException(400, 'choice must be base | rl | ov')
    async with infer_lock:
        return await asyncio.get_running_loop().run_in_executor(
            None, choose_cosyvoice_model, choice, requested)


@app.post('/api/model')
async def switch_model(body: dict):
    mid = body.get('id')
    if not mid:
        raise HTTPException(400, 'id required')
    if engine.is_ov:
        # The IR graphs are baked from one weight set; there is no second .pt to
        # hot-swap into them. Switching weights means reconverting, not reloading.
        raise HTTPException(409, {
            'code': 'engine_fixed_weights',
            'message': 'OpenVINO 引擎使用转换后的固定权重，不能热切换 llm.pt / llm.rl.pt',
        })

    def run():
        return apply_model(mid)

    async with infer_lock:
        try:
            await asyncio.get_running_loop().run_in_executor(None, lambda: (get_model(), run()))
        except FileNotFoundError:
            raise HTTPException(404, 'model file not found: {}'.format(mid))
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, '加载失败（文件与当前运行时不兼容）：{}'.format(e))
    return {'current': current_model_id}


def _sanitize_origin(raw: str):
    """Validate the provenance JSON stored on cloned/imported/designed voices."""
    if not raw or not raw.strip():
        return None
    if len(raw.encode('utf-8')) > 4096:
        raise HTTPException(400, 'origin too large')
    try:
        parsed = json.loads(raw)
    except ValueError:
        raise HTTPException(400, 'origin must be JSON')
    if not isinstance(parsed, dict):
        raise HTTPException(400, 'origin must be a JSON object')
    allowed = (
        'schema', 'imported_at', 'audio_sha256', 'author',
        'source', 'engine', 'model', 'prompt', 'preview_text',
    )
    meta = {k: parsed[k] for k in allowed
            if isinstance(parsed.get(k), (str, int, float)) and not isinstance(parsed.get(k), bool)}
    limits = {
        'schema': 64, 'audio_sha256': 128, 'author': 128,
        'source': 32, 'engine': 32, 'model': 64,
        'prompt': 500, 'preview_text': 500,
    }
    for k, cap in limits.items():
        if k in meta and len(str(meta[k])) > cap:
            raise HTTPException(400, 'origin field too long')
    if not meta:
        raise HTTPException(400, 'origin has no known fields')
    return meta


def _sanitize_bindings(raw) -> dict:
    if not isinstance(raw, dict):
        return {}
    out = {}
    for provider in ('volc', 'ali', 'minimax'):
        item = raw.get(provider)
        if not isinstance(item, dict):
            continue
        vid = item.get('id')
        if not isinstance(vid, str) or not vid.strip():
            continue
        entry = {'id': vid.strip()[:256]}
        if provider == 'ali':
            model = item.get('model')
            if isinstance(model, str) and re.match(r'^(?:qwen-audio-3\.[01]-tts-(?:flash|plus)|qwen3-tts-flash)$', model):
                entry['model'] = model
        out[provider] = entry
    return out


@app.get('/api/voices')
def voices():
    return [{'id': v['id'], 'name': v['name'], 'tags': v.get('tags', []), 'cat': v.get('cat', 'user'),
             'hue': v.get('hue', 24), 'art': v.get('art', 'bars'), 'duration': v.get('duration', 0),
             'plays': v.get('plays', ''), 'favorite': bool(v.get('favorite')), 'source': v['source'],
             'origin': v.get('origin'), 'engine': v.get('engine') or 'cosyvoice',
             'prompt_lang': v.get('prompt_lang') or 'auto',
             'prompt_text': v.get('prompt_text') or '',
             'prompt_sha256': voice_hash.file_sha256(os.path.join(v.get('dir') or '', 'prompt.wav')),
             'bindings': _sanitize_bindings(v.get('bindings')),
             'has_prompt_text': bool((v.get('prompt_text') or '').strip()),
             'source_duration': round(float(v.get('source_duration') or v.get('duration') or 0), 2),
             'source_sample_rate': int(v.get('source_sample_rate') or v.get('stored_rate') or 24000),
             'stored_rate': int(v.get('stored_rate') or 24000),
             'resampled': bool(v.get('resampled')) or (
                 bool(v.get('source_sample_rate')) and int(v.get('source_sample_rate')) != int(v.get('stored_rate') or 24000)),
             'truncated': bool(v.get('truncated')) or (
                 float(v.get('source_duration') or 0) > float(v.get('duration') or 0) + 0.05)}
            for v in load_registry()]


@app.get('/api/voices/hidden')
def hidden_voices():
    """Presets the user removed that still exist on disk (restorable)."""
    return {'ids': [i for i in load_hidden() if os.path.isdir(os.path.join(VOICE_DIR, i))]}


@app.post('/api/voices/hidden/restore')
def restore_voices(body: dict = None):
    """Put removed presets back. Without `ids` everything comes back."""
    wanted = body.get('ids') if isinstance(body, dict) else None
    hidden = load_hidden()
    keep = [i for i in hidden if isinstance(wanted, list) and i not in wanted]
    save_hidden(keep)
    return {'restored': len(hidden) - len(keep), 'hidden': keep}


@app.get('/api/voices/{vid}/sample')
def voice_sample(vid: str):
    v = find_voice(vid)
    path = os.path.join(v['dir'], 'sample.wav')
    if not os.path.isfile(path):
        path = os.path.join(v['dir'], 'prompt.wav')
    return FileResponse(path, media_type='audio/wav')


import re


_SENTENCE_END_RE = re.compile(
    r'[。！？；\n]+[”’」』）)】》〉〕］｝"\']*'
    r'|[.!?]+[”’"\')\]]*\s+'
)


def split_sentences(text: str, min_len: int = 18) -> list:
    parts, start = [], 0
    for m in _SENTENCE_END_RE.finditer(text):
        p = text[start:m.end()].strip()
        if p:
            parts.append(p)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    out, buf = [], ''
    for p in parts:
        buf += p
        if len(buf) >= min_len:
            out.append(buf)
            buf = ''
    if buf:
        if out and len(buf) < 8:
            out[-1] += buf
        else:
            out.append(buf)
    return out or ([text] if text else [])


_TRAILING_CLOSERS = "”’」』）)】》〉〕］｝]}\"'"


def _sentence_pause_sec(prev_text: str, index: int = 0, seed: int = 0) -> float:
    """Breath-like pause after one synthesized sentence before the next."""
    tail = (prev_text or '').rstrip()
    while tail and tail[-1] in _TRAILING_CLOSERS:
        tail = tail[:-1].rstrip()
    if tail.endswith(('……', '…', '...', '——', '—')):
        base = 0.68
    elif tail and tail[-1] in '！？!?':
        base = 0.58
    elif tail and tail[-1] in '。．.':
        base = 0.52
    elif tail and tail[-1] in '；;':
        base = 0.42
    else:
        base = 0.46
    # Small deterministic variation avoids mechanically identical pauses while
    # keeping the same seed reproducible.
    h = (int(seed or 0) * 1103515245 + (int(index) + 1) * 12345 + 0x9E3779B9) & 0xFFFFFFFF
    jitter = ((h & 0xFFFF) / 65535.0 * 2.0 - 1.0) * 0.04
    return round(base + jitter, 3)


def _sentence_gap_sec(engine_id: str, prev_text: str, index: int, seed: int, p: dict) -> float:
    """Inter-sentence pause for one engine/request.

    An explicit unified pause (sentence_pause > 0) wins; otherwise engines with
    a native pause knob reuse it, and the rest keep the punctuation heuristic.
    """
    pause = float(p.get('sentence_pause') or 0.0)
    if pause > 0:
        return max(0.05, min(3.0, pause))
    if engine_id == 'index25':
        ms = int(p.get('interval_silence') or 0)
        if ms > 0:
            return max(0.05, min(3.0, ms / 1000.0))
    elif engine_id == 'gsv5':
        fi = float(p.get('fragment_interval') or 0.0)
        if fi > 0:
            return max(0.05, min(3.0, fi))
    return _sentence_pause_sec(prev_text, index, seed)


def _trim_edge_silence(speech: torch.Tensor, sample_rate: int, trim_head: bool, trim_tail: bool) -> torch.Tensor:
    """Trim model padding only on synthetic seam edges, keeping a few ms of pad."""
    if speech.shape[1] <= 0:
        return speech
    env = speech.abs().amax(dim=0)
    peak = float(env.max().item())
    if peak <= 0.0:
        return speech
    thr = max(peak * 0.01, 1e-4)
    active = torch.nonzero(env > thr, as_tuple=False).flatten()
    if active.numel() == 0:
        return speech
    pad = int(sample_rate * 0.008)
    start = max(0, int(active[0].item()) - pad) if trim_head else 0
    end = min(speech.shape[1], int(active[-1].item()) + 1 + pad) if trim_tail else speech.shape[1]
    if end - start < max(1, int(sample_rate * 0.02)):
        return speech
    if start == 0 and end == speech.shape[1]:
        return speech
    return speech[:, start:end].clone()


def _fade_edges(speech: torch.Tensor, sample_rate: int, fade_in: bool, fade_out: bool, fade_sec: float = 0.035) -> None:
    """Raised-cosine ramps at splice edges so independently generated seams stay smooth."""
    if speech.shape[1] <= 0:
        return
    n = min(speech.shape[1], max(1, int(sample_rate * fade_sec)))
    ramp = 0.5 - 0.5 * torch.cos(torch.linspace(0.0, torch.pi, n, dtype=speech.dtype, device=speech.device))
    if fade_in:
        speech[:, :n] *= ramp
    if fade_out:
        speech[:, -n:] *= ramp.flip(0)


# per-request generation params (applied under infer_lock)
current_params = {
    'top_k': 25,          # LLM sampling top-k
    'flow_steps': 10,     # flow ODE steps (n_timesteps)
    'max_ratio': 20,      # max speech-token / text-token ratio
    'min_ratio': 2,       # min ratio
}


def install_param_hooks() -> None:
    """Sync the runtime params into the active engine.

    The hooks themselves are installed by the engine at load time, because the
    two backends expose different internals (torch: flow.decoder.forward,
    OpenVINO: the flow object's n_timesteps field). This function only pushes
    values, and is safe to call repeatedly.
    """
    engine.set_params(**current_params)


_CV_LANG_INSTRUCT = {
    'zh': '请用中文表达。',
    'en': '请用英语表达。',
    'ja': '请用日语表达。',
    'ko': '请用韩语表达。',
    'de': '请用德语表达。',
    'es': '请用西班牙语表达。',
    'fr': '请用法语表达。',
    'it': '请用意大利语表达。',
    'ru': '请用俄语表达。',
}

_CV_TAG_TOKENS = {
    'breath', 'laughter', 'sigh', 'cough', 'noise', 'lipsmack',
    'clucking', 'accent', 'quick_breath', 'hissing', 'vocalized-noise', 'mn',
}
_PRON_BRACKET_RE = re.compile(r'\[([^\[\]]{1,16})\]')


def _cosy_has_pronunciation(text: str) -> bool:
    return any(m.group(1) not in _CV_TAG_TOKENS for m in _PRON_BRACKET_RE.finditer(text or ''))


def _seed_cosy_rng(seed) -> None:
    """Seed every RNG CosyVoice's flow/HiFT sampling can draw from."""
    seed = int(seed or 0)
    torch.manual_seed(seed)
    try:
        random.seed(seed)
        np.random.seed(seed)
    except Exception:  # noqa: BLE001
        pass


def _build_gen_cosyvoice(text: str, v: dict, p: dict):
    """Yield ``(kind, index, total, sentence, speech)`` items for one request.

    ``kind == 'speech'`` carries a synthesized sentence; ``kind == 'gap'`` is
    the short silence inserted before the next sentence (never after the last).
    p: speed, seed, instruct, text_frontend, sent_min_len
    Model-internal stream mode deadlocks on Windows (CUDA streams across
    threads); sentence splitting gives the same streaming UX on a proven path.
    """
    if len(text) > MAX_TEXT_LEN:
        raise HTTPException(400, 'text too long (max {} chars)'.format(MAX_TEXT_LEN))
    spec = ext.SPEC_BY_ID.get('cosyvoice') or {}
    if not (v.get('prompt_text') or '').strip():
        raise HTTPException(400, 'CosyVoice3 缺少参考文本，请在声音克隆时填写样本文本')
    max_sec = int(spec.get('prompt_max_seconds') or 30)
    duration = float(v.get('duration') or 0)
    if duration > max_sec + 0.05:
        raise HTTPException(400, '参考音频 {} 秒，超过 {} 上限 {} 秒'.format(
            round(duration, 1), spec.get('name') or 'CosyVoice3', max_sec))
    prompt_wav = os.path.join(v['dir'], 'prompt.wav')
    # The engine stores the flow step count on the object itself, so a plain
    # dict write would not reach it — push the request params through the facade.
    engine.set_params(**current_params)
    if engine.supports_seed:
        _seed_cosy_rng(p.get('seed', 0))
    fixed_sentence_seed = bool(p.get('fixed_sentence_seed', True))
    prompt_text = '{}{}{}'.format(SYS_PROMPT, EOP, v.get('prompt_text', ''))
    text_frontend = bool(p.get('text_frontend', True))
    instruct_parts = []
    raw_instruct = str(p.get('instruct') or '').strip()
    if raw_instruct:
        instruct_parts.append(raw_instruct)
    lang_phrase = _CV_LANG_INSTRUCT.get(str(p.get('lang') or 'auto').lower(), '')
    if lang_phrase and lang_phrase not in raw_instruct:
        instruct_parts.append(lang_phrase)
    instruct = '{} {}{}'.format(SYS_PROMPT, ' '.join(instruct_parts), EOP) if instruct_parts else ''
    sentences = split_sentences(text, p.get('sent_min_len', 18))
    total = len(sentences)
    sample_rate = model.sample_rate
    for index, sent in enumerate(sentences):
        if fixed_sentence_seed and engine.supports_seed:
            _seed_cosy_rng(p.get('seed', 0))
        # Pronunciation tokens must reach the tokenizer untouched, so skip
        # normalisation for sentences that carry them.
        sent_frontend = text_frontend and not _cosy_has_pronunciation(sent)
        parts = [part for part in engine.synth(
            sent, prompt_text, prompt_wav, instruct=instruct,
            speed=p.get('speed', 1.0), text_frontend=sent_frontend,
        ) if part is not None and part.shape[1] > 0]
        if not parts:
            raise RuntimeError('模型没有返回音频')
        speech = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        # Only touch edges that meet a synthetic seam; a lone sentence keeps
        # its original start/end untouched. Trim the model's own silent padding
        # first so the fade lands on real speech instead of vanishing in silence.
        if total > 1:
            speech = _trim_edge_silence(
                speech, sample_rate, trim_head=index > 0, trim_tail=index + 1 < total)
            _fade_edges(speech, sample_rate, fade_in=index > 0, fade_out=index + 1 < total)
        yield ('speech', index, total, sent, speech)
        if index + 1 < total:
            gap_samples = max(1, int(round(
                _sentence_gap_sec('cosyvoice', sent, index, p.get('seed', 0), p) * sample_rate)))
            yield ('gap', index, total, sent, speech.new_zeros((speech.shape[0], gap_samples)))



def _emo_vector(val):
    if val is None or val == '':
        return None
    if isinstance(val, str):
        try:
            val = json.loads(val)
        except Exception:  # noqa: BLE001
            val = [x for x in val.replace(';', ',').split(',') if x.strip() != '']
    if not isinstance(val, (list, tuple)) or len(val) < 8:
        return None
    try:
        arr = [max(0.0, min(1.0, float(val[i]))) for i in range(8)]
    except (TypeError, ValueError):
        return None
    return arr if any(x > 0.0 for x in arr) else None


def _resolve_worker_payload(spec: dict, p: dict, v: dict, cfg: dict) -> dict:
    out = {}
    fields = (spec.get('worker_payload') or {}).get('fields') or {}
    if not isinstance(fields, dict):
        return out
    for key, rule in fields.items():
        if not isinstance(rule, dict):
            continue
        if 'const' in rule:
            out[key] = rule['const']
            continue
        raw = rule.get('from') or ''
        val = None
        if raw.startswith('p.'):
            val = p.get(raw[2:])
        elif raw.startswith('v.'):
            val = v.get(raw[2:])
        elif raw.startswith('cfg.'):
            val = cfg.get(raw[4:])
        if val is None:
            if rule.get('nullable'):
                out[key] = None
                continue
            val = rule.get('default')
        kind = rule.get('type')
        try:
            if kind == 'bool':
                val = bool(val)
            elif kind == 'int' and val is not None:
                val = int(val)
            elif kind == 'float' and val is not None:
                val = float(val)
        except (TypeError, ValueError):
            pass
        out[key] = val
    return out


def _prompt_audio_seconds(path: str) -> float:
    try:
        info = torchaudio.info(path)
        if info.num_frames and info.sample_rate:
            return float(info.num_frames) / float(info.sample_rate)
    except Exception:  # noqa: BLE001
        pass
    try:
        import soundfile as sf
        info = sf.info(path)
        if info.frames and info.samplerate:
            return float(info.frames) / float(info.samplerate)
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def _fit_reference_for_engine(spec: dict, prompt_wav: str, prompt_text: str,
                              duration_hint: float = 0.0):
    """Reject references outside the worker's true limits without guessing.

    A transcript only matches the clip it was written for, so an over-long
    reference is never sliced by ratio here. The clone UI selects an explicit
    segment and pairs it with a new transcript before submission.
    """
    max_sec = float(spec.get('prompt_max_seconds') or 15)
    min_sec = float(spec.get('prompt_min_seconds') or 0)
    name = spec.get('name') or spec.get('id') or ''
    duration = _prompt_audio_seconds(prompt_wav) or float(duration_hint or 0)
    if duration > 0 and min_sec > 0 and duration < min_sec - 0.05:
        raise HTTPException(400, '参考音频 {:.1f} 秒，低于 {} 下限 {} 秒'.format(
            round(duration, 1), name, int(min_sec)))
    if duration > max_sec + 0.05:
        raise HTTPException(400, '参考音频 {} 秒，超过 {} 上限 {} 秒，请选择片段并同步更新参考文本'.format(
            round(duration, 1), name, int(max_sec)))
    return prompt_wav, prompt_text, duration


def _external_no_ref(eid: str, p: dict) -> bool:
    """VoxCPM2 can synthesize without a reference clip in design/basic modes."""
    return eid == 'voxcpm' and (p.get('mode') or 'clone') in ('design', 'basic')


def _external_no_ref_voice(p: dict) -> dict:
    design = (p.get('mode') or '') == 'design'
    return {
        'id': '',
        'name': 'VoxCPM2 · 声音设计' if design else 'VoxCPM2 · 基础 TTS',
        'dir': '',
        'prompt_text': '',
        'prompt_lang': 'auto',
        'engine': 'voxcpm',
        'source': 'user',
    }


def _build_gen_external(text: str, v: dict, p: dict, eid: str):
    """Yield items for a worker engine.

    Native long-text engines (IndexTTS-2.5, GPT-SoVITS V5) get the whole text
    in one worker request and stream model-internal fragments back as
    ``('chunk', 0, 1, text, speech)``; the app never splits, trims, fades or
    inserts pauses for them. VoxCPM2 keeps the app-level sentence path.
    """
    if len(text) > MAX_TEXT_LEN:
        raise HTTPException(400, 'text too long (max {} chars)'.format(MAX_TEXT_LEN))
    spec = ext.SPEC_BY_ID[eid]
    profile = get_synth_profile(eid)
    native = profile.get('mode') == 'native'
    text, _ignored = sanitize_markup_for_engine(eid, text)
    text = text.strip()
    if not text:
        raise HTTPException(400, 'text is empty')
    no_ref = _external_no_ref(eid, p)
    mode = (p.get('mode') or 'clone') if eid == 'voxcpm' else ''
    prompt_wav = ''
    prompt_text = ''
    if no_ref:
        if mode == 'design' and not str(p.get('style') or '').strip():
            raise HTTPException(400, '声音设计需要填写风格或音色描述')
    else:
        prompt_wav = os.path.join(v['dir'], 'prompt.wav')
        if not os.path.isfile(prompt_wav):
            raise HTTPException(400, '音色缺少参考音频文件')
        prompt_text = (v.get('prompt_text') or '').strip()
        if spec.get('requires_prompt_text') and not prompt_text:
            raise HTTPException(400, '{} 需要参考文本，请在声音克隆时填写样本文本'.format(spec['name']))
        if mode == 'ultimate' and not prompt_text:
            raise HTTPException(400, '极致克隆需要参考文本，请在声音克隆时填写样本文本')
        prompt_wav, prompt_text, _ref_duration = _fit_reference_for_engine(
            spec, prompt_wav, prompt_text, float(v.get('duration') or 0))
    emo_audio = str(p.get('emo_audio_prompt') or '').strip()
    if emo_audio and not os.path.isfile(emo_audio):
        raise HTTPException(400, '情感参考音频文件不存在')
    if eid == 'gsv5':
        for aux_path in p.get('aux_ref_audio_paths') or []:
            if not os.path.isfile(aux_path):
                raise HTTPException(400, '附加参考音频文件不存在')
    prompt_lang = p.get('prompt_lang') or v.get('prompt_lang') or 'auto'
    if native:
        p = dict(p)
        p.update(native_pause_params(eid, p.get('sentence_pause', 0.0)))
    sentences = [text] if native else split_sentences(text, p.get('sent_min_len', 18))
    total = len(sentences)
    if not total:
        raise HTTPException(400, 'text is empty')
    seed = int(p.get('seed', 0) or 0)
    sr = None
    cfg = ext.resolve_config(eid)

    def make_payload(sent: str) -> dict:
        payload = {
            'text': sent,
            'prompt_lang': prompt_lang,
            'seed': seed,
            'fixed_sentence_seed': bool(p.get('fixed_sentence_seed', True)),
        }
        if not no_ref:
            payload['spk_audio_prompt'] = prompt_wav
            payload['ref_audio_path'] = prompt_wav
            payload['prompt_text'] = prompt_text if mode in ('clone', 'ultimate', '') else ''
        payload.update(_resolve_worker_payload(spec, p, v, cfg))
        return payload

    if native:
        payload = make_payload(text)
        if is_worker_streaming(eid):
            got = 0
            for speech, rsr in ext.synth_stream(eid, payload):
                if sr is None:
                    sr = int(rsr)
                elif int(rsr) != sr:
                    speech = torchaudio.functional.resample(speech, int(rsr), sr)
                got += 1
                yield ('chunk', 0, 1, text, speech)
            if got == 0:
                raise RuntimeError('{} 没有返回音频'.format(spec.get('short') or eid))
        else:
            speech, rsr = ext.synth_sentence(eid, payload)
            yield ('chunk', 0, 1, text, speech)
        return

    for index, sent in enumerate(sentences):
        payload = make_payload(sent)
        speech, rsr = ext.synth_sentence(eid, payload)
        if sr is None:
            sr = int(rsr)
        elif int(rsr) != sr:
            speech = torchaudio.functional.resample(speech, int(rsr), sr)
        if total > 1:
            speech = _trim_edge_silence(speech, sr, trim_head=index > 0, trim_tail=index + 1 < total)
            _fade_edges(speech, sr, fade_in=index > 0, fade_out=index + 1 < total)
        yield ('speech', index, total, sent, speech)
        if index + 1 < total:
            gap_samples = max(1, int(round(
                _sentence_gap_sec(eid, sent, index, seed, p) * sr)))
            yield ('gap', index, total, sent, speech.new_zeros((speech.shape[0], gap_samples)))


def build_gen(text: str, v: dict, p: dict):
    """Dispatch to CosyVoice or the selected external local engine."""
    eid = p.get('engine') or (v.get('engine') if v else '') or 'cosyvoice'
    if eid not in ext.SPEC_BY_ID:
        eid = 'cosyvoice'
    if not ext.SPEC_BY_ID[eid].get('builtin'):
        return _build_gen_external(text, v, p, eid)
    return _build_gen_cosyvoice(text, v, p)


def to_pcm16(t: torch.Tensor) -> bytes:
    x = t.detach().cpu().numpy().flatten().clip(-1, 1)
    return (x * 32767).astype(np.int16).tobytes()


def _as_bool(val, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, str):
        return val.strip().lower() in ('1', 'true', 'yes', 'on')
    return bool(val)


def _enum_param(val, allowed, default: str, name: str) -> str:
    if val is None or val == '':
        return default
    out = str(val).strip().lower()
    if out not in allowed:
        raise HTTPException(400, 'invalid {}: {} (allowed: {})'.format(
            name, val, ', '.join(allowed)))
    return out


def _parse_params(req: dict) -> dict:
    gd = service_cfg['gen_defaults']

    def _num(key, default, lo, hi):
        raw = req.get(key)
        if raw is None or raw == '':
            raw = default
        return max(lo, min(hi, float(raw)))

    try:
        params = {
            'speed': float(req.get('speed', gd['speed'])),
            'seed': int(req.get('seed', 0) or 0),
            'instruct': str(req.get('instruct', '') or ''),
            'text_frontend': _as_bool(req.get('text_frontend'), gd['text_frontend'])
            if 'text_frontend' in req else bool(gd['text_frontend']),
            'sent_min_len': max(4, min(80, int(req.get('sent_min_len', gd['sent_min_len'])))),
            'sentence_pause': _num('sentence_pause', gd.get('sentence_pause', 0.0), 0.0, 3.0),
            'fixed_sentence_seed': (_as_bool(req.get('fixed_sentence_seed'), bool(gd.get('fixed_sentence_seed', True)))
                                    if 'fixed_sentence_seed' in req
                                    else bool(gd.get('fixed_sentence_seed', True))),
            'timestamps': _as_bool(req.get('timestamps'), False),
            'stream': _as_bool(req.get('stream'), gd['stream']) if 'stream' in req else bool(gd['stream']),
            'top_k': max(1, min(100, int(req.get('top_k', gd['top_k'])))),
            'flow_steps': max(2, min(40, int(req.get('flow_steps', gd['flow_steps'])))),
            'max_ratio': max(2, min(60, int(req.get('max_ratio', gd['max_ratio'])))),
            'min_ratio': max(1, min(20, int(req.get('min_ratio', gd['min_ratio'])))),
            'engine': str(req.get('engine') or '').strip(),
            'lang': str(req.get('lang') or req.get('text_lang') or 'auto').strip().lower(),
            'prompt_lang': str(req.get('prompt_lang') or '').strip().lower(),
            'duration_factor': _num('duration_factor', 1.0, 0.5, 2.0),
            'emo_alpha': _num('emo_alpha', 1.0, 0.0, 1.0),
            'emo_vector': _emo_vector(req.get('emo_vector')),
            'use_emo_text': _as_bool(req.get('use_emo_text'), False),
            'emo_text': str(req.get('emo_text') or ''),
            'emo_audio_prompt': str(req.get('emo_audio_prompt') or '').strip(),
            'max_text_tokens_per_segment': int(_num('max_text_tokens_per_segment', 120, 40, 220)),
            'interval_silence': int(_num('interval_silence', 0, 0, 2000)),
            'variant': str(req.get('variant') or '').strip(),
            'sample_steps': None,
            'cfg_rate': None,
            'top_p': _num('top_p', 1.0, 0.05, 1.0),
            'temperature': _num('temperature', 1.0, 0.05, 2.0),
            'repetition_penalty': _num('repetition_penalty', 1.35, 0.5, 3.0),
            'cfg_value': _num('cfg_value', 2.0, 0.5, 4.0),
            'inference_timesteps': int(_num('inference_timesteps', 10, 2, 64)),
            'mode': str(req.get('mode') or 'clone').strip().lower(),
            'style': str(req.get('style') or '')[:300],
            'normalize': _as_bool(req.get('normalize'), False),
            'retry_badcase': _as_bool(req.get('retry_badcase'), True),
            'text_split_method': str(req.get('text_split_method') or 'cut1').strip(),
            'fragment_interval': _num('fragment_interval', 0.0, 0.0, 1.0),
            'aux_ref_audio_paths': [],
            # Stage 2 performance / diagnostics options. Everything defaults to
            # the proven safe path; experimental flags are explicit opt-ins.
            'parallel_infer': _as_bool(req.get('parallel_infer'), False),
            'use_cuda_graph': _as_bool(req.get('use_cuda_graph'), False),
            'use_flash_attention': _as_bool(req.get('use_flash_attention'), False),
            'cache_dit': _enum_param(req.get('cache_dit'), ('off', 'fast', 'slow'), 'off', 'cache_dit'),
            'inference_mode': _enum_param(req.get('inference_mode'), ('default', 'vllm'), 'default', 'inference_mode'),
            'load_denoiser': _as_bool(req.get('load_denoiser'), False),
            'dual_stream': _as_bool(req.get('dual_stream'), False),
        }
        aux_raw = req.get('aux_ref_audio_paths')
        if isinstance(aux_raw, str):
            aux_raw = [aux_raw]
        if isinstance(aux_raw, (list, tuple)):
            params['aux_ref_audio_paths'] = [
                str(x).strip() for x in aux_raw if isinstance(x, str) and str(x).strip()
            ][:5]
        if params['mode'] not in ('clone', 'design', 'ultimate', 'basic'):
            params['mode'] = 'clone'
        if params['text_split_method'] not in ('cut0', 'cut1', 'cut2', 'cut3', 'cut4', 'cut5'):
            params['text_split_method'] = 'cut1'
        if req.get('sample_steps') not in (None, '', 0, '0'):
            params['sample_steps'] = max(4, min(64, int(req['sample_steps'])))
        if req.get('cfg_rate') not in (None, ''):
            params['cfg_rate'] = max(0.0, min(3.0, float(req['cfg_rate'])))
        return params
    except (TypeError, ValueError):
        raise HTTPException(400, 'invalid generation params')




def _validate_engine_params(eid: str, raw: dict) -> None:
    """Reject values the selected provider does not advertise.

    The manifest is the contract: unknown languages, select options or
    variants must fail loudly instead of being quietly replaced by defaults.
    """
    spec = ext.SPEC_BY_ID.get(eid)
    if not isinstance(spec, dict) or not isinstance(raw, dict):
        return
    name = spec.get('name') or eid
    langs = {str(x).lower() for x in (spec.get('languages') or [])}
    for key in ('lang', 'text_lang', 'prompt_lang'):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            low = val.strip().lower()
            if langs and low not in langs:
                label = '参考语种' if key == 'prompt_lang' else '语种'
                raise HTTPException(400, '{} 不支持{}：{}'.format(name, label, low))
    variants = [str(v.get('id') if isinstance(v, dict) else v) for v in (spec.get('variants') or [])]
    if 'variant' in raw and isinstance(raw.get('variant'), str) and raw['variant'].strip():
        if raw['variant'].strip() not in variants:
            raise HTTPException(400, '{} 不支持模型版本：{}'.format(name, raw['variant']))
    for field in spec.get('param_schema') or []:
        if not isinstance(field, dict):
            continue
        ftype = field.get('type')
        api = field.get('apiKey')
        if not api:
            continue
        val = raw.get(api)
        if val is None or val == '':
            continue
        if ftype == 'select':
            values = []
            if field.get('options'):
                values = [str(o.get('value')) for o in field['options'] if isinstance(o, dict)]
            elif field.get('optionsFrom') == 'language_options':
                values = [str(o.get('value')) for o in (spec.get('language_options') or []) if isinstance(o, dict)]
            elif field.get('optionsFrom') == 'variants':
                values = variants
            if values and str(val) not in values:
                raise HTTPException(400, '{} 不支持参数 {}={}'.format(
                    name, field.get('label') or field.get('key') or api, val))


def _apply_dual_stream_guard(eid: str, p: dict) -> list:
    """Keep experimental dual-stream strictly opt-in and isolated.

    The default chunked/stream path is never touched. While the manifest
    capability is false (or the host is not Windows+CUDA), an explicit
    ``dual_stream`` request is ignored with a recorded reason.
    """
    reasons = []
    if not p.get('dual_stream'):
        return reasons
    spec = ext.SPEC_BY_ID.get(eid) or {}
    caps = spec.get('capabilities') or {}
    if not caps.get('dual_stream'):
        reason = 'dual_stream 未在能力清单中启用（experimental），已忽略并沿用默认分段推理'
    elif os.name != 'nt':
        reason = 'dual_stream 仅支持 Windows + CUDA，已忽略并沿用默认分段推理'
    elif not cuda_supported():
        reason = '未检测到可用的 CUDA，dual_stream 已忽略并沿用默认分段推理'
    else:
        reason = 'dual_stream 实验推理路径尚未接入，已忽略并沿用默认分段推理'
    p['dual_stream'] = False
    p['dual_stream_reason'] = reason
    reasons.append(reason)
    _record_fallback(eid, reason)
    return reasons


async def _ws_vc(ws: WebSocket, ws_ip: str, req: dict) -> None:
    """Long/short VC over the existing WS transport.

    ``stream`` here means segment-level progressive delivery: each converted
    slice is sent as soon as it is ready. Model-internal streaming stays off
    (see Engine.vc) because it deadlocks on Windows/CUDA.
    """
    if not vc_external_allowed(ws_ip):
        await ws.send_json({'type': 'error', 'message': '对外合成接口已停用'})
        return
    try:
        src = _vc_source(str(req.get('source_id', '')))
        p = _parse_vc_params(req)
    except HTTPException as e:
        await ws.send_json({'type': 'error', 'message': str(e.detail)})
        return
    asked = req.get('voice_id', '')
    vid = asked or service_cfg['default_voice_id']
    try:
        v = find_voice(vid) if vid else resolve_voice('')
    except HTTPException:
        if asked:
            await ws.send_json({'type': 'error', 'message': 'voice not found'})
            return
        v = resolve_voice('')

    prompt_wav = os.path.join(v['dir'], 'prompt.wav')
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    DONE = object()

    def worker():
        global last_used
        entry = None
        try:
            last_used = time.time()
            get_model()
            ensure_resident()
            entry = log_synth_start(ws_ip, v['name'], '语音转换 · {}'.format(src['name']))
            current_params['flow_steps'] = p['flow_steps']
            engine.set_params(flow_steps=p['flow_steps'])
            if engine.supports_seed:
                torch.manual_seed(p['seed'])

            wave, sr = torchaudio.load(src['path'])
            if wave.shape[0] > 1:
                wave = wave.mean(dim=0, keepdim=True)
            if sr != model.sample_rate:
                wave = torchaudio.functional.resample(wave, sr, model.sample_rate)
                sr = model.sample_rate
            segments = src['segments']
            total_segments = len(segments)
            t_start = time.time()
            total = 0
            first_ms = None
            pending = []
            os.makedirs(VC_TMP_DIR, exist_ok=True)

            loop.call_soon_threadsafe(queue.put_nowait, {
                'type': 'start', 'kind': 'vc', 'sample_rate': sr,
                'segments': total_segments, 'sentences': total_segments,
                'duration': src['duration'], 'warnings': src['warnings'],
            })

            for i, seg in enumerate(segments):
                a = max(0, min(wave.shape[1], int(round(seg['start'] * sr))))
                b = max(a + 1, min(wave.shape[1], int(round(seg['end'] * sr))))
                loop.call_soon_threadsafe(queue.put_nowait, {
                    'type': 'progress', 'segment': i + 1, 'total': total_segments,
                    'done': i, 'state': 'start',
                    'start': seg['start'], 'end': seg['end'],
                    'hard_split': seg['hard_split'],
                })
                fd, seg_path = tempfile.mkstemp(dir=VC_TMP_DIR, suffix='.wav')
                os.close(fd)
                try:
                    torchaudio.save(seg_path, wave[:, a:b], sr)
                    parts = [speech for speech in engine.vc(seg_path, prompt_wav, speed=p['speed'])]
                finally:
                    try:
                        os.remove(seg_path)
                    except OSError:
                        pass
                if not parts:
                    raise RuntimeError('模型没有返回音频')
                speech = torch.cat(parts, dim=1)
                _fade_segment(speech, sr)
                pcm = to_pcm16(speech.cpu())
                total += speech.shape[1]
                if first_ms is None:
                    first_ms = round((time.time() - t_start) * 1000)
                if p['stream']:
                    loop.call_soon_threadsafe(queue.put_nowait, pcm)
                else:
                    pending.append(pcm)
                loop.call_soon_threadsafe(queue.put_nowait, {
                    'type': 'progress', 'segment': i + 1, 'total': total_segments,
                    'done': i + 1, 'state': 'done',
                    'start': seg['start'], 'end': seg['end'],
                    'hard_split': seg['hard_split'],
                })

            if not p['stream']:
                for chunk in pending:
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            total_ms = round((time.time() - t_start) * 1000)
            duration = round(total / sr, 2)
            if entry:
                entry['duration'] = duration
                entry['ok'] = True
            loop.call_soon_threadsafe(queue.put_nowait, {
                'type': 'done', 'kind': 'vc', 'duration': duration,
                'segments': total_segments,
                'first_ms': first_ms if first_ms is not None else total_ms,
                'total_ms': total_ms,
                'rtf': round(total_ms / 1000 / duration, 3) if duration > 0 else None,
                'warnings': src['warnings'],
            })
            last_used = time.time()
        except Exception as e:  # noqa: BLE001
            if entry:
                entry['ok'] = False
            loop.call_soon_threadsafe(queue.put_nowait, {'type': 'error', 'message': str(e)})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, DONE)

    async with infer_lock:
        ws_send_task = None
        loop.run_in_executor(None, worker)
        while True:
            item = await queue.get()
            if item is DONE:
                break
            if isinstance(item, (bytes, bytearray)):
                ws_send_task = asyncio.ensure_future(ws.send_bytes(item))
            else:
                if ws_send_task is not None:
                    await ws_send_task
                    ws_send_task = None
                await ws.send_json(item)
        if ws_send_task is not None:
            await ws_send_task


@app.post('/api/tts')
async def tts_sync(voice_id: str = '', text: str = '', speed: float = None, seed: int = 0, instruct: str = '',
                   text_frontend: bool = None, sent_min_len: int = None, fixed_sentence_seed: bool = None,
                   top_k: int = None,
                   flow_steps: int = None, max_ratio: int = None, min_ratio: int = None,
                   engine: str = '', lang: str = '', text_lang: str = '', prompt_lang: str = '',
                   duration_factor: float = None, emo_alpha: float = None, emo_vector: str = '',
                   use_emo_text: bool = None, emo_text: str = '', variant: str = '',
                   sample_steps: int = None, cfg_rate: float = None, top_p: float = None,
                   temperature: float = None, repetition_penalty: float = None,
                   mode: str = '', style: str = '', normalize: bool = None,
                   retry_badcase: bool = None, emo_audio_prompt: str = '',
                   max_text_tokens_per_segment: int = None, interval_silence: int = None,
                   cfg_value: float = None, inference_timesteps: int = None,
                   text_split_method: str = '', fragment_interval: float = None,
                   parallel_infer: bool = None, use_cuda_graph: bool = None,
                   use_flash_attention: bool = None, cache_dit: str = '',
                   inference_mode: str = '', load_denoiser: bool = None,
                   dual_stream: bool = None,
                   body: dict = Body(None),
                   request: Request = None):
    # The switch is the *external* endpoint switch: the desktop app talks to this
    # same server over loopback and must keep working when the port is closed to
    # other machines.
    ip = request.client.host if request and request.client else '?'
    if not service_cfg['tts_enabled'] and not is_local_ip(ip):
        raise HTTPException(409, '对外合成接口已停用')
    raw = {
        'speed': speed, 'instruct': instruct, 'text_frontend': text_frontend,
        'sent_min_len': sent_min_len, 'fixed_sentence_seed': fixed_sentence_seed,
        'top_k': top_k, 'flow_steps': flow_steps,
        'max_ratio': max_ratio, 'min_ratio': min_ratio, 'seed': seed, 'engine': engine,
        'lang': lang or text_lang, 'prompt_lang': prompt_lang, 'duration_factor': duration_factor,
        'emo_alpha': emo_alpha, 'emo_vector': emo_vector, 'use_emo_text': use_emo_text,
        'emo_text': emo_text, 'variant': variant, 'sample_steps': sample_steps,
        'cfg_rate': cfg_rate, 'top_p': top_p, 'temperature': temperature,
        'repetition_penalty': repetition_penalty, 'mode': mode, 'style': style,
        'normalize': normalize, 'retry_badcase': retry_badcase,
        'emo_audio_prompt': emo_audio_prompt,
        'max_text_tokens_per_segment': max_text_tokens_per_segment,
        'interval_silence': interval_silence, 'cfg_value': cfg_value,
        'inference_timesteps': inference_timesteps,
        'text_split_method': text_split_method, 'fragment_interval': fragment_interval,
        'parallel_infer': parallel_infer, 'use_cuda_graph': use_cuda_graph,
        'use_flash_attention': use_flash_attention, 'cache_dit': cache_dit,
        'inference_mode': inference_mode, 'load_denoiser': load_denoiser,
        'dual_stream': dual_stream,
    }
    # JSON body fields (newer clients) override typed query params.
    if isinstance(body, dict):
        if body.get('voice_id') is not None:
            voice_id = str(body.get('voice_id') or '')
        if body.get('text') is not None:
            text = str(body.get('text') or '')
        for key in list(raw.keys()):
            if key in body and body.get(key) is not None:
                raw[key] = body.get(key)
        if body.get('lang') is not None:
            raw['lang'] = body.get('lang')
        elif body.get('text_lang') is not None:
            raw['lang'] = body.get('text_lang')
    p = _parse_params({k: val for k, val in raw.items()
                       if val is not None and not (k in ('engine', 'mode', 'style',
                                                         'text_split_method') and val == '')})
    if _external_no_ref(str(p.get('engine') or '').lower(), p):
        v = _external_no_ref_voice(p)
    else:
        wanted = voice_id or service_cfg['default_voice_id']
        try:
            v = find_voice(wanted) if wanted else resolve_voice('')
        except HTTPException:
            if voice_id:
                raise  # the caller named this voice; a 404 is the honest answer
            v = resolve_voice('')  # the stored default points at a removed preset
    entry = log_synth_start(ip, v['name'], text)
    eid = resolve_engine(p, v)
    _validate_engine_params(eid, raw)
    p['engine'] = eid
    dual_reasons = _apply_dual_stream_guard(eid, p)
    text, ignored_tags = sanitize_markup_for_engine(eid, text)
    text = text.strip()
    if not text:
        raise HTTPException(400, 'text is empty')
    chunks = []
    sr_box = {'sr': ext.SPEC_BY_ID[eid]['sample_rate']}
    t_task = time.time()

    def run():
        global last_used
        last_used = time.time()
        if eid == 'cosyvoice':
            get_model()
            ensure_resident()
            sr_box['sr'] = model.sample_rate
        else:
            prepare_external(eid)
            h = ext.worker_health(eid)
            sr_box['sr'] = int(h.get('sample_rate') or ext.SPEC_BY_ID[eid]['sample_rate'])
        for _kind, _index, _total, _sent, speech in build_gen(text, v, p):
            chunks.append(speech)
        last_used = time.time()

    try:
        async with infer_lock:
            await asyncio.get_running_loop().run_in_executor(None, run)
        sr = int(sr_box['sr'])
        entry['duration'] = round(sum(c.shape[1] for c in chunks) / sr, 2)
        entry['ok'] = True
    except Exception as e:
        entry['ok'] = False
        record_task(eid, len(text), duration=None,
                    total_ms=(time.time() - t_task) * 1000.0, ok=False,
                    error=str(e)[:300], fallbacks=_task_fallbacks(eid, dual_reasons))
        raise
    sr = int(sr_box['sr'])
    speech = torch.cat(chunks, dim=1)
    import io
    buf = io.BytesIO()
    torchaudio.save(buf, speech, sr, format='wav')
    from fastapi.responses import Response
    headers = {'X-Duration': str(speech.shape[1] / sr)}
    if ignored_tags:
        headers['X-Ignored-Tags'] = json.dumps(ignored_tags, ensure_ascii=True)
    task_fallbacks = _task_fallbacks(eid, dual_reasons)
    record_task(eid, len(text), duration=entry.get('duration'),
                total_ms=(time.time() - t_task) * 1000.0, ok=True,
                fallbacks=task_fallbacks)
    if task_fallbacks:
        headers['X-Fallbacks'] = json.dumps(task_fallbacks, ensure_ascii=True)
    return Response(
        content=buf.getvalue(),
        media_type='audio/wav',
        headers=headers,
    )


@app.post('/api/tts/stream')
async def tts_stream(request: Request, format: str = 'pcm'):
    """Progressive audio over HTTP: raw PCM16 (default) or streamed WAV.

    Body is the same JSON object WS clients send for ``type='tts'``. Each
    sentence is yielded as soon as the engine finishes it; response headers
    describe the PCM format so clients need no out-of-band conventions.
    """
    from fastapi.responses import StreamingResponse
    import struct

    ip = request.client.host if request.client else '?'
    if not service_cfg['tts_enabled'] and not is_local_ip(ip):
        raise HTTPException(409, '对外合成接口已停用')
    try:
        req = await request.json()
    except Exception:
        raise HTTPException(400, 'invalid json body')
    if not isinstance(req, dict):
        raise HTTPException(400, 'invalid json body')
    fmt = (format or 'pcm').strip().lower()
    if fmt not in ('pcm', 'wav'):
        raise HTTPException(400, 'format must be pcm or wav')
    text = str(req.get('text') or '').strip()
    if not text:
        raise HTTPException(400, 'text is empty')
    p = _parse_params(req)
    if _external_no_ref(str(p.get('engine') or '').lower(), p):
        v = _external_no_ref_voice(p)
    else:
        asked = str(req.get('voice_id') or '').strip()
        vid = asked or service_cfg['default_voice_id']
        try:
            v = find_voice(vid) if vid else resolve_voice('')
        except HTTPException:
            if asked:
                raise
            v = resolve_voice('')
    eid = resolve_engine(p, v)
    _validate_engine_params(eid, req)
    p['engine'] = eid
    p['stream'] = True
    dual_reasons = _apply_dual_stream_guard(eid, p)
    text, ignored_tags = sanitize_markup_for_engine(eid, text)
    text = text.strip()
    if not text:
        raise HTTPException(400, 'text is empty')
    spec_sr = int(ext.SPEC_BY_ID[eid].get('sample_rate') or 24000)
    hint_sr = spec_sr
    try:
        if eid == 'cosyvoice' and model is not None:
            hint_sr = int(model.sample_rate)
        elif eid != 'cosyvoice':
            hint_sr = int(ext.worker_health(eid).get('sample_rate') or spec_sr)
    except Exception:  # noqa: BLE001
        hint_sr = spec_sr

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    DONE = object()

    def worker():
        global last_used
        entry = None
        t_task = time.time()
        try:
            last_used = time.time()
            if eid == 'cosyvoice':
                get_model()
                ensure_resident()
                current_params['top_k'] = p['top_k']
                current_params['flow_steps'] = p['flow_steps']
                current_params['max_ratio'] = p['max_ratio']
                current_params['min_ratio'] = p['min_ratio']
            else:
                prepare_external(eid)
            entry = log_synth_start(ip, v['name'], text)
            sr = spec_sr
            if eid == 'cosyvoice' and model is not None:
                sr = int(model.sample_rate)
            elif eid != 'cosyvoice':
                h = ext.worker_health(eid)
                sr = int(h.get('sample_rate') or spec_sr)
            loop.call_soon_threadsafe(queue.put_nowait, ('meta', sr))
            total = 0
            t_start = time.time()
            for kind, index, total_n, _sent, speech in build_gen(text, v, p):
                total += int(speech.shape[1])
                loop.call_soon_threadsafe(queue.put_nowait, to_pcm16(speech))
            duration = round(total / sr, 2) if sr else 0
            if entry is not None:
                entry['duration'] = duration
                entry['ok'] = True
            record_task(eid, len(text), duration=duration,
                        total_ms=(time.time() - t_task) * 1000.0, ok=True,
                        fallbacks=_task_fallbacks(eid, dual_reasons))
            last_used = time.time()
        except Exception as e:  # noqa: BLE001
            if entry is not None:
                entry['ok'] = False
            record_task(eid, len(text), duration=None,
                        total_ms=(time.time() - t_task) * 1000.0, ok=False,
                        error=str(e)[:300], fallbacks=_task_fallbacks(eid, dual_reasons))
            loop.call_soon_threadsafe(queue.put_nowait, ('error', str(e)))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, DONE)

    def wav_header(sr: int) -> bytes:
        return (
            b'RIFF' + struct.pack('<I', 0xFFFFFFFF) + b'WAVE'
            + b'fmt ' + struct.pack('<IHHIIHH', 16, 1, 1, sr, sr * 2, 2, 16)
            + b'data' + struct.pack('<I', 0xFFFFFFFF)
        )

    async def stream_body():
        await infer_lock.acquire()
        fut = loop.run_in_executor(None, worker)
        try:
            actual_sr = spec_sr
            while True:
                item = await queue.get()
                if item is DONE:
                    break
                if isinstance(item, tuple) and item and item[0] == 'meta':
                    actual_sr = int(item[1] or spec_sr)
                    if fmt == 'wav':
                        yield wav_header(actual_sr)
                    continue
                if isinstance(item, (bytes, bytearray)):
                    yield bytes(item)
                elif isinstance(item, tuple) and item and item[0] == 'error':
                    raise RuntimeError(item[1])
        finally:
            try:
                await fut
            finally:
                infer_lock.release()

    headers = {
        'X-Sample-Rate': str(hint_sr),
        'X-Channels': '1',
        'X-Bits': '16',
        'X-Audio-Format': 'wav_pcm_s16le' if fmt == 'wav' else 'pcm_s16le',
        'Cache-Control': 'no-store',
    }
    if ignored_tags:
        headers['X-Ignored-Tags'] = json.dumps(ignored_tags, ensure_ascii=True)
    if dual_reasons:
        headers['X-Fallbacks'] = json.dumps(dual_reasons, ensure_ascii=True)
    return StreamingResponse(
        stream_body(),
        media_type='audio/wav' if fmt == 'wav' else 'audio/L16',
        headers=headers,
    )


@app.websocket('/api/ws')
async def ws_stream(ws: WebSocket):
    ws_ip = ws.client.host if ws.client else '?'
    # http middleware does not cover websocket handshakes: enforce the same
    # host/origin/key boundary here, plus the desktop token via subprotocol
    protocols = auth_guard.ws_subprotocols(ws.headers.get('sec-websocket-protocol', ''))
    decision = auth_guard.ws_decision(
        client_ip=ws_ip,
        host=ws.headers.get('host', ''),
        origin=ws.headers.get('origin', ''),
        app_token_ok=auth_guard.ws_client_token_ok(protocols, CLIENT_TOKEN),
        auth_enabled=service_cfg['auth_enabled'],
        api_key_configured=bool(service_cfg['api_key']),
        api_key_ok=auth_guard.request_key_ok(
            ws.headers.get('authorization', ''),
            ws.query_params.get('token', ''),
            service_cfg['api_key'],
        ),
    )
    if decision is not None:
        await ws.close(code=decision[0])
        return
    await ws.accept(subprotocol=auth_guard.WS_SUBPROTOCOL if auth_guard.WS_SUBPROTOCOL in protocols else None)
    try:
        while True:
            req = json.loads(await ws.receive_text())
            if req.get('type') == 'vc':
                await _ws_vc(ws, ws_ip, req)
                continue
            if req.get('type') != 'tts':
                await ws.send_json({'type': 'error', 'message': 'unknown request type'})
                continue
            if not service_cfg['tts_enabled'] and not is_local_ip(ws_ip):
                await ws.send_json({'type': 'error', 'message': '对外合成接口已停用'})
                continue
            asked = req.get('voice_id', '')
            vid = asked or service_cfg['default_voice_id']
            text = req.get('text', '')
            p = _parse_params(req)
            if _external_no_ref(str(p.get('engine') or '').lower(), p):
                v = _external_no_ref_voice(p)
            else:
                try:
                    v = find_voice(vid) if vid else resolve_voice('')
                except HTTPException:
                    if asked:
                        await ws.send_json({'type': 'error', 'message': 'voice not found'})
                        continue
                    v = resolve_voice('')  # stale default: speak with whatever is left

            try:
                eid = resolve_engine(p, v)
                _validate_engine_params(eid, req)
            except HTTPException as e:
                msg = e.detail if isinstance(e.detail, str) else str(e.detail)
                await ws.send_json({'type': 'error', 'message': msg})
                continue
            p = dict(p)
            p['engine'] = eid
            dual_reasons = _apply_dual_stream_guard(eid, p)
            text, ignored_tags = sanitize_markup_for_engine(eid, text)
            text = text.strip()
            if not text:
                await ws.send_json({'type': 'error', 'message': 'text is empty'})
                continue

            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()
            DONE = object()

            def worker():
                global last_used
                entry = None
                t_task = time.time()
                try:
                    last_used = time.time()
                    if eid == 'cosyvoice':
                        get_model()
                        ensure_resident()
                    else:
                        prepare_external(eid)
                    entry = log_synth_start(ws_ip, v['name'], text)
                    if eid == 'cosyvoice':
                        # per-request model params under the infer lock
                        current_params['top_k'] = p['top_k']
                        current_params['flow_steps'] = p['flow_steps']
                        current_params['max_ratio'] = p['max_ratio']
                        current_params['min_ratio'] = p['min_ratio']
                        sr = model.sample_rate
                    else:
                        h = ext.worker_health(eid)
                        sr = int(h.get('sample_rate') or ext.SPEC_BY_ID[eid]['sample_rate'])
                    total = 0
                    cursor = 0
                    timeline = []
                    want_ts = bool(p.get('timestamps'))
                    t_start = time.time()
                    first_ms = None
                    pending = []
                    # The model generates one sentence at a time (per-sentence
                    # streaming, see build_gen), so a sentence is the smallest
                    # unit of work that actually exists. Tell the client how
                    # many there are up front, then report each finished one:
                    # that is a real fraction of the job, not an estimate.
                    total_sents = 1 if is_native_long_text(eid) else max(
                        1, len(split_sentences(text, p['sent_min_len'])))
                    start_msg = {
                        'type': 'start', 'sample_rate': sr, 'sentences': total_sents,
                        'channels': 1, 'bits': 16, 'format': 'pcm_s16le',
                        'ignored_tags': ignored_tags,
                    }
                    if dual_reasons:
                        start_msg['fallbacks'] = list(dual_reasons)
                    loop.call_soon_threadsafe(queue.put_nowait, start_msg)
                    for kind, index, total_n, _sent, speech in build_gen(text, v, p):
                        pcm = to_pcm16(speech)
                        n = int(speech.shape[1])
                        total += n
                        stamp = None
                        if kind == 'speech' and want_ts:
                            stamp = {
                                'index': index, 'text': _sent,
                                'start': round(cursor / sr, 3),
                                'end': round((cursor + n) / sr, 3),
                            }
                            timeline.append(stamp)
                        if kind in ('speech', 'chunk') and first_ms is None:
                            first_ms = round((time.time() - t_start) * 1000)
                        if p['stream']:
                            loop.call_soon_threadsafe(queue.put_nowait, pcm)
                            if stamp is not None:
                                loop.call_soon_threadsafe(queue.put_nowait, {'type': 'sentence', **stamp})
                        else:
                            pending.append(pcm)
                        cursor += n
                        if kind == 'gap':
                            loop.call_soon_threadsafe(queue.put_nowait, {
                                'type': 'progress', 'done': index + 1, 'total': total_n,
                            })
                    if not p['stream']:
                        for chunk in pending:
                            loop.call_soon_threadsafe(queue.put_nowait, chunk)
                    total_ms = round((time.time() - t_start) * 1000)
                    duration = round(total / sr, 2)
                    done_msg = {
                        'type': 'done', 'duration': duration,
                        'first_ms': first_ms if first_ms is not None else total_ms,
                        'total_ms': total_ms,
                        'rtf': round(total_ms / 1000 / duration, 3) if duration > 0 else None,
                    }
                    if want_ts:
                        done_msg['timeline'] = timeline
                    task_fallbacks = _task_fallbacks(eid, dual_reasons)
                    if task_fallbacks:
                        done_msg['fallbacks'] = task_fallbacks
                    record_task(eid, len(text), duration=duration, total_ms=total_ms,
                                ok=True, fallbacks=task_fallbacks)
                    loop.call_soon_threadsafe(queue.put_nowait, done_msg)
                    last_used = time.time()
                except Exception as e:  # noqa: BLE001
                    if entry:
                        entry['ok'] = False
                    record_task(eid, len(text), duration=None,
                                total_ms=(time.time() - t_task) * 1000.0, ok=False,
                                error=str(e)[:300],
                                fallbacks=_task_fallbacks(eid, dual_reasons))
                    loop.call_soon_threadsafe(queue.put_nowait, {'type': 'error', 'message': str(e)})
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, DONE)

            async with infer_lock:
                ws_send_task = None
                loop.run_in_executor(None, worker)
                while True:
                    item = await queue.get()
                    if item is DONE:
                        break
                    if isinstance(item, (bytes, bytearray)):
                        ws_send_task = asyncio.ensure_future(ws.send_bytes(item))
                    else:
                        if ws_send_task is not None:
                            await ws_send_task
                            ws_send_task = None
                        await ws.send_json(item)
                if ws_send_task is not None:
                    await ws_send_task
    except WebSocketDisconnect:
        return


def decode_audio(path: str):
    """Decode an arbitrary upload into (waveform[1, N] float32, sample_rate).

    Order matters: torchaudio covers wav/flac/mp3, `soundfile` (shipped with the
    inference env) catches whatever the torchaudio backend cannot, and ffmpeg is
    the last resort for browser recordings (webm/opus) when it is on PATH. The
    Studio frontend already normalises to 16-bit wav, so this only helps third
    party clients that POST raw recordings.
    """
    try:
        speech, sr = torchaudio.load(path)
        return speech, sr, 'torchaudio'
    except Exception:  # noqa: BLE001 - any backend failure falls through
        pass
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype='float32', always_2d=True)
        return torch.from_numpy(np.ascontiguousarray(data.T)), sr, 'soundfile'
    except Exception:  # noqa: BLE001
        pass
    ffmpeg = shutil.which('ffmpeg') or os.environ.get('COSYVOICE_FFMPEG') or ''
    if ffmpeg:
        out = path + '.decoded.wav'
        try:
            subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-i', path,
                            '-ac', '1', '-ar', str(engine.sample_rate or 24000), out],
                           check=True, timeout=120)
            speech, sr = torchaudio.load(out)
            return speech, sr, 'ffmpeg'
        except Exception:  # noqa: BLE001
            pass
        finally:
            if os.path.exists(out):
                os.remove(out)
    raise HTTPException(400, 'cannot decode audio file: wav/mp3/flac always work, '
                             'webm/opus needs ffmpeg on PATH (or COSYVOICE_FFMPEG)')


@app.post('/api/decode')
async def decode_endpoint(file: UploadFile = File(...)):
    """Transcode an upload the browser cannot decode (wma/wmv containers…)

    into a mono 16-bit wav at the model rate. Same decode chain as /api/clone
    (torchaudio → soundfile → ffmpeg); exotic containers work only when an
    ffmpeg is on PATH (or COSYVOICE_FFMPEG). The Studio front-end falls back
    here when AudioContext.decodeAudioData rejects the file.
    """
    import io

    import soundfile as sf
    from fastapi.responses import Response

    suffix = os.path.splitext(file.filename or '')[1] or '.audio'
    fd, tmp = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        with open(tmp, 'wb') as f:
            shutil.copyfileobj(file.file, f)
        speech, sr, _decoder = decode_audio(tmp)
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        raise HTTPException(400, 'cannot decode audio file')
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    if speech.shape[0] > 1:
        speech = speech.mean(dim=0, keepdim=True)
    out_rate = model.sample_rate if model is not None else 24000
    if sr != out_rate:
        speech = torchaudio.functional.resample(speech, sr, out_rate)
    buf = io.BytesIO()
    sf.write(buf, speech.squeeze(0).numpy(), out_rate, format='WAV', subtype='PCM_16')
    return Response(content=buf.getvalue(), media_type='audio/wav')


def _preprocess_trim(speech: torch.Tensor, sample_rate: int, pad_sec: float = 0.12) -> torch.Tensor:
    if speech.numel() == 0:
        return speech
    env = speech.abs().amax(dim=0)
    peak = float(env.max().item())
    if peak <= 1e-5:
        return speech
    thr = max(peak * 0.015, 2e-4)
    active = torch.nonzero(env > thr, as_tuple=False).flatten()
    if active.numel() == 0:
        return speech
    pad = int(sample_rate * pad_sec)
    start = max(0, int(active[0].item()) - pad)
    end = min(speech.shape[1], int(active[-1].item()) + 1 + pad)
    if end - start < int(sample_rate * 0.2):
        return speech
    return speech[:, start:end].clone()


def _preprocess_denoise(speech: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """Conservative spectral gate: estimate the per-bin noise floor from quiet
    frames and attenuate below it, leaving speech peaks untouched."""
    if speech.shape[1] < 2048:
        return speech
    x = speech.mean(dim=0)
    n_fft, hop = 1024, 256
    win = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
    spec = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                      window=win, return_complex=True)
    mag = spec.abs()
    frames = mag.shape[1]
    if frames < 8:
        return speech
    k = max(1, int(round(frames * 0.15)))
    noise = torch.kthvalue(mag, k, dim=1, keepdim=True).values
    gain = ((mag - 1.5 * noise) / mag.clamp_min(1e-7)).clamp(0.1, 1.0)
    g4 = gain.unsqueeze(0).unsqueeze(0)
    g4 = torch.nn.functional.avg_pool2d(g4, kernel_size=(1, 3), stride=1, padding=(0, 1))
    g4 = torch.nn.functional.avg_pool2d(g4, kernel_size=(3, 1), stride=1, padding=(1, 0))
    gain = g4.squeeze(0).squeeze(0).clamp(0.1, 1.0)
    out = torch.istft(spec * gain, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                      window=win, length=x.numel())
    if out.numel() != x.numel() or not bool(torch.isfinite(out).all().item()):
        return speech
    rms_in = float(x.pow(2).mean().sqrt().clamp_min(1e-6).item())
    rms_out = float(out.pow(2).mean().sqrt().clamp_min(1e-6).item())
    ratio = max(1.0, min(1.4, rms_in / rms_out))
    return (out * ratio).clamp(-1, 1).unsqueeze(0)


@app.post('/api/audio/preprocess')
async def preprocess_audio_endpoint(request: Request, file: UploadFile = File(...),
                                    trim: bool = Form(False), denoise: bool = Form(False)):
    """Trim leading/trailing silence and/or apply spectral noise reduction,
    returning a 24 kHz mono PCM16 WAV. Used by the clone workbench."""
    import io
    import soundfile as sf
    from fastapi.responses import Response

    ip = request.client.host if request.client else '?'
    if not service_cfg['tts_enabled'] and not is_local_ip(ip):
        raise HTTPException(409, '对外合成接口已停用')
    suffix = os.path.splitext(file.filename or '')[1] or '.audio'
    fd, tmp = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        with open(tmp, 'wb') as f:
            shutil.copyfileobj(file.file, f)
        speech, sr, _decoder = decode_audio(tmp)
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        raise HTTPException(400, 'cannot decode audio file')
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    if speech.shape[0] > 1:
        speech = speech.mean(dim=0, keepdim=True)
    out_rate = model.sample_rate if model is not None else 24000
    if sr != out_rate:
        speech = torchaudio.functional.resample(speech, sr, out_rate)
    if speech.shape[1] == 0:
        raise HTTPException(400, 'audio is empty')
    original = speech
    if denoise:
        speech = _preprocess_denoise(speech, out_rate)
    if trim:
        speech = _preprocess_trim(speech, out_rate)
    if speech.shape[1] == 0 or float(speech.abs().max().item()) <= 1e-6:
        speech = original
    buf = io.BytesIO()
    sf.write(buf, speech.squeeze(0).numpy(), out_rate, format='WAV', subtype='PCM_16')
    return Response(
        content=buf.getvalue(),
        media_type='audio/wav',
        headers={'X-Duration': str(speech.shape[1] / out_rate)},
    )


def vc_external_allowed(ip: str) -> bool:
    return bool(service_cfg['tts_enabled']) or is_local_ip(ip)


def _vc_cleanup() -> None:
    now = time.time()
    for sid, src in list(VC_SOURCES.items()):
        if now - src['created'] <= VC_SOURCE_TTL:
            continue
        try:
            os.remove(src['path'])
        except OSError:
            pass
        VC_SOURCES.pop(sid, None)


def _vc_source(source_id: str) -> dict:
    src = VC_SOURCES.get(source_id)
    if src and time.time() - src['created'] > VC_SOURCE_TTL:
        try:
            os.remove(src['path'])
        except OSError:
            pass
        VC_SOURCES.pop(source_id, None)
        src = None
    if not src or not os.path.isfile(src['path']):
        raise HTTPException(410, '源音频已过期，请重新添加')
    return src


def _parse_vc_params(req: dict) -> dict:
    try:
        speed = float(req.get('speed', 1.0))
        flow_steps = int(req.get('flow_steps', 10))
        seed = int(req.get('seed', 0) or 0)
    except (TypeError, ValueError):
        raise HTTPException(400, 'invalid conversion params')
    return {
        'speed': max(0.5, min(2.0, speed)),
        'flow_steps': max(2, min(40, flow_steps)),
        'seed': seed,
        'stream': bool(req.get('stream', True)),
    }


def _fade_segment(speech: torch.Tensor, sample_rate: int) -> None:
    """10 ms in/out on every slice so independently generated seams stay click-free."""
    _fade_edges(speech, sample_rate, fade_in=True, fade_out=True, fade_sec=0.01)


@app.post('/api/vc/source')
async def vc_source(file: UploadFile = File(...), request: Request = None):
    """Decode and plan a source clip for voice conversion.

    The response already contains the final segment plan, so the UI can show
    "8 段" before the user starts and the WS handler does not have to redo the
    analysis. Files stay in a temp cache for one hour.
    """
    ip = request.client.host if request and request.client else '?'
    if not vc_external_allowed(ip):
        raise HTTPException(409, '对外合成接口已停用')
    if file.size and file.size > 200 * 1024 * 1024:
        raise HTTPException(400, 'audio file too large (max 200 MB)')

    suffix = os.path.splitext(file.filename or '')[1] or '.audio'
    fd, tmp = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        with open(tmp, 'wb') as f:
            shutil.copyfileobj(file.file, f)
        speech, sr, decoder = decode_audio(tmp)
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        raise HTTPException(400, 'cannot decode audio file')
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

    if speech.shape[0] > 1:
        speech = speech.mean(dim=0, keepdim=True)
    target_sr = int(engine.sample_rate or 24000)
    if sr != target_sr:
        speech = torchaudio.functional.resample(speech, sr, target_sr)
    seconds = speech.shape[1] / target_sr
    if seconds < vc_segment.MIN_SOURCE_SEC:
        raise HTTPException(400, '源语音太短，请提供至少 2 秒的声音')
    if seconds > vc_segment.MAX_SOURCE_SEC:
        raise HTTPException(400, '源语音太长，单次最多 10 分钟')

    segments, warnings = vc_segment.plan_segments(speech.squeeze(0).numpy(), target_sr)
    os.makedirs(VC_TMP_DIR, exist_ok=True)
    _vc_cleanup()
    sid = uuid.uuid4().hex
    out_path = os.path.join(VC_TMP_DIR, sid + '.wav')
    torchaudio.save(out_path, speech, target_sr)
    VC_SOURCES[sid] = {
        'path': out_path,
        'name': file.filename or 'source.wav',
        'duration': round(seconds, 3),
        'sample_rate': target_sr,
        'segments': segments,
        'warnings': warnings,
        'created': time.time(),
        'decoder': decoder,
    }
    print('[vc] source {}: {:.2f}s, {} segment(s) via {}'.format(
        sid[:8], seconds, len(segments), decoder), flush=True)
    return {
        'source_id': sid,
        'name': VC_SOURCES[sid]['name'],
        'duration': VC_SOURCES[sid]['duration'],
        'sample_rate': target_sr,
        'segments': segments,
        'warnings': warnings,
    }


@app.post('/api/vc')
async def vc_sync(source_id: str = Form(...), voice_id: str = Form(''),
                  speed: float = Form(1.0), seed: int = Form(0),
                  flow_steps: int = Form(10), request: Request = None):
    """One-shot voice conversion for short clips (curl / third-party clients).

    Long audio belongs on the WS endpoint: a 10-minute request would outlive
    normal HTTP timeouts and has no progress channel.
    """
    ip = request.client.host if request and request.client else '?'
    if not vc_external_allowed(ip):
        raise HTTPException(409, '对外合成接口已停用')
    src = _vc_source(source_id)
    if len(src['segments']) > 1:
        raise HTTPException(400, '长音频请使用应用内的分段转换接口')
    wanted = voice_id or service_cfg['default_voice_id']
    try:
        v = find_voice(wanted) if wanted else resolve_voice('')
    except HTTPException:
        if voice_id:
            raise
        v = resolve_voice('')
    p = _parse_vc_params({'speed': speed, 'seed': seed, 'flow_steps': flow_steps})
    prompt_wav = os.path.join(v['dir'], 'prompt.wav')
    entry = log_synth_start(ip, v['name'], '语音转换 · {}'.format(src['name']))
    chunks = []

    def run():
        global last_used
        last_used = time.time()
        get_model()
        ensure_resident()
        engine.set_params(flow_steps=p['flow_steps'])
        if engine.supports_seed:
            torch.manual_seed(p['seed'])
        for speech in engine.vc(src['path'], prompt_wav, speed=p['speed']):
            chunks.append(speech)
        last_used = time.time()

    try:
        async with infer_lock:
            await asyncio.get_running_loop().run_in_executor(None, run)
        if not chunks:
            raise RuntimeError('模型没有返回音频')
        entry['duration'] = round(sum(c.shape[1] for c in chunks) / model.sample_rate, 2)
        entry['ok'] = True
    except Exception:
        entry['ok'] = False
        raise
    speech = torch.cat(chunks, dim=1)
    import io
    buf = io.BytesIO()
    torchaudio.save(buf, speech, model.sample_rate, format='wav')
    from fastapi.responses import Response
    return Response(
        content=buf.getvalue(),
        media_type='audio/wav',
        headers={'X-Duration': str(speech.shape[1] / model.sample_rate)},
    )


@app.post('/api/clone')
async def clone(wav: UploadFile = File(...), prompt_text: str = Form(...), name: str = Form(...),
                tags: str = Form(''), origin: str = Form(''), engine: str = Form(''),
                prompt_lang: str = Form('auto')):
    eid = (engine or '').strip() or local_engine or 'cosyvoice'
    if eid not in ext.SPEC_BY_ID:
        raise HTTPException(400, 'unknown local engine: {}'.format(eid))
    spec = ext.SPEC_BY_ID[eid]
    if not prompt_text.strip() and spec.get('requires_prompt_text'):
        raise HTTPException(400, 'prompt_text is required')
    prompt_lang = (prompt_lang or 'auto').strip().lower() or 'auto'
    clone_langs = {str(x).lower() for x in (spec.get('languages') or [])}
    if clone_langs and prompt_lang not in clone_langs:
        raise HTTPException(400, '{} 不支持参考语种：{}'.format(spec.get('name') or eid, prompt_lang))
    # provenance written by import / voice design; validated before any file lands
    origin_meta = _sanitize_origin(origin)
    vid = 'u_{}_{}'.format(int(time.time()), uuid.uuid4().hex[:6])
    vdir = os.path.join(user_voice_dir(), vid)
    os.makedirs(vdir, exist_ok=True)
    tmp = os.path.join(vdir, 'upload.tmp')
    with open(tmp, 'wb') as f:
        shutil.copyfileobj(wav.file, f)
    try:
        speech, sr, decoder = decode_audio(tmp)
    except HTTPException:
        os.remove(tmp)
        shutil.rmtree(vdir, ignore_errors=True)
        raise
    except Exception:
        os.remove(tmp)
        shutil.rmtree(vdir, ignore_errors=True)
        raise HTTPException(400, 'cannot decode audio file')
    if speech.shape[0] > 1:
        speech = speech.mean(dim=0, keepdim=True)
    source_rate = int(sr)
    source_duration = round(speech.shape[1] / float(source_rate), 2)
    # Reference clips are stored at 24 kHz: CosyVoice's native rate, and a safe
    # conversion target while an external engine is active and no CV model is loaded.
    ref_rate = model.sample_rate if model is not None else 24000
    resampled = sr != ref_rate
    if resampled:
        speech = torchaudio.functional.resample(speech, sr, ref_rate)
    seconds = speech.shape[1] / ref_rate
    min_sec = max(2, int(spec.get('prompt_min_seconds') or 0))
    max_sec = int(spec.get('prompt_max_seconds') or 15)
    if seconds < min_sec:
        os.remove(tmp)
        shutil.rmtree(vdir, ignore_errors=True)
        raise HTTPException(400, 'audio too short: please provide {}-{} seconds of clean speech'.format(min_sec, max_sec))
    if seconds > max_sec + 0.05:
        os.remove(tmp)
        shutil.rmtree(vdir, ignore_errors=True)
        raise HTTPException(400, 'audio too long: please select a clip within {}-{} seconds and update the reference text'.format(min_sec, max_sec))
    stored_prompt_text = prompt_text.strip()
    print('[clone] engine={} decoded {}s via {} (sr={})'.format(eid, round(seconds, 2), decoder, sr), flush=True)
    torchaudio.save(os.path.join(vdir, 'prompt.wav'), speech, ref_rate)
    torchaudio.save(os.path.join(vdir, 'sample.wav'), speech, ref_rate)
    os.remove(tmp)
    meta = {
        'id': vid, 'name': name.strip() or '我的音色',
        'tags': [t for t in tags.replace(',', ' ').split() if t][:4] or ['克隆'],
        'hue': int(time.time()) % 360, 'art': 'rings', 'cat': 'user',
        'prompt_text': stored_prompt_text,
        'engine': eid,
        'prompt_lang': prompt_lang,
        'duration': round(speech.shape[1] / ref_rate, 2),
        'source_duration': source_duration,
        'source_sample_rate': source_rate,
        'stored_rate': int(ref_rate),
        'resampled': resampled,
        'truncated': False,
        'plays': '', 'favorite': False, 'created_at': int(time.time()),
    }
    if origin_meta:
        meta['origin'] = origin_meta
    jsonio.write_json_atomic(os.path.join(vdir, 'meta.json'), meta, indent=2)
    return meta


@app.post('/api/voices/{vid}')
async def update_voice(vid: str, body: dict):
    v = find_voice(vid)
    result = dict(v)
    # favorite applies to every voice (preset + user), stored in favorites.json
    if 'favorite' in body:
        favs = load_favorites()
        if body['favorite']:
            favs[vid] = True
        else:
            favs.pop(vid, None)
        save_favorites(favs)
        result['favorite'] = bool(body['favorite'])
    # rename / retag / transcript / cloud bindings only for user-cloned voices
    editable = ('name' in body or 'tags' in body or 'prompt_text' in body or 'bindings' in body)
    if editable:
        if v['source'] != 'user':
            raise HTTPException(400, 'preset voices cannot be edited')
        meta_path = os.path.join(v['dir'], 'meta.json')
        meta = jsonio.read_json(meta_path, {})
        if not isinstance(meta, dict):
            meta = {}
        if 'name' in body:
            if not isinstance(body['name'], str):
                raise HTTPException(400, 'invalid name')
            meta['name'] = body['name'].strip()[:80] or meta.get('name', '我的音色')
        if 'tags' in body:
            tags = body['tags']
            if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
                raise HTTPException(400, 'invalid tags')
            meta['tags'] = [t.strip()[:24] for t in tags if t.strip()][:8]
        if 'prompt_text' in body:
            if not isinstance(body['prompt_text'], str):
                raise HTTPException(400, 'invalid prompt_text')
            meta['prompt_text'] = body['prompt_text'].strip()[:2000]
        if 'bindings' in body:
            meta['bindings'] = _sanitize_bindings(body['bindings'])
        jsonio.write_json_atomic(meta_path, meta, indent=2)
        for k in ('name', 'tags', 'prompt_text'):
            if k in meta:
                result[k] = meta[k]
        if 'bindings' in meta:
            result['bindings'] = meta['bindings']
        result['has_prompt_text'] = bool((meta.get('prompt_text') or '').strip())
    return result


@app.delete('/api/voices/{vid}')
async def delete_voice(vid: str, purge: bool = False):
    """Remove a voice from the library.

    Cloned voices are the user's own data, so they are deleted outright.
    Presets ship with the installer: the default (`purge=false`) just hides
    them (files stay, restorable from 声音广场). `purge=true` really deletes
    the preset directory from disk — the user asked for that to be possible;
    a later reinstall brings the shipped files back either way.
    """
    v = find_voice(vid)
    favs = load_favorites()
    favs.pop(vid, None)
    save_favorites(favs)
    if v['source'] == 'user' or purge:
        shutil.rmtree(v['dir'], ignore_errors=True)
        # a purged preset must not stay on the hidden list, or a reinstall
        # would restore the files while the registry still filters them out
        if vid in load_hidden():
            save_hidden([i for i in load_hidden() if i != vid])
        return {'deleted': vid, 'hidden': False, 'purged': v['source'] != 'user'}
    hidden = load_hidden()
    if vid not in hidden:
        hidden.append(vid)
    save_hidden(hidden)
    return {'deleted': vid, 'hidden': True}


if __name__ == '__main__':
    # Load the saved switch before deciding the bind host. The FastAPI startup
    # event fires only after the socket is already open — too late to pick
    # 0.0.0.0 vs 127.0.0.1 — so this must happen here, with every name in the
    # module already defined (settings_path included).
    load_service_cfg()

    # uvicorn logs the raw request line, so a ?token= key would land in stdout
    # logs (and the app's rotated log files) in clear text.
    class _RedactAccessQuery(logging.Filter):
        def filter(self, record):
            args = record.args
            if isinstance(args, tuple) and len(args) >= 3 and isinstance(args[2], str):
                sanitized = list(args)
                sanitized[2] = auth_guard.redact_query_string(sanitized[2])
                record.args = tuple(sanitized)
            return True

    logging.getLogger('uvicorn.access').addFilter(_RedactAccessQuery())

    host = '0.0.0.0' if service_cfg.get('tts_enabled') else '127.0.0.1'
    uvicorn.run(app, host=host, port=PORT, log_level='info')
