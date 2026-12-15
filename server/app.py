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
import json
import os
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
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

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
import vc_segment  # noqa: E402  # silence-aware long-source splitter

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
        'E:/CosyVoice3/CosyVoice/pretrained_models',
        os.path.join(os.environ.get('LOCALAPPDATA', ''), 'CosyVoiceStudio', 'models'),
    ]
    for name in MODEL_DIR_NAMES:
        for root in roots:
            cand = os.path.join(root, name) if root else ''
            if cand and os.path.isfile(os.path.join(cand, 'cosyvoice3.yaml')):
                return cand
    raise RuntimeError(
        '未找到 CosyVoice3 模型目录（需包含 cosyvoice3.yaml）。'
        '可选位置：安装目录 resources/backend/pretrained_models/、'
        'E:/CosyVoice3/CosyVoice/pretrained_models/、'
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
VOICE_DIR = os.environ.get('COSYVOICE_VOICE_DIR', 'E:/CosyVoice3/studio/resources/voices')
USER_DIR = os.environ.get('COSYVOICE_USER_DIR', 'E:/CosyVoice3/studio/data')
PORT = int(os.environ.get('COSYVOICE_PORT', '51701'))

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


model: AutoModel = None
# The facade owns the model reference; `model` stays as a shorthand because the
# rest of this file (and the ws loop) reads model.sample_rate and friends.
engine = eng.Engine('torch')
infer_lock = asyncio.Lock()  # the model is single-tenant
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
    },
}


def load_service_cfg() -> None:
    try:
        with open(settings_path(), encoding='utf-8') as f:
            s = json.load(f)
        # migrate pre-0.3.45 configs: the old `listen` switch folded into
        # tts_enabled (open to LAN meant listen=lan AND tts_enabled on)
        if 'listen' in s:
            service_cfg['tts_enabled'] = bool(s.get('tts_enabled', False)) and s['listen'] == 'lan'
        else:
            service_cfg['tts_enabled'] = bool(s.get('tts_enabled', False))
        service_cfg['api_key'] = s.get('api_key', '')
        service_cfg['auth_enabled'] = bool(s.get('auth_enabled', False))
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
    except Exception:  # noqa: BLE001
        pass


def save_service_cfg() -> None:
    existing = {}
    try:
        with open(settings_path(), encoding='utf-8') as f:
            existing = json.load(f)
    except Exception:  # noqa: BLE001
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
    with open(settings_path(), 'w', encoding='utf-8') as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)


# synthesis log (external + local requests), newest first, in-memory
synth_log = []
SYNTH_LOG_MAX = 200


def is_local_ip(ip: str) -> bool:
    """Requests coming from this machine (the Studio app itself, local tools)."""
    return ip in ('127.0.0.1', '::1', 'localhost')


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


OPEN_PATHS = ('/api/health', '/api/service')


@app.middleware('http')
async def auth_middleware(request, call_next):
    if service_cfg['auth_enabled'] and service_cfg['api_key']:
        client = getattr(request.client, 'host', '') if request.client else ''
        loopback = client in ('127.0.0.1', '::1')
        path = request.url.path
        if path.startswith('/api') and not loopback \
                and not any(path.startswith(p) for p in OPEN_PATHS):
            auth = request.headers.get('authorization', '')
            token = request.query_params.get('token', '')
            key = service_cfg['api_key']
            if auth != 'Bearer {}'.format(key) and token != key:
                return JSONResponse({'detail': 'unauthorized: missing or invalid API key'}, status_code=401)
    return await call_next(request)


from fastapi.responses import JSONResponse  # noqa: E402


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
        service_cfg['api_key'] = str(body['api_key'] or '').strip()
    if 'auth_enabled' in body:
        service_cfg['auth_enabled'] = bool(body['auth_enabled'])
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
        for k in ('stream', 'speed', 'top_k', 'flow_steps', 'max_ratio', 'min_ratio', 'sent_min_len', 'text_frontend'):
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
    devs = [{'id': 'auto', 'label': '自动', 'available': True}]
    has_cuda = cuda_supported()
    for g in list_gpus():
        devs.append({
            'id': 'cuda:{}'.format(g['index']),
            'label': 'CUDA · {} GB'.format(g['vram_gb']),
            'name': g['name'],
            'available': has_cuda,
        })
    devs.append({'id': 'cuda:0', 'label': 'CUDA', 'available': has_cuda, 'hidden': True})
    devs.append({'id': 'cpu', 'label': 'CPU', 'available': True})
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
    if pref == 'cuda':
        pref = 'cuda:0'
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
# Measured on an RTX 4070: fp16 autocast is 7% *slower* than fp32 here, because a
# 0.5B model is launch-bound rather than math-bound. Kept as an opt-in for cards
# where the trade-off may differ, but off by default.
torch_fp16 = False
# False until the user actually picks an engine; lets startup choose a sane
# default instead of freezing on whatever the last build happened to prefer.
engine_explicit = False


def load_settings() -> None:
    global keep_mode, device_pref, auto_load, torch_fp16, engine_explicit
    try:
        with open(settings_path(), encoding='utf-8') as f:
            s = json.load(f)
        if s.get('keep_mode') in ('always', 'idle', 'on_use'):
            keep_mode = s['keep_mode']
        if s.get('device') in ('auto', 'cuda', 'cpu'):
            device_pref = s['device']
        if s.get('engine') in eng.ENGINE_KINDS:
            engine.kind = s['engine']
            engine_explicit = True
        torch_fp16 = bool(s.get('torch_fp16', False))
        auto_load = bool(s.get('auto_load', True))
    except Exception:  # noqa: BLE001
        pass


def save_settings() -> None:
    existing = {}
    try:
        with open(settings_path(), encoding='utf-8') as f:
            existing = json.load(f)
    except Exception:  # noqa: BLE001
        existing = {}
    existing['keep_mode'] = keep_mode
    existing['device'] = device_pref
    existing['engine'] = engine.kind
    existing['torch_fp16'] = torch_fp16
    existing['auto_load'] = auto_load
    with open(settings_path(), 'w', encoding='utf-8') as f:
        json.dump(existing, f)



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
    with open(model_state_path(), 'w', encoding='utf-8') as f:
        json.dump({'model_id': mid}, f)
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
    try:
        with open(favorites_path(), encoding='utf-8') as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


def save_favorites(favs: dict) -> None:
    with open(favorites_path(), 'w', encoding='utf-8') as f:
        json.dump(favs, f, ensure_ascii=False, indent=2)


def hidden_path() -> str:
    os.makedirs(USER_DIR, exist_ok=True)
    return os.path.join(USER_DIR, 'hidden_voices.json')


def load_hidden() -> list:
    """Preset ids the user removed from the library.

    Presets ship inside the install directory, so "delete" means hide: the
    files stay put and the id can be restored later, which also keeps a
    clipboard of the shipped assets intact for upgrades.
    """
    try:
        with open(hidden_path(), encoding='utf-8') as f:
            data = json.load(f)
    except Exception:  # noqa: BLE001
        return []
    if not isinstance(data, list):
        return []
    return [x for x in data if isinstance(x, str) and x]


def save_hidden(ids) -> None:
    with open(hidden_path(), 'w', encoding='utf-8') as f:
        json.dump(sorted({x for x in ids if isinstance(x, str) and x}), f, ensure_ascii=False, indent=2)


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
            try:
                with open(meta_path, encoding='utf-8') as f:
                    meta = json.load(f)
            except (OSError, json.JSONDecodeError):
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


def build_model() -> None:
    """Construct modules and load weights (blocking, call under infer_lock)."""
    global model, current_model_id, resident
    if model is not None:
        return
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
    t0 = time.time()
    # load_torch moves the modules to the resolved device before we touch weights
    engine.load_torch(MODEL_DIR, device_pref, resolve_device, fp16=torch_fp16)
    model = engine.model
    rl = os.path.join(MODEL_DIR, 'llm.rl.pt')
    if os.path.isfile(rl):
        model.model.llm.load_state_dict(
            torch.load(rl, map_location=model.model.device, weights_only=True), strict=True)
        model.model.llm.to(model.model.device).eval()
    current_model_id = 'llm.rl.pt'
    resident = model.model.device.type
    install_param_hooks()
    print('model ready in {:.0f}s (rl={})'.format(time.time() - t0, os.path.isfile(rl)), flush=True)
    # restore last selected model if it differs from the default RL weights
    try:
        with open(model_state_path(), encoding='utf-8') as f:
            saved = json.load(f).get('model_id')
        if saved and saved != current_model_id and os.path.isfile(os.path.join(MODEL_DIR, saved)):
            apply_model(saved)
            print('restored model:', saved, flush=True)
    except Exception as e:  # noqa: BLE001
        print('model restore skipped:', e, flush=True)
    # load_torch already honoured device_pref, so no second move is needed here.


build_lock = threading.Lock()


def _drop_model() -> None:
    """Release the loaded weights so the next build starts from a clean slate."""
    global model, resident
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
    if kind not in eng.ENGINE_KINDS:
        raise HTTPException(400, 'unknown engine: {}'.format(kind))
    if kind == engine.kind and model is not None:
        return kind
    _drop_model()
    engine.kind = kind
    save_settings()
    build_model()
    return kind


def reload_engine() -> str:
    """Rebuild on the same engine (used when a load-time flag changes)."""
    _drop_model()
    build_model()
    return engine.kind


def get_model():
    """Lazy model singleton; blocks until constructed+loaded on first call.
    Uses a thread lock (callers already hold infer_lock on the event loop)."""
    if model is None:
        with build_lock:
            if model is None:
                build_model()
    return model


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
    if not cuda_supported() and (device_pref == 'cuda' or device_pref.startswith('cuda:')):
        device_pref = 'cpu'
    elif device_pref == 'cuda':
        device_pref = 'cuda:0'
    # Only an IR-only install needs OpenVINO as the default: the .pt path stays
    # on torch, which measured the same speed on CPU and never emitted the
    # stretched take the OV graphs occasionally produce. An explicit choice in
    # settings.json always wins.
    if (not engine_explicit and not cuda_supported()
            and not MODEL_DIR and eng.ov_model_dir('')):
        engine.kind = 'ov-cpu'
        print('default engine: ov-cpu (no CUDA, no .pt weights, IR drop found)', flush=True)
    if LAZY:
        print('lazy mode: model will load on first use / explicit request', flush=True)
    else:
        # fire and forget: uvicorn binds and /api/health answers right away
        asyncio.get_running_loop().create_task(warm_model())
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


@app.get('/api/synth-log')
def get_synth_log():
    return list(synth_log)


@app.get('/api/health')
def health():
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
        'sample_rate': model.sample_rate if model else None,
        'resident': resident,
        'keep_mode': keep_mode,
        **engine.describe(),
    }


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
        'model_loaded': model is not None,
        # engine selection: what is running, and what this box can actually run
        'engine': engine.kind,
        'engines': eng.engine_options(MODEL_DIR),
        'ov_devices': eng.ov_devices(),
        'ov_model_dir': eng.ov_model_dir(MODEL_DIR),
        'torch_fp16': torch_fp16,
        **engine.describe(),
    }


@app.post('/api/settings')
async def set_settings(body: dict):
    global keep_mode, auto_load
    if 'auto_load' in body:
        auto_load = bool(body['auto_load'])
        save_settings()
    mode = body.get('keep_mode')
    device = body.get('device')
    wanted_engine = body.get('engine')
    async with infer_lock:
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
                if engine.kind == 'torch':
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
            **engine.describe()}


@app.get('/api/models')
def models():
    if engine.is_ov:
        return {'current': current_model_id, 'models': [], 'fixed': True}
    return {'current': current_model_id, 'models': list_llm_files()}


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


@app.get('/api/voices')
def voices():
    return [{'id': v['id'], 'name': v['name'], 'tags': v.get('tags', []), 'cat': v.get('cat', 'user'),
             'hue': v.get('hue', 24), 'art': v.get('art', 'bars'), 'duration': v.get('duration', 0),
             'plays': v.get('plays', ''), 'favorite': bool(v.get('favorite')), 'source': v['source'],
             'origin': v.get('origin')}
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


def build_gen(text: str, v: dict, p: dict):
    """Yield ``(kind, index, total, sentence, speech)`` items for one request.

    ``kind == 'speech'`` carries a synthesized sentence; ``kind == 'gap'`` is
    the short silence inserted before the next sentence (never after the last).
    p: speed, seed, instruct, text_frontend, sent_min_len
    Model-internal stream mode deadlocks on Windows (CUDA streams across
    threads); sentence splitting gives the same streaming UX on a proven path.
    """
    if len(text) > MAX_TEXT_LEN:
        raise HTTPException(400, 'text too long (max {} chars)'.format(MAX_TEXT_LEN))
    prompt_wav = os.path.join(v['dir'], 'prompt.wav')
    # The engine stores the flow step count on the object itself, so a plain
    # dict write would not reach it — push the request params through the facade.
    engine.set_params(**current_params)
    if engine.supports_seed:
        torch.manual_seed(p.get('seed', 0))
    prompt_text = '{}{}{}'.format(SYS_PROMPT, EOP, v.get('prompt_text', ''))
    text_frontend = bool(p.get('text_frontend', True))
    instruct = '{} {}{}'.format(SYS_PROMPT, p['instruct'], EOP) if p.get('instruct') else ''
    sentences = split_sentences(text, p.get('sent_min_len', 18))
    total = len(sentences)
    sample_rate = model.sample_rate
    for index, sent in enumerate(sentences):
        parts = [part for part in engine.synth(
            sent, prompt_text, prompt_wav, instruct=instruct,
            speed=p.get('speed', 1.0), text_frontend=text_frontend,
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
                _sentence_pause_sec(sent, index, p.get('seed', 0)) * sample_rate)))
            yield ('gap', index, total, sent, speech.new_zeros((speech.shape[0], gap_samples)))


def to_pcm16(t: torch.Tensor) -> bytes:
    x = t.detach().cpu().numpy().flatten().clip(-1, 1)
    return (x * 32767).astype(np.int16).tobytes()


def _parse_params(req: dict) -> dict:
    gd = service_cfg['gen_defaults']
    try:
        return {
            'speed': float(req.get('speed', gd['speed'])),
            'seed': int(req.get('seed', 0)),
            'instruct': str(req.get('instruct', '') or ''),
            'text_frontend': bool(req.get('text_frontend', gd['text_frontend'])),
            'sent_min_len': int(req.get('sent_min_len', gd['sent_min_len'])),
            'stream': bool(req.get('stream', gd['stream'])),
            'top_k': max(1, min(100, int(req.get('top_k', gd['top_k'])))),
            'flow_steps': max(2, min(40, int(req.get('flow_steps', gd['flow_steps'])))),
            'max_ratio': max(2, min(60, int(req.get('max_ratio', gd['max_ratio'])))),
            'min_ratio': max(1, min(20, int(req.get('min_ratio', gd['min_ratio'])))),
        }
    except (TypeError, ValueError):
        raise HTTPException(400, 'invalid generation params')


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
                   text_frontend: bool = None, sent_min_len: int = None, top_k: int = None,
                   flow_steps: int = None, max_ratio: int = None, min_ratio: int = None,
                   request: Request = None):
    # The switch is the *external* endpoint switch: the desktop app talks to this
    # same server over loopback and must keep working when the port is closed to
    # other machines.
    ip = request.client.host if request and request.client else '?'
    if not service_cfg['tts_enabled'] and not is_local_ip(ip):
        raise HTTPException(409, '对外合成接口已停用')
    wanted = voice_id or service_cfg['default_voice_id']
    try:
        v = find_voice(wanted) if wanted else resolve_voice('')
    except HTTPException:
        if voice_id:
            raise  # the caller named this voice; a 404 is the honest answer
        v = resolve_voice('')  # the stored default points at a removed preset
    entry = log_synth_start(ip, v['name'], text)
    p = _parse_params({k: val for k, val in {
        'speed': speed, 'instruct': instruct, 'text_frontend': text_frontend,
        'sent_min_len': sent_min_len, 'top_k': top_k, 'flow_steps': flow_steps,
        'max_ratio': max_ratio, 'min_ratio': min_ratio, 'seed': seed}.items() if val is not None})
    chunks = []

    def run():
        global last_used
        last_used = time.time()
        get_model()
        ensure_resident()
        for _kind, _index, _total, _sent, speech in build_gen(text, v, p):
            chunks.append(speech)
        last_used = time.time()

    try:
        async with infer_lock:
            await asyncio.get_running_loop().run_in_executor(None, run)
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


@app.websocket('/api/ws')
async def ws_stream(ws: WebSocket):
    ws_ip = ws.client.host if ws.client else '?'
    # http middleware does not cover websocket handshakes: enforce key here
    if service_cfg['auth_enabled'] and service_cfg['api_key']:
        auth = ws.headers.get('authorization', '')
        token = ws.query_params.get('token', '')
        key = service_cfg['api_key']
        if auth != 'Bearer {}'.format(key) and token != key:
            await ws.close(code=4401)
            return
    await ws.accept()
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
            try:
                v = find_voice(vid) if vid else resolve_voice('')
            except HTTPException:
                if asked:
                    await ws.send_json({'type': 'error', 'message': 'voice not found'})
                    continue
                v = resolve_voice('')  # stale default: speak with whatever is left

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
                    entry = log_synth_start(ws_ip, v['name'], text)
                    # per-request model params under the infer lock
                    current_params['top_k'] = p['top_k']
                    current_params['flow_steps'] = p['flow_steps']
                    current_params['max_ratio'] = p['max_ratio']
                    current_params['min_ratio'] = p['min_ratio']
                    total = 0
                    sr = model.sample_rate
                    t_start = time.time()
                    first_ms = None
                    pending = []
                    # The model generates one sentence at a time (per-sentence
                    # streaming, see build_gen), so a sentence is the smallest
                    # unit of work that actually exists. Tell the client how
                    # many there are up front, then report each finished one:
                    # that is a real fraction of the job, not an estimate.
                    total_sents = max(1, len(split_sentences(text, p['sent_min_len'])))
                    loop.call_soon_threadsafe(queue.put_nowait, {
                        'type': 'start', 'sample_rate': sr, 'sentences': total_sents,
                    })
                    for kind, index, total_n, _sent, speech in build_gen(text, v, p):
                        pcm = to_pcm16(speech)
                        total += speech.shape[1]
                        if kind == 'speech' and first_ms is None:
                            first_ms = round((time.time() - t_start) * 1000)
                        if p['stream']:
                            loop.call_soon_threadsafe(queue.put_nowait, pcm)
                        else:
                            pending.append(pcm)
                        if kind == 'gap':
                            loop.call_soon_threadsafe(queue.put_nowait, {
                                'type': 'progress', 'done': index + 1, 'total': total_n,
                            })
                    if not p['stream']:
                        for chunk in pending:
                            loop.call_soon_threadsafe(queue.put_nowait, chunk)
                    total_ms = round((time.time() - t_start) * 1000)
                    duration = round(total / sr, 2)
                    loop.call_soon_threadsafe(queue.put_nowait, {
                        'type': 'done', 'duration': duration,
                        'first_ms': first_ms if first_ms is not None else total_ms,
                        'total_ms': total_ms,
                        'rtf': round(total_ms / 1000 / duration, 3) if duration > 0 else None,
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
    if sr != model.sample_rate:
        speech = torchaudio.functional.resample(speech, sr, model.sample_rate)
    buf = io.BytesIO()
    sf.write(buf, speech.squeeze(0).numpy(), model.sample_rate, format='WAV', subtype='PCM_16')
    return Response(content=buf.getvalue(), media_type='audio/wav')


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
                tags: str = Form(''), origin: str = Form('')):
    if not prompt_text.strip():
        raise HTTPException(400, 'prompt_text is required')
    # provenance written by a .cvvoice import; validated before any file lands
    origin_meta = None
    if origin.strip():
        if len(origin.encode('utf-8')) > 1024:
            raise HTTPException(400, 'origin too large')
        try:
            parsed = json.loads(origin)
        except ValueError:
            raise HTTPException(400, 'origin must be JSON')
        if not isinstance(parsed, dict):
            raise HTTPException(400, 'origin must be a JSON object')
        allowed = ('schema', 'imported_at', 'audio_sha256', 'author')
        origin_meta = {k: parsed[k] for k in allowed
                       if isinstance(parsed.get(k), (str, int, float)) and not isinstance(parsed.get(k), bool)}
        for k in ('schema', 'audio_sha256', 'author'):
            if k in origin_meta and len(str(origin_meta[k])) > 128:
                raise HTTPException(400, 'origin field too long')
        if not origin_meta:
            raise HTTPException(400, 'origin has no known fields')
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
        raise
    except Exception:
        os.remove(tmp)
        raise HTTPException(400, 'cannot decode audio file')
    if speech.shape[0] > 1:
        speech = speech.mean(dim=0, keepdim=True)
    if sr != model.sample_rate:
        speech = torchaudio.functional.resample(speech, sr, model.sample_rate)
    seconds = speech.shape[1] / model.sample_rate
    if seconds < 2:
        os.remove(tmp)
        raise HTTPException(400, 'audio too short: please provide 3-30 seconds of clean speech')
    if seconds > 30:
        speech = speech[:, :int(30 * model.sample_rate)]
    print('[clone] decoded {}s via {} (sr={})'.format(round(seconds, 2), decoder, sr), flush=True)
    torchaudio.save(os.path.join(vdir, 'prompt.wav'), speech, model.sample_rate)
    torchaudio.save(os.path.join(vdir, 'sample.wav'), speech, model.sample_rate)
    os.remove(tmp)
    meta = {
        'id': vid, 'name': name.strip() or '我的音色',
        'tags': [t for t in tags.replace(',', ' ').split() if t][:4] or ['克隆'],
        'hue': int(time.time()) % 360, 'art': 'rings', 'cat': 'user',
        'prompt_text': prompt_text.strip(),
        'duration': round(speech.shape[1] / model.sample_rate, 2),
        'plays': '', 'favorite': False, 'created_at': int(time.time()),
    }
    if origin_meta:
        meta['origin'] = origin_meta
    with open(os.path.join(vdir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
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
    # rename / retag only for user-cloned voices
    if 'name' in body or 'tags' in body:
        if v['source'] != 'user':
            raise HTTPException(400, 'preset voices cannot be renamed')
        meta_path = os.path.join(v['dir'], 'meta.json')
        with open(meta_path, encoding='utf-8') as f:
            meta = json.load(f)
        if 'name' in body:
            meta['name'] = body['name']
        if 'tags' in body:
            meta['tags'] = body['tags']
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        result.update({k: body[k] for k in ('name', 'tags') if k in body})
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
    host = '0.0.0.0' if service_cfg.get('tts_enabled') else '127.0.0.1'
    uvicorn.run(app, host=host, port=PORT, log_level='info')
