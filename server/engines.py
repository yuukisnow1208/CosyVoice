"""Local TTS engine registry and worker supervisor.

CosyVoice3 stays in-process; additional local engines (IndexTTS-2.5 and
GPT-SoVITS V5) each run in their own Python environment as an isolated worker
subprocess that speaks a tiny HTTP protocol:

  GET  /health   -> {ok, state: loading|ready|error, engine, sample_rate, error}
  POST /synth    -> raw PCM16 LE bytes, header X-Sample-Rate
  POST /shutdown -> graceful exit

Only one heavy local engine is allowed in VRAM at a time, so callers coordinate
with app.py's infer_lock and call stop_all/stop_others when switching.
"""
import atexit
import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

import jsonio
from synth_profiles import iter_pcm_frames

WORKER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'engine_workers')

_SERVER_DIR = os.path.dirname(os.path.abspath(__file__))


def _manifest_candidates():
    out = []
    explicit = os.environ.get('COSYVOICE_PROVIDERS_FILE')
    if explicit:
        out.append(explicit)
    out.append(os.path.join(_SERVER_DIR, 'providers.json'))
    out.append(os.path.join(_SERVER_DIR, '..', '..', 'studio', 'shared', 'providers.json'))
    return out


def _load_manifest() -> dict:
    for path in _manifest_candidates():
        data = jsonio.read_json(path, None)
        if isinstance(data, dict) and isinstance(data.get('local'), list):
            return data
    return {'schema': 1, 'local': [], 'cloud': []}


MANIFEST = _load_manifest()


def _to_spec(p: dict) -> dict:
    variants = p.get('variants') or []
    var_ids = [v.get('id') if isinstance(v, dict) else str(v) for v in variants]
    return {
        'id': p['id'],
        'name': p.get('name', p['id']),
        'short': p.get('short', p.get('name', p['id'])),
        'vendor': p.get('vendor', ''),
        'description': p.get('description', ''),
        'license': p.get('license', ''),
        'sample_rate': p.get('sample_rate', 24000),
        'builtin': bool(p.get('builtin')),
        'runtime': p.get('runtime', 'builtin' if p.get('builtin') else 'worker'),
        'adapter': p.get('adapter', 'cosyvoice' if p.get('builtin') else 'worker'),
        'worker': p.get('worker', ''),
        'languages': p.get('languages', []),
        'language_options': p.get('language_options', []),
        'variants': var_ids,
        'variant_options': variants,
        'default_variant': p.get('default_variant') or (var_ids[0] if var_ids else ''),
        'vocab_dir': p.get('vocab_dir') or p['id'],
        'model_layout': p.get('model_layout') or 'embedded',
        'requires_prompt_text': bool(p.get('requires_prompt_text')),
        'prompt_min_seconds': int(p.get('prompt_min_seconds') or 0),
        'prompt_max_seconds': int(p.get('prompt_max_seconds') or (30 if p.get('builtin') else 15)),
        'prompt_auto_trim': bool(p.get('prompt_auto_trim')),
        'capabilities': p.get('capabilities', {}),
        'experimental': p.get('experimental', []),
        'dialects': p.get('dialects', []),
        'verification': p.get('verification', {}),
        'param_schema': p.get('param_schema', []),
        'summary_fields': p.get('summary_fields', []),
        'requirements': p.get('requirements', {}),
        'worker_payload': p.get('worker_payload', {}),
        'assets': p.get('assets', {}),
        'python_label': p.get('python_label', ''),
    }


ENGINE_SPECS = [_to_spec(p) for p in MANIFEST.get('local', [])]
SPEC_BY_ID = {s['id']: s for s in ENGINE_SPECS}
EXTERNAL_IDS = [s['id'] for s in ENGINE_SPECS if not s.get('builtin')]
VARIANTS = {s['id']: list(s.get('variants') or []) for s in ENGINE_SPECS}
BUILTIN_IDS = [s['id'] for s in ENGINE_SPECS if s.get('builtin')]


class EngineUnavailable(RuntimeError):
    """Engine files/python are missing or its worker failed to start."""


def user_dir() -> str:
    return os.environ.get('COSYVOICE_USER_DIR') or os.path.normpath(
        os.path.join(_SERVER_DIR, '..', '..', 'studio', 'data'))


def engines_root() -> str:
    return os.environ.get('COSYVOICE_ENGINES_DIR') or os.path.join(user_dir(), 'engines')


def _overrides() -> dict:
    data = jsonio.read_json(os.path.join(user_dir(), 'engines.json'), {})
    return data if isinstance(data, dict) else {}


# --- static worker launch options ---------------------------------------------
# Options in this table are baked into the worker process at spawn time. They
# are persisted in data/engines.json and applied by restarting the worker.
WORKER_OPTION_SPECS = {
    'voxcpm': {
        'load_denoiser': {'type': 'bool', 'default': False},
    },
    'index25': {
        'inference_mode': {'type': 'enum', 'values': ('default', 'vllm'), 'default': 'default'},
    },
}
_worker_options: dict = {}
_worker_options_guard = threading.RLock()


def _coerce_option(key: str, spec: dict, value):
    kind = spec.get('type')
    if kind == 'bool':
        if isinstance(value, str):
            low = value.strip().lower()
            if low in ('1', 'true', 'yes', 'on'):
                return True
            if low in ('0', 'false', 'no', 'off'):
                return False
            raise ValueError('invalid boolean option {}={}'.format(key, value))
        return bool(value)
    if kind == 'enum':
        val = str(value if value is not None else '').strip().lower()
        if val not in (spec.get('values') or ()):
            raise ValueError('invalid option {}={} (allowed: {})'.format(
                key, value, ', '.join(spec.get('values') or ())))
        return val
    return value


def get_worker_options(eid: str) -> dict:
    """Effective static launch options for an engine (defaults + overrides)."""
    specs = WORKER_OPTION_SPECS.get(eid) or {}
    ov = _overrides().get(eid)
    ov = ov if isinstance(ov, dict) else {}
    with _worker_options_guard:
        mem = dict(_worker_options.get(eid) or {})
    out = {}
    for key, spec in specs.items():
        raw = mem[key] if key in mem else ov.get(key, spec.get('default'))
        try:
            out[key] = _coerce_option(key, spec, raw)
        except ValueError:
            out[key] = spec.get('default')
    return out


def set_worker_option(eid: str, key: str, value, persist: bool = True):
    """Validate and persist one static launch option; effective after restart."""
    if eid not in SPEC_BY_ID or SPEC_BY_ID[eid].get('builtin'):
        raise ValueError('not an external engine: {}'.format(eid))
    specs = WORKER_OPTION_SPECS.get(eid) or {}
    if key not in specs:
        raise ValueError('{} does not support option {}'.format(eid, key))
    val = _coerce_option(key, specs[key], value)
    if persist:
        data = _overrides()
        entry = data.get(eid)
        entry = dict(entry) if isinstance(entry, dict) else {}
        entry[key] = val
        data[eid] = entry
        jsonio.write_json_atomic(os.path.join(user_dir(), 'engines.json'), data, indent=2)
    with _worker_options_guard:
        _worker_options.setdefault(eid, {})[key] = val
    return val


def restart_worker(eid: str, load_timeout: float = None) -> dict:
    """Stop and re-spawn a worker so changed launch options take effect."""
    if eid not in SPEC_BY_ID or SPEC_BY_ID[eid].get('builtin'):
        raise ValueError('not an external engine: {}'.format(eid))
    w = _worker(eid)
    with w['lock']:
        was_running = _alive(w)
        t0 = time.time()
        _terminate(w)
        if was_running:
            _spawn(eid, resolve_config(eid),
                   load_timeout if load_timeout is not None else _default_load_timeout())
    return {'restarted': was_running, 'restart_secs': round(time.time() - t0, 2)}


def _default_load_timeout() -> float:
    try:
        return float(os.environ.get('COSYVOICE_ENGINE_LOAD_TIMEOUT', '600'))
    except ValueError:
        return 600.0


def _env_path(eid: str, key: str) -> str:
    return os.environ.get('COSYVOICE_{}_{}'.format(eid.upper(), key.upper()), '')


def _default_python(venv_dir: str) -> str:
    if os.name == 'nt':
        standalone = os.path.join(venv_dir, 'python', 'python.exe')
        if os.path.isfile(standalone):
            return standalone
        return os.path.join(venv_dir, 'Scripts', 'python.exe')
    standalone = os.path.join(venv_dir, 'python', 'bin', 'python')
    if os.path.isfile(standalone):
        return standalone
    return os.path.join(venv_dir, 'bin', 'python')


def _prebuilt_env_dir(base: str, kind: str = '') -> str:
    if kind in ('gpu', 'cpu'):
        return os.path.join(base, 'env-' + kind)
    return os.path.join(base, 'env')


ENGINE_ENV_VERSION = 1


def _read_env_meta(env_dir: str):
    try:
        with open(os.path.join(env_dir, 'env-meta.json'), encoding='utf-8') as f:
            meta = json.load(f)
        return meta if isinstance(meta, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _env_meta_ok(eid: str, meta, kind: str) -> bool:
    return bool(
        isinstance(meta, dict)
        and meta.get('engine') == eid
        and meta.get('kind') == kind
        and int(meta.get('env_version') or 0) >= ENGINE_ENV_VERSION
        and (not meta.get('platform') or meta.get('platform') == 'win-x64')
    )


def _env_kind_dir_status(eid: str, base: str, kind: str):
    canonical = _prebuilt_env_dir(base, kind)
    if os.path.isfile(_default_python(canonical)):
        meta = _read_env_meta(canonical)
        return canonical, True, _env_meta_ok(eid, meta, kind)
    legacy = _prebuilt_env_dir(base)
    if os.path.isfile(_default_python(legacy)):
        meta = _read_env_meta(legacy)
        if isinstance(meta, dict) and meta.get('kind') == kind:
            return legacy, True, _env_meta_ok(eid, meta, kind)
    return canonical, False, False


def _pick_prebuilt_env(eid: str, base: str, preferred: str = '') -> str:
    gpu = _env_kind_dir_status(eid, base, 'gpu')
    cpu = _env_kind_dir_status(eid, base, 'cpu')
    by_kind = {'gpu': gpu, 'cpu': cpu}
    legacy_meta = _read_env_meta(_prebuilt_env_dir(base))
    legacy_kind = legacy_meta.get('kind') if isinstance(legacy_meta, dict) else ''
    pref = preferred if preferred in ('gpu', 'cpu') else ''
    order = []
    if pref:
        order.append(pref)
    if not pref and legacy_kind in ('gpu', 'cpu') and legacy_kind not in order:
        order.append(legacy_kind)
    for k in ('gpu', 'cpu'):
        if k not in order:
            order.append(k)
    for k in order:
        path, exists, ready = by_kind[k]
        if exists and ready:
            return path
    for k in order:
        path, exists, _ = by_kind[k]
        if exists:
            return path
    return ''


def _managed_env_dir(base: str, venv: str) -> str:
    for cand in (_prebuilt_env_dir(base), _prebuilt_env_dir(base, 'gpu'), _prebuilt_env_dir(base, 'cpu')):
        if os.path.abspath(venv) == os.path.abspath(cand):
            return cand
    return ''


def _python_ready(eid: str, cfg: dict) -> bool:
    py = cfg['python']
    if not os.path.isfile(py):
        return False
    env_dir = _managed_env_dir(cfg['base'], cfg['venv'])
    if not env_dir:
        return True
    meta = _read_env_meta(env_dir)
    kind = meta.get('kind') if isinstance(meta, dict) else ''
    if kind not in ('gpu', 'cpu'):
        return False
    return _env_meta_ok(eid, meta, kind)


def resolve_config(eid: str) -> dict:
    if eid not in SPEC_BY_ID:
        raise KeyError(eid)
    spec = SPEC_BY_ID[eid]
    ov = _overrides().get(eid)
    ov = ov if isinstance(ov, dict) else {}
    base = os.path.join(engines_root(), spec.get('vocab_dir') or eid)
    src = ov.get('src') or _env_path(eid, 'src') or os.path.join(base, 'src')
    if spec.get('model_layout') == 'separate':
        models = ov.get('models') or _env_path(eid, 'models') or os.path.join(base, 'models')
    else:
        models = ov.get('models') or _env_path(eid, 'models') or src
    if ov.get('venv'):
        venv = ov['venv']
    else:
        picked = _pick_prebuilt_env(eid, base, str(ov.get('env_kind') or ''))
        venv = picked or os.path.join(base, 'venv')
    python = ov.get('python') or _env_path(eid, 'python') or _default_python(venv)
    variant = str(ov.get('variant') or spec.get('default_variant') or '')
    if variant not in (spec.get('variants') or []):
        variant = spec.get('variants')[0] if spec.get('variants') else ''
    device = str(ov.get('device') or 'auto')
    cfg = {
        'id': eid, 'base': base, 'src': src, 'models': models,
        'venv': venv, 'python': python, 'variant': variant, 'device': device,
    }
    if eid == 'index25':
        cfg['qwen_emo'] = ov.get('qwen_emo', 'auto')
        cfg['inference_mode'] = get_worker_options(eid).get('inference_mode', 'default')
    elif eid == 'gsv5':
        cfg['gpt_weights'] = str(ov.get('gpt_weights') or '').strip()
        cfg['sovits_weights'] = str(ov.get('sovits_weights') or '').strip()
    elif eid == 'voxcpm':
        cfg['lora_weights'] = str(ov.get('lora_weights') or '').strip()
        cfg['load_denoiser'] = bool(get_worker_options(eid).get('load_denoiser', False))
    return cfg


def _requirements(eid: str) -> dict:
    spec = SPEC_BY_ID.get(eid) or {}
    req = spec.get('requirements')
    return req if isinstance(req, dict) else {}


def _src_required(eid: str) -> list:
    return list(_requirements(eid).get('source') or [])


def _models_required(eid: str, cfg: dict) -> list:
    req = _requirements(eid)
    out = list(req.get('models') or [])
    variant = cfg.get('variant') or (SPEC_BY_ID.get(eid, {}).get('default_variant') or '')
    by_variant = req.get('variant_models') or {}
    if isinstance(by_variant, dict):
        out += list(by_variant.get(variant) or [])
    return out


def _check(cfg: dict) -> dict:
    eid = cfg['id']
    missing = []
    for rel in _src_required(eid):
        if not os.path.exists(os.path.join(cfg['src'], rel)):
            missing.append('src/' + rel)
    for rel in _models_required(eid, cfg):
        if not os.path.isfile(os.path.join(cfg['models'], rel)):
            missing.append('models/' + rel)
    py_ok = _python_ready(eid, cfg)
    if not py_ok:
        missing.append('python')
    warnings = []
    for warn in (_requirements(eid).get('warnings') or []):
        files = warn.get('files') or []
        if files and not all(os.path.isfile(os.path.join(cfg['models'], f)) for f in files):
            warnings.append(warn.get('id') or 'warning')
    return {
        'installed': len(missing) == 0,
        'needs_env': not py_ok and all(
            os.path.exists(os.path.join(cfg['src'], r)) for r in _src_required(eid)
        ) and all(
            os.path.isfile(os.path.join(cfg['models'], r)) for r in _models_required(eid, cfg)
        ),
        'missing': missing,
        'warnings': warnings,
    }


# --- worker process supervision -------------------------------------------------

_workers: dict = {}
_workers_guard = threading.RLock()


def _worker(eid: str) -> dict:
    with _workers_guard:
        w = _workers.get(eid)
        if w is None:
            w = {
                'proc': None, 'port': 0, 'state': 'stopped', 'error': '',
                't0': 0.0, 'log': '', 'health': {}, 'lock': threading.RLock(),
                'probe': {}, 'fallbacks': [], 'last_fallbacks': [],
                'active_options': {},
            }
            _workers[eid] = w
        return w


def _worker_log_path(eid: str) -> str:
    return os.path.join(user_dir(), 'logs', '{}-worker.log'.format(eid))


def worker_log_path(eid: str) -> str:
    return _worker_log_path(eid)


def _remember_fallbacks(w: dict, reasons) -> None:
    items = [str(x).strip() for x in (reasons or []) if str(x or '').strip()]
    if not items:
        return
    hist = w.setdefault('fallbacks', [])
    for reason in items:
        if reason not in hist:
            hist.append(reason)
    del hist[:-50]


def _merge_health(w: dict, health: dict) -> None:
    if not isinstance(health, dict) or not health:
        return
    w['health'] = health
    if isinstance(health.get('probe'), dict):
        w['probe'] = dict(health.get('probe'))
    if isinstance(health.get('active_options'), dict):
        w['active_options'] = dict(health.get('active_options'))
    if isinstance(health.get('fallbacks'), list):
        _remember_fallbacks(w, health.get('fallbacks'))
    if isinstance(health.get('last_fallbacks'), list):
        w['last_fallbacks'] = [str(x) for x in health.get('last_fallbacks') if str(x).strip()]


def _header_fallbacks(headers) -> list:
    raw = ''
    try:
        raw = headers.get('X-Fallbacks') or ''
    except Exception:  # noqa: BLE001
        raw = ''
    if not raw:
        return []
    try:
        val = json.loads(raw)
    except Exception:  # noqa: BLE001
        return [str(raw)]
    if isinstance(val, list):
        return [str(x) for x in val if str(x or '').strip()]
    if isinstance(val, str) and val.strip():
        return [val]
    return []


def worker_last_fallbacks(eid: str) -> list:
    if eid not in SPEC_BY_ID or SPEC_BY_ID[eid].get('builtin'):
        return []
    w = _worker(eid)
    out = list(w.get('last_fallbacks') or [])
    if not out:
        h = worker_health(eid)
        if isinstance(h.get('last_fallbacks'), list):
            out = [str(x) for x in h.get('last_fallbacks') if str(x).strip()]
    return out


def worker_diag(eid: str) -> dict:
    """Health probe / fallbacks / active options for diagnostics."""
    if eid not in SPEC_BY_ID:
        raise KeyError(eid)
    spec = SPEC_BY_ID[eid]
    if spec.get('builtin'):
        return {
            'id': eid, 'name': spec['name'], 'builtin': True,
            'state': 'builtin', 'probe': {}, 'fallbacks': [],
            'active_options': {}, 'requested_options': {}, 'log': '',
        }
    w = _worker(eid)
    h = worker_health(eid)
    if h:
        _merge_health(w, h)
    if h:
        raw = h.get('state')
        state = 'loading' if raw == 'loading' else ('ready' if raw == 'ready' else 'error')
    else:
        state = 'ready' if _alive(w) else (w.get('state') or 'stopped')
    cfg = resolve_config(eid)
    fallbacks = list(h.get('fallbacks') if isinstance(h.get('fallbacks'), list) else [])
    merged = list(w.get('fallbacks') or [])
    for reason in fallbacks:
        if reason not in merged:
            merged.append(reason)
    return {
        'id': eid,
        'name': spec['name'],
        'builtin': False,
        'state': state,
        'probe': dict(h.get('probe') or w.get('probe') or {}),
        'fallbacks': merged,
        'last_fallbacks': list(w.get('last_fallbacks') or h.get('last_fallbacks') or []),
        'active_options': dict(h.get('active_options') or w.get('active_options') or {}),
        'requested_options': get_worker_options(eid),
        'vllm': dict(h.get('vllm') or {}),
        'load_denoiser': bool(cfg.get('load_denoiser')),
        'inference_mode': cfg.get('inference_mode') or 'default',
        'log': w.get('log') or _worker_log_path(eid),
    }


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def _http_json(url: str, payload=None, timeout: float = 2.0) -> dict:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode('utf-8')
        headers['Content-Type'] = 'application/json'
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method='POST' if data is not None else 'GET')
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def _health(port: int, timeout: float = 1.5) -> dict:
    try:
        return _http_json('http://127.0.0.1:{}/health'.format(port), timeout=timeout)
    except Exception:  # noqa: BLE001
        return {}


def _tail(path: str, limit: int = 1200) -> str:
    try:
        with open(path, 'rb') as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - limit))
            return f.read().decode('utf-8', errors='replace').strip()
    except Exception:  # noqa: BLE001
        return ''


def _alive(w: dict) -> bool:
    p = w.get('proc')
    return p is not None and p.poll() is None


def _wait_ready(w: dict, proc, timeout: float) -> dict:
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        if proc.poll() is not None:
            w['error'] = 'worker exited (code {})\n{}'.format(proc.returncode, _tail(w['log']))
            w['state'] = 'error'
            raise EngineUnavailable('引擎进程已退出：\n' + w['error'][-900:])
        h = _health(w['port'])
        if h:
            last = h
            _merge_health(w, h)
            state = h.get('state')
            if state == 'ready':
                w['state'] = 'ready'
                w['error'] = ''
                return h
            if state == 'error':
                w['error'] = str(h.get('error') or 'engine load failed')
                w['state'] = 'error'
                raise EngineUnavailable(w['error'])
            if state == 'loading':
                w['state'] = 'loading'
        time.sleep(0.4)
    msg = 'engine load timed out after {:.0f}s'.format(timeout)
    if last.get('error'):
        msg = str(last['error'])
    w['error'] = msg
    w['state'] = 'error'
    raise EngineUnavailable(msg)


def _spawn(eid: str, cfg: dict, load_timeout: float) -> dict:
    spec = SPEC_BY_ID[eid]
    worker_script = os.path.join(WORKER_DIR, spec['worker'])
    if not os.path.isfile(worker_script):
        raise EngineUnavailable('worker script missing: ' + worker_script)
    w = _worker(eid)
    if _alive(w):
        return w
    port = _free_port()
    args = [
        cfg['python'], worker_script,
        '--port', str(port),
        '--src', cfg['src'],
        '--models', cfg['models'],
        '--device', cfg.get('device') or 'auto',
    ]
    if cfg.get('variant'):
        args += ['--variant', cfg['variant']]
    if eid == 'index25':
        args += ['--qwen-emo', str(cfg.get('qwen_emo', 'auto'))]
        args += ['--inference-mode', str(cfg.get('inference_mode') or 'default')]
    elif eid == 'gsv5':
        if cfg.get('gpt_weights'):
            args += ['--gpt-weights', str(cfg['gpt_weights'])]
        if cfg.get('sovits_weights'):
            args += ['--sovits-weights', str(cfg['sovits_weights'])]
    elif eid == 'voxcpm':
        if cfg.get('lora_weights'):
            args += ['--lora-weights', str(cfg['lora_weights'])]
        if cfg.get('load_denoiser'):
            args += ['--load-denoiser']
    env = os.environ.copy()
    env.pop('PYTHONHOME', None)
    env.pop('PYTHONPATH', None)
    env['PYTHONNOUSERSITE'] = '1'
    env['PYTHONUTF8'] = '1'
    env['PYTHONIOENCODING'] = 'utf-8:replace'
    env.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
    env['COSYVOICE_ENGINE_ID'] = eid
    if eid == 'gsv5':
        bert = os.path.join(cfg['models'], 'GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large')
        if os.path.isdir(bert):
            env['bert_path'] = bert
        for cand in (os.path.join(cfg['src'], 'nltk_data'), os.path.join(cfg['venv'], 'nltk_data')):
            if os.path.isdir(cand):
                env['NLTK_DATA'] = cand
                break
    log_path = os.path.join(user_dir(), 'logs')
    os.makedirs(log_path, exist_ok=True)
    log_file = os.path.join(log_path, '{}-worker.log'.format(eid))
    w['log'] = log_file
    w['last_fallbacks'] = []
    creation = 0x08000000 if os.name == 'nt' else 0  # CREATE_NO_WINDOW
    log_fh = open(log_file, 'ab')
    try:
        log_fh.write('\n=== {} start {} ===\n'.format(time.strftime('%Y-%m-%d %H:%M:%S'),
                                                   ' '.join(args)).encode('utf-8', errors='replace'))
        log_fh.flush()
        cwd = cfg['src'] if os.path.isdir(cfg['src']) else None
        proc = subprocess.Popen(args, cwd=cwd, env=env, stdout=log_fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, creationflags=creation)
    finally:
        log_fh.close()
    w.update({'proc': proc, 'port': port, 'state': 'loading', 'error': '', 't0': time.time(), 'health': {}})
    try:
        health = _wait_ready(w, proc, load_timeout)
    except Exception:
        _terminate(w)
        raise
    w['health'] = health
    return w


def _terminate(w: dict) -> None:
    proc = w.get('proc')
    port = w.get('port') or 0
    if proc is not None and proc.poll() is None:
        if port:
            try:
                _http_json('http://127.0.0.1:{}/shutdown'.format(port), {}, timeout=1.5)
            except Exception:  # noqa: BLE001
                pass
        try:
            proc.wait(timeout=4)
        except Exception:  # noqa: BLE001
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:  # noqa: BLE001
                    pass
    w['proc'] = None
    w['port'] = 0
    if w.get('state') != 'error':
        w['state'] = 'stopped'
    w['health'] = {}


def stop_worker(eid: str) -> None:
    if eid not in SPEC_BY_ID or SPEC_BY_ID[eid].get('builtin'):
        return
    w = _worker(eid)
    with w['lock']:
        _terminate(w)


def stop_all() -> None:
    for eid in EXTERNAL_IDS:
        stop_worker(eid)


def stop_others(keep: str) -> None:
    for eid in EXTERNAL_IDS:
        if eid != keep:
            stop_worker(eid)


def ensure_worker(eid: str, load_timeout: float = None) -> dict:
    if eid not in SPEC_BY_ID or SPEC_BY_ID[eid].get('builtin'):
        raise EngineUnavailable('not an external engine: {}'.format(eid))
    cfg = resolve_config(eid)
    chk = _check(cfg)
    if not chk['installed']:
        if chk['needs_env']:
            raise EngineUnavailable('{} 的独立 Python 环境尚未安装'.format(SPEC_BY_ID[eid]['name']))
        raise EngineUnavailable('{} 文件不完整，缺少：{}'.format(
            SPEC_BY_ID[eid]['name'], '、'.join(chk['missing'][:6])))
    if load_timeout is None:
        load_timeout = _default_load_timeout()
    w = _worker(eid)
    with w['lock']:
        if _alive(w):
            h = _health(w['port'])
            state = h.get('state') if h else ''
            if state == 'ready':
                w['state'] = 'ready'
                _merge_health(w, h)
                return w
            if state == 'loading':
                w['state'] = 'loading'
                try:
                    _wait_ready(w, w['proc'], load_timeout)
                except Exception:
                    _terminate(w)
                    raise
                return w
            if state == 'error':
                w['error'] = str(h.get('error') or 'engine load failed')
                w['state'] = 'error'
                raise EngineUnavailable(w['error'])
        # stale process or dead
        if w.get('proc') is not None:
            _terminate(w)
        return _spawn(eid, cfg, load_timeout)


def wait_worker_ready(eid: str, timeout: float = 600.0) -> None:
    ensure_worker(eid, timeout)


def worker_health(eid: str, timeout: float = 1.5) -> dict:
    w = _worker(eid)
    if not _alive(w):
        return {}
    return _health(w['port'], timeout=timeout)


def synth_sentence(eid: str, payload: dict, timeout: float = 600.0):
    """POST one sentence to the worker; returns (float32 tensor[1,N], sample_rate)."""
    if eid not in SPEC_BY_ID:
        raise EngineUnavailable('unknown engine: {}'.format(eid))
    w = ensure_worker(eid)
    w['last_fallbacks'] = []
    url = 'http://127.0.0.1:{}/synth'.format(w['port'])
    body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            reasons = _header_fallbacks(resp.headers)
            if reasons:
                w['last_fallbacks'] = reasons
                _remember_fallbacks(w, reasons)
            raw = resp.read()
            sr = int(resp.headers.get('X-Sample-Rate') or w['health'].get('sample_rate') or
                     SPEC_BY_ID[eid]['sample_rate'])
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode('utf-8', errors='replace')
            msg = json.loads(detail).get('error') or json.loads(detail).get('message') or detail
        except Exception:  # noqa: BLE001
            msg = str(e)
        raise RuntimeError('{} 合成失败：{}'.format(SPEC_BY_ID[eid]['short'], msg))
    except Exception as e:  # noqa: BLE001
        raise RuntimeError('{} 合成失败：{}'.format(SPEC_BY_ID[eid]['short'], e))
    if len(raw) < 2:
        raise RuntimeError('{} 没有返回音频'.format(SPEC_BY_ID[eid]['short']))
    if len(raw) % 2:
        raw = raw[:-1]
    import numpy as np
    import torch
    pcm = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
    return torch.from_numpy(pcm.copy()).unsqueeze(0), sr


def synth_stream(eid: str, payload: dict, timeout: float = 600.0):
    """POST one full text to the worker asking for streamed PCM16 frames.

    Yields ``(float32 tensor[1, N], sample_rate)`` per worker frame as soon as
    it arrives. The worker sends a 4-byte big-endian length before each frame
    and a zero-length frame at the end.
    """
    if eid not in SPEC_BY_ID:
        raise EngineUnavailable('unknown engine: {}'.format(eid))
    w = ensure_worker(eid)
    w['last_fallbacks'] = []
    short = SPEC_BY_ID[eid]['short']
    url = 'http://127.0.0.1:{}/synth'.format(w['port'])
    body = json.dumps(dict(payload, stream=True), ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'}, method='POST')
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode('utf-8', errors='replace')
            msg = json.loads(detail).get('error') or json.loads(detail).get('message') or detail
        except Exception:  # noqa: BLE001
            msg = str(e)
        raise RuntimeError('{} 合成失败：{}'.format(short, msg))
    except Exception as e:  # noqa: BLE001
        raise RuntimeError('{} 合成失败：{}'.format(short, e))
    try:
        sr = int(resp.headers.get('X-Sample-Rate') or w['health'].get('sample_rate') or
                 SPEC_BY_ID[eid]['sample_rate'])
        reasons = _header_fallbacks(resp.headers)
        if reasons:
            w['last_fallbacks'] = reasons
            _remember_fallbacks(w, reasons)
        import numpy as np
        import torch
        try:
            for raw in iter_pcm_frames(resp.read):
                if len(raw) < 2:
                    continue
                if len(raw) % 2:
                    raw = raw[:-1]
                pcm = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
                yield torch.from_numpy(pcm.copy()).unsqueeze(0), sr
        except EOFError:
            raise RuntimeError('{} 合成失败：音频流中断'.format(short))
        except Exception as e:  # noqa: BLE001
            raise RuntimeError('{} 合成失败：{}'.format(short, e))
    finally:
        try:
            resp.close()
        except Exception:  # noqa: BLE001
            pass


def status(eid: str) -> dict:
    spec = SPEC_BY_ID.get(eid)
    if not spec:
        raise KeyError(eid)
    base = {
        'id': eid, 'name': spec['name'], 'short': spec['short'],
        'description': spec['description'], 'license': spec['license'],
        'sample_rate': spec['sample_rate'], 'languages': spec.get('languages', []),
        'variants': spec.get('variants', []), 'builtin': bool(spec.get('builtin')),
        'requires_prompt_text': bool(spec.get('requires_prompt_text')),
        'prompt_min_seconds': int(spec.get('prompt_min_seconds') or 0),
        'prompt_max_seconds': int(spec.get('prompt_max_seconds') or 15),
        'prompt_auto_trim': bool(spec.get('prompt_auto_trim')),
        'language_options': spec.get('language_options', []),
        'capabilities': spec.get('capabilities', {}),
    }
    if spec.get('builtin'):
        base.update({
            'installed': True, 'needs_env': False, 'missing': [], 'warnings': [],
            'state': 'builtin', 'error': '', 'paths': {},
        })
        return base
    cfg = resolve_config(eid)
    chk = _check(cfg)
    w = _worker(eid)
    live_state = 'stopped'
    live_error = ''
    health = {}
    if _alive(w):
        h = _health(w['port'])
        if h:
            _merge_health(w, h)
            health = h
            state = h.get('state')
            live_state = 'loading' if state == 'loading' else ('ready' if state == 'ready' else 'error')
            live_error = str(h.get('error') or '')
        else:
            live_state = w.get('state') or 'loading'
            live_error = w.get('error') or ''
    elif w.get('state') in ('error', 'stopped') and w.get('error'):
        live_state = 'error'
        live_error = w.get('error') or ''
    if not chk['installed']:
        state = 'needs_env' if chk['needs_env'] else 'missing'
    else:
        state = live_state
    fallbacks = list(w.get('fallbacks') or [])
    for reason in (health.get('fallbacks') if isinstance(health.get('fallbacks'), list) else []):
        if reason not in fallbacks:
            fallbacks.append(reason)
    base.update({
        'installed': chk['installed'], 'needs_env': chk['needs_env'],
        'missing': chk['missing'], 'warnings': chk['warnings'],
        'state': state, 'error': live_error,
        'variant': cfg.get('variant') or '',
        'device': cfg.get('device') or 'auto',
        'qwen_emo': health.get('qwen_emo'),
        'load_denoiser': bool(cfg.get('load_denoiser')),
        'inference_mode': cfg.get('inference_mode') or 'default',
        'vllm': dict(health.get('vllm') or {}),
        'options': get_worker_options(eid),
        'probe': dict(health.get('probe') or w.get('probe') or {}),
        'fallbacks': fallbacks,
        'last_fallbacks': list(w.get('last_fallbacks') or health.get('last_fallbacks') or []),
        'active_options': dict(health.get('active_options') or w.get('active_options') or {}),
        'weights': {
            'gpt': cfg.get('gpt_weights') or '',
            'sovits': cfg.get('sovits_weights') or '',
            'lora': cfg.get('lora_weights') or '',
        },
        'active_weights': {
            'gpt': health.get('gpt_weights') or '',
            'sovits': health.get('sovits_weights') or '',
            'lora': health.get('lora_weights') or '',
        },
        'paths': {
            'dir': cfg['base'], 'src': cfg['src'], 'models': cfg['models'],
            'python': cfg['python'], 'venv': cfg['venv'],
            'log': w.get('log') or _worker_log_path(eid),
        },
    })
    return base


def evaluate_vllm_compat(installed: bool, version: str = '', torch_version: str = '',
                         cuda_available: bool = False, import_error: str = '') -> dict:
    """Pure compatibility verdict for IndexTTS vLLM mode."""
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
    major = None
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


_VLLM_PROBE_SCRIPT = r'''
import importlib.util
import json

out = {
    "installed": False,
    "version": "",
    "torch_version": "",
    "cuda_available": False,
    "import_error": "",
}
try:
    import torch
    out["torch_version"] = str(getattr(torch, "__version__", "") or "")
    out["cuda_available"] = bool(torch.cuda.is_available())
except Exception as exc:
    out["import_error"] = "torch: %s" % exc
try:
    if importlib.util.find_spec("vllm") is not None:
        out["installed"] = True
        try:
            import vllm
            out["version"] = str(getattr(vllm, "__version__", "") or "")
        except Exception as exc:
            out["import_error"] = "vllm: %s" % exc
except Exception as exc:
    out["import_error"] = "vllm: %s" % exc
print("__VLLM_PROBE__" + json.dumps(out, ensure_ascii=False))
'''

_vllm_probe_cache: dict = {}
_vllm_probe_guard = threading.RLock()
VLLM_PROBE_TTL = 300.0


def probe_index25_vllm(python_path: str, timeout: float = 25.0) -> dict:
    """Run a tiny subprocess probe inside the index25 worker Python env."""
    py = str(python_path or '')
    if not py or not os.path.isfile(py):
        return evaluate_vllm_compat(False, import_error='index25 Python 环境不存在')
    now = time.time()
    with _vllm_probe_guard:
        cached = _vllm_probe_cache.get(py)
        if cached and now - cached[0] < VLLM_PROBE_TTL:
            return dict(cached[1])
    env = os.environ.copy()
    env.pop('PYTHONHOME', None)
    env.pop('PYTHONPATH', None)
    env['PYTHONNOUSERSITE'] = '1'
    env['PYTHONUTF8'] = '1'
    env['PYTHONIOENCODING'] = 'utf-8:replace'
    raw = {}
    error = ''
    try:
        proc = subprocess.run(
            [py, '-c', _VLLM_PROBE_SCRIPT],
            capture_output=True, text=True, timeout=timeout, env=env,
            creationflags=(0x08000000 if os.name == 'nt' else 0),
        )
        if proc.returncode != 0:
            error = (proc.stderr or proc.stdout or 'probe exit {}'.format(proc.returncode)).strip()[-300:]
        else:
            for line in (proc.stdout or '').splitlines():
                if line.startswith('__VLLM_PROBE__'):
                    raw = json.loads(line[len('__VLLM_PROBE__'):])
                    break
            if not raw:
                error = 'vLLM 探测无输出'
    except Exception as e:  # noqa: BLE001
        error = str(e)[:200]
    if error and not raw:
        info = evaluate_vllm_compat(False, import_error=error)
    else:
        info = evaluate_vllm_compat(
            raw.get('installed', False), raw.get('version', ''),
            raw.get('torch_version', ''), bool(raw.get('cuda_available')),
            raw.get('import_error', ''),
        )
    with _vllm_probe_guard:
        _vllm_probe_cache[py] = (now, dict(info))
    return info


def detect_index25_vllm(cfg: dict = None) -> dict:
    """Report whether IndexTTS vLLM mode is available (worker health or probe)."""
    if 'index25' not in SPEC_BY_ID:
        return evaluate_vllm_compat(False)
    w = _worker('index25')
    if _alive(w):
        h = _health(w['port'])
        if h:
            _merge_health(w, h)
        if isinstance(h.get('vllm'), dict) and h['vllm']:
            return dict(h['vllm'])
    if cfg is None:
        try:
            cfg = resolve_config('index25')
        except Exception as e:  # noqa: BLE001
            return evaluate_vllm_compat(False, import_error=str(e)[:120])
    return probe_index25_vllm(cfg.get('python') or '')


def all_status() -> list:
    out = []
    for spec in ENGINE_SPECS:
        try:
            out.append(status(spec['id']))
        except Exception as e:  # noqa: BLE001
            out.append({'id': spec['id'], 'name': spec['name'], 'state': 'error', 'error': str(e),
                        'installed': False, 'missing': [], 'capabilities': spec.get('capabilities', {})})
    return out


def status_by_id() -> dict:
    return {s['id']: s for s in all_status()}


def stop_all_atexit() -> None:
    stop_all()


atexit.register(stop_all_atexit)
