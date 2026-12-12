"""Inference engine facade: one interface over two execution paths.

    torch — the original PyTorch modules (CUDA or CPU)
    ov    — OpenVINO IR graphs (Intel iGPU / NPU / CPU)

The two paths exist because they want different hardware. OpenVINO on the iGPU
keeps the discrete GPU idle, which is what you want while a game is running;
torch + CUDA is the fastest path when the box has nothing else to do.

Everything the server needs to know about the active path goes through here, so
app.py never has to ask "which backend am I on" before touching the model.
"""
import os
import re
import time
from pathlib import Path

# User-facing engine ids. The label is what the settings page shows; the
# devices list is what the engine will actually try, in order.
ENGINE_KINDS = {
    'torch': {
        'label': 'PyTorch',
        'hint': '有独显时用显卡加速最快；打游戏时会和游戏抢显存',
        'devices': [],
    },
    'ov-igpu': {
        'label': 'OpenVINO · 核显',
        'hint': '核显推理，独显完全让给游戏；速度约为独显的 1/5',
        'devices': ['GPU'],
    },
    'ov-npu': {
        'label': 'OpenVINO · NPU + 核显',
        'hint': 'NPU 跑语言模型、核显跑声码器；速度约为独显的 1/4.5',
        'devices': ['NPU', 'GPU'],
    },
    'ov-cpu': {
        'label': 'OpenVINO · CPU',
        'hint': '不占显卡，比 PyTorch 跑 CPU 快 10–20%（内置兜底）',
        'devices': ['CPU'],
    },
}

NPU_OV_CONFIG = {
    'NPU_USE_NPUW': 'YES',
    'NPUW_LLM': 'YES',
    'NPUW_LLM_SHARED_HEAD': 'False',
    'NPUW_ONLINE_PIPELINE': 'NONE',
}


def is_ov(kind: str) -> bool:
    return kind.startswith('ov')


# ---------------------------------------------------------------- OV discovery

def ov_available() -> bool:
    try:
        import openvino  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def ov_devices() -> list:
    """OpenVINO devices as [{id, name}], e.g. GPU.0 / NPU / CPU."""
    if not ov_available():
        return []
    try:
        import openvino as ov
        core = ov.Core()
        out = []
        for d in core.available_devices:
            try:
                name = core.get_property(d, 'FULL_DEVICE_NAME')
            except Exception:  # noqa: BLE001
                name = d
            out.append({'id': d, 'name': name})
        return out
    except Exception:  # noqa: BLE001
        return []


def ov_model_dir(model_dir: str = '') -> str:
    """Locate the converted OpenVINO IR drop.

    It is a separate download from the .pt weights (2.7 GB, fp16 graphs) because
    a torch user should not have to pay for it and vice versa.
    """
    env = os.environ.get('COSYVOICE_OV_DIR')
    if env and os.path.isfile(os.path.join(env, 'openvino_model.xml')):
        return env
    roots = []
    if model_dir:
        # sibling of the .pt drop, e.g. .../Fun-CosyVoice3-0.5B-2512-ov
        roots.append(os.path.join(os.path.dirname(model_dir.rstrip('/\\')),
                                  os.path.basename(model_dir.rstrip('/\\')) + '-ov'))
    roots.append(os.path.join(os.environ.get('LOCALAPPDATA', ''),
                              'CosyVoiceStudio', 'models', 'Fun-CosyVoice3-0.5B-2512-ov'))
    for root in roots:
        if root and os.path.isfile(os.path.join(root, 'openvino_model.xml')):
            return root
    return ''


def _clone(v):
    """Copy a cached frontend result so callers can slice it in place."""
    if isinstance(v, tuple):
        return tuple(x.clone() if hasattr(x, 'clone') else x for x in v)
    return v.clone() if hasattr(v, 'clone') else v


def cache_prompt_features(model_obj, limit: int = 24):
    """Reuse the prompt-audio features across sentences of one request.

    Every sentence used to re-run the speech tokenizer (a 970 MB graph) and the
    speaker embedder over the same prompt.wav. Both are pure functions of the
    file, so a small LRU turns an N-sentence request from N+1 passes into 1 —
    which matters most on the OpenVINO path, where that graph runs on the CPU.
    """
    fe = getattr(model_obj, 'frontend', None)
    if fe is None or getattr(fe, '_studio_cached', False):
        return
    import collections
    store = collections.OrderedDict()

    def key_for(name, wav):
        try:
            st = os.stat(wav)
            stamp = (st.st_mtime_ns, st.st_size)
        except OSError:
            stamp = (0, 0)
        return (name, os.path.abspath(str(wav)), stamp)

    def wrap(orig, name):
        def inner(wav, *a, **kw):
            k = key_for(name, wav)
            hit = store.get(k)
            if hit is None:
                hit = orig(wav, *a, **kw)
                store[k] = hit
                while len(store) > limit:
                    store.popitem(last=False)
            else:
                store.move_to_end(k)
            return _clone(hit)
        return inner

    for name in ('_extract_speech_token', '_extract_spk_embedding', '_extract_speech_feat'):
        orig = getattr(fe, name, None)
        if orig is not None:
            setattr(fe, name, wrap(orig, name))
    fe._studio_cached = True


# ---------------------------------------------------------------- the engine

class Engine:
    """Holds the loaded model plus the few capabilities app.py must branch on."""

    def __init__(self, kind: str = 'torch'):
        self.kind = kind
        self.model = None
        self.device = 'cpu'
        self.fp16 = False
        self.params = {'top_k': 25, 'flow_steps': 10, 'max_ratio': 20, 'min_ratio': 2}

    # -- capability flags ------------------------------------------------
    @property
    def is_ov(self) -> bool:
        return is_ov(self.kind)

    @property
    def sample_rate(self) -> int:
        return getattr(self.model, 'sample_rate', 24000) if self.model else 24000

    @property
    def supports_weights_switch(self) -> bool:
        """Only torch can swap llm.rl.pt / llm.pt at runtime; IR graphs are baked."""
        return not self.is_ov

    @property
    def supports_offload(self) -> bool:
        """OpenVINO keeps its graphs resident; there is no VRAM to give back."""
        return not self.is_ov

    @property
    def supports_seed(self) -> bool:
        """The OV path pre-generates its flow noise, so a seed has nothing to reseed."""
        return not self.is_ov

    # -- lifecycle -------------------------------------------------------
    def load_torch(self, model_dir: str, device_pref: str, resolve_device, fp16: bool = False):
        from cosyvoice.cli.cosyvoice import AutoModel
        t0 = time.time()
        # fp16 wraps the LLM, flow and vocoder in autocast (see model.py); on Ada
        # and newer it is a straight win, on older cards it is not, so it stays a
        # flag rather than a default.
        self.fp16 = bool(fp16)
        self.model = AutoModel(model_dir=model_dir, fp16=self.fp16)
        dev = resolve_device(device_pref)
        m = self.model.model
        m.llm.to(dev)
        m.flow.to(dev)
        m.hift.to(dev)
        m.device = dev
        self.device = str(dev)
        cache_prompt_features(self.model)
        self.install_torch_hooks()
        return time.time() - t0

    def load_ov(self, ov_dir: str, kind: str):
        # Absolute import: engine.py is loaded as a top-level module by app.py
        # (server/ is on sys.path), so a relative import has no parent package.
        from ov_engine.ov_cosyvoice import OVCosyVoice3
        t0 = time.time()
        llm_dev, flow_dev = self._ov_device_plan(kind)
        cfg = NPU_OV_CONFIG if llm_dev == 'NPU' else None
        self.model = OVCosyVoice3(
            model_dir=ov_dir,
            device='CPU',
            llm_device=llm_dev,
            flow_device=flow_dev,
            hift_device=flow_dev,
            frontend_device='CPU',
            npu_ov_config=cfg,
        )
        self.device = '{} / {}'.format(llm_dev, flow_dev)
        cache_prompt_features(self.model)
        self.install_ov_hooks()
        return time.time() - t0

    def _ov_device_plan(self, kind: str):
        """Pick the LLM device and the flow/vocoder device for a given engine id."""
        devs = ov_devices()
        have = {d['id'] for d in devs}
        # GPU.0 is *usually* the Intel iGPU, but remote-play tools register
        # virtual display adapters that OpenVINO's GPU plugin also enumerates
        # (and that cannot run inference). Skip any device whose reported name
        # looks virtual before falling back to index order.
        gpu_ids = sorted([d['id'] for d in devs if d['id'].startswith('GPU')],
                         key=lambda x: int(x.split('.')[1]) if '.' in x else 0)
        virtual_re = re.compile(r'virtual|indirect|parsec|sunshine|gameviewer|todesk|duet|spacedesk|idd', re.I)
        real = [g for g in gpu_ids
                if not virtual_re.search(devs[[d['id'] for d in devs].index(g)].get('name') or '')]
        igpu = (real or gpu_ids or ['CPU'])[0]
        if kind == 'ov-npu' and 'NPU' in have:
            return 'NPU', igpu
        if kind == 'ov-cpu':
            return 'CPU', 'CPU'
        return igpu, igpu

    # -- runtime params ---------------------------------------------------
    def install_torch_hooks(self):
        """Inject per-request sampling params into the torch modules."""
        llm = self.model.model.llm
        if not getattr(llm, '_studio_hooked', False):
            orig = llm.inference

            def _inference(*a, **kw):
                kw.setdefault('sampling', self.params['top_k'])
                kw.setdefault('max_token_text_ratio', self.params['max_ratio'])
                kw.setdefault('min_token_text_ratio', self.params['min_ratio'])
                return orig(*a, **kw)

            llm.inference = _inference
            llm._studio_hooked = True
        dec = self.model.model.flow.decoder
        if not getattr(dec, '_studio_hooked', False):
            orig_fwd = dec.forward

            def _forward(*a, **kw):
                kw['n_timesteps'] = self.params['flow_steps']
                return orig_fwd(*a, **kw)

            dec.forward = _forward
            dec._studio_hooked = True

    def install_ov_hooks(self):
        """Same idea for the IR path: the LLM takes kwargs, the flow takes a field."""
        llm = self.model.model.llm
        if not getattr(llm, '_studio_hooked', False):
            orig = llm.inference

            def _inference(*a, **kw):
                kw.setdefault('sampling', self.params['top_k'])
                kw.setdefault('max_token_text_ratio', self.params['max_ratio'])
                kw.setdefault('min_token_text_ratio', self.params['min_ratio'])
                return orig(*a, **kw)

            llm.inference = _inference
            llm._studio_hooked = True

    def set_params(self, top_k=None, flow_steps=None, max_ratio=None, min_ratio=None):
        for key, val in (('top_k', top_k), ('flow_steps', flow_steps),
                         ('max_ratio', max_ratio), ('min_ratio', min_ratio)):
            if val is not None:
                self.params[key] = int(val)
        if self.is_ov and self.model is not None:
            # OVFlow builds its Euler time span from this field on every call.
            self.model.model.flow.n_timesteps = self.params['flow_steps']

    # -- inference --------------------------------------------------------
    def _ov_infer_once(self, sent: str, prompt_text: str, prompt_wav: str,
                       instruct: str, speed: float, text_frontend: bool) -> list:
        """One full OV pass over a sentence, buffered to a list.

        Buffering matters: the retry below must restart from a clean request,
        and yielding straight from the generator could duplicate chunks if the
        failure landed mid-sentence."""
        if instruct:
            gen = self.model.inference_instruct2(sent, instruct, prompt_wav, stream=False,
                                                 speed=speed, text_frontend=text_frontend)
        else:
            gen = self.model.inference_zero_shot(sent, prompt_text, prompt_wav, stream=False,
                                                 speed=speed, text_frontend=text_frontend)
        return [out['tts_speech'] for out in gen]

    def synth(self, sent: str, prompt_text: str, prompt_wav: str, instruct: str = '',
              speed: float = 1.0, text_frontend: bool = True):
        """Yield speech tensors for one sentence, matching the torch API shape."""
        if self.is_ov:
            try:
                outs = self._ov_infer_once(sent, prompt_text, prompt_wav, instruct, speed, text_frontend)
            except RuntimeError as e:
                # OpenVINO can fail a shape check once right after the prompt
                # (reference audio) changes: the cached infer_request validates
                # the new dynamic shape against stale state — "Check
                # 'cmp::le(kernel, dim.get_length())' failed ... Convolution".
                # A rerun with identical inputs succeeds, so retry exactly once
                # before surfacing the error.
                msg = str(e)
                if not ('Check' in msg and 'failed at' in msg):
                    raise
                outs = self._ov_infer_once(sent, prompt_text, prompt_wav, instruct, speed, text_frontend)
            yield from outs
            return
        if instruct:
            gen = self.model.inference_instruct2(sent, instruct, prompt_wav, stream=False,
                                                 speed=speed, text_frontend=text_frontend)
        else:
            gen = self.model.inference_zero_shot(sent, prompt_text, prompt_wav, stream=False,
                                                 speed=speed, text_frontend=text_frontend)
        for out in gen:
            yield out['tts_speech']

    def vc(self, source_wav: str, prompt_wav: str, speed: float = 1.0):
        """Voice conversion: keep the source delivery, swap in the target timbre.

        The model's internal streaming path is deliberately not used here: it
        deadlocks on Windows/CUDA (the same reason synth() forces stream=False).
        Long sources are streamed by segments in app.py instead.

        Each source slice is written to a temporary wav because the upstream
        frontend loads a path, not a tensor. The prompt feature cache in
        cache_prompt_features() means the target timbre is tokenized once.
        """
        if self.is_ov:
            try:
                outs = [out['tts_speech'] for out in
                        self.model.inference_vc(source_wav, prompt_wav, stream=False, speed=speed)]
            except RuntimeError as e:
                # OpenVINO can validate a cached graph against a stale prompt
                # shape once after the target voice changes; one retry fixes it.
                msg = str(e)
                if not ('Check' in msg and 'failed at' in msg):
                    raise
                outs = [out['tts_speech'] for out in
                        self.model.inference_vc(source_wav, prompt_wav, stream=False, speed=speed)]
            yield from outs
            return
        for out in self.model.inference_vc(source_wav, prompt_wav, stream=False, speed=speed):
            yield out['tts_speech']

    # -- reporting --------------------------------------------------------
    def describe(self) -> dict:
        return {
            'engine': self.kind,
            'engine_label': ENGINE_KINDS.get(self.kind, {}).get('label', self.kind),
            'engine_device': self.device,
            'engine_is_ov': self.is_ov,
            'supports_weights_switch': self.supports_weights_switch,
            'supports_offload': self.supports_offload,
            'supports_seed': self.supports_seed,
            'fp16': bool(self.fp16),
        }


def _torch_cuda_ok() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def engine_options(model_dir: str = '') -> list:
    """What the settings page should offer, with real availability."""
    opts = []
    ov_ok = ov_available()
    devs = {d['id']: d['name'] for d in ov_devices()} if ov_ok else {}
    ov_dir = ov_model_dir(model_dir)
    has_igpu = 'GPU.0' in devs or 'GPU' in devs
    has_npu = 'NPU' in devs
    # Hints must match the user's actual hardware: "fastest on a discrete GPU"
    # is wrong copy on a CPU-only box, and "1/5 of CUDA" is meaningless without
    # an NVIDIA card. ENGINE_KINDS hints stay as fallback for odd states.
    cuda = _torch_cuda_ok()
    hints = {
        'torch': '用独立显卡加速，速度最快；打游戏时会和游戏抢显存' if cuda
                 else '当前没有可用独显，走 CPU 推理；想更快可换 OpenVINO · CPU',
        'ov-igpu': '核显推理，独显完全让给游戏；速度约为独显的 1/5' if cuda
                   else '核显推理，不需要独立显卡；速度介于独显与纯 CPU 之间',
        'ov-npu': 'NPU 跑语言模型、核显跑声码器；速度约为独显的 1/4.5' if cuda
                  else 'NPU 跑语言模型、核显跑声码器，完全不占独立显卡',
    }
    for kind, meta in ENGINE_KINDS.items():
        if kind == 'torch':
            opts.append({
                'id': kind, 'label': meta['label'],
                'hint': hints.get(kind, meta['hint']),
                'available': True, 'reason': '',
            })
            continue
        reason = ''
        if not ov_ok:
            reason = '未安装 OpenVINO 运行时'
        elif not ov_dir:
            reason = '未下载 OpenVINO 模型（2.7 GB）'
        elif kind == 'ov-npu' and not has_npu:
            reason = '未检测到 NPU'
        elif kind == 'ov-igpu' and not has_igpu:
            reason = '未检测到 Intel 核显'
        opts.append({
            'id': kind, 'label': meta['label'],
            'hint': hints.get(kind, meta['hint']),
            'available': not reason, 'reason': reason,
        })
    return opts
