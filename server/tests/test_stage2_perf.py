"""Stage 2 performance / diagnostics tests (no model downloads or GPU needed).

Covers the manifest contract, request parsing defaults/validation, worker
payload fields, static worker options, capability fallback logic, the
diagnostics ring buffer and log locations. Tests that need the project venv
(torch/numpy) skip cleanly when those packages are absent.
"""
import asyncio
import copy
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest import mock

SERVER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKERS_DIR = os.path.join(SERVER_DIR, 'engine_workers')
for _p in (SERVER_DIR, WORKERS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import auth_guard  # noqa: E402
import engines as ext  # noqa: E402
import gsv5_worker  # noqa: E402
import index25_worker  # noqa: E402
import voxcpm_worker  # noqa: E402

try:
    import numpy as np
    import torch
except Exception:  # noqa: BLE001
    np = None
    torch = None


STAGE2_DEFAULTS = {
    'gsv5': {
        'parallel_infer': False,
        'use_cuda_graph': False,
        'use_flash_attention': False,
        'cache_dit': 'off',
    },
    'index25': {'inference_mode': 'default'},
    'voxcpm': {'load_denoiser': False},
}


def _temp_dir(testcase, prefix='stage2-'):
    path = tempfile.mkdtemp(prefix=prefix)
    testcase.addCleanup(lambda: shutil.rmtree(path, ignore_errors=True))
    return path


def _make_ref(testcase):
    d = _temp_dir(testcase, 'stage2-ref-')
    path = os.path.join(d, 'prompt.wav')
    with open(path, 'wb') as f:
        f.write(b'RIFF')
    return path


class ManifestParityTests(unittest.TestCase):
    def _local(self, eid):
        for engine in ext.MANIFEST.get('local', []):
            if engine.get('id') == eid:
                return engine
        self.fail('manifest missing engine ' + eid)

    def test_stage2_schema_defaults_match_backend_contract(self):
        for eid, expected in STAGE2_DEFAULTS.items():
            engine = self._local(eid)
            schema = {
                f.get('apiKey'): f for f in (engine.get('param_schema') or [])
                if isinstance(f, dict) and f.get('apiKey')
            }
            payload = ((engine.get('worker_payload') or {}).get('fields') or {})
            for api, default in expected.items():
                with self.subTest(engine=eid, field=api):
                    self.assertIn(api, schema)
                    self.assertEqual(schema[api].get('default'), default)
                    self.assertIn(api, payload)
                    self.assertEqual(payload[api].get('from'), 'p.' + api)
                    self.assertEqual(payload[api].get('default'), default)

        gsv5 = {f.get('apiKey'): f for f in self._local('gsv5').get('param_schema', [])}
        self.assertEqual(
            {o.get('value') for o in gsv5['cache_dit'].get('options', [])},
            {'off', 'fast', 'slow'},
        )
        idx = {f.get('apiKey'): f for f in self._local('index25').get('param_schema', [])}
        self.assertEqual(
            {o.get('value') for o in idx['inference_mode'].get('options', [])},
            {'default', 'vllm'},
        )
        vox = {f.get('apiKey'): f for f in self._local('voxcpm').get('param_schema', [])}
        self.assertTrue(vox['load_denoiser'].get('restartRequired'))

    def test_cosyvoice_dual_stream_is_experimental_and_disabled(self):
        cosy = self._local('cosyvoice')
        self.assertIn('dual_stream', cosy.get('experimental') or [])
        self.assertFalse((cosy.get('capabilities') or {}).get('dual_stream'))
        for eid in ('index25', 'gsv5', 'voxcpm'):
            caps = self._local(eid).get('capabilities') or {}
            self.assertFalse(bool(caps.get('dual_stream')))


class ParseParamsStage2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch is None:
            raise unittest.SkipTest('requires project venv with torch')
        import app as backend_app
        cls.app = backend_app
        cls.ext = backend_app.ext

    def test_defaults_are_safe_and_existing_params_preserved(self):
        p = self.app._parse_params({})
        for api, val in STAGE2_DEFAULTS['gsv5'].items():
            self.assertEqual(p[api], val)
        self.assertEqual(p['inference_mode'], 'default')
        self.assertFalse(p['load_denoiser'])
        self.assertFalse(p['dual_stream'])
        # Existing synthesis parameters must remain untouched.
        self.assertEqual(p['text_split_method'], 'cut1')
        self.assertFalse(p['normalize'])
        self.assertEqual(p['cfg_value'], 2.0)
        self.assertEqual(p['inference_timesteps'], 10)
        self.assertEqual(p['sample_steps'], None)
        self.assertEqual(p['cfg_rate'], None)

    def test_explicit_stage2_values(self):
        p = self.app._parse_params({
            'parallel_infer': True,
            'use_cuda_graph': 'true',
            'use_flash_attention': 1,
            'cache_dit': 'slow',
            'inference_mode': 'vllm',
            'load_denoiser': True,
            'dual_stream': True,
            'text_split_method': 'cut2',
            'normalize': True,
            'cfg_value': 1.5,
            'inference_timesteps': 24,
        })
        self.assertIs(p['parallel_infer'], True)
        self.assertIs(p['use_cuda_graph'], True)
        self.assertIs(p['use_flash_attention'], True)
        self.assertEqual(p['cache_dit'], 'slow')
        self.assertEqual(p['inference_mode'], 'vllm')
        self.assertIs(p['load_denoiser'], True)
        self.assertIs(p['dual_stream'], True)
        self.assertEqual(p['text_split_method'], 'cut2')
        self.assertIs(p['normalize'], True)
        self.assertEqual(p['cfg_value'], 1.5)
        self.assertEqual(p['inference_timesteps'], 24)

    def test_invalid_enum_values_return_400(self):
        from fastapi import HTTPException
        for key, bad in (('cache_dit', 'turbo'), ('inference_mode', 'tensorrt')):
            with self.subTest(key=key), self.assertRaises(HTTPException) as ctx:
                self.app._parse_params({key: bad})
            self.assertEqual(ctx.exception.status_code, 400)
            # Empty/None falls back to the safe default.
            self.assertEqual(self.app._parse_params({key: ''})[key],
                             STAGE2_DEFAULTS['gsv5' if key == 'cache_dit' else 'index25'][key])

    def test_worker_payload_carries_stage2_fields(self):
        p = self.app._parse_params({
            'parallel_infer': True,
            'use_cuda_graph': True,
            'use_flash_attention': True,
            'cache_dit': 'fast',
            'inference_mode': 'vllm',
            'load_denoiser': True,
        })
        cfg = {'variant': 'v5dev', 'load_denoiser': True, 'inference_mode': 'vllm'}
        gsv = self.app._resolve_worker_payload(self.ext.SPEC_BY_ID['gsv5'], p, {}, cfg)
        self.assertIs(gsv['parallel_infer'], True)
        self.assertIs(gsv['use_cuda_graph'], True)
        self.assertIs(gsv['use_flash_attention'], True)
        self.assertEqual(gsv['cache_dit'], 'fast')
        idx = self.app._resolve_worker_payload(self.ext.SPEC_BY_ID['index25'], p, {}, cfg)
        self.assertEqual(idx['inference_mode'], 'vllm')
        vox = self.app._resolve_worker_payload(self.ext.SPEC_BY_ID['voxcpm'], p, {}, cfg)
        self.assertIs(vox['load_denoiser'], True)
        self.assertEqual(vox['cfg_value'], 2.0)
        self.assertEqual(vox['inference_timesteps'], 10)

        defaults = self.app._parse_params({})
        gsv_d = self.app._resolve_worker_payload(self.ext.SPEC_BY_ID['gsv5'], defaults, {}, cfg)
        self.assertIs(gsv_d['parallel_infer'], False)
        self.assertIs(gsv_d['use_cuda_graph'], False)
        self.assertIs(gsv_d['use_flash_attention'], False)
        self.assertEqual(gsv_d['cache_dit'], 'off')
        self.assertEqual(
            self.app._resolve_worker_payload(self.ext.SPEC_BY_ID['index25'], defaults, {}, cfg)['inference_mode'],
            'default',
        )
        self.assertIs(
            self.app._resolve_worker_payload(self.ext.SPEC_BY_ID['voxcpm'], defaults, {}, cfg)['load_denoiser'],
            False,
        )

    def test_every_manifest_payload_param_exists_in_parser(self):
        defaults = self.app._parse_params({})
        for engine in self.ext.MANIFEST.get('local', []):
            fields = ((engine.get('worker_payload') or {}).get('fields') or {})
            for name, rule in fields.items():
                if not isinstance(rule, dict):
                    continue
                src = str(rule.get('from') or '')
                if src.startswith('p.'):
                    with self.subTest(engine=engine.get('id'), field=name):
                        self.assertIn(src[2:], defaults)


class WorkerOptionTests(unittest.TestCase):
    def setUp(self):
        self.user = _temp_dir(self, 'stage2-user-')
        for patcher in (
            mock.patch.object(ext, 'user_dir', return_value=self.user),
            mock.patch.object(ext, '_env_path', return_value=''),
            mock.patch.dict(ext._worker_options, clear=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_defaults_and_persistence_in_engines_json(self):
        self.assertEqual(ext.get_worker_options('voxcpm'), {'load_denoiser': False})
        self.assertEqual(ext.get_worker_options('index25'), {'inference_mode': 'default'})
        self.assertEqual(ext.get_worker_options('gsv5'), {})
        self.assertFalse(ext.resolve_config('voxcpm')['load_denoiser'])
        self.assertEqual(ext.resolve_config('index25')['inference_mode'], 'default')

        ext.set_worker_option('voxcpm', 'load_denoiser', True)
        ext.set_worker_option('index25', 'inference_mode', 'vllm')
        self.assertTrue(ext.resolve_config('voxcpm')['load_denoiser'])
        self.assertEqual(ext.resolve_config('index25')['inference_mode'], 'vllm')

        path = os.path.join(self.user, 'engines.json')
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        self.assertIs(data['voxcpm']['load_denoiser'], True)
        self.assertEqual(data['index25']['inference_mode'], 'vllm')

        # Values loaded back from engines.json after an in-memory reset.
        with mock.patch.dict(ext._worker_options, clear=True):
            self.assertEqual(ext.get_worker_options('voxcpm'), {'load_denoiser': True})
            self.assertEqual(ext.get_worker_options('index25'), {'inference_mode': 'vllm'})

    def test_validation_rejects_unknown_engine_option_and_bad_values(self):
        for eid, key, val in (
            ('cosyvoice', 'load_denoiser', True),
            ('voxcpm', 'parallel_infer', True),
            ('voxcpm', 'load_denoiser', 'maybe'),
            ('index25', 'inference_mode', 'tensorrt'),
            ('nosuch', 'x', 1),
        ):
            with self.subTest(eid=eid, key=key), self.assertRaises(ValueError):
                ext.set_worker_option(eid, key, val)
        self.assertFalse(os.path.exists(os.path.join(self.user, 'engines.json')))

    def test_coerces_bool_and_enum_strings(self):
        self.assertIs(ext.set_worker_option('voxcpm', 'load_denoiser', 'on'), True)
        self.assertIs(ext.set_worker_option('voxcpm', 'load_denoiser', '0'), False)
        self.assertEqual(ext.set_worker_option('index25', 'inference_mode', ' VLLM '), 'vllm')

    def test_engine_options_route_persists_and_restarts(self):
        if torch is None:
            self.skipTest('requires project venv with torch')
        import app as backend_app
        from fastapi import HTTPException
        saved_user = backend_app.ext.user_dir
        try:
            with mock.patch.object(ext, 'status', return_value={'state': 'stopped'}):
                out = asyncio.run(backend_app.set_engine_options(
                    'voxcpm', {'load_denoiser': True}))
            self.assertTrue(out['ok'])
            self.assertIs(out['options']['load_denoiser'], True)
            self.assertFalse(out['restarted'])
            self.assertEqual(out['restart_cost'], 'worker_restart')

            with mock.patch.object(ext, 'status',
                                   side_effect=[{'state': 'ready'}, {'state': 'stopped'}]), \
                    mock.patch.object(ext, 'stop_worker') as stop, \
                    mock.patch.object(ext, 'ensure_worker') as ensure:
                out2 = asyncio.run(backend_app.set_engine_options(
                    'voxcpm', {'key': 'load_denoiser', 'value': '0'}))
            self.assertTrue(out2['restarted'])
            self.assertIs(out2['options']['load_denoiser'], False)
            stop.assert_called_once_with('voxcpm')
            ensure.assert_called_once_with('voxcpm')

            for eid, body in (
                ('cosyvoice', {'load_denoiser': True}),
                ('voxcpm', {'parallel_infer': True}),
                ('voxcpm', {}),
            ):
                with self.subTest(eid=eid, body=body), self.assertRaises(HTTPException) as ctx:
                    asyncio.run(backend_app.set_engine_options(eid, body))
                self.assertEqual(ctx.exception.status_code, 400)
        finally:
            self.assertIs(backend_app.ext.user_dir, saved_user)

    def test_worker_diag_and_status_expose_probe_fallbacks_options(self):
        with mock.patch.dict(ext._workers, clear=True), \
                mock.patch.object(ext, 'worker_health', return_value={}), \
                mock.patch.object(ext, '_alive', return_value=False), \
                mock.patch.object(ext, 'resolve_config', return_value={
                    'id': 'voxcpm', 'base': 'b', 'src': 's', 'models': 'm',
                    'python': 'p', 'venv': 'v', 'variant': '', 'device': 'auto',
                    'load_denoiser': True, 'lora_weights': '',
                }), \
                mock.patch.object(ext, 'get_worker_options', return_value={'load_denoiser': True}):
            w = ext._worker('voxcpm')
            w.update({
                'state': 'stopped', 'probe': {'cuda': True},
                'fallbacks': ['probe fallback'], 'last_fallbacks': ['last fallback'],
                'active_options': {'load_denoiser': False},
            })
            diag = ext.worker_diag('voxcpm')
            self.assertEqual(diag['probe'], {'cuda': True})
            self.assertEqual(diag['fallbacks'], ['probe fallback'])
            self.assertEqual(diag['last_fallbacks'], ['last fallback'])
            self.assertEqual(diag['active_options'], {'load_denoiser': False})
            self.assertEqual(diag['requested_options'], {'load_denoiser': True})
            self.assertTrue(diag['load_denoiser'])
            self.assertIn('voxcpm-worker.log', diag['log'])

            with mock.patch.object(ext, '_check', return_value={
                'installed': True, 'needs_env': False, 'missing': [], 'warnings': [],
            }):
                st = ext.status('voxcpm')
            for key in ('load_denoiser', 'inference_mode', 'vllm', 'options',
                        'probe', 'fallbacks', 'last_fallbacks', 'active_options'):
                self.assertIn(key, st)
            self.assertTrue(st['load_denoiser'])
            self.assertEqual(st['options'], {'load_denoiser': True})


class WorkerSpawnFlagTests(unittest.TestCase):
    def setUp(self):
        self.user = _temp_dir(self, 'stage2-spawn-')
        self.p_user = mock.patch.object(ext, 'user_dir', return_value=self.user)
        self.p_user.start()
        self.addCleanup(self.p_user.stop)

    def _spawn_args(self, eid, cfg):
        w = mock.Mock()
        with mock.patch.dict(ext._workers, clear=True), \
                mock.patch.object(ext, '_wait_ready', return_value={}), \
                mock.patch.object(ext, '_free_port', return_value=12345), \
                mock.patch.object(ext.subprocess, 'Popen', return_value=w) as popen:
            ext._spawn(eid, cfg, 1.0)
        return list(popen.call_args[0][0])

    def test_voxcpm_load_denoiser_flag_is_opt_in(self):
        base = {'python': 'py', 'src': 'src', 'models': 'models', 'device': 'auto', 'variant': ''}
        on = self._spawn_args('voxcpm', dict(base, load_denoiser=True))
        self.assertIn('--load-denoiser', on)
        off = self._spawn_args('voxcpm', dict(base, load_denoiser=False))
        self.assertNotIn('--load-denoiser', off)

    def test_index25_inference_mode_flag_defaults_and_overrides(self):
        base = {'python': 'py', 'src': 'src', 'models': 'models', 'device': 'auto',
                'variant': '', 'qwen_emo': 'auto'}
        default = self._spawn_args('index25', base)
        i = default.index('--inference-mode')
        self.assertEqual(default[i + 1], 'default')
        vllm = self._spawn_args('index25', dict(base, inference_mode='vllm'))
        j = vllm.index('--inference-mode')
        self.assertEqual(vllm[j + 1], 'vllm')


class Gsv5FallbackTests(unittest.TestCase):
    def setUp(self):
        self.old_state = copy.deepcopy(gsv5_worker.STATE)
        self.old_tts = gsv5_worker.TTS_OBJ
        gsv5_worker.STATE.update({
            'state': 'ready', 'error': '', 'sample_rate': 48000,
            'probe': {}, 'fallbacks': [], 'last_fallbacks': [],
            'active_options': dict(gsv5_worker.DEFAULT_OPTIONS),
        })

    def tearDown(self):
        gsv5_worker.STATE.clear()
        gsv5_worker.STATE.update(self.old_state)
        gsv5_worker.TTS_OBJ = self.old_tts

    def test_requested_options_defaults_and_validation(self):
        self.assertEqual(gsv5_worker._requested_options({}), gsv5_worker.DEFAULT_OPTIONS)
        req = gsv5_worker._requested_options({
            'parallel_infer': 'true', 'use_cuda_graph': 1,
            'use_flash_attention': True, 'cache_dit': 'FAST',
        })
        self.assertEqual(req, {
            'parallel_infer': True, 'use_cuda_graph': True,
            'use_flash_attention': True, 'cache_dit': 'fast',
        })
        with self.assertRaises(RuntimeError):
            gsv5_worker._requested_options({'cache_dit': 'turbo'})

    def test_downgrade_options_reports_unsupported_flags(self):
        all_off = gsv5_worker.DEFAULT_OPTIONS
        eff, reasons = gsv5_worker._downgrade_options(all_off, {
            'cuda': False, 'parallel_infer': False, 'use_cuda_graph': False,
            'flash_attn': False, 'cache_dit': False,
        })
        self.assertEqual(eff, all_off)
        self.assertEqual(reasons, [])

        req = {'parallel_infer': True, 'use_cuda_graph': True,
               'use_flash_attention': True, 'cache_dit': 'slow'}
        eff, reasons = gsv5_worker._downgrade_options(req, {
            'cuda': False, 'parallel_infer': False, 'use_cuda_graph': False,
            'flash_attn': False, 'cache_dit': False,
        })
        self.assertEqual(eff, gsv5_worker.DEFAULT_OPTIONS)
        self.assertEqual(len(reasons), 4)
        self.assertTrue(all('回退' in r for r in reasons))

        eff, reasons = gsv5_worker._downgrade_options(req, {
            'cuda': True, 'parallel_infer': True, 'use_cuda_graph': True,
            'flash_attn': True, 'cache_dit': True,
        })
        self.assertEqual(eff, req)
        self.assertEqual(reasons, [])

    def test_prepare_uses_payload_options_and_safe_defaults(self):
        ref = _make_ref(self)
        gsv5_worker.STATE['probe'] = {
            'cuda': True, 'parallel_infer': True, 'use_cuda_graph': True,
            'flash_attn': False, 'cache_dit': False,
        }
        with mock.patch.object(gsv5_worker, 'TTS_OBJ', object()):
            payload = {
                'text': '你好', 'ref_audio_path': ref, 'prompt_text': '样本',
                'parallel_infer': True, 'use_cuda_graph': True,
                'use_flash_attention': True, 'cache_dit': 'fast',
            }
            inputs, meta = gsv5_worker._prepare(payload)
            self.assertIs(inputs['parallel_infer'], True)
            self.assertIs(inputs['use_cuda_graph'], True)
            self.assertIs(inputs['use_flash_attention'], False)
            self.assertEqual(inputs['cache_dit'], 'off')
            self.assertEqual(meta['requested_options']['cache_dit'], 'fast')
            self.assertEqual(meta['active_options'], {
                'parallel_infer': True, 'use_cuda_graph': True,
                'use_flash_attention': False, 'cache_dit': 'off',
            })
            self.assertTrue(meta['experimental'])
            self.assertEqual(len(meta['fallbacks']), 2)
            self.assertEqual(gsv5_worker.STATE['active_options'],
                             meta['active_options'])

            default_inputs, default_meta = gsv5_worker._prepare({
                'text': '你好', 'ref_audio_path': ref, 'prompt_text': '样本',
            })
            self.assertIs(default_inputs['parallel_infer'], False)
            self.assertIs(default_inputs['use_cuda_graph'], False)
            self.assertIs(default_inputs['use_flash_attention'], False)
            self.assertEqual(default_inputs['cache_dit'], 'off')
            self.assertEqual(default_meta['fallbacks'], [])
            self.assertFalse(default_meta['experimental'])

    @unittest.skipIf(np is None, 'requires numpy')
    def test_runtime_failure_retries_once_with_safe_defaults(self):
        class FakeTTS:
            def __init__(self):
                self.calls = []

            def run(self, inputs):
                self.calls.append(dict(inputs))
                if (inputs.get('parallel_infer') or inputs.get('use_cuda_graph')
                        or inputs.get('use_flash_attention')
                        or inputs.get('cache_dit') != 'off'):
                    raise RuntimeError('experimental boom')
                yield 48000, np.zeros(16, dtype=np.int16)

        ref = _make_ref(self)
        gsv5_worker.STATE['probe'] = {
            'cuda': True, 'parallel_infer': True, 'use_cuda_graph': True,
            'flash_attn': True, 'cache_dit': True,
        }
        fake = FakeTTS()
        gsv5_worker.TTS_OBJ = fake
        payload = {
            'text': '你好', 'ref_audio_path': ref, 'prompt_text': '样本',
            'parallel_infer': True, 'cache_dit': 'fast',
        }
        sr, pcm = gsv5_worker._synth(payload)
        self.assertEqual(sr, 48000)
        self.assertEqual(len(pcm), 32)
        self.assertEqual(len(fake.calls), 2)
        self.assertIs(fake.calls[0]['parallel_infer'], True)
        self.assertEqual(fake.calls[0]['cache_dit'], 'fast')
        self.assertIs(fake.calls[1]['parallel_infer'], False)
        self.assertIs(fake.calls[1]['use_cuda_graph'], False)
        self.assertIs(fake.calls[1]['use_flash_attention'], False)
        self.assertEqual(fake.calls[1]['cache_dit'], 'off')
        self.assertEqual(gsv5_worker.STATE['active_options'],
                         gsv5_worker.DEFAULT_OPTIONS)
        self.assertEqual(gsv5_worker.STATE['last_fallbacks'], [
            '实验性性能选项执行失败，已回退默认安全选项：experimental boom'])
        self.assertIn('实验性性能选项执行失败',
                      gsv5_worker.STATE['fallbacks'][0])

    @unittest.skipIf(np is None, 'requires numpy')
    def test_stream_runtime_failure_retries_before_first_chunk(self):
        class FakeTTS:
            def __init__(self):
                self.calls = []

            def run(self, inputs):
                self.calls.append(dict(inputs))
                if inputs.get('cache_dit') != 'off':
                    raise RuntimeError('stream boom')
                yield 48000, np.ones(8, dtype=np.int16)

        ref = _make_ref(self)
        gsv5_worker.STATE['probe'] = {
            'cuda': True, 'parallel_infer': True, 'use_cuda_graph': True,
            'flash_attn': True, 'cache_dit': True,
        }
        fake = FakeTTS()
        gsv5_worker.TTS_OBJ = fake
        inputs, meta = gsv5_worker._prepare({
            'text': '你好', 'ref_audio_path': ref, 'prompt_text': '样本',
            'cache_dit': 'slow',
        })
        chunks = list(gsv5_worker._stream_chunks(inputs, meta))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(len(chunks[0]), 16)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(fake.calls[1]['cache_dit'], 'off')
        self.assertTrue(any('回退默认安全选项' in r for r in meta['fallbacks']))
        self.assertTrue(any('回退默认安全选项' in r
                            for r in gsv5_worker.STATE['last_fallbacks']))


class Index25FallbackTests(unittest.TestCase):
    def setUp(self):
        self.old_state = copy.deepcopy(index25_worker.STATE)
        self.old_model = index25_worker.MODEL

    def tearDown(self):
        index25_worker.STATE.clear()
        index25_worker.STATE.update(self.old_state)
        index25_worker.MODEL = self.old_model

    def test_evaluate_vllm_compat_and_engines_parity(self):
        cases = [
            (False, '', '', False, ''),
            (True, '0.7.0', '2.4.0', False, ''),
            (True, '0.7.0', '1.13.1', True, ''),
            (True, '0.7.0', '2.4.0', True, ''),
            (True, '0.7.0', '2.4.0', True, 'import failed'),
        ]
        for args in cases:
            with self.subTest(args=args):
                a = index25_worker.evaluate_vllm_compat(*args)
                b = ext.evaluate_vllm_compat(*args)
                self.assertEqual(a, b)
                self.assertEqual(set(a), {'installed', 'version', 'compatible',
                                          'available', 'reason'})
        self.assertIn('未安装', index25_worker.evaluate_vllm_compat(False)['reason'])
        self.assertIn('CUDA', index25_worker.evaluate_vllm_compat(True, '', '2.4.0', False)['reason'])
        self.assertIn('不兼容', index25_worker.evaluate_vllm_compat(True, '', '1.13.1', True)['reason'])
        ok = index25_worker.evaluate_vllm_compat(True, '0.7.0', '2.4.0', True)
        self.assertTrue(ok['available'])
        self.assertTrue(ok['compatible'])
        bad = index25_worker.evaluate_vllm_compat(True, '0.7.0', '2.4.0', True, 'boom')
        self.assertFalse(bad['available'])
        self.assertIn('导入失败', bad['reason'])

    def test_detect_index25_vllm_without_python_reports_reason(self):
        with mock.patch.dict(ext._workers, clear=True):
            info = ext.detect_index25_vllm({'python': ''})
        self.assertFalse(info['available'])
        self.assertIn('Python', info['reason'])

    def test_resolve_mode_falls_back_and_keeps_default(self):
        index25_worker.STATE['inference_mode'] = 'default'
        index25_worker.STATE['vllm'] = {
            'installed': False, 'compatible': False, 'available': False,
            'reason': 'vLLM 未安装', 'version': '',
        }
        index25_worker.MODEL = None
        mode, reasons = index25_worker._resolve_mode({'inference_mode': 'vllm'})
        self.assertEqual(mode, 'default')
        self.assertEqual(len(reasons), 1)
        self.assertIn('vLLM 不可用', reasons[0])
        self.assertEqual(index25_worker.STATE['active_options']['inference_mode'], 'default')

        mode, reasons = index25_worker._resolve_mode({})
        self.assertEqual(mode, 'default')
        self.assertEqual(reasons, [])

        index25_worker.STATE['inference_mode'] = 'vllm'
        mode, reasons = index25_worker._resolve_mode({})
        self.assertEqual(mode, 'default')
        self.assertIn('vLLM 不可用', reasons[0])

        index25_worker.STATE['vllm'] = {
            'installed': True, 'compatible': True, 'available': True,
            'reason': '', 'version': '0.7.0',
        }
        index25_worker.MODEL = SimpleNamespace()
        mode, reasons = index25_worker._resolve_mode({'inference_mode': 'vllm'})
        self.assertEqual(mode, 'default')
        self.assertIn('未提供 vLLM 推理入口', reasons[0])

        index25_worker.MODEL = SimpleNamespace(vllm_infer=lambda **kw: None)
        mode, reasons = index25_worker._resolve_mode({'inference_mode': 'vllm'})
        self.assertEqual(mode, 'vllm')
        self.assertEqual(reasons, [])
        self.assertEqual(index25_worker.STATE['active_options'],
                         {'inference_mode': 'vllm', 'vllm_available': True})

    def test_infer_args_and_runtime_vllm_failure_fallback(self):
        ref = _make_ref(self)
        index25_worker.STATE.update({
            'state': 'ready', 'error': '', 'sample_rate': 22050,
            'inference_mode': 'default', 'last_fallbacks': [], 'fallbacks': [],
            'vllm': {'installed': False, 'compatible': False, 'available': False,
                     'reason': 'vLLM 未安装', 'version': ''},
        })
        index25_worker.MODEL = SimpleNamespace(qwen_emo=None)
        kwargs, meta = index25_worker._infer_args({
            'text': '你好', 'spk_audio_prompt': ref, 'inference_mode': 'vllm',
        })
        self.assertEqual(meta['inference_mode'], 'default')
        self.assertTrue(any('vLLM 不可用' in r for r in meta['fallbacks']))
        self.assertEqual(index25_worker.STATE['last_fallbacks'], meta['fallbacks'])
        self.assertEqual(kwargs['text'], '你好')

        class FakeModel:
            def __init__(self):
                self.infer_calls = 0

            def vllm_infer(self, **kw):
                raise RuntimeError('vllm boom')

            def infer(self, **kw):
                self.infer_calls += 1
                return 'default-path', kw

        fake = FakeModel()
        index25_worker.MODEL = fake
        meta2 = {'fallbacks': []}
        ret = index25_worker._infer_call({'text': 'x'}, 'vllm', meta2, stream=False)
        self.assertEqual(ret[0], 'default-path')
        self.assertEqual(fake.infer_calls, 1)
        self.assertEqual(ret[1]['stream_return'], False)
        self.assertEqual(len(meta2['fallbacks']), 1)
        self.assertIn('vLLM 推理失败', meta2['fallbacks'][0])
        self.assertEqual(index25_worker.STATE['active_options']['inference_mode'], 'default')


class VoxcpmWorkerTests(unittest.TestCase):
    def setUp(self):
        self.old_state = copy.deepcopy(voxcpm_worker.STATE)
        self.old_model = voxcpm_worker.MODEL

    def tearDown(self):
        voxcpm_worker.STATE.clear()
        voxcpm_worker.STATE.update(self.old_state)
        voxcpm_worker.MODEL = self.old_model

    def test_parser_load_denoiser_default_false(self):
        base = ['--port', '1', '--src', 's', '--models', 'm']
        off = voxcpm_worker._build_parser().parse_args(base)
        self.assertIs(off.load_denoiser, False)
        on = voxcpm_worker._build_parser().parse_args(base + ['--load-denoiser'])
        self.assertIs(on.load_denoiser, True)

    @unittest.skipIf(torch is None, 'requires project venv with torch')
    def test_load_passes_load_denoiser_and_synth_denoise_stays_separate(self):
        for flag in (False, True):
            with self.subTest(load_denoiser=flag):
                tmp = _temp_dir(self, 'stage2-vox-')
                calls = {}

                class FakeVoxCPM:
                    @classmethod
                    def from_pretrained(cls, models, **kwargs):
                        calls['models'] = models
                        calls.update(kwargs)
                        return SimpleNamespace(
                            tts_model=SimpleNamespace(sample_rate=48000, device='cpu'),
                            generate=lambda **kw: None,
                        )

                fake_mod = types.ModuleType('voxcpm')
                fake_mod.VoxCPM = FakeVoxCPM
                args = SimpleNamespace(
                    port=1, src=tmp, models=tmp, device='cpu', variant='',
                    lora_weights='', load_denoiser=flag,
                )
                cwd = os.getcwd()
                had_src = tmp in sys.path
                voxcpm_worker.STATE.update({'state': 'loading', 'error': ''})
                try:
                    with mock.patch.dict(sys.modules, {'voxcpm': fake_mod}):
                        voxcpm_worker._load(args)
                finally:
                    os.chdir(cwd)
                    if not had_src and tmp in sys.path:
                        sys.path.remove(tmp)
                self.assertEqual(voxcpm_worker.STATE['state'], 'ready')
                self.assertIs(calls.get('load_denoiser'), flag)
                self.assertIs(voxcpm_worker.STATE['load_denoiser'], flag)

        # The denoiser launch option must not toggle per-request denoise.
        voxcpm_worker.STATE.update({'state': 'ready', 'sample_rate': 48000})
        voxcpm_worker.MODEL = SimpleNamespace(generate=lambda **kw: None)
        sr, meta, kwargs = voxcpm_worker._synth_kwargs({
            'text': 'hello', 'mode': 'design', 'style': 'warm', 'load_denoiser': True,
        })
        self.assertEqual(sr, 48000)
        self.assertIs(kwargs['denoise'], False)
        self.assertEqual(meta['mode'], 'design')


class DiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch is None:
            raise unittest.SkipTest('requires project venv with torch')
        import app as backend_app
        cls.app = backend_app
        cls.ext = backend_app.ext

    def setUp(self):
        self._tasks = copy.deepcopy(self.app.recent_tasks)
        self._fallbacks = copy.deepcopy(self.app.fallback_log)
        self.app.recent_tasks.clear()
        self.app.fallback_log.clear()

    def tearDown(self):
        self.app.recent_tasks[:] = self._tasks
        self.app.fallback_log[:] = self._fallbacks

    def test_record_task_ring_buffer_is_bounded_and_computes_rtf(self):
        for i in range(self.app.RECENT_TASKS_MAX + 10):
            entry = self.app.record_task(
                'gsv5', i, duration=2.0, total_ms=1000.0,
                ok=(i % 2 == 0), error='', fallbacks=['a', '', 'b'] if i == 10 else None,
            )
            self.assertIn('ts', entry)
        self.assertEqual(len(self.app.recent_tasks), self.app.RECENT_TASKS_MAX)
        newest = self.app.recent_tasks[0]
        self.assertEqual(newest['text_len'], self.app.RECENT_TASKS_MAX + 9)
        self.assertEqual(newest['rtf'], 0.5)
        self.assertEqual(newest['duration'], 2.0)
        self.assertEqual(newest['total_ms'], 1000.0)
        self.assertFalse(newest['ok'])
        oldest = self.app.recent_tasks[-1]
        self.assertEqual(oldest['text_len'], 10)
        self.assertEqual(oldest['fallbacks'], ['a', 'b'])
        self.assertEqual(oldest['engine'], 'gsv5')

    def test_fallback_log_ring_buffer_and_dual_stream_guard(self):
        p = {'dual_stream': True}
        reasons = self.app._apply_dual_stream_guard('cosyvoice', p)
        self.assertEqual(len(reasons), 1)
        self.assertIn('dual_stream', reasons[0])
        self.assertIs(p['dual_stream'], False)
        self.assertEqual(p['dual_stream_reason'], reasons[0])
        self.assertEqual(len(self.app.fallback_log), 1)
        self.assertEqual(self.app.fallback_log[0]['engine'], 'cosyvoice')

        # Off is a no-op and does not record a fallback.
        p2 = {'dual_stream': False}
        self.assertEqual(self.app._apply_dual_stream_guard('cosyvoice', p2), [])
        self.assertEqual(len(self.app.fallback_log), 1)

        for i in range(self.app.FALLBACK_LOG_MAX + 5):
            self.app._record_fallback('index25', 'reason-{}'.format(i))
        self.assertEqual(len(self.app.fallback_log), self.app.FALLBACK_LOG_MAX)
        self.assertEqual(self.app.fallback_log[0]['reason'],
                         'reason-{}'.format(self.app.FALLBACK_LOG_MAX + 4))

    def test_diagnostics_snapshot_is_local_and_exposes_paths(self):
        self.app.record_task('gsv5', 12, duration=1.5, total_ms=600.0, ok=True)
        self.app._apply_dual_stream_guard('cosyvoice', {'dual_stream': True})
        user = _temp_dir(self, 'stage2-diag-')
        fake_status = [{'id': 'gsv5', 'state': 'ready'}]
        fake_workers = {'gsv5': {'id': 'gsv5', 'state': 'ready', 'probe': {'cuda': True},
                                  'fallbacks': ['fb'], 'active_options': {'cache_dit': 'off'},
                                  'log': os.path.join(user, 'logs', 'gsv5-worker.log')}}
        fake_vllm = {'installed': False, 'compatible': False, 'available': False,
                     'reason': 'vLLM 未安装', 'version': ''}
        with mock.patch.object(self.app, 'list_gpus', return_value=[{'name': 'fake', 'vram_mb': 8192}]), \
                mock.patch.object(self.app.ext, 'user_dir', return_value=user), \
                mock.patch.object(self.app.ext, 'all_status', return_value=fake_status), \
                mock.patch.object(self.app.ext, 'worker_diag',
                                  side_effect=lambda eid: fake_workers.get(eid, {})), \
                mock.patch.object(self.app.ext, 'detect_index25_vllm', return_value=fake_vllm), \
                mock.patch.object(self.app.ext, 'worker_log_path',
                                  side_effect=lambda eid: os.path.join(user, 'logs', eid + '-worker.log')):
            snap = self.app.diagnostics()
        self.assertIs(snap['telemetry'], False)
        self.assertEqual(snap['gpus'], [{'name': 'fake', 'vram_mb': 8192}])
        self.assertEqual(snap['logs']['dir'], os.path.join(user, 'logs'))
        self.assertEqual(snap['logs']['engine_workers']['gsv5'],
                         os.path.join(user, 'logs', 'gsv5-worker.log'))
        for eid in self.ext.EXTERNAL_IDS:
            self.assertIn(eid, snap['logs']['engine_workers'])
        self.assertEqual(snap['workers']['gsv5']['fallbacks'], ['fb'])
        self.assertEqual(snap['recent_tasks'][0]['rtf'], 0.4)
        self.assertEqual(snap['fallbacks'][0]['engine'], 'cosyvoice')
        self.assertEqual(snap['index25_vllm'], fake_vllm)
        self.assertIn('device', snap)
        self.assertIn('model', snap)
        self.assertIn('resident', snap)
        self.assertIn('warmup', snap)
        self.assertIn('engines', snap)

    def test_diagnostics_is_local_only_like_system(self):
        for path in ('/api/diagnostics', '/api/system'):
            decision = auth_guard.http_decision(
                client_ip='192.168.1.20', host='192.168.1.10:51701',
                origin='', method='GET', path=path, app_token_ok=False,
                auth_enabled=False, api_key_configured=False, api_key_ok=False,
            )
            self.assertIsNotNone(decision, path)
            self.assertEqual(decision[0], 403, path)
            self.assertNotIn(path, auth_guard.REMOTE_PATHS)


if __name__ == '__main__':
    unittest.main()
