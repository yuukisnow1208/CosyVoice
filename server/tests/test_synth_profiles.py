"""Unit tests for per-engine synth profiles and native worker streaming.

Pure helpers and the engine client run under any Python; worker/torch tests
need the project venv (``.venv/Scripts/python.exe``) and skip without torch.
"""
import asyncio
import io
import json
import os
import re
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import contextlib
from types import SimpleNamespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

SERVER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKERS_DIR = os.path.join(SERVER_DIR, 'engine_workers')
for _p in (SERVER_DIR, WORKERS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import synth_profiles as sp  # noqa: E402
import engines as ext  # noqa: E402

try:
    import numpy as np
    import torch
    import torchaudio
except Exception:  # noqa: BLE001
    np = None
    torch = None
    torchaudio = None


def _frame(payload: bytes) -> bytes:
    return len(payload).to_bytes(4, 'big') + payload


def _parse_frames(raw: bytes):
    """Parse a complete stream including terminator; fail on trailing bytes."""
    out = []
    pos = 0
    while True:
        if pos + 4 > len(raw):
            raise AssertionError('truncated frame header at {}'.format(pos))
        size = int.from_bytes(raw[pos:pos + 4], 'big')
        pos += 4
        if size == 0:
            break
        if pos + size > len(raw):
            raise AssertionError('truncated frame payload at {}'.format(pos))
        out.append(raw[pos:pos + size])
        pos += size
    if pos != len(raw):
        raise AssertionError('trailing bytes after terminator')
    return out


class _TempRefMixin:
    def make_ref(self, name='prompt.wav'):
        d = tempfile.mkdtemp(prefix='synth-profile-')
        self.addCleanup(lambda: __import__('shutil').rmtree(d, ignore_errors=True))
        path = os.path.join(d, name)
        with open(path, 'wb') as f:
            f.write(b'RIFF')
        return d, path


class SynthProfilesTests(unittest.TestCase):
    def test_profiles_modes_and_flags(self):
        expected = {
            'cosyvoice': ('sentence', True, False, True),
            'voxcpm': ('sentence', True, False, False),
            'index25': ('native', False, True, False),
            'gsv5': ('native', False, True, False),
            'volc': ('cloud', False, False, True),
            'ali': ('cloud', False, False, True),
            'minimax': ('cloud', False, False, False),
        }
        for eid, (mode, trim_fade, streaming, markup) in expected.items():
            with self.subTest(eid=eid):
                prof = sp.get_synth_profile(eid)
                self.assertEqual(prof['mode'], mode)
                self.assertEqual(prof['trim_fade'], trim_fade)
                self.assertEqual(prof['streaming'], streaming)
                self.assertEqual(prof['markup'], markup)
                self.assertEqual(sp.is_native_long_text(eid), mode == 'native')
                self.assertEqual(sp.is_worker_streaming(eid), streaming)

    def test_profile_lookup_normalizes_and_falls_back(self):
        self.assertEqual(sp.get_synth_profile(' Index25 ')['mode'], 'native')
        self.assertEqual(sp.get_synth_profile('')['mode'], 'sentence')
        self.assertEqual(sp.get_synth_profile('unknown')['mode'], 'sentence')
        self.assertEqual(sp.get_synth_profile('unknown')['markup'], True)

    def test_native_pause_params(self):
        self.assertEqual(sp.native_pause_params('index25', 0.35), {'interval_silence': 350})
        self.assertEqual(sp.native_pause_params('index25', 0.1234), {'interval_silence': 123})
        self.assertEqual(sp.native_pause_params('index25', 5.0), {'interval_silence': 2000})
        self.assertEqual(sp.native_pause_params('index25', 0), {})
        self.assertEqual(sp.native_pause_params('index25', -1), {})
        self.assertEqual(sp.native_pause_params('index25', None), {})
        self.assertEqual(sp.native_pause_params('index25', 'bogus'), {})
        self.assertEqual(sp.native_pause_params('gsv5', 0.25), {'fragment_interval': 0.25})
        self.assertEqual(sp.native_pause_params('gsv5', 0.12345), {'fragment_interval': 0.123})
        self.assertEqual(sp.native_pause_params('gsv5', 2.5), {'fragment_interval': 1.0})
        self.assertEqual(sp.native_pause_params('gsv5', 0), {})
        self.assertEqual(sp.native_pause_params('cosyvoice', 0.5), {})
        self.assertEqual(sp.native_pause_params('voxcpm', 0.5), {})
        self.assertEqual(sp.native_pause_params('volc', 0.5), {})

    def test_sanitize_markup_keeps_cosyvoice_untouched(self):
        text = '<strong>你好</strong>[laughter][happy]世界'
        self.assertEqual(sp.sanitize_markup_for_engine('cosyvoice', text), (text, []))
        self.assertEqual(sp.sanitize_markup_for_engine('volc', text), (text, []))
        self.assertEqual(sp.sanitize_markup_for_engine('ali', text), (text, []))

    def test_sanitize_markup_strips_known_tokens_for_local_non_markup(self):
        text = '<strong>你好</strong>，[laughter]世界！[happy]'
        clean, ignored = sp.sanitize_markup_for_engine('index25', text)
        self.assertEqual(clean, '你好，世界！')
        self.assertEqual(ignored, ['<strong>', '</strong>', '[laughter]', '[happy]'])
        clean, ignored = sp.sanitize_markup_for_engine('gsv5', '<laughter/>测试[breath]')
        self.assertEqual(clean, '测试')
        self.assertEqual(ignored, ['<laughter/>', '[breath]'])
        clean, ignored = sp.sanitize_markup_for_engine('voxcpm', '<strong/>测试')
        self.assertEqual(clean, '测试')
        self.assertEqual(ignored, ['<strong/>'])
        clean, ignored = sp.sanitize_markup_for_engine('minimax', '[happy]测试')
        self.assertEqual(clean, '测试')
        self.assertEqual(ignored, ['[happy]'])

    def test_sanitize_markup_preserves_plain_brackets_and_pronunciation(self):
        text = '见[1]和[注]：<词|zhong4>，还有[普通文本]'
        self.assertEqual(sp.sanitize_markup_for_engine('index25', text), (text, []))
        text = '他说<词|zhong4>[sigh]后[2]离开'
        clean, ignored = sp.sanitize_markup_for_engine('gsv5', text)
        self.assertEqual(clean, '他说<词|zhong4>后[2]离开')
        self.assertEqual(ignored, ['[sigh]'])

    def test_sanitize_markup_dedupes_in_first_seen_order(self):
        clean, ignored = sp.sanitize_markup_for_engine(
            'index25', '[happy]甲[sad]乙[happy]丙[sad]')
        self.assertEqual(clean, '甲乙丙')
        self.assertEqual(ignored, ['[happy]', '[sad]'])
        self.assertEqual(sp.sanitize_markup_for_engine('index25', ''), ('', []))
        self.assertEqual(sp.sanitize_markup_for_engine('index25', '   '), ('   ', []))

    def test_known_tokens_match_typescript_markup_source(self):
        ts_path = os.path.join(SERVER_DIR, '..', '..', 'studio', 'electron', 'cloud', 'markup.ts')
        if not os.path.isfile(ts_path):
            self.skipTest('studio markup.ts not present next to backend')
        with open(ts_path, encoding='utf-8') as f:
            src = f.read()
        tokens = set()
        for m in re.finditer(r"'(\[[^'\n]+\]|<[^'\n]+>)'", src):
            tok = m.group(1)
            pair = re.match(r'^<([A-Za-z]+)></\1>$', tok)
            if pair:
                tokens.add('<{}>'.format(pair.group(1)))
                tokens.add('</{}>'.format(pair.group(1)))
            else:
                tokens.add(tok)
        tokens.update({'<strong/>', '<laughter/>'})
        # Comment mentions like '<strong></strong>' normalize to the same pair.
        self.assertEqual(tokens, sp._KNOWN_TOKENS)


class PcmProtocolTests(unittest.TestCase):
    def test_read_exact_and_clean_eof(self):
        r = io.BytesIO(b'abcd').read
        self.assertEqual(sp.read_exact(r, 4), b'abcd')
        self.assertEqual(sp.read_exact(r, 4, allow_eof=True), b'')
        with self.assertRaises(EOFError):
            sp.read_exact(io.BytesIO(b'').read, 4, allow_eof=False)
        with self.assertRaises(EOFError):
            sp.read_exact(io.BytesIO(b'ab').read, 4, allow_eof=True)

    def test_iter_pcm_frames_reads_frames_across_partial_reads(self):
        payloads = [b'abc', b'', b'defgh', b'\x00\x01']
        stream = b''.join(_frame(p) for p in payloads if p) + b'\x00\x00\x00\x00'
        out = list(sp.iter_pcm_frames(io.BytesIO(stream).read, chunk_size=2))
        self.assertEqual(b''.join(out), b'abcdefgh\x00\x01')
        self.assertTrue(all(len(c) <= 2 for c in out))

    def test_iter_pcm_frames_empty_stream_terminates(self):
        self.assertEqual(list(sp.iter_pcm_frames(io.BytesIO(b'\x00\x00\x00\x00').read)), [])

    def test_iter_pcm_frames_requires_terminator(self):
        with self.assertRaises(EOFError):
            list(sp.iter_pcm_frames(io.BytesIO(_frame(b'abcd')).read))
        with self.assertRaises(EOFError):
            list(sp.iter_pcm_frames(io.BytesIO(b'').read))
        with self.assertRaises(EOFError):
            list(sp.iter_pcm_frames(io.BytesIO(b'\x00\x00').read))
        with self.assertRaises(EOFError):
            list(sp.iter_pcm_frames(io.BytesIO(
                b'\x00\x00\x00\x05abc').read))


class _StubStreamHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    disable_nagle_algorithm = True
    mode = 'ok'
    last_body = None

    def log_message(self, fmt, *args):  # noqa: A003
        pass

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get('Content-Length') or 0)
        body = self.rfile.read(length)
        type(self).last_body = json.loads(body.decode('utf-8'))
        self.close_connection = True
        if self.mode == 'error':
            data = json.dumps({'error': 'reference audio missing'}).encode('utf-8')
            self.send_response(500)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        payloads = [b'\x00\x80\xff\xff\x00\x00\x01\x00\xff\x7f']
        if self.mode == 'ok_two':
            payloads = [b'\x00\x80\x00\x00', b'\xff\x7f']
        elif self.mode == 'odd':
            payloads = [b'\x01\x00\x03']
        self.send_response(200)
        self.send_header('Content-Type', 'application/octet-stream')
        self.send_header('X-Sample-Rate', '22050')
        self.send_header('Connection', 'close')
        self.end_headers()
        for p in payloads:
            self.wfile.write(_frame(p))
            self.wfile.flush()
        if self.mode != 'drop':
            self.wfile.write(b'\x00\x00\x00\x00')
            self.wfile.flush()


@unittest.skipIf(torch is None, 'requires project venv with torch')
class EngineClientStreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(('127.0.0.1', 0), _StubStreamHandler)
        cls.srv.daemon_threads = True
        cls.thread = threading.Thread(
            target=cls.srv.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        cls.thread.start()
        cls.port = cls.srv.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        _StubStreamHandler.mode = 'ok'
        _StubStreamHandler.last_body = None
        self.patcher = mock.patch.object(
            ext, 'ensure_worker',
            return_value={'port': self.port, 'health': {'sample_rate': 22050}})
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        if 'index25' not in ext.SPEC_BY_ID:
            self.skipTest('provider manifest missing index25')

    def test_stream_yields_float_tensors_from_framed_pcm(self):
        items = list(ext.synth_stream('index25', {'text': '你好'}))
        self.assertEqual(len(items), 1)
        tensor, sr = items[0]
        self.assertEqual(sr, 22050)
        self.assertEqual(tuple(tensor.shape), (1, 5))
        expected = torch.tensor([[-32768, -1, 0, 1, 32767]], dtype=torch.float32) / 32768.0
        self.assertTrue(torch.allclose(tensor, expected))
        self.assertIs(_StubStreamHandler.last_body.get('stream'), True)
        self.assertEqual(_StubStreamHandler.last_body.get('text'), '你好')

    def test_stream_yields_one_tensor_per_worker_frame(self):
        _StubStreamHandler.mode = 'ok_two'
        items = list(ext.synth_stream('index25', {'text': 'hi'}))
        self.assertEqual([tuple(t.shape) for t, _ in items], [(1, 2), (1, 1)])
        self.assertTrue(torch.allclose(
            items[0][0], torch.tensor([[-1.0, 0.0]], dtype=torch.float32)))
        self.assertTrue(torch.allclose(
            items[1][0], torch.tensor([[32767 / 32768.0]], dtype=torch.float32)))

    def test_stream_trims_odd_payload_byte(self):
        _StubStreamHandler.mode = 'odd'
        items = list(ext.synth_stream('index25', {'text': 'hi'}))
        self.assertEqual(len(items), 1)
        self.assertEqual(tuple(items[0][0].shape), (1, 1))
        self.assertTrue(torch.allclose(
            items[0][0], torch.tensor([[1 / 32768.0]], dtype=torch.float32)))

    def test_stream_missing_terminator_reports_interrupted(self):
        _StubStreamHandler.mode = 'drop'
        with self.assertRaises(RuntimeError) as ctx:
            list(ext.synth_stream('index25', {'text': 'hi'}))
        self.assertIn('音频流中断', str(ctx.exception))

    def test_stream_http_error_maps_worker_detail(self):
        _StubStreamHandler.mode = 'error'
        with self.assertRaises(RuntimeError) as ctx:
            list(ext.synth_stream('index25', {'text': 'hi'}))
        msg = str(ctx.exception)
        self.assertIn('合成失败', msg)
        self.assertIn('reference audio missing', msg)

    def test_stream_unknown_engine_raises(self):
        with self.assertRaises(ext.EngineUnavailable):
            list(ext.synth_stream('nope', {'text': 'hi'}))


def _quiet_handler(module):
    class Quiet(module.Handler):
        def log_message(self, fmt, *args):  # noqa: A003
            pass
    return Quiet


def _start_worker_server(handler_cls):
    srv = ThreadingHTTPServer(('127.0.0.1', 0), handler_cls)
    srv.daemon_threads = True
    t = threading.Thread(
        target=srv.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
    t.start()
    return srv, t, srv.server_address[1]


def _stop_worker_server(srv, thread):
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=2)


def _post_json(port, payload):
    req = urllib.request.Request(
        'http://127.0.0.1:{}/synth'.format(port),
        data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers={'Content-Type': 'application/json'}, method='POST')
    return urllib.request.urlopen(req, timeout=10)


@unittest.skipIf(torch is None, 'requires project venv with torch')
class Index25WorkerStreamTests(_TempRefMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import index25_worker as worker
        cls.worker = worker
        cls.srv, cls.thread, cls.port = _start_worker_server(_quiet_handler(worker))

    @classmethod
    def tearDownClass(cls):
        _stop_worker_server(cls.srv, cls.thread)

    def setUp(self):
        w = self.worker
        self._orig_model = w.MODEL
        self._orig_state = dict(w.STATE)
        self._orig_print = w.traceback.print_exc
        w.traceback.print_exc = lambda: None
        w.STATE.update(state='ready', error='', sample_rate=22050)
        self.addCleanup(self._restore)
        self.ref_dir, self.ref = self.make_ref('ref.wav')

    def _restore(self):
        w = self.worker
        w.MODEL = self._orig_model
        w.STATE.clear()
        w.STATE.update(self._orig_state)
        w.traceback.print_exc = self._orig_print

    def _install(self, items):
        class FakeModel:
            qwen_emo = None

            def __init__(self):
                self.calls = []

            def infer(self, **kwargs):
                self.calls.append(kwargs)
                if kwargs.get('stream_return'):
                    yield from items
                return (22050, np.zeros(4, dtype=np.int16))

        fake = FakeModel()
        self.worker.MODEL = fake
        return fake

    def test_stream_http_framed_pcm_with_lag_and_trailing_silence_drop(self):
        if np is None:
            self.skipTest('requires numpy')
        wav1 = torch.tensor([[0.0, 123.0, -32767.0, 32767.0]], dtype=torch.float32)
        silence = torch.zeros((1, 2), dtype=torch.float32)
        wav2 = torch.tensor([[7.0, -7.0]], dtype=torch.float32)
        trailing = torch.zeros((1, 3), dtype=torch.float32)
        fake = self._install([wav1, silence, wav2, trailing])
        payload = {'stream': True, 'text': '你好', 'spk_audio_prompt': self.ref,
                   'interval_silence': 250}
        with _post_json(self.port, payload) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get('Content-Type'), 'application/octet-stream')
            self.assertEqual(resp.headers.get('X-Sample-Rate'), '22050')
            self.assertIn('close', (resp.headers.get('Connection') or '').lower())
            self.assertIsNone(resp.headers.get('Content-Length'))
            raw = resp.read()
        frames = _parse_frames(raw)
        expected = [
            np.array([0, 123, -32767, 32767], dtype='<i2').tobytes(),
            np.zeros(2, dtype='<i2').tobytes(),
            np.array([7, -7], dtype='<i2').tobytes(),
        ]
        self.assertEqual(frames, expected)
        self.assertEqual(len(fake.calls), 1)
        call = fake.calls[0]
        self.assertIs(call.get('stream_return'), True)
        self.assertEqual(call.get('interval_silence'), 250)
        self.assertEqual(call.get('spk_audio_prompt'), self.ref)
        self.assertEqual(call.get('lang'), 'zh')

    def test_stream_ignores_non_tensor_items(self):
        wav1 = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
        wav2 = torch.tensor([[3.0]], dtype=torch.float32)
        self._install([wav1, [wav1], wav2])
        payload = {'stream': True, 'text': 'hi', 'spk_audio_prompt': self.ref, 'lang': 'en'}
        with _post_json(self.port, payload) as resp:
            raw = resp.read()
        frames = _parse_frames(raw)
        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0], np.array([1, 2], dtype='<i2').tobytes())
        self.assertEqual(frames[1], np.array([3], dtype='<i2').tobytes())

    def test_stream_only_silence_raises(self):
        self._install([torch.zeros((1, 4), dtype=torch.float32)])
        kwargs, meta = self.worker._infer_args(
            {'text': 'hi', 'spk_audio_prompt': self.ref, 'lang': 'en'})
        with self.assertRaises(RuntimeError) as ctx:
            list(self.worker._stream_chunks(kwargs, meta))
        self.assertIn('no audio', str(ctx.exception))

    def test_stream_validation_error_returns_json_before_headers(self):
        self._install([])
        for payload, needle in [
            ({'stream': True, 'text': ' ', 'spk_audio_prompt': self.ref}, 'text is empty'),
            ({'stream': True, 'text': 'hi', 'spk_audio_prompt': self.ref + '.missing'},
             'reference audio missing'),
        ]:
            with self.subTest(needle=needle):
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    _post_json(self.port, payload)
                err = ctx.exception
                self.assertEqual(err.code, 500)
                self.assertTrue(
                    (err.headers.get('Content-Type') or '').startswith('application/json'))
                body = json.loads(err.read().decode('utf-8'))
                self.assertIn(needle, body.get('error') or '')
                err.close()


@unittest.skipIf(torch is None, 'requires project venv with torch')
class Gsv5WorkerStreamTests(_TempRefMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import gsv5_worker as worker
        cls.worker = worker
        cls.srv, cls.thread, cls.port = _start_worker_server(_quiet_handler(worker))

    @classmethod
    def tearDownClass(cls):
        _stop_worker_server(cls.srv, cls.thread)

    def setUp(self):
        w = self.worker
        self._orig_obj = w.TTS_OBJ
        self._orig_state = dict(w.STATE)
        self._orig_print = w.traceback.print_exc
        w.traceback.print_exc = lambda: None
        w.STATE.update(state='ready', error='', sample_rate=48000)
        self.addCleanup(self._restore)
        self.ref_dir, self.ref = self.make_ref('ref.wav')

    def _restore(self):
        w = self.worker
        w.TTS_OBJ = self._orig_obj
        w.STATE.clear()
        w.STATE.update(self._orig_state)
        w.traceback.print_exc = self._orig_print

    def _install(self, outputs):
        class FakeTTS:
            def __init__(self):
                self.inputs = None

            def run(self, inputs):
                self.inputs = dict(inputs)
                for item in outputs:
                    yield item

        fake = FakeTTS()
        self.worker.TTS_OBJ = fake
        return fake

    def test_stream_http_fragment_mode_and_pcm16_conversion(self):
        if np is None:
            self.skipTest('requires numpy')
        fake = self._install([
            (48000, np.array([0.0, 0.5, -0.5], dtype=np.float32)),
            (48000, np.array([100, -100], dtype=np.int16)),
        ])
        payload = {
            'stream': True, 'text': '你好[1]', 'ref_audio_path': self.ref,
            'prompt_text': '样本', 'prompt_lang': 'zh', 'text_lang': 'zh',
            'fragment_interval': 0.25, 'text_split_method': 'cut3',
        }
        with _post_json(self.port, payload) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get('Content-Type'), 'application/octet-stream')
            self.assertEqual(resp.headers.get('X-Sample-Rate'), '48000')
            self.assertIn('close', (resp.headers.get('Connection') or '').lower())
            self.assertIsNone(resp.headers.get('Content-Length'))
            raw = resp.read()
        frames = _parse_frames(raw)
        self.assertEqual(frames, [
            np.array([0, 16383, -16383], dtype='<i2').tobytes(),
            np.array([100, -100], dtype='<i2').tobytes(),
        ])
        self.assertIsNotNone(fake.inputs)
        self.assertIs(fake.inputs.get('return_fragment'), True)
        self.assertIs(fake.inputs.get('streaming_mode'), False)
        self.assertEqual(fake.inputs.get('fragment_interval'), 0.25)
        self.assertEqual(fake.inputs.get('text_split_method'), 'cut3')
        self.assertEqual(fake.inputs.get('text'), '你好[1]')

    def test_stream_empty_output_raises(self):
        self._install([])
        inputs, meta = self.worker._prepare({
            'text': '你好', 'ref_audio_path': self.ref, 'prompt_text': '样本'})
        with self.assertRaises(RuntimeError) as ctx:
            list(self.worker._stream_chunks(inputs, meta))
        self.assertIn('no audio', str(ctx.exception))

    def test_stream_validation_error_returns_json_before_headers(self):
        self._install([])
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _post_json(self.port, {
                'stream': True, 'text': '你好', 'ref_audio_path': self.ref, 'prompt_text': ''})
        err = ctx.exception
        self.assertEqual(err.code, 500)
        self.assertTrue((err.headers.get('Content-Type') or '').startswith('application/json'))
        body = json.loads(err.read().decode('utf-8'))
        self.assertIn('参考文本', body.get('error') or '')
        err.close()

    def test_out_of_range_reference_returns_json_before_headers(self):
        import wave
        long_ref = os.path.join(self.ref_dir, 'long.wav')
        with wave.open(long_ref, 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b'\x01\x00' * (16000 * 12))
        self._install([])
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _post_json(self.port, {
                'stream': True, 'text': '你好', 'ref_audio_path': long_ref, 'prompt_text': '样本'})
        err = ctx.exception
        self.assertEqual(err.code, 500)
        self.assertTrue((err.headers.get('Content-Type') or '').startswith('application/json'))
        body = json.loads(err.read().decode('utf-8'))
        self.assertIn('3~10', body.get('error') or '')
        err.close()

    def test_model_error_before_first_fragment_returns_json(self):
        class BoomTTS:
            def run(self, inputs):
                raise RuntimeError('boom ref')
                yield  # pragma: no cover
        self.worker.TTS_OBJ = BoomTTS()
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _post_json(self.port, {
                'stream': True, 'text': '你好', 'ref_audio_path': self.ref, 'prompt_text': '样本'})
        err = ctx.exception
        self.assertEqual(err.code, 500)
        self.assertTrue((err.headers.get('Content-Type') or '').startswith('application/json'))
        body = json.loads(err.read().decode('utf-8'))
        self.assertIn('boom ref', body.get('error') or '')
        err.close()


@unittest.skipIf(torch is None, 'requires project venv with torch')
class BuildGenProfileTests(_TempRefMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app as backend_app
        cls.app = backend_app
        cls.ext = backend_app.ext
        for eid in ('index25', 'gsv5', 'voxcpm'):
            if eid not in cls.ext.SPEC_BY_ID:
                raise unittest.SkipTest('provider manifest missing ' + eid)

    def setUp(self):
        self.dir, self.prompt = self.make_ref('prompt.wav')
        self.voice = {
            'id': 'v', 'name': '测试', 'dir': self.dir, 'prompt_text': '样本',
            'prompt_lang': 'auto', 'duration': 5.0, 'engine': 'voxcpm',
        }
        p = mock.patch.object(self.ext, 'resolve_config', return_value={'variant': 'v5dev'})
        p.start()
        self.addCleanup(p.stop)

    def _text(self):
        return '第一句。第二句。'

    def test_index25_native_single_streaming_request(self):
        seen = []

        def fake_stream(eid, payload):
            seen.append((eid, dict(payload)))
            yield torch.tensor([[0.25, -0.25]], dtype=torch.float32), 22050
            yield torch.tensor([[0.5]], dtype=torch.float32), 22050

        with mock.patch.object(self.ext, 'synth_stream', side_effect=fake_stream), \
                mock.patch.object(self.ext, 'synth_sentence', side_effect=AssertionError('must not split')):
            items = list(self.app._build_gen_external(
                '<strong>你好</strong>，世界。', self.voice,
                {'engine': 'index25', 'sentence_pause': 0.35}, 'index25'))
        self.assertEqual(len(seen), 1)
        eid, payload = seen[0]
        self.assertEqual(eid, 'index25')
        self.assertEqual(payload['text'], '你好，世界。')
        self.assertEqual(payload['interval_silence'], 350)
        self.assertEqual(payload['spk_audio_prompt'], self.prompt)
        kinds = []
        for item in items:
            self.assertEqual(item[0], 'chunk')
            self.assertEqual(item[1], 0)
            self.assertEqual(item[2], 1)
            self.assertEqual(item[3], '你好，世界。')
            self.assertEqual(tuple(item[4].shape), (1, 2 if not kinds else 1))
            kinds.append(item[0])
        self.assertEqual(len(kinds), 2)

    def test_gsv5_native_pause_and_markup_preserve_aliases(self):
        seen = []

        def fake_stream(eid, payload):
            seen.append((eid, dict(payload)))
            yield torch.zeros((1, 3), dtype=torch.float32), 48000

        with mock.patch.object(self.ext, 'synth_stream', side_effect=fake_stream):
            items = list(self.app._build_gen_external(
                '见[1]说[sigh]好', self.voice,
                {'engine': 'gsv5', 'sentence_pause': 0.2}, 'gsv5'))
        self.assertEqual(len(seen), 1)
        eid, payload = seen[0]
        self.assertEqual(eid, 'gsv5')
        self.assertEqual(payload['text'], '见[1]说好')
        self.assertEqual(payload['ref_audio_path'], self.prompt)
        self.assertEqual(payload['prompt_text'], '样本')
        self.assertAlmostEqual(payload['fragment_interval'], 0.2)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0][0], 'chunk')

    def test_native_zero_pause_keeps_configured_native_value(self):
        seen = []

        def fake_stream(eid, payload):
            seen.append((eid, dict(payload)))
            yield torch.zeros((1, 2), dtype=torch.float32), 22050

        with mock.patch.object(self.ext, 'synth_stream', side_effect=fake_stream):
            list(self.app._build_gen_external(
                '你好', self.voice,
                {'engine': 'index25', 'sentence_pause': 0, 'interval_silence': 400}, 'index25'))
        self.assertEqual(seen[0][1]['interval_silence'], 400)

    def test_native_empty_stream_raises_no_audio(self):
        with mock.patch.object(self.ext, 'synth_stream', return_value=iter(())):
            with self.assertRaises(RuntimeError) as ctx:
                list(self.app._build_gen_external(
                    '你好', self.voice, {'engine': 'index25'}, 'index25'))
        self.assertIn('没有返回音频', str(ctx.exception))

    def test_voxcpm_keeps_sentence_split_and_gaps(self):
        calls = []

        def fake_sentence(eid, payload):
            calls.append(dict(payload))
            return torch.full((1, 1000), 0.5, dtype=torch.float32), 48000

        with mock.patch.object(self.app, 'split_sentences', return_value=['第一句。', '第二句。']), \
                mock.patch.object(self.ext, 'synth_sentence', side_effect=fake_sentence), \
                mock.patch.object(self.ext, 'synth_stream', side_effect=AssertionError('must not stream')):
            items = list(self.app._build_gen_external(
                '第一句。第二句。', self.voice, {'engine': 'voxcpm'}, 'voxcpm'))
        self.assertEqual([c['text'] for c in calls], ['第一句。', '第二句。'])
        self.assertEqual([i[0] for i in items], ['speech', 'gap', 'speech'])
        self.assertEqual(items[0][1:4], (0, 2, '第一句。'))
        self.assertEqual(items[1][1:4], (0, 2, '第一句。'))
        self.assertEqual(items[2][1:4], (1, 2, '第二句。'))
        self.assertGreater(items[1][4].shape[1], 0)
        self.assertIs(self.ext.SPEC_BY_ID['voxcpm']['builtin'], False)

    def test_external_payload_carries_fixed_sentence_seed(self):
        seen = []

        def fake_stream(eid, payload):
            seen.append(dict(payload))
            yield torch.zeros((1, 2), dtype=torch.float32), 22050

        with mock.patch.object(self.ext, 'synth_stream', side_effect=fake_stream):
            list(self.app._build_gen_external(
                '你好', self.voice,
                {'engine': 'index25', 'seed': 99, 'fixed_sentence_seed': False}, 'index25'))
        self.assertEqual(seen[0]['seed'], 99)
        self.assertIs(seen[0]['fixed_sentence_seed'], False)

        seen.clear()
        with mock.patch.object(self.ext, 'synth_stream', side_effect=fake_stream):
            list(self.app._build_gen_external(
                '你好', self.voice,
                {'engine': 'gsv5', 'seed': 7}, 'gsv5'))
        self.assertEqual(seen[0]['seed'], 7)
        self.assertIs(seen[0]['fixed_sentence_seed'], True)

        calls = []

        def fake_sentence(eid, payload):
            calls.append(dict(payload))
            return torch.zeros((1, 100), dtype=torch.float32), 48000

        with mock.patch.object(self.app, 'split_sentences', return_value=['甲。', '乙。']), \
                mock.patch.object(self.ext, 'synth_sentence', side_effect=fake_sentence):
            list(self.app._build_gen_external(
                '甲。乙。', self.voice,
                {'engine': 'voxcpm', 'seed': 55, 'fixed_sentence_seed': False}, 'voxcpm'))
        self.assertEqual([c['seed'] for c in calls], [55, 55])
        self.assertEqual([c['fixed_sentence_seed'] for c in calls], [False, False])


class Gsv5ReferenceFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch is None:
            raise unittest.SkipTest('requires project venv with torch')
        import app as backend_app
        cls.app = backend_app

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='gsv5-ref-')
        self.addCleanup(self.tmp.cleanup)
        self.old_user = self.app.USER_DIR
        self.app.USER_DIR = self.tmp.name
        self.addCleanup(lambda: setattr(self.app, 'USER_DIR', self.old_user))

    def _make_wav(self, seconds, rate=24000):
        import wave
        path = os.path.join(self.tmp.name, 'prompt_%s.wav' % seconds)
        with wave.open(path, 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(b'\x01\x00' * int(seconds * rate))
        return path

    def test_proportional_prompt_text_slicing_is_removed(self):
        self.assertFalse(hasattr(self.app, '_slice_prompt_text'))

    def test_over_limit_reference_is_rejected_without_slicing(self):
        wav = self._make_wav(12.0)
        text = '在声音的世界里，每一种音色都有自己的温度。' * 4
        spec = {'id': 'gsv5', 'name': 'GPT-SoVITS V5', 'prompt_min_seconds': 3,
                'prompt_max_seconds': 10, 'prompt_auto_trim': True}
        with self.assertRaises(Exception) as ctx:
            self.app._fit_reference_for_engine(spec, wav, text)
        msg = str(ctx.exception)
        self.assertIn('上限 10', msg)
        self.assertIn('选择片段', msg)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, 'cache', 'prompt_refs')))

    def test_reference_within_limit_keeps_original_audio_and_text(self):
        wav = self._make_wav(8.0)
        text = '在声音的世界里，每一种音色都有自己的温度。' * 2
        spec = {'id': 'gsv5', 'name': 'GPT-SoVITS V5', 'prompt_min_seconds': 3,
                'prompt_max_seconds': 10, 'prompt_auto_trim': True}
        out, kept, duration = self.app._fit_reference_for_engine(spec, wav, text)
        self.assertEqual(out, wav)
        self.assertEqual(kept, text)
        self.assertAlmostEqual(duration, 8.0, places=1)

    def test_short_reference_is_rejected_for_gsv5(self):
        wav = self._make_wav(2.0)
        spec = {'id': 'gsv5', 'name': 'GPT-SoVITS V5', 'prompt_min_seconds': 3,
                'prompt_max_seconds': 10, 'prompt_auto_trim': True}
        with self.assertRaises(Exception) as ctx:
            self.app._fit_reference_for_engine(spec, wav, '样本')
        self.assertIn('下限 3', str(ctx.exception))

    def test_build_gen_rejects_overlong_reference_instead_of_trimming(self):
        wav = self._make_wav(12.0)
        d = os.path.dirname(wav)
        voice = {
            'id': 'v', 'name': '长样本', 'dir': d, 'prompt_text': '第一句话。第二句话。第三句话。' * 10,
            'prompt_lang': 'auto', 'duration': 12.0, 'engine': 'gsv5',
        }
        os.replace(wav, os.path.join(d, 'prompt.wav'))
        seen = []

        def fake_stream(eid, payload):
            seen.append(dict(payload))
            yield torch.zeros((1, 2), dtype=torch.float32), 48000

        with mock.patch.object(self.app.ext, 'resolve_config', return_value={'variant': 'v5dev'}), \
                mock.patch.object(self.app.ext, 'synth_stream', side_effect=fake_stream):
            with self.assertRaises(Exception) as ctx:
                list(self.app._build_gen_external('你好', voice, {'engine': 'gsv5'}, 'gsv5'))
        self.assertIn('上限 10', str(ctx.exception))
        self.assertEqual(seen, [])

    def test_clone_rejects_overlong_reference_without_leaving_voice(self):
        import wave
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(b'\x01\x00' * int(12.0 * 24000))
        fake = SimpleNamespace(file=io.BytesIO(buf.getvalue()))
        with self.assertRaises(Exception) as ctx:
            asyncio.run(self.app.clone(
                wav=fake, prompt_text='原参考文本', name='长样本', tags='',
                origin='', engine='gsv5', prompt_lang='auto'))
        self.assertIn('audio too long', str(ctx.exception))
        vdir = os.path.join(self.tmp.name, 'voices')
        leftovers = [x for x in os.listdir(vdir) if os.path.isdir(os.path.join(vdir, x))]
        self.assertEqual(leftovers, [])


class FixedSentenceSeedTests(_TempRefMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app as backend_app
        cls.app = backend_app

    def setUp(self):
        self.dir, self.prompt = self.make_ref('prompt.wav')

    def test_parse_params_defaults_and_override(self):
        with mock.patch.dict(self.app.service_cfg['gen_defaults'], {'fixed_sentence_seed': True}, clear=False):
            self.assertIs(self.app._parse_params({})['fixed_sentence_seed'], True)
            self.assertIs(self.app._parse_params({'fixed_sentence_seed': False})['fixed_sentence_seed'], False)
        with mock.patch.dict(self.app.service_cfg['gen_defaults'], {'fixed_sentence_seed': False}, clear=False):
            self.assertIs(self.app._parse_params({})['fixed_sentence_seed'], False)
            self.assertIs(self.app._parse_params({'fixed_sentence_seed': True})['fixed_sentence_seed'], True)

    def test_cosyvoice_reseeds_per_sentence_only_when_enabled(self):
        import types

        class FakeEngine:
            supports_seed = True

            def __init__(self):
                self.calls = []

            def set_params(self, **kwargs):
                pass

            def synth(self, sent, prompt_text, prompt_wav, instruct='', speed=1.0, text_frontend=True):
                self.calls.append(sent)
                return [torch.rand(1, 4, dtype=torch.float32)]

        voice = {
            'id': 'v', 'name': '测试', 'dir': self.dir, 'prompt_text': '样本',
            'prompt_lang': 'auto', 'duration': 0.0,
        }

        def run(fixed):
            fake = FakeEngine()
            with mock.patch.object(self.app, 'engine', fake), \
                    mock.patch.object(self.app, 'model', types.SimpleNamespace(sample_rate=24000)), \
                    mock.patch.object(self.app, 'current_params', {}), \
                    mock.patch.object(self.app, 'split_sentences', return_value=['第一句。', '第二句。']), \
                    mock.patch.object(self.app, '_trim_edge_silence', side_effect=lambda x, *a, **k: x), \
                    mock.patch.object(self.app, '_fade_edges'):
                items = list(self.app._build_gen_cosyvoice(
                    '第一句。第二句。', voice,
                    {'seed': 1234, 'fixed_sentence_seed': fixed, 'sent_min_len': 18,
                     'text_frontend': False}))
            return fake.calls, [item[4] for item in items if item[0] == 'speech']

        calls, fixed_speech = run(True)
        self.assertEqual(calls, ['第一句。', '第二句。'])
        self.assertEqual(len(fixed_speech), 2)
        self.assertTrue(torch.equal(fixed_speech[0], fixed_speech[1]))

        _, free_speech = run(False)
        self.assertEqual(len(free_speech), 2)
        self.assertFalse(torch.equal(free_speech[0], free_speech[1]))

    @unittest.skipIf(torch is None, 'requires project venv with torch')
    def test_gsv5_worker_reseeds_per_fragment(self):
        import types
        import gsv5_worker as w
        orig_obj, orig_state = w.TTS_OBJ, dict(w.STATE)
        try:
            class FakeDecoder:
                def infer_panel(self, *args, **kwargs):
                    return float(torch.rand(1).item())

            class FakeTTS:
                def __init__(self):
                    self.t2s_model = types.SimpleNamespace(model=FakeDecoder())

                def run(self, inputs):
                    for _ in range(3):
                        yield 48000, np.array([self.t2s_model.model.infer_panel()], dtype='float32')

            def run(fixed):
                w.STATE.update(state='ready', error='', sample_rate=48000)
                w.TTS_OBJ = FakeTTS()
                torch.manual_seed(7)
                sr, raw = w._synth({'text': '你好', 'ref_audio_path': self.prompt,
                                    'prompt_text': '样本', 'seed': 42,
                                    'fixed_sentence_seed': fixed})
                self.assertEqual(sr, 48000)
                return np.frombuffer(raw, dtype='<i2')

            fixed_vals = run(True)
            self.assertEqual(len(fixed_vals), 3)
            self.assertEqual(len(set(fixed_vals.tolist())), 1)
            free_vals = run(False)
            self.assertGreater(len(set(free_vals.tolist())), 1)
            self.assertIsNone(w._FIXED_SEED)
        finally:
            w.TTS_OBJ, w.STATE = orig_obj, orig_state
            w._FIXED_SEED = None

    @unittest.skipIf(torch is None, 'requires project venv with torch')
    def test_index25_worker_reseeds_per_internal_segment(self):
        import types
        import index25_worker as w
        orig_model, orig_state = w.MODEL, dict(w.STATE)
        try:
            class FakeGPT:
                def inference_speech(self, *args, **kwargs):
                    return float(torch.rand(1).item())

            class FakeModel:
                qwen_emo = None

                def __init__(self):
                    self.gpt = FakeGPT()

                def infer(self, **kwargs):
                    if kwargs.get('stream_return'):
                        def gen():
                            for _ in range(3):
                                yield torch.tensor([[self.gpt.inference_speech() * 1000.0]], dtype=torch.float32)
                        return gen()
                    vals = [self.gpt.inference_speech() for _ in range(3)]
                    return 22050, (np.array(vals, dtype='float32') * 10000.0).astype('int16')

            def run(fixed):
                w.STATE.update(state='ready', error='', sample_rate=22050)
                w.MODEL = FakeModel()
                sr, raw = w._synth({'text': '你好', 'spk_audio_prompt': self.prompt,
                                    'seed': 42, 'fixed_sentence_seed': fixed})
                self.assertEqual(sr, 22050)
                return np.frombuffer(raw, dtype='<i2')

            fixed_vals = run(True)
            self.assertEqual(len(fixed_vals), 3)
            self.assertEqual(len(set(fixed_vals.tolist())), 1)
            free_vals = run(False)
            self.assertGreater(len(set(free_vals.tolist())), 1)
            self.assertIsNone(w._FIXED_SEED)
        finally:
            w.MODEL, w.STATE = orig_model, orig_state
            w._FIXED_SEED = None


class ModelsEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app as backend_app
        cls.app = backend_app

    def test_returns_disk_weights_and_engine_meta_under_ov(self):
        d = tempfile.mkdtemp(prefix='models-endpoint-')
        self.addCleanup(lambda: __import__('shutil').rmtree(d, ignore_errors=True))
        with open(os.path.join(d, 'llm.rl.pt'), 'wb') as f:
            f.write(b'\0' * 32)
        fake_engine = mock.Mock()
        fake_engine.is_ov = True
        fake_engine.kind = 'ov-igpu'
        with mock.patch.object(self.app, 'MODEL_DIR', d), \
                mock.patch.object(self.app, 'engine', fake_engine), \
                mock.patch.object(self.app.eng, 'ov_model_dir', return_value='/ov/model'):
            out = self.app.models()
        self.assertEqual(out['current'], self.app.current_model_id)
        self.assertTrue(out['fixed'])
        self.assertEqual(out['engine'], 'ov-igpu')
        self.assertTrue(out['ov_installed'])
        self.assertEqual([m['id'] for m in out['models']], ['llm.rl.pt'])

    def test_reports_ov_weights_missing_without_ov_model(self):
        d = tempfile.mkdtemp(prefix='models-endpoint-')
        self.addCleanup(lambda: __import__('shutil').rmtree(d, ignore_errors=True))
        fake_engine = mock.Mock()
        fake_engine.is_ov = False
        fake_engine.kind = 'torch'
        with mock.patch.object(self.app, 'MODEL_DIR', d), \
                mock.patch.object(self.app, 'engine', fake_engine), \
                mock.patch.object(self.app.eng, 'ov_model_dir', return_value=''):
            out = self.app.models()
        self.assertEqual(out['models'], [])
        self.assertFalse(out['fixed'])
        self.assertEqual(out['engine'], 'torch')
        self.assertFalse(out['ov_installed'])

    def test_auto_load_target_respects_last_transport(self):
        fn = self.app._auto_load_target
        self.assertEqual(fn(True, False, 'local', 'gsv5'), 'gsv5')
        self.assertEqual(fn(True, False, 'local', 'cosyvoice'), 'cosyvoice')
        self.assertEqual(fn(False, False, 'local', 'cosyvoice'), '')
        self.assertEqual(fn(True, True, 'local', 'cosyvoice'), '')
        self.assertEqual(fn(True, False, 'volc', 'cosyvoice'), '')
        self.assertEqual(fn(True, False, 'minimax', 'voxcpm'), '')
        self.assertEqual(fn(True, False, 'local', 'unknown-engine'), '')



class _FakeChoiceEngine:
    def __init__(self, kind='torch'):
        self.kind = kind
        self.model = None
        self.device = 'CPU'

    @property
    def is_ov(self):
        return self.kind.startswith('ov')


class _FakeLLM:
    def __init__(self):
        self.states = []
        self.moves = []
        self.evaluated = False

    def load_state_dict(self, sd, strict=True):
        self.states.append(sd)

    def to(self, dev):
        self.moves.append(dev)
        return self

    def eval(self):
        self.evaluated = True
        return self


class _FakeLoadedModel:
    def __init__(self):
        self.sample_rate = 24000
        self.model = SimpleNamespace(
            llm=_FakeLLM(),
            device=SimpleNamespace(type='cpu'),
        )


class _FakeBuildEngine(_FakeChoiceEngine):
    def __init__(self, kind='torch'):
        super().__init__(kind)
        self.ov_dir = ''

    def load_torch(self, model_dir, device_pref, resolve_device, fp16=False):
        self.kind = 'torch'
        self.model = _FakeLoadedModel()
        return 0.01

    def load_ov(self, ov_dir, kind):
        self.kind = kind
        self.ov_dir = ov_dir
        self.device = 'GPU / CPU'
        self.model = _FakeLoadedModel()
        return 0.01


class CosyModelChoiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app as backend_app
        cls.app = backend_app

    def _make_env(self, *, engine_kind='torch', local_engine='cosyvoice', current='llm.pt',
                  state_model='llm.pt', ov_dir='/ov/model', options=None,
                  model_present=True, engine=None):
        tmp = tempfile.mkdtemp(prefix='cosy-choice-')
        self.addCleanup(lambda: __import__('shutil').rmtree(tmp, ignore_errors=True))
        models_dir = os.path.join(tmp, 'models')
        user_dir = os.path.join(tmp, 'user')
        os.makedirs(models_dir)
        os.makedirs(user_dir)
        for name in ('llm.pt', 'llm.rl.pt'):
            with open(os.path.join(models_dir, name), 'wb') as f:
                f.write(b'\0' * 16)
        if state_model:
            with open(os.path.join(user_dir, 'model_state.json'), 'w', encoding='utf-8') as f:
                json.dump({'model_id': state_model}, f)
        fake_engine = engine or _FakeChoiceEngine(engine_kind)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(self.app, 'MODEL_DIR', models_dir))
        stack.enter_context(mock.patch.object(self.app, 'USER_DIR', user_dir))
        stack.enter_context(mock.patch.object(self.app, 'MODEL_ERROR', ''))
        stack.enter_context(mock.patch.object(self.app, 'engine', fake_engine))
        stack.enter_context(mock.patch.object(self.app, 'local_engine', local_engine))
        stack.enter_context(mock.patch.object(self.app, 'last_ov_kind', 'ov-igpu'))
        stack.enter_context(mock.patch.object(self.app, 'current_model_id', current))
        stack.enter_context(mock.patch.object(self.app, 'model', object() if model_present else None))
        stack.enter_context(mock.patch.object(
            self.app, 'warmup', {'state': 'idle', 'error': '', 'secs': 0.0, 't0': 0.0}))
        stack.enter_context(mock.patch.object(self.app, 'save_settings', lambda: None))
        stack.enter_context(mock.patch.object(
            self.app, 'resolve_device', return_value=SimpleNamespace(type='cpu')))
        stack.enter_context(mock.patch.object(self.app.eng, 'ov_model_dir', return_value=ov_dir))
        if options is None:
            options = [
                {'id': 'torch', 'available': True},
                {'id': 'ov-igpu', 'available': True},
                {'id': 'ov-npu', 'available': True},
                {'id': 'ov-cpu', 'available': True},
            ]
        stack.enter_context(mock.patch.object(self.app.eng, 'engine_options', return_value=options))
        stack.enter_context(mock.patch.object(self.app.ext, 'status_by_id', return_value={}))
        return {
            'models_dir': models_dir,
            'user_dir': user_dir,
            'engine': fake_engine,
        }

    def _read_state(self, env):
        with open(os.path.join(env['user_dir'], 'model_state.json'), encoding='utf-8') as f:
            return json.load(f)

    def _patch_loader(self, env):
        build_calls = []
        drop_calls = []

        def fake_drop(stop_ext=False):
            drop_calls.append(bool(stop_ext))
            env['engine'].model = None
            self.app.model = None

        def fake_build(preferred_model=''):
            build_calls.append(preferred_model)
            self.app.model = object()
            env['engine'].model = self.app.model
            if env['engine'].is_ov:
                self.app.current_model_id = 'openvino-fp16'
            else:
                self.app.current_model_id = preferred_model or 'llm.rl.pt'
                if preferred_model:
                    self.app._write_model_state(preferred_model)

        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(self.app, '_drop_model', side_effect=fake_drop))
        stack.enter_context(mock.patch.object(self.app, 'build_model', side_effect=fake_build))
        return build_calls, drop_calls

    def test_base_to_ov_to_rl_rebuilds_once_and_ov_keeps_preference(self):
        env = self._make_env(engine_kind='torch', current='llm.pt', state_model='llm.pt')
        build_calls, drop_calls = self._patch_loader(env)

        out_ov = self.app.choose_cosyvoice_model('ov')
        self.assertEqual(build_calls, [''])
        self.assertEqual(drop_calls, [True])
        self.assertEqual(env['engine'].kind, 'ov-igpu')
        self.assertEqual(out_ov['engine'], 'ov-igpu')
        self.assertEqual(out_ov['current'], 'openvino-fp16')
        self.assertEqual(self.app.local_engine, 'cosyvoice')
        # OV selection must not replace the saved Base/RL preference.
        self.assertEqual(self._read_state(env), {'model_id': 'llm.pt'})

        out_rl = self.app.choose_cosyvoice_model('rl')
        self.assertEqual(build_calls, ['', 'llm.rl.pt'])
        self.assertEqual(len(drop_calls), 2)
        self.assertEqual(env['engine'].kind, 'torch')
        self.assertEqual(out_rl['current'], 'llm.rl.pt')
        self.assertEqual(self._read_state(env), {'model_id': 'llm.rl.pt'})

        # Selecting the active model again is a no-op rebuild and keeps preference.
        self.app.choose_cosyvoice_model('rl')
        self.assertEqual(build_calls, ['', 'llm.rl.pt'])
        self.assertEqual(len(drop_calls), 2)
        self.assertEqual(self._read_state(env), {'model_id': 'llm.rl.pt'})

        out_base = self.app.choose_cosyvoice_model('base')
        self.assertEqual(build_calls, ['', 'llm.rl.pt', 'llm.pt'])
        self.assertEqual(len(drop_calls), 3)
        self.assertEqual(out_base['engine'], 'torch')
        self.assertEqual(out_base['current'], 'llm.pt')
        self.assertEqual(self._read_state(env), {'model_id': 'llm.pt'})

    def test_selecting_cosyvoice_from_external_engine_rebuilds_once(self):
        env = self._make_env(local_engine='gsv5', engine_kind='torch', current='llm.pt', state_model='llm.pt')
        build_calls, drop_calls = self._patch_loader(env)
        out = self.app.choose_cosyvoice_model('base')
        self.assertEqual(out['local_engine'], 'cosyvoice')
        self.assertEqual(self.app.local_engine, 'cosyvoice')
        self.assertEqual(build_calls, ['llm.pt'])
        self.assertEqual(drop_calls, [True])
        self.assertEqual(env['engine'].kind, 'torch')

    def test_ov_reuses_last_available_backend(self):
        env = self._make_env(engine_kind='torch', options=[
            {'id': 'torch', 'available': True},
            {'id': 'ov-igpu', 'available': True},
            {'id': 'ov-npu', 'available': True},
            {'id': 'ov-cpu', 'available': True},
        ])
        self.app.last_ov_kind = 'ov-npu'
        build_calls, _drop = self._patch_loader(env)
        out = self.app.choose_cosyvoice_model('ov')
        self.assertEqual(env['engine'].kind, 'ov-npu')
        self.assertEqual(out['engine'], 'ov-npu')
        self.assertEqual(self.app.last_ov_kind, 'ov-npu')
        self.assertEqual(build_calls, [''])
        self.assertNotIn('torch', build_calls)

    def test_ov_falls_back_when_last_backend_unavailable(self):
        env = self._make_env(engine_kind='torch', options=[
            {'id': 'torch', 'available': True},
            {'id': 'ov-igpu', 'available': True},
            {'id': 'ov-npu', 'available': False},
            {'id': 'ov-cpu', 'available': True},
        ])
        self.app.last_ov_kind = 'ov-npu'
        self._patch_loader(env)
        out = self.app.choose_cosyvoice_model('ov')
        self.assertEqual(env['engine'].kind, 'ov-igpu')
        self.assertEqual(out['engine'], 'ov-igpu')
        self.assertEqual(self.app.last_ov_kind, 'ov-igpu')

    def test_ov_respects_requested_available_backend(self):
        env = self._make_env(engine_kind='torch')
        self._patch_loader(env)
        out = self.app.choose_cosyvoice_model('ov', 'ov-cpu')
        self.assertEqual(env['engine'].kind, 'ov-cpu')
        self.assertEqual(out['engine'], 'ov-cpu')

    def test_ov_missing_model_and_missing_weights_reject_without_rebuild(self):
        env = self._make_env(ov_dir='')
        build_calls, drop_calls = self._patch_loader(env)
        with self.assertRaises(self.app.HTTPException) as ctx:
            self.app.choose_cosyvoice_model('ov')
        self.assertEqual(ctx.exception.status_code, 404)
        self.assertEqual(build_calls, [])
        self.assertEqual(drop_calls, [])

        os.remove(os.path.join(env['models_dir'], 'llm.pt'))
        with self.assertRaises(self.app.HTTPException) as ctx2:
            self.app.choose_cosyvoice_model('base')
        self.assertEqual(ctx2.exception.status_code, 404)
        self.assertEqual(build_calls, [])
        self.assertEqual(drop_calls, [])

    def test_ov_without_available_backend_rejected(self):
        env = self._make_env(options=[
            {'id': 'torch', 'available': True},
            {'id': 'ov-igpu', 'available': False},
            {'id': 'ov-npu', 'available': False},
            {'id': 'ov-cpu', 'available': False},
        ])
        build_calls, drop_calls = self._patch_loader(env)
        with self.assertRaises(self.app.HTTPException) as ctx:
            self.app.choose_cosyvoice_model('ov')
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(build_calls, [])
        self.assertEqual(drop_calls, [])

    def test_ov_mode_still_rejects_hot_llm_switch(self):
        env = self._make_env(engine_kind='ov-igpu')
        with self.assertRaises(self.app.HTTPException) as ctx:
            asyncio.run(self.app.switch_model({'id': 'llm.pt'}))
        self.assertEqual(ctx.exception.status_code, 409)
        self.assertEqual(env['engine'].kind, 'ov-igpu')

    def test_build_model_preferred_loads_once_and_persists_choice(self):
        fake_engine = _FakeBuildEngine('torch')
        env = self._make_env(engine=fake_engine, model_present=False, current='llm.rl.pt', state_model='llm.rl.pt')
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(self.app.ext, 'stop_all', lambda: None))
        stack.enter_context(mock.patch.object(self.app, 'install_param_hooks', lambda: None))
        stack.enter_context(mock.patch.object(
            self.app, '_load_state', side_effect=lambda path: {'weights': os.path.basename(path)}))
        self.app.build_model(preferred_model='llm.pt')
        llm = self.app.model.model.llm
        self.assertEqual(llm.states, [{'weights': 'llm.pt'}])
        self.assertEqual(self.app.current_model_id, 'llm.pt')
        self.assertEqual(self._read_state(env), {'model_id': 'llm.pt'})

    def test_build_model_restores_saved_preference_in_one_pass(self):
        fake_engine = _FakeBuildEngine('torch')
        env = self._make_env(engine=fake_engine, model_present=False, current='llm.rl.pt', state_model='llm.pt')
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(self.app.ext, 'stop_all', lambda: None))
        stack.enter_context(mock.patch.object(self.app, 'install_param_hooks', lambda: None))
        stack.enter_context(mock.patch.object(
            self.app, '_load_state', side_effect=lambda path: {'weights': os.path.basename(path)}))
        self.app.build_model()
        llm = self.app.model.model.llm
        self.assertEqual(llm.states, [{'weights': 'llm.pt'}])
        self.assertEqual(self.app.current_model_id, 'llm.pt')
        self.assertEqual(self._read_state(env), {'model_id': 'llm.pt'})

    def test_build_model_ov_keeps_saved_torch_preference(self):
        fake_engine = _FakeBuildEngine('ov-igpu')
        env = self._make_env(engine=fake_engine, model_present=False, current='llm.rl.pt', state_model='llm.pt')
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(self.app.ext, 'stop_all', lambda: None))
        stack.enter_context(mock.patch.object(self.app, 'install_param_hooks', lambda: None))
        self.app.build_model()
        self.assertEqual(self.app.current_model_id, 'openvino-fp16')
        self.assertEqual(self._read_state(env), {'model_id': 'llm.pt'})


if __name__ == '__main__':
    unittest.main(verbosity=2)
