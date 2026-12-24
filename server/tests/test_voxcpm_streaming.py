"""VoxCPM2 worker streaming tests (fake model; requires numpy only)."""
import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

SERVER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKERS_DIR = os.path.join(SERVER_DIR, 'engine_workers')
for _p in (SERVER_DIR, WORKERS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import voxcpm_worker as worker  # noqa: E402

try:
    import numpy as np
except Exception:  # noqa: BLE001
    np = None


def _post_json(port, payload):
    req = urllib.request.Request(
        'http://127.0.0.1:{}/synth'.format(port),
        data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers={'Content-Type': 'application/json'}, method='POST')
    return urllib.request.urlopen(req, timeout=10)


def _split_frames(raw):
    """Return (frames, terminated). Raises on malformed/truncated payloads."""
    frames = []
    pos = 0
    while pos + 4 <= len(raw):
        size = int.from_bytes(raw[pos:pos + 4], 'big')
        pos += 4
        if size == 0:
            return frames, True
        if pos + size > len(raw):
            raise AssertionError('truncated frame payload')
        frames.append(raw[pos:pos + size])
        pos += size
    if pos != len(raw):
        raise AssertionError('trailing bytes after frames')
    return frames, False


@unittest.skipIf(np is None, 'requires numpy')
class VoxCpmWorkerStreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Quiet(worker.Handler):
            def log_message(self, fmt, *args):  # noqa: A003
                pass

        cls.srv = ThreadingHTTPServer(('127.0.0.1', 0), Quiet)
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
        self._orig_model = worker.MODEL
        self._orig_state = dict(worker.STATE)
        self._orig_print = worker.traceback.print_exc
        worker.traceback.print_exc = lambda: None
        worker.STATE.update(state='ready', error='', sample_rate=48000)
        self.addCleanup(self._restore)

    def _restore(self):
        worker.MODEL = self._orig_model
        worker.STATE.clear()
        worker.STATE.update(self._orig_state)
        worker.traceback.print_exc = self._orig_print

    def _install(self, chunks, fail_after=None):
        class FakeModel:
            def __init__(self):
                self.calls = []
                self.gen_calls = []
                self.stream_closed = False

            def generate(self, **kwargs):
                self.calls.append(('generate', kwargs))
                return np.array([0.25, -0.25], dtype=np.float32)

            def generate_streaming(self, **kwargs):
                self.gen_calls.append(kwargs)
                try:
                    for i, item in enumerate(chunks):
                        if fail_after is not None and i == fail_after:
                            raise RuntimeError('midstream boom')
                        yield item
                finally:
                    self.stream_closed = True

        fake = FakeModel()
        worker.MODEL = fake
        return fake

    def test_health_reports_streaming_flag(self):
        worker.STATE['streaming'] = True
        with urllib.request.urlopen(
                'http://127.0.0.1:{}/health'.format(self.port), timeout=5) as resp:
            body = json.loads(resp.read().decode('utf-8'))
        self.assertTrue(body.get('ok'))
        self.assertTrue(body.get('streaming'))

    def test_stream_http_frames_pcm16_and_disables_retry(self):
        fake = self._install([
            np.array([0.0, 0.5, -0.5, 1.5], dtype=np.float32),
            np.array([], dtype=np.float32),
            np.array([0.25, -0.25], dtype=np.float32),
        ])
        payload = {
            'stream': True, 'text': '你好', 'mode': 'ultimate',
            'ref_audio_path': __file__, 'prompt_text': '样本',
            'cfg_value': 2.5, 'inference_timesteps': 12,
            'seed': 7, 'retry_badcase': True,
        }
        with _post_json(self.port, payload) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get('Content-Type'), 'application/octet-stream')
            self.assertEqual(resp.headers.get('X-Sample-Rate'), '48000')
            self.assertIn('close', (resp.headers.get('Connection') or '').lower())
            self.assertIsNone(resp.headers.get('Content-Length'))
            raw = resp.read()
        frames, terminated = _split_frames(raw)
        self.assertTrue(terminated)
        self.assertEqual(frames, [
            np.array([0, 16383, -16383, 32767], dtype='<i2').tobytes(),
            np.array([8191, -8191], dtype='<i2').tobytes(),
        ])
        self.assertEqual(len(fake.calls), 0)
        self.assertEqual(len(fake.gen_calls), 1)
        call = fake.gen_calls[0]
        self.assertIs(call.get('retry_badcase'), False)
        self.assertEqual(call.get('seed'), 7)
        self.assertEqual(call.get('cfg_value'), 2.5)
        self.assertEqual(call.get('inference_timesteps'), 12)
        self.assertEqual(call.get('reference_wav_path'), __file__)
        self.assertEqual(call.get('prompt_wav_path'), __file__)
        self.assertEqual(call.get('prompt_text'), '样本')
        self.assertEqual(call.get('text'), '你好')
        self.assertTrue(fake.stream_closed)

    def test_non_stream_path_unchanged(self):
        fake = self._install([])
        with _post_json(self.port, {'text': '你好', 'mode': 'basic'}) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get('Content-Length'), '4')
            self.assertEqual(resp.headers.get('X-Sample-Rate'), '48000')
            raw = resp.read()
        self.assertEqual(raw, np.array([8191, -8191], dtype='<i2').tobytes())
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(len(fake.gen_calls), 0)
        self.assertIs(fake.calls[0][1].get('retry_badcase'), True)

    def test_missing_streaming_capability_returns_json_before_headers(self):
        class NoStreamModel:
            def generate(self, **kwargs):
                return np.zeros(2, dtype=np.float32)

        worker.MODEL = NoStreamModel()
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _post_json(self.port, {'stream': True, 'text': '你好', 'mode': 'basic'})
        err = ctx.exception
        self.assertEqual(err.code, 500)
        self.assertTrue((err.headers.get('Content-Type') or '').startswith('application/json'))
        body = json.loads(err.read().decode('utf-8'))
        self.assertIn('不支持流式合成', body.get('error') or '')
        err.close()

    def test_validation_error_returns_json_before_headers(self):
        self._install([])
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _post_json(self.port, {'stream': True, 'text': '你好', 'mode': 'design', 'style': ''})
        err = ctx.exception
        self.assertEqual(err.code, 500)
        self.assertTrue((err.headers.get('Content-Type') or '').startswith('application/json'))
        body = json.loads(err.read().decode('utf-8'))
        self.assertIn('声音设计需要填写风格或音色描述', body.get('error') or '')
        err.close()

    def test_empty_stream_returns_json_before_headers(self):
        self._install([])
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _post_json(self.port, {'stream': True, 'text': '你好', 'mode': 'basic'})
        err = ctx.exception
        self.assertEqual(err.code, 500)
        body = json.loads(err.read().decode('utf-8'))
        self.assertIn('model returned no audio', body.get('error') or '')
        err.close()

    def test_midstream_failure_closes_without_terminator(self):
        self._install(
            [np.array([0.5, -0.5], dtype=np.float32),
             np.array([0.5, -0.5], dtype=np.float32)],
            fail_after=1,
        )
        with _post_json(self.port, {'stream': True, 'text': '你好', 'mode': 'basic'}) as resp:
            self.assertEqual(resp.status, 200)
            raw = resp.read()
        frames, terminated = _split_frames(raw)
        self.assertFalse(terminated)
        self.assertEqual(frames, [np.array([16383, -16383], dtype='<i2').tobytes()])


if __name__ == '__main__':
    unittest.main()
