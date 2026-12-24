"""Voice design provenance and cloud binding sanitization tests."""
import json
import os
import sys
import unittest

SERVER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SERVER_DIR not in sys.path:
    sys.path.insert(0, SERVER_DIR)

try:
    import torch  # noqa: F401
except Exception:  # noqa: BLE001
    torch = None


class VoiceOriginTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch is None:
            raise unittest.SkipTest('requires project venv with torch')
        import app as backend_app
        cls.app = backend_app

    def test_design_origin_keeps_known_fields_only(self):
        meta = self.app._sanitize_origin(json.dumps({
            'source': 'design',
            'engine': 'ali',
            'model': 'qwen-audio-3.1-tts-flash',
            'prompt': '温柔的女声',
            'preview_text': '你好，这是试听。',
            'ignored': 'drop me',
            'audio_sha256': 'a' * 64,
        }))
        self.assertEqual(meta['source'], 'design')
        self.assertEqual(meta['engine'], 'ali')
        self.assertEqual(meta['model'], 'qwen-audio-3.1-tts-flash')
        self.assertEqual(meta['prompt'], '温柔的女声')
        self.assertEqual(meta['preview_text'], '你好，这是试听。')
        self.assertNotIn('ignored', meta)

    def test_origin_empty_invalid_and_oversized(self):
        self.assertIsNone(self.app._sanitize_origin(''))
        self.assertIsNone(self.app._sanitize_origin('  '))
        with self.assertRaises(Exception) as ctx:
            self.app._sanitize_origin('{bad')
        self.assertEqual(getattr(ctx.exception, 'status_code', None), 400)
        with self.assertRaises(Exception):
            self.app._sanitize_origin(json.dumps({'unknown': 'x'}))
        with self.assertRaises(Exception):
            self.app._sanitize_origin(json.dumps({'prompt': 'x' * 501}))
        with self.assertRaises(Exception):
            self.app._sanitize_origin(json.dumps({'source': 'design', 'prompt': 'x' * 2000}))

    def test_bindings_accept_confirmed_ali_models_only(self):
        out = self.app._sanitize_bindings({
            'ali': {'id': 'v1', 'model': 'qwen3-tts-flash'},
            'minimax': {'id': 'v2'},
            'volc': {'id': 'v3'},
            'other': {'id': 'v4'},
        })
        self.assertEqual(out['ali'], {'id': 'v1', 'model': 'qwen3-tts-flash'})
        self.assertEqual(out['minimax'], {'id': 'v2'})
        self.assertEqual(out['volc'], {'id': 'v3'})
        self.assertNotIn('other', out)
        bad = self.app._sanitize_bindings({'ali': {'id': 'v1', 'model': 'qwen-audio-9.9-tts-plus'}})
        self.assertEqual(bad['ali'], {'id': 'v1'})


if __name__ == '__main__':
    unittest.main()
