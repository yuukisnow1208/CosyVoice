"""Tests for the atomic JSON persistence helpers."""
import os
import sys
import tempfile
import unittest

SERVER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SERVER_DIR not in sys.path:
    sys.path.insert(0, SERVER_DIR)

import jsonio  # noqa: E402


class ReadJsonTests(unittest.TestCase):
    def test_missing_returns_default(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(jsonio.read_json(os.path.join(d, 'nope.json'), {'a': 1}), {'a': 1})

    def test_corrupt_file_logs_and_returns_default(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'bad.json')
            with open(path, 'w', encoding='utf-8') as f:
                f.write('{"a": ')
            with self.assertLogs('cosyvoice', level='WARNING') as logs:
                self.assertEqual(jsonio.read_json(path, []), [])
            self.assertTrue(any('bad.json' in line for line in logs.output))

    def test_roundtrip_preserves_unicode(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'ok.json')
            data = {'name': '我的音色', 'tags': ['测试']}
            jsonio.write_json_atomic(path, data, indent=2)
            with open(path, encoding='utf-8') as f:
                raw = f.read()
            self.assertIn('我的音色', raw)
            self.assertEqual(jsonio.read_json(path, {}), data)


class WriteJsonAtomicTests(unittest.TestCase):
    def test_no_temp_files_left(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'data.json')
            jsonio.write_json_atomic(path, {'x': 1})
            self.assertEqual(os.listdir(d), ['data.json'])

    def test_creates_parent_directory(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'nested', 'deep', 'data.json')
            jsonio.write_json_atomic(path, [1, 2])
            self.assertEqual(jsonio.read_json(path, None), [1, 2])

    def test_failed_serialize_keeps_previous_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'data.json')
            jsonio.write_json_atomic(path, {'good': True})
            with self.assertRaises(TypeError):
                jsonio.write_json_atomic(path, {'bad': object()})
            self.assertEqual(jsonio.read_json(path, None), {'good': True})
            self.assertEqual(os.listdir(d), ['data.json'])


if __name__ == '__main__':
    unittest.main()
