"""Unit tests for server/voice_hash.py (pure, no torch imports)."""
import hashlib
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import voice_hash  # noqa: E402


class VoiceHashTests(unittest.TestCase):
    def setUp(self):
        voice_hash.clear_cache()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, 'prompt.wav')

    def test_digest_matches_hashlib(self):
        payload = b'RIFF' + bytes(range(256)) * 16
        with open(self.path, 'wb') as fh:
            fh.write(payload)
        self.assertEqual(voice_hash.file_sha256(self.path), hashlib.sha256(payload).hexdigest())

    def test_cache_invalidates_on_change(self):
        with open(self.path, 'wb') as fh:
            fh.write(b'one')
        first = voice_hash.file_sha256(self.path)
        with open(self.path, 'wb') as fh:
            fh.write(b'two')
        second = voice_hash.file_sha256(self.path)
        self.assertNotEqual(first, second)
        self.assertEqual(second, hashlib.sha256(b'two').hexdigest())

    def test_missing_and_empty_paths(self):
        self.assertIsNone(voice_hash.file_sha256(''))
        self.assertIsNone(voice_hash.file_sha256(None))
        self.assertIsNone(voice_hash.file_sha256(os.path.join(self._tmp.name, 'nope.wav')))


if __name__ == '__main__':
    unittest.main()
