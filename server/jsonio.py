"""Atomic JSON persistence helpers.

A crash or power loss mid-save must not leave a truncated settings file that
would silently reset every preference, so writes go to a sibling temp file and
are swapped in with ``os.replace``. Unreadable files log a warning before
callers fall back to defaults.
"""
import json
import logging
import os
import tempfile

LOG = logging.getLogger('cosyvoice')


def read_json(path, default):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return default
    except (OSError, ValueError) as exc:
        LOG.warning('failed to read %s: %s', path, exc)
        return default


def write_json_atomic(path, data, *, indent=None, ensure_ascii=False):
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + os.path.basename(path) + '.', suffix='.tmp', dir=folder)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=ensure_ascii, indent=indent)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
