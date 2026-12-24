"""Content hashing for voice reference audio."""
import hashlib
import os
import threading

_CACHE = {}
_CACHE_LIMIT = 1024
_LOCK = threading.Lock()
_CHUNK = 1024 * 1024


def file_sha256(path):
    """SHA-256 hex digest of a file, memoized by (path, mtime_ns, size)."""
    if not path:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = os.path.abspath(path)
    stamp = (st.st_mtime_ns, st.st_size)
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None and hit[0] == stamp:
            return hit[1]
    digest = hashlib.sha256()
    try:
        with open(path, 'rb') as fh:
            for chunk in iter(lambda: fh.read(_CHUNK), b''):
                digest.update(chunk)
    except OSError:
        return None
    value = digest.hexdigest()
    with _LOCK:
        if len(_CACHE) >= _CACHE_LIMIT and key not in _CACHE:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = (stamp, value)
    return value


def clear_cache():
    with _LOCK:
        _CACHE.clear()
