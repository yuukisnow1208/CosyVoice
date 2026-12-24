"""Request-boundary guards for the embedded FastAPI server.

Two trust zones share one socket:

* loopback callers (the Studio renderer and local tools) may use the full
  management API, but only through a loopback Host and either no browser
  Origin, the Vite dev origin, or the per-install desktop token header that
  Electron injects. This closes browser CSRF / DNS-rebinding against
  ``127.0.0.1`` while keeping non-browser local clients working.
* remote (LAN) callers only reach the public synthesis endpoints, and only
  with the API key whenever authentication is enabled. An enabled-but-empty
  key fails closed.
"""

import hmac
import re

_QUERY_SECRET_RE = re.compile(r'(?i)([?&](?:token|api_key|key|client)=)[^&\s]*')

CLIENT_HEADER = 'x-voice-desktop'
WS_SUBPROTOCOL = 'voice-desktop'
DEV_ORIGINS = frozenset({
    'http://localhost:5173',
    'http://127.0.0.1:5173',
    'http://[::1]:5173',
})
REMOTE_PATHS = frozenset({
    '/api/health',
    '/api/tts',
    '/api/tts/stream',
    '/api/ws',
    '/api/vc',
    '/api/vc/source',
})
OPEN_REMOTE_PATHS = frozenset({'/api/health'})
LOCAL_HOSTNAMES = frozenset({'localhost', '127.0.0.1', '::1'})
LOOPBACK_IPS = frozenset({'127.0.0.1', '::1', '::ffff:127.0.0.1', 'localhost'})


def is_loopback(ip: str) -> bool:
    return (ip or '').strip().lower() in LOOPBACK_IPS


def tokens_match(given: str, expected: str) -> bool:
    if not given or not expected:
        return False
    return hmac.compare_digest(str(given), str(expected))


def host_is_local(host: str) -> bool:
    value = (host or '').strip().lower()
    if not value:
        return False
    if value.startswith('['):
        name = value[1:].split(']', 1)[0]
    elif value.count(':') == 1:
        name = value.rsplit(':', 1)[0]
    else:
        name = value
    return name in LOCAL_HOSTNAMES


def bearer_matches(authorization: str, key: str) -> bool:
    parts = (authorization or '').strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != 'bearer':
        return False
    return tokens_match(parts[1].strip(), key)


def request_key_ok(authorization: str, query_token: str, key: str) -> bool:
    return bearer_matches(authorization, key) or tokens_match(query_token, key)


def _normalize_path(path: str) -> str:
    value = path or '/'
    if len(value) > 1:
        value = value.rstrip('/') or '/'
    return value


def http_decision(
    *,
    client_ip: str,
    host: str,
    origin: str,
    method: str,
    path: str,
    app_token_ok: bool,
    auth_enabled: bool,
    api_key_configured: bool,
    api_key_ok: bool,
) -> tuple[int, str] | None:
    """Return ``(status_code, detail)`` to reject, or ``None`` to allow."""
    verb = (method or '').upper()
    clean_path = _normalize_path(path)
    if is_loopback(client_ip):
        if not host_is_local(host):
            return 403, 'forbidden: invalid Host header'
        if verb == 'OPTIONS':
            return None
        if origin and origin not in DEV_ORIGINS and not app_token_ok:
            return 403, 'forbidden: cross-origin request blocked'
        return None
    if clean_path not in REMOTE_PATHS:
        return 403, 'forbidden: management API is only available on localhost'
    if verb == 'OPTIONS':
        return None
    if not auth_enabled or clean_path in OPEN_REMOTE_PATHS:
        return None
    if not api_key_configured:
        return 503, 'API key authentication is enabled but no key is configured'
    if not api_key_ok:
        return 401, 'unauthorized: missing or invalid API key'
    return None


def ws_subprotocols(header_value: str) -> list[str]:
    return [p.strip() for p in (header_value or '').split(',') if p.strip()]


def ws_client_token_ok(protocols: list[str], expected: str) -> bool:
    if WS_SUBPROTOCOL not in protocols or not expected:
        return False
    return any(tokens_match(p, expected) for p in protocols if p != WS_SUBPROTOCOL)


def ws_decision(
    *,
    client_ip: str,
    host: str,
    origin: str,
    app_token_ok: bool,
    auth_enabled: bool,
    api_key_configured: bool,
    api_key_ok: bool,
) -> tuple[int, str] | None:
    """Same trust rules as :func:`http_decision` for the /api/ws handshake."""
    if is_loopback(client_ip):
        if not host_is_local(host):
            return 4403, 'forbidden: invalid Host header'
        if origin and origin not in DEV_ORIGINS and not app_token_ok:
            return 4403, 'forbidden: cross-origin websocket blocked'
        return None
    if not auth_enabled:
        return None
    if not api_key_configured:
        return 4403, 'API key authentication is enabled but no key is configured'
    if not api_key_ok:
        return 4401, 'unauthorized: missing or invalid API key'
    return None


def resolve_service_auth(current_key: str, current_auth: bool, body: dict) -> tuple[str, bool]:
    key = str(body.get('api_key') or '').strip() if 'api_key' in body else current_key
    auth = bool(body['auth_enabled']) if 'auth_enabled' in body else current_auth
    if auth and not key:
        raise ValueError('启用 API 鉴权前请先填写或生成 API Key')
    return key, auth


def redact_query_string(text: str) -> str:
    """Mask secrets carried in the query string (?token= / ?api_key=) for logs."""
    return _QUERY_SECRET_RE.sub(r'\1***', text)
