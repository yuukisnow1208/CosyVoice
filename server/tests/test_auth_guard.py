"""Unit tests for the request-boundary guard (loopback management API vs LAN).

Pure Python: no torch, no FastAPI app import needed.
"""
import os
import sys
import unittest

SERVER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SERVER_DIR not in sys.path:
    sys.path.insert(0, SERVER_DIR)

import auth_guard as g  # noqa: E402


def http(**over):
    base = dict(
        client_ip='127.0.0.1', host='127.0.0.1:51701', origin='',
        method='POST', path='/api/service', app_token_ok=False,
        auth_enabled=False, api_key_configured=False, api_key_ok=False,
    )
    base.update(over)
    return g.http_decision(**base)


def ws(**over):
    base = dict(
        client_ip='127.0.0.1', host='127.0.0.1:51701', origin='',
        app_token_ok=False, auth_enabled=False,
        api_key_configured=False, api_key_ok=False,
    )
    base.update(over)
    return g.ws_decision(**base)


class TokenTests(unittest.TestCase):
    def test_tokens_match_requires_both_sides(self):
        self.assertTrue(g.tokens_match('abc', 'abc'))
        self.assertFalse(g.tokens_match('abc', 'abd'))
        self.assertFalse(g.tokens_match('', ''))
        self.assertFalse(g.tokens_match('abc', ''))

    def test_bearer_and_query_key(self):
        self.assertTrue(g.request_key_ok('Bearer sk-1', '', 'sk-1'))
        self.assertTrue(g.request_key_ok('bearer  sk-1 ', '', 'sk-1'))
        self.assertTrue(g.request_key_ok('', 'sk-1', 'sk-1'))
        self.assertFalse(g.request_key_ok('Bearer sk-2', 'sk-2', 'sk-1'))
        self.assertFalse(g.request_key_ok('Basic sk-1', '', 'sk-1'))
        self.assertFalse(g.request_key_ok('Bearer sk-1', '', ''))

    def test_host_is_local(self):
        for host in ('127.0.0.1:51701', 'localhost:51701', 'LOCALHOST', '[::1]:51701', '::1'):
            self.assertTrue(g.host_is_local(host), host)
        for host in ('', 'evil.com', 'evil.com:51701', '127.0.0.1.evil.com',
                     'localhost.evil.com:51701', '192.168.1.9:51701'):
            self.assertFalse(g.host_is_local(host), host)


class LoopbackHttpTests(unittest.TestCase):
    def test_local_management_allowed_without_origin_or_with_dev_origin(self):
        self.assertIsNone(http(method='GET', path='/api/settings'))
        self.assertIsNone(http(origin='http://localhost:5173', path='/api/service'))
        self.assertIsNone(http(origin='http://127.0.0.1:5173', path='/api/settings'))

    def test_dns_rebinding_host_rejected(self):
        d = http(host='evil.example:51701', method='GET', path='/api/settings')
        self.assertEqual(d[0], 403)

    def test_cross_origin_browser_request_rejected(self):
        for origin in ('https://evil.example', 'null', 'http://localhost:3000'):
            d = http(origin=origin, path='/api/service')
            self.assertEqual(d[0], 403, origin)

    def test_desktop_token_allows_null_origin(self):
        self.assertIsNone(http(origin='null', app_token_ok=True, path='/api/service'))

    def test_preflight_allowed(self):
        self.assertIsNone(http(method='OPTIONS', origin='http://localhost:5173', path='/api/settings'))

    def test_dev_origin_does_not_unlock_other_ports_via_host(self):
        d = http(host='127.0.0.1.evil.com:51701', origin='http://localhost:5173')
        self.assertEqual(d[0], 403)


class RemoteHttpTests(unittest.TestCase):
    def test_management_routes_blocked_for_lan(self):
        for path in ('/api/service', '/api/service/', '/api/settings', '/api/voices',
                     '/api/clone', '/api/models', '/api/training/run', '/api/engines',
                     '/api/system', '/docs', '/openapi.json'):
            d = http(client_ip='192.168.1.20', host='192.168.1.10:51701',
                     method='GET', path=path)
            self.assertEqual(d[0], 403, path)

    def test_public_routes_pass_when_auth_disabled(self):
        for path in ('/api/health', '/api/tts', '/api/tts/stream', '/api/vc', '/api/vc/source'):
            d = http(client_ip='192.168.1.20', host='192.168.1.10:51701',
                     method='POST', path=path)
            self.assertIsNone(d, path)

    def test_public_routes_require_key_when_auth_enabled(self):
        over = dict(client_ip='192.168.1.20', host='192.168.1.10:51701',
                    auth_enabled=True, api_key_configured=True)
        self.assertEqual(http(path='/api/tts', api_key_ok=False, **over)[0], 401)
        self.assertIsNone(http(path='/api/tts', api_key_ok=True, **over))
        self.assertIsNone(http(path='/api/health', method='GET', api_key_ok=False, **over))

    def test_auth_enabled_without_key_fails_closed(self):
        over = dict(client_ip='192.168.1.20', host='192.168.1.10:51701',
                    auth_enabled=True, api_key_configured=False)
        self.assertEqual(http(path='/api/tts', api_key_ok=False, **over)[0], 503)

    def test_remote_preflight_on_public_route_allowed(self):
        d = http(client_ip='192.168.1.20', host='192.168.1.10:51701',
                 auth_enabled=True, api_key_configured=True, api_key_ok=False,
                 method='OPTIONS', path='/api/tts')
        self.assertIsNone(d)


class WebsocketTests(unittest.TestCase):
    def test_local_ws_without_origin_allowed(self):
        self.assertIsNone(ws())

    def test_local_ws_cross_origin_rejected_unless_token(self):
        self.assertEqual(ws(origin='https://evil.example')[0], 4403)
        self.assertEqual(ws(origin='null')[0], 4403)
        self.assertIsNone(ws(origin='null', app_token_ok=True))

    def test_local_ws_bad_host_rejected(self):
        self.assertEqual(ws(host='evil.example:51701')[0], 4403)

    def test_remote_ws_auth(self):
        over = dict(client_ip='192.168.1.20', host='192.168.1.10:51701',
                    auth_enabled=True, api_key_configured=True)
        self.assertEqual(ws(api_key_ok=False, **over)[0], 4401)
        self.assertIsNone(ws(api_key_ok=True, **over))
        self.assertIsNone(ws(client_ip='192.168.1.20', host='192.168.1.10:51701'))

    def test_remote_ws_fails_closed_without_key(self):
        d = ws(client_ip='192.168.1.20', host='192.168.1.10:51701',
               auth_enabled=True, api_key_configured=False)
        self.assertEqual(d[0], 4403)

    def test_subprotocol_token(self):
        protocols = g.ws_subprotocols('voice-desktop, abc123')
        self.assertTrue(g.ws_client_token_ok(protocols, 'abc123'))
        self.assertFalse(g.ws_client_token_ok(protocols, 'other'))
        self.assertFalse(g.ws_client_token_ok(g.ws_subprotocols('abc123'), 'abc123'))
        self.assertFalse(g.ws_client_token_ok(protocols, ''))
        self.assertFalse(g.ws_client_token_ok(g.ws_subprotocols(''), 'abc123'))


class ServiceAuthTests(unittest.TestCase):
    def test_enable_auth_requires_key(self):
        with self.assertRaises(ValueError):
            g.resolve_service_auth('', False, {'auth_enabled': True})
        with self.assertRaises(ValueError):
            g.resolve_service_auth('sk-1', False, {'auth_enabled': True, 'api_key': '   '})

    def test_cannot_clear_key_while_auth_enabled(self):
        with self.assertRaises(ValueError):
            g.resolve_service_auth('sk-1', True, {'api_key': ''})

    def test_valid_transitions(self):
        self.assertEqual(
            g.resolve_service_auth('', False, {'api_key': ' sk-2 ', 'auth_enabled': True}),
            ('sk-2', True),
        )
        self.assertEqual(
            g.resolve_service_auth('sk-1', True, {'auth_enabled': False, 'api_key': ''}),
            ('', False),
        )
        self.assertEqual(g.resolve_service_auth('sk-1', True, {}), ('sk-1', True))


class LogRedactionTests(unittest.TestCase):
    def test_query_secrets_masked(self):
        line = 'POST /api/ws?token=sk-secret&x=1 HTTP/1.1'
        self.assertEqual(
            g.redact_query_string(line),
            'POST /api/ws?token=***&x=1 HTTP/1.1',
        )
        self.assertEqual(
            g.redact_query_string('GET /api/tts?api_key=abc HTTP/1.1'),
            'GET /api/tts?api_key=*** HTTP/1.1',
        )
        self.assertEqual(g.redact_query_string('GET /api/health'), 'GET /api/health')


if __name__ == '__main__':
    unittest.main()
