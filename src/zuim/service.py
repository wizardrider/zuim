"""Loopback-only reference HTTP transport; no trained backend is shipped."""
from __future__ import annotations
import argparse
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Protocol
from . import __version__

OPERATIONS = ('embed', 'classify', 'rank', 'select-tool', 'extract', 'generate', 'analyze')
MAX_BODY = 65536
MAX_TEXT = 8192

class Backend(Protocol):
    """Trusted, explicitly injected backend. Never executes proposed tools."""
    def capabilities(self) -> dict: ...
    def invoke(self, operation: str, payload: dict) -> dict: ...

class UnavailableBackend:
    def capabilities(self):
        return {'model_status': 'unqualified', 'operations': [], 'production_ready': False}
    def invoke(self, operation, payload):
        raise NotImplementedError


def validate(operation, p):
    def text(v):
        return isinstance(v, str) and 0 < len(v) <= MAX_TEXT and bool(v.strip())
    def texts(v, limit):
        return isinstance(v, list) and 0 < len(v) <= limit and all(text(x) for x in v)
    fields = {
        'embed': ({'texts'}, lambda: texts(p['texts'], 1)),
        'classify': ({'text', 'labels'}, lambda: text(p['text']) and texts(p['labels'], 32)),
        'rank': ({'query', 'documents'}, lambda: text(p['query']) and texts(p['documents'], 32)),
        'select-tool': ({'instruction', 'tools'}, lambda: text(p['instruction']) and texts(p['tools'], 32)),
        'extract': ({'text', 'fields'}, lambda: text(p['text']) and texts(p['fields'], 32)),
        'generate': ({'prompt', 'max_new_tokens'}, lambda: text(p['prompt']) and type(p['max_new_tokens']) is int and 1 <= p['max_new_tokens'] <= 256),
        'analyze': ({'text'}, lambda: text(p['text'])),
    }
    keys, check = fields[operation]
    if not isinstance(p, dict) or set(p) != keys or not check():
        raise ValueError('Invalid request fields or limits')


def create_server(*, token: str, port: int = 8765, backend: Backend | None = None):
    if not isinstance(token, str) or len(token) < 32 or not token.isascii() or any(ord(c) <= 32 or ord(c) >= 127 for c in token):
        raise ValueError('Set an ASCII bearer token of at least 32 characters')
    backend = backend if backend is not None else UnavailableBackend()
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(5)
        def log_message(self, *args):
            pass  # no input or credential logging
        def reply(self, status, body):
            raw = json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        def error(self, status, code):
            self.reply(status, {'error': {'code': code}})
        def authorized(self):
            auth = self.headers.get('Authorization', '').encode('utf-8')
            if not hmac.compare_digest(auth, ('Bearer '+token).encode()):
                self.error(401, 'unauthorized')
                return False
            return True
        def do_GET(self):
            if not self.authorized(): return
            if self.path == '/v1/health':
                self.reply(200, {'status': 'ok', 'service_version': __version__})
            elif self.path == '/v1/capabilities':
                try:
                    info = backend.capabilities()
                    self.reply(200, {**info, 'api_version': 'v1', 'service_version': __version__})
                except Exception:
                    self.error(500, 'backend_error')
            else: self.error(404, 'not_found')
        def do_POST(self):
            if not self.authorized(): return
            operation = self.path.removeprefix('/v1/')
            if self.path != '/v1/'+operation or operation not in OPERATIONS:
                self.error(404, 'not_found'); return
            if self.headers.get('Transfer-Encoding') or self.headers.get_content_type() != 'application/json':
                self.error(415, 'unsupported_content_type'); return
            lengths = self.headers.get_all('Content-Length') or []
            if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit() or len(lengths[0]) > 8:
                self.error(400, 'invalid_length'); return
            length = int(lengths[0])
            if not 0 < length <= MAX_BODY:
                self.error(413, 'body_limit'); return
            try:
                raw = self.rfile.read(length)
                if len(raw) != length: raise ValueError('Incomplete body')
                def reject_constant(value): raise ValueError('Non-finite JSON')
                def unique(pairs):
                    result = {}
                    for key, value in pairs:
                        if key in result: raise ValueError('Duplicate key')
                        result[key] = value
                    return result
                payload = json.loads(raw.decode('utf-8'), parse_constant=reject_constant, object_pairs_hook=unique)
                validate(operation, payload)
            except (ValueError, UnicodeError, OSError, RecursionError):
                self.error(400, 'invalid_request'); return
            try:
                if operation not in backend.capabilities().get('operations', []):
                    self.error(503, 'model_unavailable'); return
                result = backend.invoke(operation, payload)
                self.reply(200, {'result': result})
            except Exception:
                self.error(500, 'backend_error')
    return HTTPServer(('127.0.0.1', port), Handler)


def main():
    parser = argparse.ArgumentParser(description='ZUIM local experimental API (no trained model)')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    with create_server(token=os.environ.get('ZUIM_API_TOKEN', ''), port=args.port) as server:
        print(f'ZUIM API listening at http://127.0.0.1:{server.server_port}; model unavailable', flush=True)
        server.serve_forever()

if __name__ == '__main__': main()
