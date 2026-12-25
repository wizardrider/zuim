"""Dependency-free client for the local v1 JSON API."""
import json
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler, ProxyHandler
from urllib.error import HTTPError

class APIError(RuntimeError):
    def __init__(self, status):
        super().__init__(f'ZUIM HTTP {status}'); self.status = status

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs): return None

class ZuimClient:
    def __init__(self, token, base_url='http://127.0.0.1:8765', timeout=10):
        u = urlsplit(base_url)
        if u.username or u.password or u.query or u.fragment or u.path not in ('','/') or not u.hostname or not (u.scheme == 'https' or (u.scheme == 'http' and u.hostname in ('localhost','127.0.0.1','::1'))): raise ValueError('Require HTTPS or loopback HTTP')
        if not token or timeout <= 0: raise ValueError('Token and positive timeout required')
        self.base=base_url.rstrip('/'); self.token=token; self.timeout=timeout
        self.opener=build_opener(ProxyHandler({}), NoRedirect())
    def request(self, route, payload=None):
        if route in ('health','capabilities'):
            if payload is not None: raise ValueError('GET requires no payload')
        elif route not in ('embed','classify','rank','select-tool','extract','generate','analyze') or payload is None: raise ValueError('Unknown route or missing payload')
        req=Request(self.base+'/v1/'+route, data=None if payload is None else json.dumps(payload,allow_nan=False).encode(), headers={'Authorization':'Bearer '+self.token,'Content-Type':'application/json'})
        try:
            with self.opener.open(req,timeout=self.timeout) as response:
                raw=response.read(4*1024*1024+1)
                if len(raw)>4*1024*1024: raise ValueError('Oversized response')
                return json.loads(raw)
        except HTTPError as exc: raise APIError(exc.code) from None
    def health(self): return self.request('health')
    def capabilities(self): return self.request('capabilities')
    def embed(self,texts): return self.request('embed',{'texts':texts})
