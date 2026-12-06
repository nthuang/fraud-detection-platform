"""Small, synchronous HTTP client. No direct database or model access."""
import httpx
import re


class APIError(RuntimeError):
    pass


def identifier(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}',value):
        raise APIError('Invalid stream or transaction identifier')
    return value


class APIClient:
    def __init__(self,base_url):
        self.base_url=base_url.rstrip('/')

    def request(self,method,path,**kwargs):
        try:
            with httpx.Client(base_url=self.base_url,timeout=65,trust_env=False) as client:
                response=client.request(method,path,**kwargs)
                if response.is_error:
                    if response.status_code==409: raise APIError('Conflict: refresh the record and try again.')
                    raise APIError(f'API returned HTTP {response.status_code} for {path}.')
                return response.json()
        except (httpx.HTTPError,ValueError) as exc:
            raise APIError('Cannot read API response. Verify the server is running and configured.') from exc

    def get(self,path,**kwargs): return self.request('GET',path,**kwargs)
    def patch(self,path,**kwargs): return self.request('PATCH',path,**kwargs)
    def post(self,path,**kwargs): return self.request('POST',path,**kwargs)
