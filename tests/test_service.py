import threading
import pytest
from zuim.service import create_server, OPERATIONS
from zuim.client import ZuimClient, APIError
TOKEN='test-only-token-not-for-production-12345'
class Fixture:
    def capabilities(self):return {'model_status':'synthetic_test','production_ready':False,'operations':list(OPERATIONS)}
    def invoke(self,operation,payload):return {'operation':operation,'echo':payload,'synthetic':True}
@pytest.fixture(params=[None,Fixture()])
def service(request):
    with create_server(token=TOKEN,port=0,backend=request.param) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        yield ZuimClient(TOKEN,f'http://127.0.0.1:{server.server_port}'),request.param
        server.shutdown();thread.join()
def test_transport(service):
    c,backend=service
    assert c.health()['status']=='ok'
    assert c.capabilities()['production_ready'] is False
    if backend:assert c.embed(['မြန်မာ'])['result']['echo']['texts']==['မြန်မာ']
    else:
        with pytest.raises(APIError) as e:c.embed(['မြန်မာ'])
        assert e.value.status==503
    with pytest.raises(APIError) as e:ZuimClient('wrong',c.base).health()
    assert e.value.status==401
@pytest.mark.parametrize('route,body',[('embed',{'texts':[]}),('embed',{'texts':['x','y']}),('generate',{'prompt':'x','max_new_tokens':True}),('analyze',{'text':'x','other':'y'})])
def test_validation(service,route,body):
    c,_=service
    with pytest.raises(APIError) as e:c.request(route,body)
    assert e.value.status==400

def test_no_remote_plaintext():
    with pytest.raises(ValueError):ZuimClient(TOKEN,'http://example.com')
    with pytest.raises(ValueError):create_server(token='short')
