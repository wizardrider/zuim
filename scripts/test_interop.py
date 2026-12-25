"""Real loopback HTTP smoke tests using explicitly synthetic fixture outputs."""
import os, sys, subprocess, tempfile, threading, secrets
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from zuim.service import create_server, OPERATIONS
from zuim.client import ZuimClient
class Fixture:
    def capabilities(self):return {'model_status':'synthetic_test','production_ready':False,'operations':list(OPERATIONS)}
    def invoke(self,operation,payload):return {'operation':operation,'echo':payload,'synthetic':True}
def main():
    token=secrets.token_hex(32)
    with create_server(token=token,port=0,backend=Fixture()) as s, tempfile.TemporaryDirectory() as tmp:
        t=threading.Thread(target=s.serve_forever,daemon=True);t.start()
        env={**os.environ,'ZUIM_API_TOKEN':token,'ZUIM_TEST_URL':f'http://127.0.0.1:{s.server_port}'}
        try:
            c=ZuimClient(token,env['ZUIM_TEST_URL']);assert c.health()['status']=='ok';assert c.embed(['မြန်မာ'])['result']['echo']['texts']==['မြန်မာ'];print('PASS Python HTTP',flush=True)
            for label,cmd,cwd in [('PHP',['php','tests/interop/php.php'],root),('Node.js',['node','tests/interop/node.mjs'],root),('Java compile',['javac','-encoding','UTF-8','-d',tmp,'sdk/java/ZuimClient.java','tests/interop/JavaSmoke.java'],root),('Java',['java','-cp',tmp,'JavaSmoke'],root),('Go',['go','test','-count=1','./...'],root/'sdk/go'),('TypeScript types',['tsc','--noEmit','--strict','--module','nodenext','--target','es2022','tests/interop/typescript.mts'],root)]:
                subprocess.run(cmd,cwd=cwd,env=env,check=True,timeout=120);print('PASS '+label,flush=True)
        finally:s.shutdown();t.join()
if __name__=='__main__':main()
