"""Measure a pinned public GGUF on the native loopback server; smoke only."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request
from huggingface_hub import HfApi, hf_hub_download

REPO="ggml-org/Qwen3.5-0.8B-Base-GGUF"
REV="09e7517"
BASE="http://127.0.0.1:18881"
def request(path, payload=None):
    data=None if payload is None else json.dumps(payload).encode()
    req=urllib.request.Request(BASE+path,data=data,headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=90) as response:
        return json.load(response)
def main():
    quant,server=sys.argv[1:]
    if quant not in ("Q4_0","Q8_0"): raise ValueError("Unapproved format")
    info=HfApi(token=False).model_info(REPO,revision=REV,files_metadata=True,token=False)
    if not info.sha.startswith(REV) or not re.fullmatch("[0-9a-f]{40}",info.sha) or info.card_data.get("license")!="apache-2.0":
        raise ValueError("Unexpected GGUF identity")
    name=f"Qwen3.5-0.8B-Base-{quant}.gguf"
    f=next(x for x in info.siblings if x.rfilename==name)
    if not f.lfs or not 0<f.size<1024**3: raise ValueError("Unexpected weights metadata")
    path=Path(hf_hub_download(REPO,name,revision=info.sha,token=False))
    with path.open("rb") as stream: sha=hashlib.file_digest(stream,"sha256").hexdigest()
    if path.stat().st_size!=f.size or sha!=f.lfs.sha256: raise ValueError("GGUF hash mismatch")
    print(json.dumps(dict(model=REPO,revision=info.sha,quant=quant,bytes=f.size,sha256=sha)),flush=True)
    command=[server] + (["serve"] if Path(server).name=="llama" else []) + ["-m",str(path),"-c","2048","-t","2","-ngl","0","-np","1","--host","127.0.0.1","--port","18881"]
    logfile=Path("native-server.log")
    with logfile.open("w") as log:
        start=time.monotonic()
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if proc.poll() is not None: raise RuntimeError("Server exited")
                try:
                    if request("/health").get("status")=="ok": break
                except OSError: pass
                time.sleep(0.5)
            else: raise TimeoutError("Server startup")
            startup=time.monotonic()-start
            tests=[("en","Software should validate user input because"),("my","ဆော့ဖ်ဝဲကို ပုံမှန်မွမ်းမံသင့်သည့် အကြောင်းရင်းမှာ"),("mixed","API security အတွက် အရေးကြီးသော အချက်များမှာ")]
            measurements=[]
            for lang,prompt in tests:
                t=time.monotonic()
                response=request("/completion",dict(prompt=prompt,n_predict=64,temperature=0,seed=0,cache_prompt=False,stream=False))
                timings=response.get("timings",{})
                count=timings.get("predicted_n",0)
                if count<1: raise ValueError("Missing measured generation")
                row=dict(language=lang,output=response.get("content"),timings=timings,wall_seconds=time.monotonic()-t)
                measurements.append(row)
                print(json.dumps(row,ensure_ascii=False),flush=True)
            status=Path(f"/proc/{proc.pid}/status").read_text()
            peak=int(re.search(r"^VmHWM:\s+(\d+) kB",status,re.M).group(1))
            print(json.dumps(dict(status="native_smoke_only",quant=quant,threads=2,context=2048,startup_seconds=startup,server_peak_rss_kib=peak,under_2_gib_process_rss=peak<=2097152,under_1_gib_process_rss=peak<=1048576,memory_qualified=False,quality_qualified=False,measurements=measurements),ensure_ascii=False,indent=2))
        finally:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
    print(logfile.read_text()[-12000:])

if __name__=="__main__":
    main()
