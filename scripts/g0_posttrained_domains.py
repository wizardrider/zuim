"""Public bounded post-trained CPU comparison. No training or release qualification."""
import hashlib,json,re,subprocess,sys,time,unicodedata
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
from g0_native import request

MODELS={
    "minicpm-q4":("openbmb/MiniCPM5-1B-GGUF","5385560","MiniCPM5-1B-Q4_K_M.gguf"),
    "minicpm-q8":("openbmb/MiniCPM5-1B-GGUF","5385560","MiniCPM5-1B-Q8_0.gguf"),
    "qwen-q4":("ggml-org/Qwen3.5-0.8B-GGUF","1c0b529","Qwen3.5-0.8B-Q4_0.gguf"),
    "qwen-q8":("ggml-org/Qwen3.5-0.8B-GGUF","1c0b529","Qwen3.5-0.8B-Q8_0.gguf"),
}

def norm(s):
    return unicodedata.normalize("NFC",s).strip()

def grade(case,output):
    if case["kind"]=="review": return None
    if case["kind"]=="json":
        try:
            v=json.loads(output)
            a=json.loads(case["answer"])
            return type(v) is dict and set(v)==set(a) and all(type(v[k]) is type(a[k]) and v[k]==a[k] for k in a)
        except (ValueError,TypeError): return False
    return norm(output)==norm(case["answer"])

def main():
    candidate,server=sys.argv[1:]
    repo,rev,filename=MODELS[candidate]
    info=HfApi(token=False).model_info(repo,revision=rev,files_metadata=True,token=False)
    if not info.sha.startswith(rev) or not re.fullmatch("[0-9a-f]{40}",info.sha) or info.card_data.get("license")!="apache-2.0":
        raise ValueError("Unverified model identity/license")
    f=next(x for x in info.siblings if x.rfilename==filename)
    if not f.lfs or not 0<f.size<2*1024**3: raise ValueError("Unverified file metadata")
    path=Path(hf_hub_download(repo,filename,revision=info.sha,token=False))
    with path.open("rb") as s: sha=hashlib.file_digest(s,"sha256").hexdigest()
    if path.stat().st_size!=f.size or sha!=f.lfs.sha256: raise ValueError("Weight integrity failure")
    print(json.dumps(dict(candidate=candidate,repo=repo,revision=info.sha,file=filename,bytes=f.size,sha256=sha)),flush=True)
    data=Path("datasets/g0_posttrained_domains.jsonl")
    cases=[json.loads(x) for x in data.read_text(encoding="utf-8").splitlines() if x]
    assert len(cases)==54 and len({x["id"] for x in cases})==54
    command=[server]+(["serve"] if Path(server).name=="llama" else [])+["-m",str(path),"-c","2048","-t","2","-ngl","0","-np","1","--host","127.0.0.1","--port","18881"]
    logpath=Path("native-server.log")
    with logpath.open("w") as log:
        start=time.monotonic()
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if proc.poll() is not None: raise RuntimeError("Server exited")
                try:
                    if request("/health").get("status")=="ok": break
                except OSError: pass
                time.sleep(.5)
            else: raise TimeoutError("Server startup")
            startup=time.monotonic()-start
            scores={}; rows=[]
            for c in cases:
                start=time.monotonic()
                payload=dict(messages=[dict(role="user",content=c["question"])],temperature=0,seed=42,
                    max_tokens=192 if c["kind"]=="review" else 48,stream=False,
                    chat_template_kwargs=dict(enable_thinking=False))
                result=request("/v1/chat/completions",payload)
                ch=result["choices"][0]; msg=ch["message"]
                output=msg.get("content") or ""
                if not isinstance(output,str): raise ValueError("Unexpected content type")
                correct=grade(c,output)
                row=dict(id=c["id"],domain=c["domain"],kind=c["kind"],output=output,expected=c["answer"],correct=correct,
                    finish_reason=ch.get("finish_reason"),reasoning_present=bool(msg.get("reasoning_content")),usage=result.get("usage"),timings=result.get("timings"),wall_seconds=time.monotonic()-start)
                d=scores.setdefault(c["domain"],dict(correct=0,total=0,review=0))
                if correct is None: d["review"]+=1
                else: d["correct"]+=int(correct);d["total"]+=1
                rows.append(row)
                print(json.dumps(row,ensure_ascii=False),flush=True)
            status=Path(f"/proc/{proc.pid}/status").read_text()
            peak=int(re.search(r"^VmHWM:\s+(\d+) kB",status,re.M).group(1))
            print(json.dumps(dict(status="posttrained_domain_smoke_only",candidate=candidate,revision=info.sha,model_sha256=sha,model_bytes=f.size,
                dataset_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),threads=2,context=2048,startup_seconds=startup,server_peak_rss_kib=peak,
                under_2_gib_server_rss=peak<=2097152,under_1_gib_server_rss=peak<=1048576,domains=scores,
                exact_correct=sum(d["correct"] for d in scores.values()),exact_total=sum(d["total"] for d in scores.values()),
                manual_review_total=sum(d["review"] for d in scores.values()),quality_qualified=False,memory_qualified=False,embedding_qualified=False,
                rows=rows),ensure_ascii=False,indent=2),flush=True)
        finally:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: proc.kill();proc.wait()
if __name__=="__main__": main()
