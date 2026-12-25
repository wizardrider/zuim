"""Permissive-license model comparison; bounded CPU benchmark only. No training or release qualification."""
import hashlib,json,re,subprocess,sys,time,unicodedata
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
import urllib.request,platform,statistics
def request(path,payload=None):
    data=None if payload is None else json.dumps(payload).encode()
    req=urllib.request.Request("http://127.0.0.1:18881"+path,data=data,headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=90) as response: return json.load(response)

MODELS={
    "sailor2-q4":("QuantFactory/Sailor2-1B-Chat-GGUF","27ae3f1","Sailor2-1B-Chat.Q4_K_M.gguf","apache-2.0","sail/Sailor2-1B-Chat"),
    "qwen25-05-q4":("Qwen/Qwen2.5-0.5B-Instruct-GGUF","9217f5d","qwen2.5-0.5b-instruct-q4_k_m.gguf","apache-2.0",None),
    "qwen-coder-05-q4":("Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF","ebb2015","qwen2.5-coder-0.5b-instruct-q4_k_m.gguf","apache-2.0",None),
    "granite-q4":("lmstudio-community/granite-3.0-1b-a400m-instruct-GGUF","dc947e9","granite-3.0-1b-a400m-instruct-Q4_K_M.gguf","apache-2.0","ibm-granite/granite-3.0-1b-a400m-instruct"),
    "smollm2-q8":("HuggingFaceTB/SmolLM2-360M-Instruct-GGUF","593b5a2","smollm2-360m-instruct-q8_0.gguf","apache-2.0","HuggingFaceTB/SmolLM2-360M-Instruct"),
    "minicpm-q4":("openbmb/MiniCPM5-1B-GGUF","5385560dd3e232bcc3577fd9442c332cad2facbd","MiniCPM5-1B-Q4_K_M.gguf","apache-2.0",None),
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

def normalized_grade(case, output):
    if case["kind"]=="review": return None
    value=norm(output)
    fenced=re.fullmatch(r"\x60\x60\x60(?:json|text)?\s*\n(.*?)\n?\x60\x60\x60",value,re.S|re.I)
    if fenced: value=fenced.group(1).strip()
    if case["kind"]=="json": return grade(case,value)
    value=value.strip("\x60* ").strip()
    return grade(case,value)

def main():
    candidate,server=sys.argv[1:]
    repo,rev,filename,license_id,upstream=MODELS[candidate]
    api=HfApi(token=False)
    info=api.model_info(repo,revision=rev,files_metadata=True,token=False)
    if not info.sha.startswith(rev) or not re.fullmatch("[0-9a-f]{40}",info.sha):
        raise ValueError("Unverified model identity")
    actual_license=info.card_data.get("license") if info.card_data else None
    if upstream:
        # Fail closed: community conversion alone is not proof of derivative permissions.
        try:
            origin=api.model_info(upstream,token=False)
            origin_license=origin.card_data.get("license") if origin.card_data else None
        except Exception as exc:
            print(json.dumps(dict(status="BLOCKED_UPSTREAM_LICENSE",candidate=candidate,reason=type(exc).__name__,upstream=upstream)),flush=True)
            raise RuntimeError("Cannot establish upstream license") from exc
        if origin_license != "apache-2.0" or actual_license != origin_license:
            print(json.dumps(dict(status="BLOCKED_UPSTREAM_LICENSE",candidate=candidate,upstream_license=origin_license,quant_license=actual_license)),flush=True)
            raise RuntimeError("Unverified derivative license")
        license_id=origin_license
        print(json.dumps(dict(upstream=upstream,upstream_revision=origin.sha,upstream_license=origin_license)),flush=True)
    elif actual_license!=license_id:
        raise ValueError("Unexpected model license")
    print(json.dumps(dict(license=license_id,research_only=True)),flush=True)
    f=next(x for x in info.siblings if x.rfilename==filename)
    if not f.lfs or not 0<f.size<2*1024**3: raise ValueError("Unverified file metadata")
    path=Path(hf_hub_download(repo,filename,revision=info.sha,token=False))
    with path.open("rb") as s: sha=hashlib.file_digest(s,"sha256").hexdigest()
    if path.stat().st_size!=f.size or sha!=f.lfs.sha256: raise ValueError("Weight integrity failure")
    print(json.dumps(dict(candidate=candidate,repo=repo,revision=info.sha,file=filename,bytes=f.size,sha256=sha)),flush=True)
    data=Path("datasets/g0_permissive_models.jsonl")
    cases=[json.loads(x) for x in data.read_text(encoding="utf-8").splitlines() if x]
    assert len(cases)==78 and len({x["id"] for x in cases})==78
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
                    max_tokens=256 if c["kind"]=="review" else 96,stream=False,
                    chat_template_kwargs=dict(enable_thinking=False))
                result=request("/v1/chat/completions",payload)
                ch=result["choices"][0]; msg=ch["message"]
                output=msg.get("content") or ""
                if not isinstance(output,str): raise ValueError("Unexpected content type")
                correct=grade(c,output)
                normalized=normalized_grade(c,output)
                row=dict(id=c["id"],domain=c["domain"],kind=c["kind"],output=output,expected=c["answer"],correct=correct,normalized_correct=normalized,
                    finish_reason=ch.get("finish_reason"),reasoning_present=bool(msg.get("reasoning_content")),usage=result.get("usage"),timings=result.get("timings"),wall_seconds=time.monotonic()-start)
                d=scores.setdefault(c["domain"],dict(correct=0,normalized_correct=0,total=0,review=0))
                if correct is None: d["review"]+=1
                else: d["correct"]+=int(correct);d["normalized_correct"]+=int(normalized);d["total"]+=1
                rows.append(row)
                print(json.dumps(row,ensure_ascii=False),flush=True)
            status=Path(f"/proc/{proc.pid}/status").read_text()
            peak=int(re.search(r"^VmHWM:\s+(\d+) kB",status,re.M).group(1))
            print(json.dumps(dict(status="permissive_model_native_screen_only",candidate=candidate,revision=info.sha,model_sha256=sha,model_bytes=f.size,
                dataset_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),threads=2,context=2048,startup_seconds=startup,server_peak_rss_kib=peak,
                under_2_gib_server_rss=peak<=2097152,under_1_gib_server_rss=peak<=1048576,domains=scores,
                exact_correct=sum(d["correct"] for d in scores.values()),exact_total=sum(d["total"] for d in scores.values()),
                normalized_correct=sum(d["normalized_correct"] for d in scores.values()),
                aggregate_decode_tok_s=sum((a["timings"] or {}).get("predicted_n",0) for a in rows)/max(1e-9,sum((a["timings"] or {}).get("predicted_ms",0) for a in rows)/1000),
                median_wall_seconds=statistics.median(a["wall_seconds"] for a in rows),
                truncated=sum(a["finish_reason"]=="length" for a in rows),
                manual_review_total=sum(d["review"] for d in scores.values()),quality_qualified=False,memory_qualified=False,embedding_qualified=False,
                rows=rows),ensure_ascii=False,indent=2),flush=True)
        finally:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: proc.kill();proc.wait()
if __name__=="__main__": main()
