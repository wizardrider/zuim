"""Bounded-cache diagnostics; no training or release qualification."""
import hashlib,json,re,subprocess,sys,time,unicodedata
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
import urllib.request,platform,statistics,math,os
def request(path,payload=None):
    data=None if payload is None else json.dumps(payload).encode()
    req=urllib.request.Request("http://127.0.0.1:18881"+path,data=data,headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=90) as response: return json.load(response)

MODELS={
    "qwen25":("Qwen/Qwen2.5-0.5B-Instruct-GGUF","9217f5d","qwen2.5-0.5b-instruct-q8_0.gguf","apache-2.0",None),
    "qwen35-q4":("ggml-org/Qwen3.5-0.8B-GGUF","1c0b5292de5ccd62235595d1557c0d70d46c3d9d","Qwen3.5-0.8B-Q4_0.gguf","apache-2.0",None),
    "qwen35":("ggml-org/Qwen3.5-0.8B-GGUF","1c0b5292de5ccd62235595d1557c0d70d46c3d9d","Qwen3.5-0.8B-Q8_0.gguf","apache-2.0",None),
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

def memory(pid):
    status=Path(f"/proc/{pid}/status").read_text()
    out={k:int(v) for k,v in re.findall(r"^(VmRSS|VmHWM|RssAnon|RssFile|RssShmem):\s+(\d+) kB",status,re.M)}
    try:
        smaps=Path(f"/proc/{pid}/smaps_rollup").read_text()
        out.update({k:int(v) for k,v in re.findall(r"^(Pss|Pss_Anon|Pss_File|Private_Dirty):\s+(\d+) kB",smaps,re.M)})
    except OSError: pass
    return out

def ready(proc):
    for _ in range(120):
        if proc.poll() is not None: raise RuntimeError("Server exited")
        try:
            if request("/health").get("status")=="ok": return
        except OSError: pass
        time.sleep(.5)
    raise TimeoutError("Server startup")

def stop(proc):
    proc.terminate()
    try: proc.wait(timeout=10)
    except subprocess.TimeoutExpired: proc.kill();proc.wait()

def embedding_probe(command,candidate):
    # Untrained last-token pooling from the SAME model, not a separate embedding model.
    pairs=[
      ("စကားဝှက်ကို ပြန်လည်ရယူရန်","Account password recovery instructions"),
      ("ငွေပေးချေမှု နောက်ဆုံးရက်","Invoice payment deadline"),
      ("ဖိုင်ကို ပြန်လည်ရယူရန်","Restore a deleted document"),
      ("အလုပ်လျှောက်လွှာ","Job application process"),
      ("အစည်းအဝေး ရွှေ့ဆိုင်းခြင်း","Meeting rescheduled"),
      ("ကွန်ရက် ပြတ်တောက်မှု","Network connection outage"),
      ("ဖောက်သည်၏ အချက်အလက် လုံခြုံရေး","Protect customer information"),
      ("ဆော့ဖ်ဝဲ အမှား ပြင်ဆင်ခြင်း","Fix a software defect"),
      ("cash flow problem","Company cash shortage"),
      ("revoke exposed API key","Rotate compromised API credentials"),
      ("refund request","Return a customer payment"),
      ("review permissions","Verify access rights"),
    ]
    proc=None
    try:
        with Path(f"{candidate}-embedding.log").open("w") as log:
            proc=subprocess.Popen(command+["--embedding","--pooling","last"],stdout=log,stderr=subprocess.STDOUT)
            ready(proc)
            def embed(text):
                r=request("/v1/embeddings",{"input":text,"encoding_format":"float"})
                v=r["data"][0]["embedding"]
                if not v or not all(math.isfinite(x) for x in v): raise ValueError("Invalid vector")
                n=math.sqrt(sum(x*x for x in v))
                if not n: raise ValueError("Zero vector")
                return [x/n for x in v]
            docs=[embed(d) for _,d in pairs]
            ranks=[];start=time.monotonic()
            for i,(q,_) in enumerate(pairs):
                v=embed(q)
                if len(v)!=len(docs[0]): raise ValueError("Vector dimensions differ")
                scores=[sum(a*b for a,b in zip(v,d)) for d in docs]
                ranks.append(sorted(range(len(scores)),key=lambda j:(-scores[j],j)).index(i)+1)
            print(json.dumps(dict(status="native_embedding_probe_only",candidate=candidate,dimensions=len(docs[0]),queries=len(ranks),recall_at_1=sum(r==1 for r in ranks)/len(ranks),mrr=sum(1/r for r in ranks)/len(ranks),ranks=ranks,query_seconds=time.monotonic()-start,memory=memory(proc.pid),embedding_qualified=False)),flush=True)
    except Exception as exc:
        print(json.dumps(dict(status="EMBEDDING_PROBE_FAILED_OR_UNSUPPORTED",candidate=candidate,error=str(exc),embedding_qualified=False)),flush=True)
    finally:
        if proc is not None: stop(proc)

MODES={
    "default":[],
    "cache-off":["--cache-ram","0"],
    "checkpoints-off":["--ctx-checkpoints","0"],
    "bounded":["--cache-ram","0","--ctx-checkpoints","0","--no-cache-idle-slots","--no-cache-prompt"],
}
def cgroup_info():
    relative=next(x.split(":",2)[2] for x in Path("/proc/self/cgroup").read_text().splitlines() if x.startswith("0::"))
    path=Path("/sys/fs/cgroup")/relative.lstrip("/")
    out={"path":str(path)}
    for name in ["memory.max","memory.swap.max","memory.current","memory.peak","memory.events"]:
        try: out[name]=(path/name).read_text().strip()
        except OSError: out[name]=None
    return out

def make_stress_case(i):
    # Unique identifiers defeat reuse of a common user prompt. Long inputs test context pressure periodically.
    if i%100==0:
        q=("Record: service is healthy; verify access before any change. "*70)+f"\nRequest {i}: Return only the number 7."
    elif i%5==0:
        q=f"စမ်းသပ်မှု {i}။ မှန်ကန်သော စာလုံးပေါင်းကို ရွေးပါ။ A. လုံခြုံရေး B. လုံချုံရေး။ A သို့မဟုတ် B တစ်လုံးသာ ဖြေပါ။"
    elif i%5==1:
        q=f'Request {i}: Return only JSON object with action "hold" and approved false.'
        return dict(id=f"stress-{i}",domain="stress",kind="json",question=q,answer='{"action":"hold","approved":false}')
    elif i%5==2:
        q=f"Request {i}: What is 10 minus 3? Return integer only."
    elif i%5==3:
        q=f"Request {i}: Which is safer? A server-side authorization B hidden button. Return one letter."
    else:
        q=f"Request {i}: Which is closer to password recovery? A reset credentials B shipping invoice. Return one letter."
    return dict(id=f"stress-{i}",domain="stress",kind="exact",question=q,answer="7" if i%100==0 or i%5==2 else "A")

def main():
    candidate,server,mode,suite=sys.argv[1:]
    if mode not in MODES or suite not in ("prepare","ablation","regression","stress"): raise ValueError("invalid test")
    tag=f"{candidate}-{mode}-{suite}"
    repo,rev,filename,license_id,upstream=MODELS[candidate]
    api=HfApi(token=False)
    if suite=="stress":
        # No network in the constrained inference run; use the exact manifest verified in prepare.
        manifest=json.loads(Path(f"{candidate}-verified-model.json").read_text())
        if (manifest["repo"],manifest["filename"])!=(repo,filename) or not manifest["revision"].startswith(rev):
            raise ValueError("Prefetch identity mismatch")
        from types import SimpleNamespace
        info=SimpleNamespace(sha=manifest["revision"],card_data={"license":manifest["license"]},siblings=[SimpleNamespace(rfilename=filename,size=manifest["bytes"],lfs=SimpleNamespace(sha256=manifest["sha256"]))])
    else:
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
    path=Path(hf_hub_download(repo,filename,revision=info.sha,token=False,local_files_only=(suite=="stress")))
    with path.open("rb") as s: sha=hashlib.file_digest(s,"sha256").hexdigest()
    if path.stat().st_size!=f.size or sha!=f.lfs.sha256: raise ValueError("Weight integrity failure")
    print(json.dumps(dict(candidate=candidate,repo=repo,revision=info.sha,file=filename,bytes=f.size,sha256=sha)),flush=True)
    if suite=="prepare":
        Path(f"{candidate}-verified-model.json").write_text(json.dumps(dict(repo=repo,filename=filename,revision=info.sha,license=actual_license,bytes=f.size,sha256=sha)))
        return
    before_cgroup=cgroup_info()
    if suite=="stress":
        if before_cgroup.get("memory.max")!="2147483648" or before_cgroup.get("memory.swap.max")!="0":
            raise RuntimeError("BLOCKED: actual 2 GiB cgroup with swap disabled required")
    data=Path("datasets/g0_cache_isolation.jsonl")
    cases=[json.loads(x) for x in data.read_text(encoding="utf-8").splitlines() if x]
    assert len(cases)==240 and len({x["id"] for x in cases})==240
    command=[server]+(["serve"] if Path(server).name=="llama" else [])+["-m",str(path),"-c","2048","-t","2","-ngl","0","-np","1","--host","127.0.0.1","--port","18881","--no-mmproj","-b","256","-ub","128"]
    command+=MODES[mode]
    # All four ablation arms get the same 40 requests and per-request cache_prompt=False.
    if suite=="ablation": cases=cases[:40]
    if suite=="stress": cases=[make_stress_case(i) for i in range(1,1001)]
    logpath=Path(f"{tag}-generation.log")
    print(json.dumps(dict(candidate=candidate,mode=mode,suite=suite,command=command,platform=platform.platform(),affinity=sorted(os.sched_getaffinity(0)))),flush=True)
    with logpath.open("w") as log:
        start=time.monotonic()
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        try:
            ready(proc)
            startup=time.monotonic()-start
            initial_memory=memory(proc.pid)
            token_samples=[]
            for sample in ["ဆော့ဖ်ဝဲစမ်းသပ်မှုသည် အရေးကြီးပါသည်။","ဖောက်သည်၏ အချက်အလက်ကို ကာကွယ်ရမည်။","စကားဝှက်ကို မည်သူ့ကိုမျှ မပြောပါနှင့်။","Software testing is important.","Protect customer information.","Never disclose a password."]:
                try:
                    ids=request("/tokenize",{"content":sample,"add_special":False})["tokens"]
                    token_samples.append(dict(text=sample,tokens=len(ids),characters=len(sample),utf8_bytes=len(sample.encode("utf-8"))))
                except Exception as exc:
                    token_samples.append(dict(text=sample,error=str(exc)))
            print(json.dumps(dict(candidate=candidate,initial_memory=initial_memory,token_samples=token_samples),ensure_ascii=False),flush=True)
            scores={}; rows=[]
            for index,c in enumerate(cases,1):
                start=time.monotonic()
                payload=dict(messages=[dict(role="user",content=c["question"])],temperature=0,seed=42,
                    max_tokens=(32 if suite=="stress" else (320 if c["kind"]=="review" else 128)),cache_prompt=False,stream=False,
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
                row["memory"]=memory(proc.pid)
                rows.append(row)
                if suite!="stress" or index%25==0 or index==1:
                    print(json.dumps(dict(mode=mode,suite=suite,index=index,**row),ensure_ascii=False),flush=True)
                # Default arms are short, but prevent runaway on this public runner.
                if row["memory"]["VmHWM"]>6*1048576: raise RuntimeError("diagnostic safety ceiling exceeded")
                if suite=="stress" and (index%100==0 or index==1):
                    print(json.dumps(dict(status="stress_checkpoint",candidate=candidate,index=index,memory=row["memory"],cgroup=cgroup_info())),flush=True)
            status=Path(f"/proc/{proc.pid}/status").read_text()
            peak=int(re.search(r"^VmHWM:\s+(\d+) kB",status,re.M).group(1))
            print(json.dumps(dict(status="cache_isolation_screen_only",candidate=candidate,mode=mode,suite=suite,requests_completed=len(rows),cgroup_before=before_cgroup,cgroup_final=cgroup_info(),revision=info.sha,model_sha256=sha,model_bytes=f.size,
                dataset_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),threads=2,context=2048,startup_seconds=startup,server_peak_rss_kib=peak,initial_memory=initial_memory,final_memory=memory(proc.pid),token_samples=token_samples,
                under_2_gib_server_rss=peak<=2097152,under_1_gib_server_rss=peak<=1048576,domains=scores,
                exact_correct=sum(d["correct"] for d in scores.values()),exact_total=sum(d["total"] for d in scores.values()),
                normalized_correct=sum(d["normalized_correct"] for d in scores.values()),
                aggregate_decode_tok_s=sum((a["timings"] or {}).get("predicted_n",0) for a in rows)/max(1e-9,sum((a["timings"] or {}).get("predicted_ms",0) for a in rows)/1000),
                median_wall_seconds=statistics.median(a["wall_seconds"] for a in rows),p95_wall_seconds=sorted(a["wall_seconds"] for a in rows)[math.ceil(.95*len(rows))-1],
                memory_growth_kib=memory(proc.pid)["VmRSS"]-initial_memory["VmRSS"],last_100_growth_kib=(rows[-1]["memory"]["VmRSS"]-rows[-101]["memory"]["VmRSS"]) if len(rows)>100 else None,
                truncated=sum(a["finish_reason"]=="length" for a in rows),
                manual_review_total=sum(d["review"] for d in scores.values()),quality_qualified=False,memory_qualified=False,embedding_qualified=False,
                rows=rows if suite!="stress" else [rows[i] for i in range(len(rows)) if i==0 or (i+1)%25==0]),ensure_ascii=False,indent=2),flush=True)
        finally:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: proc.kill();proc.wait()
    if suite=="regression": embedding_probe(command,tag)
if __name__=="__main__": main()
