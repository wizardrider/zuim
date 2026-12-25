"""Bounded public Base-model triage; not held-out qualification."""
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import sys
import time

from huggingface_hub import HfApi, hf_hub_download
from zuim.screening import load_jsonl, validate, score
from zuim.screening_runner import prompt_for

MODELS = {
    "qwen35": ("Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68", "qwen3_5"),
    "minicpm": ("openbmb/MiniCPM5-1B-Base", "f120ef9", "llama"),
    "qwen25": ("Qwen/Qwen2.5-1.5B", "8faed76", "qwen2"),
}
ENDPOINT = "https://huggingface.co"

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def prepare(key, root):
    name, revision, expected_type = MODELS[key]
    info = HfApi(endpoint=ENDPOINT, token=False).model_info(name, revision=revision, files_metadata=True, token=False)
    if not info.sha.startswith(revision) or not re.fullmatch("[a-f0-9]{40}", info.sha) or info.card_data.get("license") != "apache-2.0":
        raise ValueError("Unexpected revision or license")
    allowed = {"config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "merges.txt", "vocab.json", "tokenizer.model", "generation_config.json", "model.safetensors.index.json", "LICENSE", "preprocessor_config.json", "video_preprocessor_config.json", "added_tokens.json"}
    files = [f for f in info.siblings if f.rfilename in allowed or re.fullmatch(r"model(?:\.safetensors-\d+-of-\d+|-\d+-of-\d+)?\.safetensors", f.rfilename)]
    if not {"config.json", "tokenizer_config.json"} <= {f.rfilename for f in files} or not any(f.rfilename.endswith(".safetensors") for f in files):
        raise ValueError("Incomplete inventory")
    if any(not isinstance(f.size,int) or f.size <= 0 for f in files) or sum(f.size for f in files)>4*1024**3 or len(files)>32:
        raise ValueError("Snapshot budget")
    root.mkdir()
    hashes={}
    for f in files:
        p=Path(hf_hub_download(name,f.rfilename,revision=info.sha,token=False,endpoint=ENDPOINT))
        dest=root/f.rfilename
        shutil.copyfile(p,dest)
        if dest.stat().st_size!=f.size:
            raise ValueError("Size mismatch")
        sha=digest(dest)
        if f.lfs is not None:
            if sha!=f.lfs.sha256:
                raise ValueError("LFS digest mismatch")
        else:
            h=hashlib.sha1(usedforsecurity=False)
            h.update(f"blob {f.size}\0".encode())
            h.update(dest.read_bytes())
            if h.hexdigest()!=f.blob_id:
                raise ValueError("Git blob mismatch")
        hashes[f.rfilename]=sha
    if key=="qwen35" and hashes.get("model.safetensors-00001-of-00001.safetensors")!="c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c":
        raise ValueError("Unexpected known Base digest")
    config=json.loads((root/"config.json").read_text())
    if config.get("model_type")!=expected_type:
        raise ValueError("Architecture mismatch")
    print(json.dumps(dict(model=name,revision=info.sha,hashes=hashes),ensure_ascii=False),flush=True)
    return name,info.sha

def main():
    key=sys.argv[1]
    root=Path(sys.argv[2])
    name,revision=prepare(key,root)
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen3_5ForConditionalGeneration
    torch.set_num_threads(2)
    torch.manual_seed(0)
    start=time.monotonic()
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    cls=Qwen3_5ForConditionalGeneration if key=="qwen35" else AutoModelForCausalLM
    model,loading=cls.from_pretrained(root,local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.float32,output_loading_info=True)
    if any(loading.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):
        raise ValueError("Incompatible checkpoint")
    model.eval()
    load=time.monotonic()-start
    dataset=Path("datasets/g0_public_triage.jsonl")
    cases=load_jsonl(dataset)
    validate(cases)
    results=[]
    for case in cases:
        prompt=prompt_for(case)
        inp=tok(prompt,return_tensors="pt")
        n=inp["input_ids"].shape[1]
        if n>1024: raise ValueError("Context limit")
        start=time.monotonic()
        with torch.inference_mode():
            if case["kind"]=="choice":
                prefix=inp["input_ids"][0].tolist()
                scores={}
                for letter in "ABCD":
                    full=tok(prompt+" "+letter,return_tensors="pt")["input_ids"][0].tolist()
                    if full[:n]!=prefix or len(full)!=n+1: raise ValueError("Choice token contract")
                    scores[letter]=full[-1]
                if len(set(scores.values()))!=4: raise ValueError("Duplicate token")
                logits=model(**inp,use_cache=False,return_dict=True,logits_to_keep=1).logits[0,-1].float()
                if not torch.isfinite(logits).all(): raise ValueError("Nonfinite logits")
                values={k:float(logits[v]) for k,v in scores.items()}
                output=max(values,key=values.get)
                row=dict(id=case["id"],output=output,choice_logits=values)
            else:
                out=model.generate(**inp,max_new_tokens=96,do_sample=False)
                row=dict(id=case["id"],output=tok.decode(out[0,n:],skip_special_tokens=True),generated_tokens=int(out.shape[1]-n))
        row.update(input_tokens=n,elapsed_seconds=time.monotonic()-start)
        results.append(row)
        print(json.dumps(row,ensure_ascii=False),flush=True)
    print(json.dumps(dict(model=name,revision=revision,torch=torch.__version__,transformers=transformers.__version__,threads=2,dtype="float32",load_seconds=load,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,dataset_sha256=digest(dataset),report=score(cases,results)),ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
