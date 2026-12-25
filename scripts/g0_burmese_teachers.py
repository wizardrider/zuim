"""Compare Burmese sentence-pair preferences of encoder and causal models.

Masked pseudo-log-likelihood and causal likelihood are different objectives.
Only within-model rankings are compared. Public smoke fixtures, not gold data.
"""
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

MODELS = {
    "qwen35": ("Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68", "qwen3_5"),
    "sea300": ("aisingapore/SEA-LION-ModernBERT-300M", "main", "modernbert"),
    "sea600": ("aisingapore/SEA-LION-ModernBERT-600M", "main", "modernbert"),
}
ENDPOINT = "https://huggingface.co"

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def prepare(key, root):
    name, revision, expected_type = MODELS[key]
    info = HfApi(endpoint=ENDPOINT, token=False).model_info(name, revision=revision, files_metadata=True, token=False)
    if (revision != "main" and not info.sha.startswith(revision)) or not re.fullmatch("[a-f0-9]{40}", info.sha) or info.card_data.get("license") != ("apache-2.0" if key=="qwen35" else "mit"):
        raise ValueError("Unexpected revision or license")
    allowed = {"config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "merges.txt", "vocab.json", "tokenizer.model", "generation_config.json", "model.safetensors.index.json", "LICENSE", "preprocessor_config.json", "video_preprocessor_config.json", "added_tokens.json", "spiece.model", "sentencepiece.bpe.model", "tokenizer.model.v3", "NOTICE"}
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


def assess(text, tok, model, masked, torch):
    enc=tok(text, return_tensors="pt", return_special_tokens_mask=True)
    ids=enc["input_ids"]
    attn=enc["attention_mask"]
    special=enc["special_tokens_mask"][0].tolist()
    positions=[i for i,v in enumerate(special) if not v]
    if not positions or ids.shape[1]>96:
        raise ValueError("Sentence outside bounded token budget")
    start=time.monotonic()
    values=[]
    with torch.inference_mode():
        if masked:
            if tok.mask_token_id is None:
                raise ValueError("Missing mask token")
            # Score only the original token at each masked position.
            # Small batches keep vocabulary projection memory bounded.
            for j in range(0,len(positions),2):
                pos=positions[j:j+2]
                batch=ids.repeat(len(pos),1)
                idx=torch.arange(len(pos))
                batch[idx,pos]=tok.mask_token_id
                logits=model(input_ids=batch,attention_mask=attn.repeat(len(pos),1),return_dict=True).logits[idx,pos].float()
                vals=logits.log_softmax(-1)[idx,ids[0,pos]]
                values.extend(vals.tolist())
        else:
            # Common prefix is not required; compare whole-sentence
            # causal likelihood excluding special tokens and first position.
            pos=[i for i in positions if i>0]
            if not pos:
                raise ValueError("No causal scoring positions")
            logits=model(input_ids=ids,attention_mask=attn,use_cache=False,return_dict=True).logits[0]
            vals=logits[[i-1 for i in pos]].float().log_softmax(-1)
            values=vals[torch.arange(len(pos)),ids[0,pos]].tolist()
    if not values or not all(__import__("math").isfinite(v) for v in values):
        raise ValueError("Nonfinite likelihood")
    # Normalization sensitivity is reported; neither method is a calibrated
    # comparable absolute probability across architectures/tokenizers.
    return dict(tokens=len(positions),scored_tokens=len(values),
                logp_per_token=sum(values)/len(values),
                logp_per_char=sum(values)/len(text),
                seconds=time.monotonic()-start)

def main():
    key=sys.argv[1]
    name,revision=prepare(key,Path(sys.argv[2]))
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForMaskedLM, Qwen3_5ForConditionalGeneration
    torch.set_num_threads(2)
    torch.manual_seed(0)
    masked=key!="qwen35"
    root=Path(sys.argv[2])
    start=time.monotonic()
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    cls=AutoModelForMaskedLM if masked else Qwen3_5ForConditionalGeneration
    model,loading=cls.from_pretrained(root,local_files_only=True,trust_remote_code=False,
                         use_safetensors=True,dtype=torch.float32,output_loading_info=True)
    if any(loading.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):
        raise ValueError("Incompatible checkpoint")
    model.eval()
    load=time.monotonic()-start
    dataset=Path("datasets/g0_burmese_teacher_pairs.jsonl")
    cases=[json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(cases)==16 and len({c["id"] for c in cases})==16
    counts={}
    tokens=chars=0
    for case in cases:
        a=assess(case["a"],tok,model,masked,torch)
        b=assess(case["b"],tok,model,masked,torch)
        wins={}
        for metric in ("logp_per_char","logp_per_token"):
            wins[metric]="a" if a[metric]>b[metric] else "b" if b[metric]>a[metric] else "tie"
        d=counts.setdefault(case["domain"],dict(total=0,char_correct=0,token_correct=0,agreement=0))
        d["total"]+=1
        d["char_correct"]+=int(wins["logp_per_char"]==case["answer"])
        d["token_correct"]+=int(wins["logp_per_token"]==case["answer"])
        d["agreement"]+=int(wins["logp_per_char"]==wins["logp_per_token"])
        tokens+=a["tokens"]+b["tokens"]
        chars+=len(case["a"])+len(case["b"])
        print(json.dumps(dict(id=case["id"],domain=case["domain"],a=a,b=b,answer=case["answer"],predicted=wins),ensure_ascii=False),flush=True)
    print(json.dumps(dict(model=name,revision=revision,objective="masked_pseudo_likelihood" if masked else "causal_likelihood",torch=torch.__version__,transformers=transformers.__version__,threads=2,dtype="float32",load_seconds=load,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,dataset_sha256=digest(dataset),total_text_tokens=tokens,total_unicode_codepoints=chars,domains=counts,quality_qualified=False,native_writing_qualified=False),ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
