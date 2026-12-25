"""Real CPU micro-adaptation, fixed public synthetic data, no published weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import sys
import time

from g0_burmese_teachers import prepare, assess, MODELS
from zuim.micro_pilot import inject_ffn_lora, teacher_target, soft_pair_loss
from zuim.screening_runner import prompt_for

DATA=Path("datasets/g1_micro_train.jsonl")
PAIRS=Path("datasets/g0_burmese_teacher_pairs.jsonl")
TRIAGE=Path("datasets/g0_public_triage.jsonl")
MODELS["sea300"]=("aisingapore/SEA-LION-ModernBERT-300M","e3d70b810769bf86ae9041d1943e0ecd10b62b31","modernbert")

def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def offline():
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"

def load(key, root):
    name,rev=prepare(key,root)
    offline()
    import torch
    from transformers import AutoTokenizer, AutoModelForMaskedLM, Qwen3_5ForConditionalGeneration
    torch.set_num_threads(4)
    torch.manual_seed(42)
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    cls=AutoModelForMaskedLM if key=="sea300" else Qwen3_5ForConditionalGeneration
    model,info=cls.from_pretrained(root,local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.float32,output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):
        raise ValueError("Checkpoint mismatch")
    return tok,model,name,rev

def teacher(root,out):
    import torch
    tok,model,name,rev=load("sea300",root)
    model.eval()
    targets={}
    for row in read(DATA):
        if row["kind"]!="pair": continue
        a=assess(row["good"],tok,model,True,torch)
        b=assess(row["bad"],tok,model,True,torch)
        p=teacher_target(a["logp_per_char"],b["logp_per_char"]) if a["logp_per_token"]>b["logp_per_token"] else None
        targets[row["id"]]=dict(target=p,good=a,bad=b)
    accepted=sum(v["target"] is not None for v in targets.values())
    if accepted<8: raise ValueError("Insufficient teacher agreement")
    result=dict(model=name,revision=rev,data_sha256=sha(DATA),targets=targets,accepted=accepted)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(dict(teacher=name,revision=rev,accepted=accepted,total=len(targets),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)

def evaluate(model,tok,torch):
    model.eval()
    pairs=[]
    for row in read(PAIRS):
        a=assess(row["a"],tok,model,False,torch)
        b=assess(row["b"],tok,model,False,torch)
        pairs.append(dict(id=row["id"],domain=row["domain"],answer=row["answer"],
            char_prediction="a" if a["logp_per_char"]>b["logp_per_char"] else "b",
            token_prediction="a" if a["logp_per_token"]>b["logp_per_token"] else "b"))
    choices=[]
    with torch.inference_mode():
        for row in read(TRIAGE):
            if row["kind"]!="choice" or row["domain"]=="burmese": continue
            prompt=prompt_for(row)
            inp=tok(prompt,return_tensors="pt")
            n=inp["input_ids"].shape[1]
            prefix=inp["input_ids"][0].tolist()
            ids=[]
            for letter in "ABCD":
                full=tok(prompt+" "+letter,return_tensors="pt")["input_ids"][0].tolist()
                if full[:n]!=prefix or len(full)!=n+1: raise ValueError("Choice token contract")
                ids.append(full[-1])
            scores=model(**inp,use_cache=False,return_dict=True,logits_to_keep=1).logits[0,-1,ids]
            pred="ABCD"[int(scores.argmax())]
            choices.append(dict(id=row["id"],answer=row["answer"],prediction=pred))
        inp=tok("Instruction: အသေးစားလုပ်ငန်းတစ်ခုအတွက် စကားဝှက်များကို လုံခြုံစွာ ထိန်းသိမ်းသင့်သည့် အကြောင်းရင်းကို မြန်မာလို ဝါကျနှစ်ကြောင်းဖြင့် ရေးပါ။\nResponse:",return_tensors="pt")
        n=inp["input_ids"].shape[1]
        gen=model.generate(**inp,max_new_tokens=64,do_sample=False)
        writing=tok.decode(gen[0,n:],skip_special_tokens=True)
    return dict(pair_char_correct=sum(r["answer"]==r["char_prediction"] for r in pairs),
                pair_token_correct=sum(r["answer"]==r["token_prediction"] for r in pairs),pair_total=len(pairs),
                non_burmese_correct=sum(r["answer"]==r["prediction"] for r in choices),non_burmese_total=len(choices),
                pairs=pairs,choices=choices,writing_output=writing,native_writing_qualified=False)

def completion(model,tok,prompt,response,torch):
    # Explicit boundary, identical tokenization for both arms.
    prefix=tok("Instruction: "+prompt+"\nResponse:\n",add_special_tokens=False)["input_ids"]
    suffix=tok(response,add_special_tokens=False)["input_ids"]
    if not prefix or not suffix or len(prefix)+len(suffix)>256:
        raise ValueError("Invalid training token budget")
    ids=torch.tensor([prefix+suffix],dtype=torch.long)
    logits=model(input_ids=ids,use_cache=False,return_dict=True).logits[0,len(prefix)-1:-1].float()
    losses=torch.nn.functional.cross_entropy(logits,ids[0,len(prefix):],reduction="none")
    return losses.mean(), -losses.sum()/len(response), len(prefix)+len(suffix),len(suffix)

def train(root,arm,cache):
    import torch
    from transformers import __version__ as transformers_version
    tok,model,name,rev=load("qwen35",root)
    rows=read(DATA)
    if len(rows)!=32 or len({r["id"] for r in rows})!=32: raise ValueError("Training inventory mismatch")
    # Existing public development tests may not be used for training.
    eval_text={r[k] for r in read(PAIRS) for k in ("a","b")}
    if any(r["good"] in eval_text or r.get("bad") in eval_text for r in rows): raise ValueError("Exact test leakage")
    teacher_scores={}
    if arm=="kd":
        payload=json.loads(cache.read_text(encoding="utf-8"))
        if payload["data_sha256"]!=sha(DATA) or payload["revision"]!=MODELS["sea300"][1]:
            raise ValueError("Teacher cache mismatch")
        teacher_scores=payload["targets"]
    before=evaluate(model,tok,torch)
    print(json.dumps(dict(arm=arm,phase="before",result=before),ensure_ascii=False),flush=True)
    torch.manual_seed(42)
    trainable=inject_ffn_lora(model)
    params=[p for p in model.parameters() if p.requires_grad]
    initial=[p.detach().clone() for p in params]
    optim=torch.optim.AdamW(params,lr=1e-4,weight_decay=0)
    random.Random(42).shuffle(rows)
    start=time.monotonic()
    steps=tokens=supervised=kd_steps=0
    history=[]
    model.train()
    for row in rows:
        if time.monotonic()-start>720: break
        tick=time.monotonic()
        optim.zero_grad(set_to_none=True)
        sft,good,n,targets=completion(model,tok,row["prompt"],row["good"],torch)
        objective=sft
        teacher_p=teacher_scores.get(row["id"],{}).get("target")
        if teacher_p is not None:
            _,bad,m,_=completion(model,tok,row["prompt"],row["bad"],torch)
            objective=objective+.2*soft_pair_loss(good,bad,teacher_p)
            n+=m
            kd_steps+=1
        if not torch.isfinite(objective): raise ValueError("Nonfinite objective")
        objective.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
            raise ValueError("Missing or nonfinite adapter gradients")
        norm=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
        optim.step()
        steps+=1
        tokens+=n
        supervised+=targets
        record=dict(step=steps,id=row["id"],loss=float(objective.detach()),sft=float(sft.detach()),gradient_norm=float(norm),processed_tokens=n,seconds=time.monotonic()-tick,teacher_target=teacher_p)
        history.append(record)
        print(json.dumps(record),flush=True)
    elapsed=time.monotonic()-start
    changed=sum(int(not torch.equal(p.detach(),old)) for p,old in zip(params,initial))
    if not steps or not changed or (arm=="kd" and not kd_steps): raise ValueError("No verified training update")
    after=evaluate(model,tok,torch)
    report=dict(status="micro_training_evidence_only",arm=arm,model=name,revision=rev,torch=torch.__version__,transformers=transformers_version,threads=4,dtype="float32",trainable_parameters=trainable,changed_adapter_tensors=changed,planned_steps=32,completed_steps=steps,teacher_steps=kd_steps,processed_training_tokens=tokens,supervised_target_tokens=supervised,train_seconds=elapsed,processed_tokens_per_second=tokens/elapsed,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,data_sha256=sha(DATA),pair_test_sha256=sha(PAIRS),triage_sha256=sha(TRIAGE),before=before,after=after,quality_qualified=False,memory_qualified=False,weights_published=False)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    if steps!=32: raise RuntimeError("Time cap reached: incomplete matched-budget pilot")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["teacher","sft","kd"])
    parser.add_argument("root",type=Path)
    parser.add_argument("--cache",type=Path,required=True)
    a=parser.parse_args()
    if a.mode=="teacher": teacher(a.root,a.cache)
    else: train(a.root,a.mode,a.cache)

if __name__=="__main__":
    main()
