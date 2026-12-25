"""CUDA calibration only: reproduce the V2 rank experiment, no weight publication."""
import argparse
import json
import random
import resource
import time
from pathlib import Path
from g1_micro_adaptation import load,read,sha,MODELS,TRIAGE
from g1_micro_v2 import DATA,DEV,OLD,WRITING
from zuim.micro_pilot import inject_ffn_lora
from zuim.micro_v2 import pooled,preference_loss
from zuim.screening_runner import prompt_for

PAIRS=OLD

def gpu_assess(text,tok,model,masked,torch):
    if masked: raise ValueError("Student causal scoring only")
    enc=tok(text,return_tensors="pt",return_special_tokens_mask=True)
    pos=[i for i,v in enumerate(enc.pop("special_tokens_mask")[0].tolist()) if not v and i>0]
    if not pos or enc["input_ids"].shape[1]>96: raise ValueError("Invalid scoring context")
    enc=enc.to("cuda")
    with torch.inference_mode():
        out=model(**enc,use_cache=False,return_dict=True).logits[0,[i-1 for i in pos]].float()
        losses=torch.nn.functional.cross_entropy(out,enc["input_ids"][0,pos],reduction="none")
    return dict(logp_per_char=-float(losses.sum())/len(text),logp_per_token=-float(losses.mean()))

def evaluate(model,tok,torch):
    model.eval()
    pairs=[]
    for row in read(PAIRS):
        a=gpu_assess(row["a"],tok,model,False,torch)
        b=gpu_assess(row["b"],tok,model,False,torch)
        pairs.append(dict(id=row["id"],domain=row["domain"],answer=row["answer"],
            char_prediction="a" if a["logp_per_char"]>b["logp_per_char"] else "b",
            token_prediction="a" if a["logp_per_token"]>b["logp_per_token"] else "b"))
    choices=[]
    with torch.inference_mode():
        for row in read(TRIAGE):
            if row["kind"]!="choice" or row["domain"]=="burmese": continue
            prompt=prompt_for(row)
            inp=tok(prompt,return_tensors="pt").to("cuda")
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
        inp=tok("Instruction: အသေးစားလုပ်ငန်းတစ်ခုအတွက် စကားဝှက်များကို လုံခြုံစွာ ထိန်းသိမ်းသင့်သည့် အကြောင်းရင်းကို မြန်မာလို ဝါကျနှစ်ကြောင်းဖြင့် ရေးပါ။\nResponse:",return_tensors="pt").to("cuda")
        n=inp["input_ids"].shape[1]
        gen=model.generate(**inp,max_new_tokens=64,do_sample=False)
        writing=tok.decode(gen[0,n:],skip_special_tokens=True)
    return dict(pair_char_correct=sum(r["answer"]==r["char_prediction"] for r in pairs),
                pair_token_correct=sum(r["answer"]==r["token_prediction"] for r in pairs),pair_total=len(pairs),
                non_burmese_correct=sum(r["answer"]==r["prediction"] for r in choices),non_burmese_total=len(choices),
                pairs=pairs,choices=choices,writing_output=writing,native_writing_qualified=False)


def supervised(model,tok,row,torch):
    # Match generation prompt including newline and teach explicit EOS.
    prefix=tok("Instruction: "+row["prompt"]+"\nResponse:\n",add_special_tokens=False)["input_ids"]
    target=tok(row["good"],add_special_tokens=False)["input_ids"]
    if tok.eos_token_id is None: raise ValueError("No EOS token")
    target=target+[tok.eos_token_id]
    if not prefix or len(prefix)+len(target)>256: raise ValueError("Training context budget")
    ids=torch.tensor([prefix+target],dtype=torch.long,device="cuda")
    # Project only target positions (and final unused token), not the full prompt.
    logits=model(input_ids=ids,use_cache=False,return_dict=True,logits_to_keep=len(target)+1).logits[0,:-1].float()
    loss=torch.nn.functional.cross_entropy(logits,ids[0,len(prefix):])
    return loss,len(prefix)+len(target),len(target)

def raw_score(model,tok,text,torch,with_feature=False):
    # Same causal score and normalization as the prior G0 pair test.
    enc=tok(text,return_tensors="pt",return_special_tokens_mask=True)
    positions=[i for i,v in enumerate(enc.pop("special_tokens_mask")[0].tolist()) if not v]
    pos=[i for i in positions if i>0]
    if not pos or enc["input_ids"].shape[1]>96: raise ValueError("Pair context budget")
    enc=enc.to("cuda")
    out=model(**enc,use_cache=False,return_dict=True,output_hidden_states=with_feature)
    logits=out.logits[0,[i-1 for i in pos]].float()
    losses=torch.nn.functional.cross_entropy(logits,enc["input_ids"][0,pos],reduction="none")
    vec=pooled(out.hidden_states[-1],positions) if with_feature else None
    return -losses.sum()/len(text),vec,int(enc["input_ids"].shape[1])


def evaluation(model,tok,torch):
    original=evaluate(model,tok,torch)
    results=[]
    for row in read(DEV):
        a=gpu_assess(row["a"],tok,model,False,torch)
        b=gpu_assess(row["b"],tok,model,False,torch)
        results.append(dict(id=row["id"],domain=row["domain"],answer=row["answer"],
            char_prediction="a" if a["logp_per_char"]>b["logp_per_char"] else "b",
            token_prediction="a" if a["logp_per_token"]>b["logp_per_token"] else "b"))
    writing=[]
    with torch.inference_mode():
        for prompt in WRITING:
            inp=tok("Instruction: "+prompt+"\nResponse:\n",return_tensors="pt").to("cuda")
            n=inp["input_ids"].shape[1]
            out=model.generate(**inp,max_new_tokens=96,do_sample=False)
            writing.append(dict(prompt=prompt,output=tok.decode(out[0,n:],skip_special_tokens=True),tokens=int(out.shape[1]-n)))
    return dict(original=original,new_dev_char_correct=sum(r["answer"]==r["char_prediction"] for r in results),
        new_dev_token_correct=sum(r["answer"]==r["token_prediction"] for r in results),new_dev_total=len(results),
        new_dev_pairs=results,writing=writing,native_writing_qualified=False)


def train(root,cache,report,precision):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU; choose an available GPU accelerator in Kaggle")
    if precision=="bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is not supported on this GPU")
    dtype={"fp32":torch.float32,"fp16":torch.float16,"bf16":torch.bfloat16}[precision]
    # Keep frozen weights and all trainable adapters FP32. Autocast only the
    # training forward passes, with explicit FP32 losses and optional scaling.
    torch.backends.cuda.matmul.allow_tf32=False
    tok,model,name,rev=load("qwen35",root)
    model=model.to("cuda")
    rows=read(DATA)
    if len(rows)!=44 or len({r["id"] for r in rows})!=44: raise ValueError("Training inventory")
    excluded={r[k] for r in read(OLD)+read(DEV) for k in ("a","b")}
    if any(r["good"] in excluded or r.get("bad") in excluded or r["prompt"] in WRITING for r in rows):
        raise ValueError("Exact dev overlap")
    payload=json.loads(cache.read_text())
    if payload["revision"]!=MODELS["sea300"][1] or payload["data_sha256"]!=sha(DATA):
        raise ValueError("Teacher cache mismatch")
    torch.cuda.reset_peak_memory_stats()
    before=evaluation(model,tok,torch)
    print(json.dumps(dict(phase="before",result=before),ensure_ascii=False),flush=True)
    torch.manual_seed(42)
    count=inject_ffn_lora(model)
    params=[p for p in model.parameters() if p.requires_grad]
    initial=[p.detach().clone() for p in params]
    optim=torch.optim.AdamW(params,lr=5e-5,weight_decay=0)
    # Use conservative FP16 scaling and bounded same-row recovery. A failed
    # gradient attempt must never reach optimizer.step or count as an update.
    def new_scaler(scale):
        return torch.amp.GradScaler("cuda",enabled=precision=="fp16",init_scale=scale,
                                   growth_interval=2000)
    scaler=new_scaler(16.0)
    named_params=[(name,p) for name,p in model.named_parameters() if p.requires_grad]
    random.Random(42).shuffle(rows)
    torch.cuda.synchronize()
    start=time.monotonic()
    steps=tokens=supervised_tokens=kd_steps=0
    attempts=attempted_tokens=overflow_retries=0
    model.train()
    for row in rows:
        for attempt in range(3 if precision=="fp16" else 1):
            if time.monotonic()-start>900:
                raise RuntimeError("Training time budget exceeded")
            tick=time.monotonic()
            attempts+=1
            optim.zero_grad(set_to_none=True)
            scale=float(scaler.get_scale())
            with torch.autocast("cuda",dtype=dtype,enabled=precision!="fp32"):
                sft,n,t=supervised(model,tok,row,torch)
            if not torch.isfinite(sft):
                raise ValueError(f"Nonfinite SFT forward loss at {row['id']}, scale={scale}")
            sft_value=float(sft.detach())
            scaler.scale(sft).backward()
            del sft
            p=payload["targets"].get(row["id"],{}).get("target")
            rank_value=None
            if p is not None:
                with torch.autocast("cuda",dtype=dtype,enabled=precision!="fp32"):
                    good,_,ng=raw_score(model,tok,row["good"],torch)
                    bad,_,nb=raw_score(model,tok,row["bad"],torch)
                    rank=preference_loss(good,bad,p)
                    loss=.3*rank
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite KD forward loss at {row['id']}, scale={scale}")
                rank_value=float(rank.detach())
                scaler.scale(loss).backward()
                del loss,rank,good,bad
                n+=ng+nb
            attempted_tokens+=n
            scaler.unscale_(optim)
            missing=[name for name,p in named_params if p.grad is None]
            nonfinite=[name for name,p in named_params
                       if p.grad is not None and not torch.isfinite(p.grad).all()]
            if missing or nonfinite:
                print(json.dumps(dict(event="gradient_rejected",id=row["id"],
                    attempt=attempt+1,scale=scale,missing_count=len(missing),
                    nonfinite_count=len(nonfinite),missing=missing[:8],
                    nonfinite=nonfinite[:8],sft_loss=sft_value,
                    rank_loss=rank_value)),flush=True)
                optim.zero_grad(set_to_none=True)
                if missing:
                    raise ValueError("Missing gradients; inspect graph connectivity")
                if precision!="fp16" or attempt==2 or scale<=1.0:
                    raise ValueError("Nonfinite gradients at recovery limit; no optimizer update")
                # Discard the entire failed accumulation and scaler state.
                # Retry the same row with lower scale, no weight/optimizer update.
                overflow_retries+=1
                scaler=new_scaler(max(1.0,scale/4.0))
                continue
            norm=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
            scaler.step(optim)
            scaler.update()
            torch.cuda.synchronize()
            steps+=1
            tokens+=n
            supervised_tokens+=t
            kd_steps+=int(p is not None)
            print(json.dumps(dict(step=steps,id=row["id"],sft_loss=sft_value,
                rank_loss=rank_value,gradient_norm=float(norm),processed_tokens=n,
                scale=scale,attempt=attempt+1,seconds=time.monotonic()-tick)),flush=True)
            break
    elapsed=time.monotonic()-start
    changed=sum(int(not torch.equal(a.detach(),b)) for a,b in zip(params,initial))
    if steps!=len(rows) or not changed or not kd_steps:
        raise RuntimeError("Incomplete or no actual update")
    after=evaluation(model,tok,torch)
    result=dict(status="cuda_calibration_only",gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,
        precision=precision,model=name,revision=rev,trainable_adapter_parameters=count,changed_adapter_tensors=changed,steps=steps,teacher_steps=kd_steps,
        processed_training_tokens=tokens,supervised_target_tokens=supervised_tokens,train_seconds=elapsed,processed_tokens_per_second=tokens/elapsed,
        attempted_training_tokens=attempted_tokens,training_attempts=attempts,overflow_retries=overflow_retries,final_loss_scale=float(scaler.get_scale()),
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
        gpu_total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,peak_host_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        data_sha256=sha(DATA),dev_sha256=sha(DEV),before=before,after=after,quality_qualified=False,memory_qualified=False,weights_published=False)
    report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--precision",choices=["fp32","fp16","bf16"],default="fp32")
    a=p.parse_args()
    train(a.root,a.cache,a.report,a.precision)
