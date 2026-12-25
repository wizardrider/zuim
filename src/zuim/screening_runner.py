"""Opt-in offline Linux Base-model screening; not native-runtime qualification."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

from zuim.qualification import verify_snapshot
from zuim.screening import load_jsonl, validate

def prompt_for(case):
    if case["kind"] == "human_review":
        return "Instruction: " + case["prompt"] + "\nResponse:"
    options = "\n".join(f"{letter}. {option}" for letter, option in zip("ABCD", case["options"]))
    return ("Choose one correct answer, A, B, C or D. Output the letter only.\n"
            "Example: 2+2? A. 1 B. 4 C. 5 D. 6\nAnswer: B\n\nQuestion: "
            + case["prompt"] + "\n" + options + "\nAnswer:")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("cases", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--limit", type=int, default=3)
    p.add_argument("--choice-likelihood", action="store_true", help="Separate constrained next-token choice diagnostic")
    a = p.parse_args()
    if sys.platform != "linux" or not 1 <= a.threads <= 4 or not 1 <= a.limit <= 120:
        p.error("Linux, 1-4 threads and 1-120 cases required")
    meta_path = a.output.with_suffix(".metadata.json")
    if a.output.exists() or meta_path.exists():
        p.error("Refusing to overwrite output")
    evidence = verify_snapshot(a.model, a.manifest)
    cases = load_jsonl(a.cases)
    validate(cases)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    start = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(str(a.model), local_files_only=True, trust_remote_code=False)
    model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(a.model), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float32, output_loading_info=True)
    if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Incompatible checkpoint")
    model.eval()
    load_seconds = time.monotonic() - start
    with a.output.open("x", encoding="utf-8") as f:
        for case in cases[:a.limit]:
            inp = tokenizer(prompt_for(case), return_tensors="pt", truncation=False)
            n = inp["input_ids"].shape[1]
            if n > 1024:
                raise ValueError("Prompt exceeds bounded context")
            start = time.monotonic()
            with torch.inference_mode():
                if a.choice_likelihood and case["kind"] == "choice":
                    prefix = inp["input_ids"][0].tolist()
                    option_ids = {}
                    for letter in "ABCD":
                        full = tokenizer(prompt_for(case) + " " + letter, return_tensors="pt", truncation=False)["input_ids"][0].tolist()
                        if full[:n] != prefix or len(full) != n + 1:
                            raise ValueError("Choice suffix must be one token without changing the prefix")
                        option_ids[letter] = full[-1]
                    if len(set(option_ids.values())) != 4:
                        raise ValueError("Choice tokens must be distinct")
                    logits = model(**inp, use_cache=False, return_dict=True, logits_to_keep=1).logits[0, -1].float()
                    if not torch.isfinite(logits).all():
                        raise ValueError("Nonfinite next-token logits")
                    scores = {k: float(logits[v]) for k, v in option_ids.items()}
                    answer = max(scores, key=scores.get)
                    row = dict(id=case["id"], output=answer, input_tokens=n,
                               generated_tokens=0, choice_logits=scores, mode="constrained_choice")
                else:
                    out = model.generate(**inp, max_new_tokens=4 if case["kind"] == "choice" else 128, do_sample=False)
                    gen = out[0, n:]
                    row = dict(id=case["id"], output=tokenizer.decode(gen, skip_special_tokens=True),
                               input_tokens=n, generated_tokens=int(gen.numel()), mode="greedy_generation")
            row["elapsed_seconds"] = time.monotonic() - start
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    meta = dict(**evidence, status="development_screen_only", quality_qualified=False,
                memory_qualified=False, dataset_sha256=hashlib.sha256(a.cases.read_bytes()).hexdigest(),
                torch=torch.__version__, transformers=transformers.__version__, platform=platform.platform(),
                threads=a.threads, dtype="float32", load_seconds=load_seconds,
                choice_mode="constrained_next_token" if a.choice_likelihood else "strict_greedy_generation",
                process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with meta_path.open("x", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

if __name__ == "__main__":
    main()
