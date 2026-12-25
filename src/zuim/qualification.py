"""Offline, fail-closed qualification of an owner-reviewed local candidate.

This is a smoke probe, not a trained-model, accuracy or deployment gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import resource
import sys
import time

CANDIDATE = "Qwen/Qwen3.5-0.8B-Base"
MAX_FILES = 128
MAX_BYTES = 8 * 1024**3
SHA256 = re.compile(r"[0-9a-f]{64}")
REVISION = re.compile(r"[0-9a-f]{40}")


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_snapshot(directory: Path, manifest_path: Path) -> dict:
    """Manifest is a trusted, independently reviewed input, not a signature."""
    root = directory.resolve(strict=True)
    if not root.is_dir() or directory.is_symlink():
        raise ValueError("Expected a real local model directory")
    if manifest_path.stat().st_size > 65536:
        raise ValueError("Manifest too large")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("model_id") != CANDIDATE:
        raise ValueError("Unexpected candidate")
    revision = manifest.get("revision")
    if not isinstance(revision, str) or not REVISION.fullmatch(revision):
        raise ValueError("Require immutable upstream revision")
    files = manifest.get("files")
    if not isinstance(files, dict) or not 1 <= len(files) <= MAX_FILES:
        raise ValueError("Invalid file inventory")
    if not {"config.json", "tokenizer.json"} <= files.keys() or not any(
        name.endswith(".safetensors") for name in files
    ):
        raise ValueError("Incomplete snapshot inventory")
    actual = set()
    total = 0
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Symlinks are not permitted in snapshot")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("Nonregular file in snapshot")
        name = path.relative_to(root).as_posix()
        actual.add(name)
        total += path.stat().st_size
        if len(actual) > MAX_FILES or total > MAX_BYTES:
            raise ValueError("Snapshot exceeds qualification budget")
    if actual != set(files):
        raise ValueError("Unexpected or missing snapshot files")
    for name, digest in files.items():
        posix = PurePosixPath(name)
        if (posix.is_absolute() or ".." in posix.parts or
                posix.as_posix() != name or "\\" in name):
            raise ValueError("Unsafe manifest path")
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            raise ValueError("Invalid digest")
        if posix.suffix not in {".json", ".safetensors", ".txt", ".md", ".jinja", ".model", ".tiktoken"} and posix.name not in {"LICENSE", "NOTICE", ".gitattributes"}:
            raise ValueError("Unsupported snapshot file")
        if sha256_file(root / name) != digest:
            raise ValueError(f"Digest mismatch: {name}")
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config")
    if config.get("model_type") != "qwen3_5" or not isinstance(text, dict) or text.get("hidden_size") != 1024:
        raise ValueError("Unexpected Qwen3.5 text configuration")
    return {"model_id": CANDIDATE, "revision": revision, "snapshot_bytes": total,
            "manifest_sha256": sha256_file(manifest_path), "hidden_size": 1024}


def probe(directory: Path, manifest_path: Path, threads: int = 2) -> dict:
    if not 1 <= threads <= 4:
        raise ValueError("Threads must be in [1, 4]")
    evidence = verify_snapshot(directory, manifest_path)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True,
                                             trust_remote_code=False)
    # Full upstream class deliberately used for the initial compatibility
    # probe. Vision is not invoked. This is not the optimized text runtime.
    model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float32, output_loading_info=True,
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Checkpoint load reported incompatible weights")
    model.eval()
    load_seconds = time.perf_counter() - start
    rows = []
    for language, prompt in [
        ("en", "Summarize this: Software should validate user input."),
        ("my", "ဆော့ဖ်ဝဲတွင် အသုံးပြုသူ၏ အချက်အလက်ကို စစ်ဆေးပါ။"),
        ("mixed", "API ကို စစ်ဆေးပြီး JSON ပြန်ပေးပါ။"),
    ]:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
        with torch.inference_mode():
            start = time.perf_counter()
            result = model(**inputs, output_hidden_states=True, use_cache=False,
                           return_dict=True, logits_to_keep=1)
            hidden = result.hidden_states[-1]
            if tuple(hidden.shape) != (1, inputs["input_ids"].shape[1], 1024) or not torch.isfinite(hidden).all():
                raise ValueError("Invalid hidden-state contract")
            feature_seconds = time.perf_counter() - start
            del hidden, result
            start = time.perf_counter()
            output = model.generate(**inputs, max_new_tokens=8, do_sample=False)
            generation_seconds = time.perf_counter() - start
        count = output.shape[1] - inputs["input_ids"].shape[1]
        if not 1 <= count <= 8:
            raise ValueError("Invalid generation token count")
        rows.append({"language": language, "input_tokens": inputs["input_ids"].shape[1],
                     "generated_tokens": count, "feature_seconds": feature_seconds,
                     "generation_seconds": generation_seconds})
    # Linux ru_maxrss is KiB. Not equivalent to isolated service cgroup peak.
    return {**evidence, "status": "smoke_pass", "quality_qualified": False,
            "memory_qualified": False, "platform": platform.platform(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "threads": threads, "dtype": "float32", "load_seconds": load_seconds,
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "samples": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Qualification probe currently supports Linux only")
    if args.verify_only:
        result = {**verify_snapshot(args.directory, args.manifest),
                  "status": "integrity_only", "quality_qualified": False, "memory_qualified": False}
    else:
        result = probe(args.directory, args.manifest, args.threads)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
