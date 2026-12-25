"""Acquire the pinned public Base checkpoint for a bounded research CI smoke test.

No credentials, executable model files, or unpinned model revisions are accepted.
Upstream file metadata and the independently recorded weights digest are checked
before a local manifest is generated. This is not a release provenance signature.
"""
from __future__ import annotations
import hashlib
import json
import os
import shutil
from pathlib import Path
import sys

from huggingface_hub import HfApi, hf_hub_download

MODEL = "Qwen/Qwen3.5-0.8B-Base"
REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
WEIGHTS = "model.safetensors-00001-of-00001.safetensors"
WEIGHTS_SHA256 = "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c"
FILES = {
    "LICENSE", "config.json", "merges.txt", WEIGHTS,
    "model.safetensors.index.json", "preprocessor_config.json",
    "tokenizer.json", "tokenizer_config.json", "video_preprocessor_config.json",
    "vocab.json",
}
MAX_TOTAL = 2 * 1024**3
ENDPOINT = "https://huggingface.co"

def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def git_blob_hash(path):
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: prepare_g0_ci_snapshot.py MODEL_DIR MANIFEST")
    root, manifest = map(Path, sys.argv[1:])
    if root.exists() or manifest.exists():
        raise ValueError("Use fresh paths")
    if root.resolve() in manifest.resolve().parents:
        raise ValueError("Manifest must be outside model directory")
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    api = HfApi(endpoint=ENDPOINT, token=False)
    info = api.model_info(MODEL, revision=REVISION, token=False, files_metadata=True)
    if info.sha != REVISION or info.card_data is None or info.card_data.get("license") != "apache-2.0":
        raise ValueError("Unexpected upstream revision or license")
    records = {item.rfilename: item for item in info.siblings or [] if item.rfilename in FILES}
    if set(records) != FILES or any(not isinstance(item.size, int) or item.size <= 0 for item in records.values()):
        raise ValueError("Unexpected upstream inventory")
    if sum(item.size for item in records.values()) > MAX_TOTAL:
        raise ValueError("Download exceeds bounded budget")
    if records[WEIGHTS].lfs is None or records[WEIGHTS].lfs.sha256 != WEIGHTS_SHA256:
        raise ValueError("Weights digest differs from reviewed public digest")
    root.mkdir(parents=True)
    hashes = {}
    for name in sorted(FILES):
        item = records[name]
        cached = Path(hf_hub_download(MODEL, name, revision=REVISION, endpoint=ENDPOINT, token=False))
        dest = root / name
        shutil.copyfile(cached, dest)
        if dest.stat().st_size != item.size:
            raise ValueError(f"Unexpected size: {name}")
        sha = sha256_file(dest)
        if item.lfs is not None:
            if sha != item.lfs.sha256:
                raise ValueError(f"Upstream SHA256 mismatch: {name}")
        elif git_blob_hash(dest) != item.blob_id:
            raise ValueError(f"Upstream Git blob mismatch: {name}")
        hashes[name] = sha
    manifest.write_text(json.dumps(dict(model_id=MODEL, revision=REVISION, files=hashes), indent=2), encoding="utf-8")
    print(json.dumps(dict(model=MODEL, revision=REVISION, snapshot_bytes=sum(i.size for i in records.values()), weights_sha256=hashes[WEIGHTS], manifest_sha256=sha256_file(manifest)), indent=2))

if __name__ == "__main__":
    main()
