"""Explicit resource and release controls; planning settings are not qualification evidence."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    max_context: int
    peak_ram_mib: int
    max_batch: int = 1

PROFILES = {p.name: p for p in (RuntimeProfile("eco",512,768), RuntimeProfile("standard",2048,1024), RuntimeProfile("compatibility",4096,2048))}


def check_request(profile: RuntimeProfile, *, input_tokens: int, output_tokens: int = 0, batch: int = 1):
    if input_tokens <= 0 or output_tokens < 0 or batch <= 0:
        raise ValueError("Invalid request sizes")
    if input_tokens + output_tokens > profile.max_context or batch > profile.max_batch:
        raise ValueError("Resource budget exceeded")


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def embedding_space_id(*, artifact_sha256: str, tokenizer_sha256: str, pooling: str,
                       purpose: str, dimension: int, normalization: str = "l2") -> str:
    fields = dict(artifact_sha256=artifact_sha256, tokenizer_sha256=tokenizer_sha256,
                  pooling=pooling, purpose=purpose, dimension=dimension, normalization=normalization)
    if dimension <= 0 or any(len(d) != 64 or any(c not in "0123456789abcdef" for c in d) for d in (artifact_sha256,tokenizer_sha256)):
        raise ValueError("Invalid fingerprint fields")
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",",":")).encode()).hexdigest()


def cgroup_memory() -> dict:
    root = Path("/sys/fs/cgroup")
    result = {}
    for name in ("memory.current", "memory.peak", "memory.max"):
        try:
            raw = (root / name).read_text().strip()
            result[name] = None if raw == "max" else int(raw)
        except (OSError, ValueError):
            result[name] = None
    return result
