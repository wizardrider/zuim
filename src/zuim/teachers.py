"""Offline teacher adapters and aligned multi-teacher similarity distillation.

Teachers are training-only. Never load them in the inference service.
The caller must supply an independently reviewed, immutable local snapshot.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re

import torch
from torch import Tensor
from torch.nn import functional as F

SEA_LION = "aisingapore/SEA-LION-ModernBERT-Embedding-300M"
QWEN = "Qwen/Qwen3-Embedding-0.6B"
TEACHERS = {SEA_LION: {"similarity": "STS", "query": "Retrieval", "document": None},
            QWEN: {"similarity": None, "query": "query", "document": None}}
MODULES = {"sentence_transformers.models.Transformer",
           "sentence_transformers.models.Pooling",
           "sentence_transformers.models.Normalize"}
MAX_BATCH = 64
MAX_TEXT = 8192
HEX = re.compile(r"[0-9a-f]{64}")
REVISION = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class TeacherIdentity:
    model_id: str
    revision: str
    manifest_sha256: str

    def __post_init__(self):
        if self.model_id not in TEACHERS or not REVISION.fullmatch(self.revision) or not HEX.fullmatch(self.manifest_sha256):
            raise ValueError("Invalid teacher identity")


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_snapshot(directory: Path, manifest: Path, identity: TeacherIdentity):
    if directory.is_symlink() or not directory.is_dir() or not manifest.is_file() or manifest.is_symlink():
        raise ValueError("Expected reviewed local snapshot and manifest")
    if manifest.stat().st_size > 65536 or _hash(manifest) != identity.manifest_sha256:
        raise ValueError("Manifest integrity failure")
    obj = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or obj.get("model_id") != identity.model_id or obj.get("revision") != identity.revision:
        raise ValueError("Manifest identity mismatch")
    inventory = obj.get("files")
    if not isinstance(inventory, dict) or not 1 <= len(inventory) <= 128:
        raise ValueError("Invalid snapshot inventory")
    root = directory.resolve()
    actual, size = set(), 0
    for p in root.rglob("*"):
        if p.is_symlink():
            raise ValueError("Snapshot symlink rejected")
        if p.is_dir():
            continue
        if not p.is_file():
            raise ValueError("Nonregular snapshot file")
        rel = p.relative_to(root).as_posix()
        if p.suffix not in {".json", ".safetensors", ".txt", ".model", ".md", ".jinja", ".tiktoken"} and p.name not in {"LICENSE", "NOTICE", ".gitattributes"}:
            raise ValueError("Unsupported snapshot file")
        actual.add(rel)
        size += p.stat().st_size
        if len(actual) > 128 or size > 8 * 1024**3:
            raise ValueError("Snapshot exceeds budget")
    if actual != set(inventory) or not {"modules.json", "config.json", "tokenizer.json"} <= actual or not any(p.endswith(".safetensors") for p in actual):
        raise ValueError("Snapshot inventory mismatch")
    for name, digest in inventory.items():
        if not isinstance(digest, str) or not HEX.fullmatch(digest) or _hash(root / name) != digest:
            raise ValueError("Snapshot file integrity failure")
    modules = json.loads((root / "modules.json").read_text(encoding="utf-8"))
    if not isinstance(modules, list) or not 2 <= len(modules) <= 3:
        raise ValueError("Unsupported teacher module list")
    kinds = []
    for item in modules:
        if not isinstance(item, dict) or item.get("type") not in MODULES:
            raise ValueError("Unsupported teacher module")
        module_path = item.get("path")
        if not isinstance(module_path, str):
            raise ValueError("Invalid teacher module path")
        posix = PurePosixPath(module_path)
        if posix.is_absolute() or ".." in posix.parts or "\\" in module_path:
            raise ValueError("Invalid teacher module path")
        if not (root / module_path).is_dir():
            raise ValueError("Missing teacher module path")
        kinds.append(item["type"])
    expected = ["sentence_transformers.models.Transformer", "sentence_transformers.models.Pooling"]
    if kinds[:2] != expected or (len(kinds) == 3 and kinds[2] != "sentence_transformers.models.Normalize"):
        raise ValueError("Unsupported teacher module order")
    return root


def _vectors(value: Tensor, count: int) -> Tensor:
    if not isinstance(value, Tensor) or value.ndim != 2 or value.shape[0] != count or not 1 <= value.shape[1] <= 4096:
        raise ValueError("Invalid embedding shape")
    if not value.is_floating_point() or not torch.isfinite(value).all():
        raise ValueError("Nonfinite or nonfloating embeddings")
    value = value.float()
    norms = torch.linalg.vector_norm(value, dim=-1)
    if not torch.isfinite(norms).all() or (norms <= 1e-8).any():
        raise ValueError("Invalid embedding norm")
    return F.normalize(value, dim=-1)


class LocalTeacher:
    def __init__(self, directory: Path, manifest: Path, identity: TeacherIdentity, *, max_length: int = 512):
        if type(max_length) is not int or not 32 <= max_length <= 2048:
            raise ValueError("Invalid teacher context")
        root = _verify_snapshot(directory, manifest, identity)
        from sentence_transformers import SentenceTransformer
        self.identity = identity
        self.model = SentenceTransformer(str(root), device="cpu",
                                         local_files_only=True, trust_remote_code=False,
                                         model_kwargs={"use_safetensors": True})
        self.model.max_seq_length = max_length
        self.model.eval()

    def encode(self, texts: list[str], *, role: str = "similarity") -> Tensor:
        if role not in TEACHERS[self.identity.model_id]:
            raise ValueError("Invalid embedding role")
        if not isinstance(texts, list) or not 1 <= len(texts) <= MAX_BATCH or any(
            not isinstance(t, str) or not t.strip() or len(t) > MAX_TEXT for t in texts
        ):
            raise ValueError("Invalid teacher batch")
        name = TEACHERS[self.identity.model_id][role]
        if name is not None and name not in self.model.prompts:
            raise ValueError("Expected teacher prompt missing")
        # Explicit empty prompt disables any snapshot default for documents.
        kwargs = {"prompt_name": name} if name is not None else {"prompt": ""}
        with torch.inference_mode():
            result = self.model.encode(texts, batch_size=min(8, len(texts)),
                                       convert_to_tensor=True, normalize_embeddings=True,
                                       show_progress_bar=False, **kwargs)
        return _vectors(result, len(texts)).detach().cpu()


@dataclass(frozen=True)
class TeacherBatch:
    identity: TeacherIdentity
    dataset_sha256: str
    row_ids: tuple[str, ...]
    embeddings: Tensor
    split: str = "train"
    role: str = "similarity"


def multi_teacher_loss(student: Tensor, row_ids: tuple[str, ...], dataset_sha256: str,
                       teachers: list[TeacherBatch], *, weights: list[float] | None = None,
                       temperature: float = 0.1) -> Tensor:
    """Match neighbor distributions in each independent teacher space.

    At least three rows are needed because a two-row off-diagonal softmax is
    degenerate. IDs and dataset digest bind the supplied batches, but do not
    independently establish source rights or split membership.
    """
    if not 3 <= len(row_ids) <= MAX_BATCH or any(not isinstance(r, str) or not r for r in row_ids) or len(set(row_ids)) != len(row_ids):
        raise ValueError("Require distinct aligned rows")
    if not HEX.fullmatch(dataset_sha256) or not math.isfinite(temperature) or not 0.01 <= temperature <= 1:
        raise ValueError("Invalid dataset digest or temperature")
    if not 1 <= len(teachers) <= 2 or len({t.identity.model_id for t in teachers}) != len(teachers):
        raise ValueError("Require distinct approved teacher types")
    if weights is None:
        weights = [1.0] * len(teachers)
    if len(weights) != len(teachers) or any(not math.isfinite(w) or not 0 < w <= 100 for w in weights):
        raise ValueError("Invalid teacher weights")
    s = _vectors(student, len(row_ids))
    mask = torch.eye(len(row_ids), dtype=torch.bool, device=s.device)
    logits = ((s @ s.T) / temperature).masked_fill(mask, -1e4)
    total = s.new_zeros(())
    for teacher, weight in zip(teachers, weights):
        if teacher.dataset_sha256 != dataset_sha256 or teacher.row_ids != row_ids or teacher.split != "train" or teacher.role != "similarity":
            raise ValueError("Teacher batch is not aligned training evidence")
        t = _vectors(teacher.embeddings.detach(), len(row_ids)).to(s.device)
        target = ((t @ t.T) / temperature).masked_fill(mask, -1e4).softmax(-1)
        total = total + weight * F.kl_div(logits.log_softmax(-1), target, reduction="batchmean")
    result = total / sum(weights)
    if not torch.isfinite(result):
        raise ValueError("Nonfinite distillation loss")
    return result
