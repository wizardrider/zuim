"""Bounded immutable training-only feature shards using safetensors.

Cache identity binds input provenance, model/tokenizer and extraction policy.
This is an offline training utility, not part of the inference RAM budget.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import torch
from torch import Tensor

from .dataset import MAX_BYTES, validate_dataset

HEX = re.compile(r"[0-9a-f]{64}")
REV = re.compile(r"[0-9a-f]{40}")
MAX_ROWS = 4096
MAX_SHARD_BYTES = 40 * 1024 * 1024
MAX_HEADER_BYTES = 1024 * 1024


@dataclass(frozen=True)
class FeatureKey:
    dataset_sha256: str
    source_catalog_sha256: str
    foundation_revision: str
    foundation_manifest_sha256: str
    tokenizer_sha256: str
    extractor_version: str
    row_ids: tuple[str, ...]
    max_length: int = 512
    hidden_size: int = 1024
    split: str = "train"
    pooling: str = "last_valid_token"

    def __post_init__(self):
        for field in ("dataset_sha256", "source_catalog_sha256", "foundation_manifest_sha256", "tokenizer_sha256"):
            if not HEX.fullmatch(getattr(self, field)):
                raise ValueError("Invalid feature provenance digest")
        if not REV.fullmatch(self.foundation_revision) or not REV.fullmatch(self.extractor_version):
            raise ValueError("Require immutable foundation and extractor revisions")
        if self.split != "train" or self.pooling != "last_valid_token":
            raise ValueError("Unsupported extraction policy")
        if type(self.max_length) is not int or not 32 <= self.max_length <= 2048 or self.hidden_size != 1024:
            raise ValueError("Unsupported feature dimensions")
        if not isinstance(self.row_ids, tuple) or not 1 <= len(self.row_ids) <= MAX_ROWS or any(
            not isinstance(r, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", r)
            for r in self.row_ids
        ) or len(set(self.row_ids)) != len(self.row_ids):
            raise ValueError("Invalid row identifiers")

    def canonical(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def read_training_inputs(dataset: Path, catalog: Path, key: FeatureKey) -> list[str]:
    """Return only ordered, explicitly requested training rows."""
    report = validate_dataset(dataset, catalog)
    if report["dataset_sha256"] != key.dataset_sha256 or report["source_catalog_sha256"] != key.source_catalog_sha256:
        raise ValueError("Dataset provenance mismatch")
    with dataset.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES or hashlib.sha256(raw).hexdigest() != key.dataset_sha256:
        raise ValueError("Dataset changed after admission")
    requested = set(key.row_ids)
    texts = {}
    for line in raw.splitlines():
        row = json.loads(line)
        if row["id"] in requested:
            if row["split"] != "train":
                raise ValueError("Evaluation row cannot enter feature training cache")
            texts[row["id"]] = row["input"]
    if set(texts) != requested:
        raise ValueError("Unknown feature row")
    return [texts[r] for r in key.row_ids]


def _checked(features: Tensor, key: FeatureKey) -> Tensor:
    if not isinstance(features, Tensor) or features.shape != (len(key.row_ids), key.hidden_size):
        raise ValueError("Invalid feature shape")
    if features.dtype != torch.float32 or features.device.type != "cpu":
        raise ValueError("Require CPU float32 features")
    if not torch.isfinite(features).all():
        raise ValueError("Nonfinite features")
    return features.detach().contiguous().clone()


def extract_frozen_features(model, tokenizer, dataset: Path, catalog: Path, key: FeatureKey, *, batch_size=4) -> Tensor:
    """Extract admitted input rows without updating the frozen backbone.

    The caller must bind model/tokenizer objects to the reviewed identities in
    the key; this utility does not verify an arbitrary Python object's origin.
    """
    if type(batch_size) is not int or not 1 <= batch_size <= 16:
        raise ValueError("Invalid extraction batch size")
    if not getattr(model, "freeze", False) or any(p.requires_grad for p in model.backbone.parameters()):
        raise ValueError("Require a frozen backbone")
    texts = read_training_inputs(dataset, catalog, key)
    model.eval()
    rows = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                            max_length=key.max_length, return_tensors="pt")
        with torch.no_grad():
            features = model.features(encoded["input_ids"], encoded["attention_mask"])
        rows.append(features.detach().to(device="cpu", dtype=torch.float32))
    return _checked(torch.cat(rows, dim=0), key)


def write_cache(path: Path, key: FeatureKey, features: Tensor) -> str:
    """Publish a new immutable shard atomically; never overwrite."""
    from safetensors.torch import save

    raw = save({"features": _checked(features, key)}, metadata={"zuim_key": key.canonical()})
    if len(raw) > MAX_SHARD_BYTES:
        raise ValueError("Feature shard exceeds budget")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".zuim-cache-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return hashlib.sha256(raw).hexdigest()


def read_cache(path: Path, key: FeatureKey, expected_sha256: str) -> Tensor:
    """Validate exact bytes and provenance before returning trainable tensors."""
    from safetensors.torch import load

    if not HEX.fullmatch(expected_sha256) or path.is_symlink() or not path.is_file():
        raise ValueError("Invalid feature shard")
    with path.open("rb") as stream:
        raw = stream.read(MAX_SHARD_BYTES + 1)
    if len(raw) < 8 or len(raw) > MAX_SHARD_BYTES or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Feature shard integrity failure")
    header_length = int.from_bytes(raw[:8], "little")
    if not 2 <= header_length <= MAX_HEADER_BYTES or header_length > len(raw) - 8:
        raise ValueError("Invalid feature shard header")
    header = json.loads(raw[8:8 + header_length])
    if not isinstance(header, dict) or set(header) != {"__metadata__", "features"}:
        raise ValueError("Invalid shard inventory")
    if header["__metadata__"] != {"zuim_key": key.canonical()}:
        raise ValueError("Feature cache identity mismatch")
    info = header["features"]
    if not isinstance(info, dict) or info.get("dtype") != "F32" or info.get("shape") != [len(key.row_ids), key.hidden_size]:
        raise ValueError("Unexpected cached tensor metadata")
    return _checked(load(raw)["features"], key)
