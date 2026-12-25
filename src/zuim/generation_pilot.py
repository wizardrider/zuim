"""Target-only adaptation helpers; no model loading, downloading or job activation."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
from pathlib import Path
import torch
from torch import Tensor
from torch.nn import functional as F
from .dataset import validate_dataset, _json, MAX_BYTES

@dataclass(frozen=True)
class GenerationExample:
    row_id: str
    ids: tuple[int, ...]
    target_start: int

    @property
    def target_tokens(self):
        return len(self.ids) - self.target_start

def prepare_example(row: dict, tokenizer, *, max_tokens: int = 512) -> GenerationExample:
    """Use the post-trained tokenizer's actual chat template; reject boundary mismatch."""
    if type(max_tokens) is not int or not 2 <= max_tokens <= 2048:
        raise ValueError("Invalid sequence budget")
    if row["task"] != "generation" or row["split"] != "train":
        raise ValueError("Only training generation rows are admitted")
    if not row["target"].strip() or row["input"].strip() == row["target"].strip():
        raise ValueError("Empty or exact echo target")
    user = [{"role": "user", "content": row["input"]}]
    kwargs = dict(tokenize=True, return_dict=False, enable_thinking=False)
    prefix = tokenizer.apply_chat_template(user, add_generation_prompt=True, **kwargs)
    full = tokenizer.apply_chat_template(
        user + [{"role": "assistant", "content": row["target"]}],
        add_generation_prompt=False, **kwargs)
    if (not isinstance(prefix, list) or not isinstance(full, list)
            or not all(type(v) is int and v >= 0 for v in prefix + full)
            or not prefix or full[:len(prefix)] != prefix
            or len(full) <= len(prefix) or len(full) > max_tokens):
        raise ValueError("Template boundary, target or length check failed")
    return GenerationExample(row["id"], tuple(full), len(prefix))

def prepare_training_rows(dataset: Path, catalog: Path, tokenizer, *,
                          max_tokens: int = 512, token_budget: int = 10_000):
    """Return only training examples and counts; structural admission is not rights clearance."""
    if type(token_budget) is not int or not 1 <= token_budget <= 100_000:
        raise ValueError("Micro-pilot token budget must be in [1, 100000]")
    evidence = validate_dataset(dataset, catalog)
    # Read a bounded immutable byte view and compare to the admission digest.
    with dataset.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES or hashlib.sha256(raw).hexdigest() != evidence["dataset_sha256"]:
        raise ValueError("Dataset changed after admission")
    with catalog.open("rb") as stream:
        source = stream.read(MAX_BYTES + 1)
    if len(source) > MAX_BYTES or hashlib.sha256(source).hexdigest() != evidence["source_catalog_sha256"]:
        raise ValueError("Catalog changed after admission")
    examples, total, supervised = [], 0, 0
    for line in raw.splitlines():
        row = _json(line.decode("utf-8"))
        if row["split"] != "train" or row["task"] != "generation":
            continue
        ex = prepare_example(row, tokenizer, max_tokens=max_tokens)
        if total + len(ex.ids) > token_budget:
            raise ValueError("Training token budget exceeded; prepare a reviewed smaller split")
        examples.append(ex)
        total += len(ex.ids)
        supervised += ex.target_tokens
    if not examples:
        raise ValueError("No training generation rows")
    return examples, {**evidence, "generation_rows": len(examples),
                      "processed_tokens": total, "supervised_tokens": supervised,
                      "training_authorized": False}

def target_only_loss(logits: Tensor, ids: Tensor, target_start: int) -> Tensor:
    """Single sequence, causal shift; prompt tokens are excluded from supervision."""
    if (ids.ndim != 2 or ids.shape[0] != 1 or ids.dtype != torch.long
            or logits.ndim != 3 or logits.shape[:2] != ids.shape
            or type(target_start) is not int or not 1 <= target_start < ids.shape[1]):
        raise ValueError("Invalid target-only loss input")
    pred = logits[0, target_start-1:-1].float()
    target = ids[0, target_start:]
    loss = F.cross_entropy(pred, target)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite supervised loss")
    return loss
