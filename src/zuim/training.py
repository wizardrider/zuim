"""Frozen-feature pilot utilities. Never labels untrained weights as qualified."""
from __future__ import annotations
import torch
from torch import nn, Tensor
from torch.nn import functional as F


def contrastive_loss(a: Tensor, b: Tensor, temperature: float = .07) -> Tensor:
    if a.ndim != 2 or a.shape != b.shape or a.size(0) < 2 or temperature <= 0:
        raise ValueError("Need at least two aligned contrastive pairs")
    logits = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T / temperature
    labels = torch.arange(a.size(0), device=a.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def similarity_distillation(student: Tensor, teacher: Tensor, temperature: float = .1) -> Tensor:
    """Match pairwise similarity, not incompatible teacher/student vector coordinates."""
    if student.ndim != 2 or teacher.ndim != 2 or student.size(0) != teacher.size(0) or student.size(0) < 2 or temperature <= 0:
        raise ValueError("Need aligned batches")
    s = F.normalize(student, dim=-1)
    t = F.normalize(teacher.detach(), dim=-1)
    s_logits = s @ s.T / temperature
    t_logits = t @ t.T / temperature
    mask = torch.eye(s.size(0), dtype=torch.bool, device=s.device)
    # Finite mask avoids 0 * infinity in KL.
    return F.kl_div(s_logits.masked_fill(mask, -1e4).log_softmax(-1),
                    t_logits.masked_fill(mask, -1e4).softmax(-1), reduction="batchmean")


def classification_step(heads: nn.Module, optimizer: torch.optim.Optimizer,
                        features: Tensor, labels: Tensor, mode: str) -> float:
    if mode not in {"automation", "analytical"}:
        raise ValueError("Classification mode required")
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(heads(features.detach(), mode), labels)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite loss")
    loss.backward()
    optimizer.step()
    return float(loss.detach())
