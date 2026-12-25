"""One backbone, explicit task modes, independently trainable reference heads."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
import torch
from torch import Tensor, nn
from torch.nn import functional as F

Mode = Literal["semantic", "automation", "analytical", "generation"]

@dataclass(frozen=True)
class HeadConfig:
    hidden_size: int = 1024
    embedding_dimension: int = 384
    intent_classes: int = 8
    analytical_classes: int = 4
    max_head_parameters: int = 5_000_000

    def __post_init__(self):
        if min(self.hidden_size, self.embedding_dimension, self.intent_classes, self.analytical_classes) <= 0:
            raise ValueError("Head dimensions must be positive")
        if self.embedding_dimension > self.hidden_size:
            raise ValueError("Embedding dimension exceeds hidden size")


def last_valid_token(hidden: Tensor, mask: Tensor) -> Tensor:
    if hidden.ndim != 3 or mask.shape != hidden.shape[:2]:
        raise ValueError("Invalid hidden state or attention mask shape")
    valid = mask.bool()
    if not valid.any(dim=1).all():
        raise ValueError("Empty attention mask")
    positions = torch.arange(hidden.size(1), device=hidden.device).expand_as(mask)
    idx = positions.masked_fill(~valid, -1).max(dim=1).values
    return hidden[torch.arange(hidden.size(0), device=hidden.device), idx]


class SpecializedHeads(nn.Module):
    def __init__(self, cfg: HeadConfig):
        super().__init__()
        self.cfg = cfg
        self.semantic = nn.Linear(cfg.hidden_size, cfg.embedding_dimension)
        self.automation = nn.Linear(cfg.hidden_size, cfg.intent_classes)
        self.analytical = nn.Linear(cfg.hidden_size, cfg.analytical_classes)
        self.tool_query = nn.Linear(cfg.hidden_size, cfg.embedding_dimension)
        self.tool_candidate = nn.Linear(cfg.hidden_size, cfg.embedding_dimension)
        self.ranking = nn.Linear(cfg.hidden_size, 1)
        if self.parameter_count() > cfg.max_head_parameters:
            raise ValueError("Head parameter budget exceeded")

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, features: Tensor, mode: Mode) -> Tensor:
        if features.ndim != 2 or features.shape[-1] != self.cfg.hidden_size:
            raise ValueError("Invalid pooled features")
        if mode == "semantic":
            return F.normalize(self.semantic(features), dim=-1)
        if mode == "automation":
            return self.automation(features)
        if mode == "analytical":
            return self.analytical(features)
        raise ValueError(f"Unsupported head mode: {mode}")

    def score_tools(self, instruction: Tensor, candidates: Tensor) -> Tensor:
        """Scores caller-supplied candidates, never executes a tool."""
        if instruction.ndim != 2 or candidates.ndim != 3 or instruction.size(0) != candidates.size(0):
            raise ValueError("Invalid tool scoring shapes")
        q = F.normalize(self.tool_query(instruction), dim=-1)
        k = F.normalize(self.tool_candidate(candidates), dim=-1)
        return torch.einsum("bd,bnd->bn", q, k)


class UnifiedModel(nn.Module):
    """Backbone contract: forward_features(ids, mask) -> [B,T,H]; generate optional."""
    def __init__(self, backbone: nn.Module, cfg: HeadConfig, *, freeze: bool = True):
        super().__init__()
        self.backbone = backbone
        self.heads = SpecializedHeads(cfg)
        self.freeze = freeze
        if freeze:
            backbone.requires_grad_(False)
            backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def features(self, ids: Tensor, mask: Tensor) -> Tensor:
        if ids.ndim != 2 or ids.shape != mask.shape or ids.numel() == 0:
            raise ValueError("Invalid input shape")
        if not mask.bool().any(dim=1).all():
            raise ValueError("Empty attention mask")
        if self.freeze:
            with torch.no_grad():
                hidden = self.backbone.forward_features(ids, mask)
        else:
            hidden = self.backbone.forward_features(ids, mask)
        return last_valid_token(hidden, mask)

    def forward(self, ids: Tensor, mask: Tensor, mode: Mode) -> Tensor:
        if mode == "generation":
            raise ValueError("Use generate with explicit output token limit")
        return self.heads(self.features(ids, mask), mode)

    def generate(self, ids: Tensor, mask: Tensor, *, max_new_tokens: int = 64):
        if not 1 <= max_new_tokens <= 256:
            raise ValueError("Invalid generation limit")
        if ids.ndim != 2 or ids.shape != mask.shape or not mask.bool().any(dim=1).all():
            raise ValueError("Invalid generation input")
        if not hasattr(self.backbone, "generate"):
            raise NotImplementedError("Generation unavailable")
        with torch.no_grad():
            return self.backbone.generate(ids, mask, max_new_tokens=max_new_tokens)
