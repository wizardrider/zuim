"""Experimental nested semantic training on aligned features, not a trained model."""
import math
import torch
from torch import Tensor
from torch.nn import functional as F

def nested_contrastive_loss(a: Tensor, b: Tensor, dimensions: tuple[int, ...],
                            temperature: float = 0.07) -> Tensor:
    """Equal-weight symmetric InfoNCE over independently normalized prefixes.

    Both projections may receive gradients. Pairs must come from the admitted
    training split, with aligned row IDs and appropriate negative sampling.
    """
    if a.ndim != 2 or a.shape != b.shape or a.shape[0] < 2:
        raise ValueError("Need at least two aligned feature pairs")
    if not a.is_floating_point() or a.dtype != b.dtype or a.device != b.device:
        raise ValueError("Need matching floating tensors")
    if not dimensions or any(type(d) is not int or d <= 0 or d > a.shape[1] for d in dimensions):
        raise ValueError("Invalid prefix dimensions")
    if tuple(sorted(set(dimensions))) != dimensions or dimensions[-1] != a.shape[1]:
        raise ValueError("Dimensions must increase and include full width")
    if not math.isfinite(temperature) or temperature < 1e-4:
        raise ValueError("Invalid temperature")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Nonfinite feature input")
    # Compute logits in FP32 for lower-precision training; keep FP64 if supplied.
    if a.dtype in (torch.float16, torch.bfloat16):
        a, b = a.float(), b.float()
    labels = torch.arange(a.shape[0], device=a.device)
    losses = []
    for d in dimensions:
        x = F.normalize(a[:, :d], dim=-1)
        y = F.normalize(b[:, :d], dim=-1)
        logits = (x @ y.T) / temperature
        losses.append((F.cross_entropy(logits, labels) +
                       F.cross_entropy(logits.T, labels)) / 2)
    loss = torch.stack(losses).mean()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite loss")
    return loss
