"""Pure helpers for the second bounded micro-adaptation experiment."""
import torch
from torch.nn import functional as F

def pooled(hidden, positions):
    if hidden.ndim!=3 or hidden.shape[0]!=1 or not positions:
        raise ValueError("Invalid feature shape")
    return hidden[0,positions].float().mean(dim=0)

def feature_alignment(projected, teacher):
    if projected.shape!=teacher.shape or projected.ndim!=1:
        raise ValueError("Feature shape mismatch")
    return 1-F.cosine_similarity(projected[None,:],teacher.detach()[None,:],dim=-1).mean()

def preference_loss(good,bad,target):
    if not .5<target<=.98:
        raise ValueError("Invalid preference target")
    return F.binary_cross_entropy_with_logits((good-bad)/.1,good.new_tensor(target))
