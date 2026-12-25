"""Minimal, auditable LoRA for the G1 micro smoke. No model download here."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class LowRankLinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int=8, alpha: float=16.0):
        super().__init__()
        if not isinstance(base, nn.Linear) or rank<1:
            raise ValueError("Linear module and positive rank required")
        self.base=base
        self.base.requires_grad_(False)
        self.a=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=base.weight.dtype))
        self.b=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))
        self.scale=alpha/rank

    def forward(self,x):
        return self.base(x)+F.linear(F.linear(x,self.a),self.b)*self.scale

def inject_ffn_lora(model, rank=8):
    model.requires_grad_(False)
    targets=[(name,module) for name,module in model.named_modules()
             if isinstance(module,nn.Linear) and name.endswith((".mlp.gate_proj",".mlp.up_proj",".mlp.down_proj"))]
    if len(targets)!=72:
        raise ValueError(f"Expected 72 text FFN linear layers, found {len(targets)}")
    for name,module in targets:
        parent_path,child=name.rsplit(".",1)
        setattr(model.get_submodule(parent_path),child,LowRankLinear(module,rank))
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable!=2654208:
        raise ValueError(f"Unexpected LoRA parameter count {trainable}")
    return trainable

def teacher_target(good, bad, temperature=.1):
    """Reject disagreements with authored labels; return a bounded soft target."""
    if not all(math.isfinite(v) for v in (good,bad,temperature)) or temperature<=0:
        raise ValueError("Invalid teacher scores")
    margin=good-bad
    if margin<=.02:
        return None
    return min(.98, 1/(1+math.exp(-min(60,margin/temperature))))

def soft_pair_loss(good_score,bad_score,target):
    if not .5<target<=.98:
        raise ValueError("Invalid teacher target")
    return F.binary_cross_entropy_with_logits((good_score-bad_score)/.1,good_score.new_tensor(target))
