import pytest
import torch
from torch import nn
from zuim.micro_pilot import LowRankLinear, teacher_target, soft_pair_loss

def test_lora_initial_and_grad():
    base=nn.Linear(4,3)
    x=torch.randn(2,4)
    expected=base(x).detach()
    layer=LowRankLinear(base,rank=2)
    assert torch.allclose(layer(x),expected)
    layer(x).sum().backward()
    assert layer.b.grad is not None and layer.b.grad.abs().sum()>0
    assert base.weight.grad is None

def test_teacher_rejects_wrong_or_small_margin():
    assert teacher_target(-2,-1) is None
    assert teacher_target(-1,-1.001) is None
    assert .5<teacher_target(-1,-2)<=.98
    with pytest.raises(ValueError):
        teacher_target(float("nan"),-1)

def test_soft_pair_gradient():
    good=torch.tensor(-.2,requires_grad=True)
    bad=torch.tensor(-.3,requires_grad=True)
    loss=soft_pair_loss(good,bad,.95)
    loss.backward()
    assert good.grad<0 and bad.grad>0
