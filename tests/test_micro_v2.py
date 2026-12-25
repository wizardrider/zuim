import pytest
import torch
from zuim.micro_v2 import pooled,feature_alignment,preference_loss

def test_pool_excludes_unselected():
    x=torch.tensor([[[2.,4.],[9.,9.],[4.,6.]]])
    assert torch.equal(pooled(x,[0,2]),torch.tensor([3.,5.]))
    with pytest.raises(ValueError): pooled(x,[])

def test_feature_gradient_and_frozen_teacher():
    a=torch.tensor([1.,2.],requires_grad=True)
    b=torch.tensor([2.,1.],requires_grad=True)
    feature_alignment(a,b).backward()
    assert torch.isfinite(a.grad).all() and b.grad is None

def test_pair_gradient():
    a=torch.tensor(-.2,requires_grad=True)
    b=torch.tensor(-.3,requires_grad=True)
    preference_loss(a,b,.95).backward()
    assert a.grad<0 and b.grad>0
