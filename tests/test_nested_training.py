import pytest
import torch
from torch import nn
from zuim.nested_training import nested_contrastive_loss

def test_nested_training_updates_projection_only():
    torch.manual_seed(42)
    backbone = nn.Linear(12, 16).requires_grad_(False)
    head = nn.Linear(16, 8)
    raw = torch.randn(12, 12)
    a = backbone(raw)
    b = backbone(raw + .01 * torch.randn_like(raw))
    before = backbone.weight.detach().clone()
    opt = torch.optim.SGD(head.parameters(), lr=.15)
    initial = nested_contrastive_loss(head(a), head(b), (2, 4, 8)).item()
    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        loss = nested_contrastive_loss(head(a), head(b), (2, 4, 8))
        loss.backward()
        opt.step()
    assert nested_contrastive_loss(head(a), head(b), (2, 4, 8)).item() < initial
    assert torch.equal(before, backbone.weight)
    assert backbone.weight.grad is None

@pytest.mark.parametrize("dims", [(), (0, 8), (8, 4), (4, 4, 8), (4,), (4, 9), (True, 8)])
def test_bad_dimensions(dims):
    with pytest.raises(ValueError):
        nested_contrastive_loss(torch.randn(4, 8), torch.randn(4, 8), dims)

def test_nonfinite_and_half_precision():
    a = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn_like(a)
    loss = nested_contrastive_loss(a, b, (4, 8))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(a.grad).all()
    with pytest.raises(ValueError):
        nested_contrastive_loss(torch.full((4,8), float("nan")), b.float(), (4,8))
    with pytest.raises(ValueError):
        nested_contrastive_loss(a, b, (4,8), float("nan"))
