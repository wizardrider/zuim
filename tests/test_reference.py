import pytest
import torch
from torch import nn
from zuim.model import HeadConfig, UnifiedModel, SpecializedHeads, last_valid_token
from zuim.training import contrastive_loss, similarity_distillation, classification_step
from zuim.policy import PROFILES, check_request, embedding_space_id


class TinyTestBackbone(nn.Module):
    """Synthetic unit-test fixture, not a language model or benchmark."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(32, 8)
    def forward_features(self, ids, mask):
        return self.embedding(ids)


def fixture_model():
    torch.manual_seed(7)
    return UnifiedModel(TinyTestBackbone(), HeadConfig(hidden_size=8, embedding_dimension=4))


def test_heads_share_backbone():
    m = fixture_model()
    ids = torch.tensor([[1,2,0],[0,3,4]])
    mask = torch.tensor([[1,1,0],[0,1,1]])
    assert m(ids,mask,"semantic").shape == (2,4)
    assert torch.allclose(m(ids,mask,"semantic").norm(dim=1), torch.ones(2))
    assert m(ids,mask,"automation").shape == (2,8)
    assert m(ids,mask,"analytical").shape == (2,4)
    assert not any(p.requires_grad for p in m.backbone.parameters())
    m.train()
    assert not m.backbone.training


def test_mask_pooling_left_right():
    h = torch.arange(12).reshape(2,3,2)
    assert torch.equal(last_valid_token(h,torch.tensor([[1,1,0],[0,1,1]])),torch.stack((h[0,1],h[1,2])))
    with pytest.raises(ValueError): last_valid_token(h,torch.zeros(2,3))


def test_head_budget():
    assert SpecializedHeads(HeadConfig()).parameter_count() < 5_000_000
    with pytest.raises(ValueError): SpecializedHeads(HeadConfig(max_head_parameters=1))


def test_training_changes_head_not_backbone():
    m = fixture_model()
    ids = torch.tensor([[1,2],[3,4]])
    f = m.features(ids, torch.ones_like(ids))
    before = m.heads.automation.weight.detach().clone()
    base = m.backbone.embedding.weight.detach().clone()
    loss = classification_step(m.heads, torch.optim.SGD(m.heads.parameters(),lr=.1), f, torch.tensor([1,2]), "automation")
    assert loss > 0
    assert not torch.equal(before,m.heads.automation.weight)
    assert torch.equal(base,m.backbone.embedding.weight)


def test_distillation_different_dimensions():
    a = torch.randn(4,8,requires_grad=True)
    b = torch.randn(4,12)
    loss = similarity_distillation(a,b)
    assert torch.isfinite(loss)
    loss.backward()
    assert a.grad is not None
    assert torch.isfinite(contrastive_loss(a,a))


def test_resource_limit_and_fingerprint():
    p = PROFILES["standard"]
    check_request(p,input_tokens=2000,output_tokens=48)
    with pytest.raises(ValueError): check_request(p,input_tokens=2048,output_tokens=1)
    with pytest.raises(ValueError): check_request(p,input_tokens=1,batch=2)
    fields = dict(artifact_sha256="a"*64,tokenizer_sha256="b"*64,pooling="last",purpose="search")
    assert embedding_space_id(**fields,dimension=384) != embedding_space_id(**fields,dimension=256)


def test_tool_proposals_only():
    h = SpecializedHeads(HeadConfig(hidden_size=8,embedding_dimension=4))
    assert h.score_tools(torch.rand(2,8),torch.rand(2,3,8)).shape == (2,3)


def test_generation_unavailable_on_fixture():
    m=fixture_model()
    ids=torch.tensor([[1,2]])
    with pytest.raises(NotImplementedError): m.generate(ids,torch.ones_like(ids))
    with pytest.raises(ValueError): m.generate(ids,torch.ones_like(ids),max_new_tokens=257)
