import json
import pytest
import torch
from zuim.precision import select_precision
from zuim.generation_pilot import prepare_example, prepare_training_rows, target_only_loss

def test_precision_policy():
    args = dict(cuda=True, capability=(7, 5), native_bf16=False)
    assert select_precision(**args).mode == "fp32"
    assert select_precision(cuda=True, capability=(8, 9), native_bf16=True).mode == "bf16"
    assert select_precision(cuda=True, capability=(8, 9), native_bf16=False).mode == "fp32"
    with pytest.raises(ValueError):
        select_precision(**args, requested="bf16")
    with pytest.raises(ValueError):
        select_precision(**args, requested="fp16")
    assert select_precision(**args, requested="fp16", allow_experimental_fp16=True).experimental
    with pytest.raises(ValueError):
        select_precision(cuda=False, capability=(0, 0), native_bf16=False)

class FixtureTokenizer:
    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        assert kwargs["enable_thinking"] is False
        return [1, 2, 3] if add_generation_prompt else [1, 2, 3, 4, 5]

def row(i, split="train", task="generation"):
    return dict(id=f"r{i}", group_id=f"g{i}", source_id="fixture", split=split,
                task=task, language="my", input=f"input {i}", target=f"target {i}")

def test_target_boundary():
    e = prepare_example(row(1), FixtureTokenizer())
    assert e.ids == (1, 2, 3, 4, 5) and e.target_start == 3 and e.target_tokens == 2
    with pytest.raises(ValueError):
        prepare_example(row(2, "test"), FixtureTokenizer())
    with pytest.raises(ValueError):
        prepare_example(row(2), FixtureTokenizer(), max_tokens=4)
    class Bad(FixtureTokenizer):
        def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
            return [1, 2, 3] if add_generation_prompt else [1, 9, 4, 5]
    with pytest.raises(ValueError):
        prepare_example(row(3), Bad())
    with pytest.raises(ValueError):
        prepare_example(dict(row(4), target="input 4"), FixtureTokenizer())

def test_frozen_splits_and_budget(tmp_path):
    data, cat = tmp_path / "rows.jsonl", tmp_path / "catalog.json"
    rows = [row(1), row(2, "validation"), row(3, "test"), row(4, task="semantic")]
    data.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
    cat.write_text(json.dumps(dict(schema_version=1, sources={"fixture": dict(
        license="fixture only", provenance="synthetic", review_ref="unit-test",
        training_allowed=True, public_safe=True)})), encoding="utf-8")
    examples, report = prepare_training_rows(data, cat, FixtureTokenizer(), token_budget=5)
    assert [e.row_id for e in examples] == ["r1"]
    assert report["processed_tokens"] == 5 and report["supervised_tokens"] == 2
    assert report["training_authorized"] is False
    with pytest.raises(ValueError):
        prepare_training_rows(data, cat, FixtureTokenizer(), token_budget=4)

def test_loss_excludes_prompt_and_updates_tiny_projection():
    torch.manual_seed(11)
    projection = torch.nn.Linear(4, 8)
    x = torch.randn(1, 5, 4)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    opt = torch.optim.SGD(projection.parameters(), lr=.1)
    logits = projection(x)
    logits.retain_grad()
    loss = target_only_loss(logits, ids, 3)
    loss.backward()
    assert torch.count_nonzero(logits.grad[0, :2]) == 0
    assert torch.count_nonzero(logits.grad[0, 2:4]) > 0
    before = projection.weight.detach().clone()
    opt.step()
    assert not torch.equal(before, projection.weight)
    with pytest.raises(ValueError):
        target_only_loss(logits, ids, 5)
