import hashlib
import json
from pathlib import Path

import pytest
import torch

from zuim.teachers import SEA_LION, QWEN, TeacherIdentity, TeacherBatch, multi_teacher_loss, _verify_snapshot

DIGEST = "a" * 64
IDS = ("a", "b", "c", "d")


def identity(model):
    return TeacherIdentity(model, "b" * 40, "c" * 64)


def batch(model, dim, **kw):
    fields = dict(identity=identity(model), dataset_sha256=DIGEST, row_ids=IDS,
                  embeddings=torch.randn(4, dim, requires_grad=True))
    fields.update(kw)
    return TeacherBatch(**fields)


def test_distinct_dimensions_and_student_gradients():
    torch.manual_seed(7)
    student = torch.randn(4, 5, requires_grad=True)
    teachers = [batch(SEA_LION, 7), batch(QWEN, 11)]
    loss = multi_teacher_loss(student, IDS, DIGEST, teachers, weights=[2, 1])
    assert torch.isfinite(loss)
    loss.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()
    assert all(t.embeddings.grad is None for t in teachers)


@pytest.mark.parametrize("fields", [
    {"split": "test"}, {"split": "validation"}, {"role": "query"},
    {"row_ids": IDS[::-1]}, {"dataset_sha256": "d" * 64},
    {"embeddings": torch.zeros(4, 3)}, {"embeddings": torch.full((4, 3), float("nan"))},
    {"embeddings": torch.randn(3, 3)},
])
def test_invalid_batch(fields):
    with pytest.raises(ValueError):
        multi_teacher_loss(torch.randn(4, 5), IDS, DIGEST, [batch(SEA_LION, 5, **fields)])


def test_duplicate_teacher_and_degenerate_pair():
    student = torch.randn(4, 5)
    with pytest.raises(ValueError):
        multi_teacher_loss(student, IDS, DIGEST, [batch(SEA_LION, 5), batch(SEA_LION, 5)])
    with pytest.raises(ValueError):
        multi_teacher_loss(student[:2], IDS[:2], DIGEST, [batch(SEA_LION, 5)])


def test_invalid_weights():
    for weights in ([0], [float("nan")], [1, 2]):
        with pytest.raises(ValueError):
            multi_teacher_loss(torch.randn(4, 5), IDS, DIGEST, [batch(SEA_LION, 5)], weights=weights)


def test_identity_revision():
    with pytest.raises(ValueError):
        TeacherIdentity(SEA_LION, "main", DIGEST)


def test_snapshot_inventory(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    (root / "1_Pooling").mkdir()
    payload = {"modules.json": json.dumps([
        {"path": "", "type": "sentence_transformers.models.Transformer"},
        {"path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
    ]).encode(), "tokenizer.json": b"{}", "config.json": b"{}",
               "model.safetensors": b"synthetic only", "1_Pooling/config.json": b"{}"}
    for name, data in payload.items():
        (root / name).write_bytes(data)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"model_id": SEA_LION, "revision": "b" * 40,
                                    "files": {name: hashlib.sha256(data).hexdigest() for name, data in payload.items()}}))
    ident = TeacherIdentity(SEA_LION, "b" * 40, hashlib.sha256(manifest.read_bytes()).hexdigest())
    assert _verify_snapshot(root, manifest, ident) == root
    (root / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError):
        _verify_snapshot(root, manifest, ident)
