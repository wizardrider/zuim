from dataclasses import replace
import hashlib
import json

import pytest
import torch

from zuim.feature_cache import FeatureKey, read_training_inputs, read_cache, write_cache


@pytest.fixture
def inputs(tmp_path):
    dataset = tmp_path / "data.jsonl"
    catalog = tmp_path / "catalog.json"
    source = {"license": "fixture-only", "provenance": "synthetic", "review_ref": "fixture",
              "training_allowed": True, "public_safe": True}
    catalog.write_text(json.dumps({"schema_version": 1, "sources": {"fixture": source}}))
    rows = []
    for row_id, split in (("a", "train"), ("b", "train"), ("c", "validation"), ("d", "test")):
        rows.append(dict(id=row_id, group_id=row_id, source_id="fixture", split=split,
                         task="semantic", language="en", input="input " + row_id, target="target " + row_id))
    dataset.write_text("".join(json.dumps(r) + "\n" for r in rows))
    key = FeatureKey(hashlib.sha256(dataset.read_bytes()).hexdigest(),
                     hashlib.sha256(catalog.read_bytes()).hexdigest(),
                     "a" * 40, "b" * 64, "c" * 64, "d" * 40, ("b", "a"))
    return dataset, catalog, key


def test_training_order_and_split(inputs):
    dataset, catalog, key = inputs
    assert read_training_inputs(dataset, catalog, key) == ["input b", "input a"]
    for row_id in ("c", "d", "missing"):
        with pytest.raises(ValueError):
            read_training_inputs(dataset, catalog, replace(key, row_ids=(row_id,)))


def test_roundtrip_and_no_overwrite(inputs, tmp_path):
    _, _, key = inputs
    path = tmp_path / "features.safetensors"
    features = torch.randn(2, 1024)
    digest = write_cache(path, key, features)
    assert torch.equal(read_cache(path, key, digest), features)
    with pytest.raises(FileExistsError):
        write_cache(path, key, features)
    assert torch.equal(read_cache(path, key, digest), features)


def test_identity_and_integrity(inputs, tmp_path):
    _, _, key = inputs
    path = tmp_path / "features.safetensors"
    digest = write_cache(path, key, torch.ones(2, 1024))
    with pytest.raises(ValueError, match="identity"):
        read_cache(path, replace(key, row_ids=("a", "b")), digest)
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="integrity"):
        read_cache(path, key, digest)


@pytest.mark.parametrize("features", [torch.zeros(3, 1024), torch.ones(2, 1024, dtype=torch.int64),
                                      torch.full((2, 1024), float("nan"))])
def test_invalid_features(inputs, tmp_path, features):
    with pytest.raises(ValueError):
        write_cache(tmp_path / "invalid.safetensors", inputs[2], features)


def test_no_evaluation_key(inputs):
    with pytest.raises(ValueError):
        replace(inputs[2], split="test")


def test_changed_dataset(inputs):
    dataset, catalog, key = inputs
    dataset.write_bytes(dataset.read_bytes().replace(b"input a", b"input x"))
    with pytest.raises(ValueError, match="provenance"):
        read_training_inputs(dataset, catalog, key)
