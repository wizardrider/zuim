import json

import pytest

from zuim.dataset import validate_dataset


@pytest.fixture
def inputs(tmp_path):
    catalog = tmp_path / "catalog.json"
    data = tmp_path / "examples.jsonl"
    source = {"license": "fixture-only", "provenance": "synthetic unit test",
              "review_ref": "fixture", "training_allowed": True, "public_safe": True}
    catalog.write_text(json.dumps({"schema_version": 1, "sources": {"test": source}}))
    rows = [
        {"id": "1", "group_id": "g1", "source_id": "test", "split": "train",
         "task": "semantic", "language": "en", "input": "Find documents", "target": "Search files"},
        {"id": "2", "group_id": "g2", "source_id": "test", "split": "validation",
         "task": "automation", "language": "my", "input": "ဖိုင်ရှာပါ", "target": "search"},
        {"id": "3", "group_id": "g3", "source_id": "test", "split": "test",
         "task": "analytical", "language": "mixed", "input": "API error ကိုစစ်ပါ", "target": "review"},
    ]
    def write():
        data.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    write()
    return data, catalog, rows, write


def test_admission(inputs):
    data, catalog, _, _ = inputs
    report = validate_dataset(data, catalog)
    assert report["rows"] == 3
    assert report["splits"] == {"train": 1, "validation": 1, "test": 1}
    assert len(report["dataset_sha256"]) == 64
    assert not report["quality_qualified"]
    assert not report["license_and_privacy_independently_verified"]


@pytest.mark.parametrize("field,value", [
    ("id", "1"), ("source_id", "unapproved"), ("group_id", "g1"),
    ("input", "  FIND DOCUMENTS "), ("task", "unknown"), ("language", "unknown"),
    ("target", "not a class identifier"), ("split", "unknown"),
])
def test_rejects_invalid_row(inputs, field, value):
    data, catalog, rows, write = inputs
    rows[1][field] = value
    write()
    with pytest.raises(ValueError, match="Dataset row 2 rejected"):
        validate_dataset(data, catalog)


def test_catalog_review(inputs):
    data, catalog, _, _ = inputs
    obj = json.loads(catalog.read_text())
    obj["sources"]["test"]["public_safe"] = False
    catalog.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="affirmative review"):
        validate_dataset(data, catalog)


def test_missing_split(inputs):
    data, catalog, rows, write = inputs
    rows.pop()
    write()
    with pytest.raises(ValueError, match="three frozen splits"):
        validate_dataset(data, catalog)


def test_duplicate_keys(inputs):
    data, catalog, _, _ = inputs
    raw = data.read_text(encoding="utf-8")
    data.write_text(raw.replace('"id": "1"', '"id": "1", "id": "1"', 1), encoding="utf-8")
    with pytest.raises(ValueError):
        validate_dataset(data, catalog)


def test_duplicate_normalized_example(inputs):
    data, catalog, rows, write = inputs
    rows.append(dict(rows[0], id="4", group_id="g4", input=" FIND DOCUMENTS "))
    write()
    with pytest.raises(ValueError):
        validate_dataset(data, catalog)
