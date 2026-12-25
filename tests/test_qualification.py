import hashlib
import json

import pytest

from zuim.qualification import CANDIDATE, verify_snapshot


@pytest.fixture
def snapshot(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    data = {
        "config.json": json.dumps({"model_type": "qwen3_5", "text_config": {"hidden_size": 1024}}).encode(),
        "tokenizer.json": b"{}",
        "model.safetensors": b"synthetic fixture; not real weights",
    }
    for name, content in data.items():
        (root / name).write_bytes(content)
    manifest = {"model_id": CANDIDATE, "revision": "a" * 40,
                "files": {k: hashlib.sha256(v).hexdigest() for k, v in data.items()}}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return root, path, manifest


def test_integrity_only(snapshot):
    root, path, _ = snapshot
    result = verify_snapshot(root, path)
    assert result["revision"] == "a" * 40
    assert result["hidden_size"] == 1024
    assert result["snapshot_bytes"] > 0
    assert "status" not in result


def test_tamper(snapshot):
    root, path, _ = snapshot
    (root / "model.safetensors").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Digest mismatch"):
        verify_snapshot(root, path)


def test_extra_file(snapshot):
    root, path, _ = snapshot
    (root / "unexpected.py").write_text("pass")
    with pytest.raises(ValueError, match="Unexpected or missing"):
        verify_snapshot(root, path)


def test_symlink(snapshot, tmp_path):
    root, path, _ = snapshot
    outside = tmp_path / "outside.txt"
    outside.write_text("external")
    (root / "linked.txt").symlink_to(outside)
    with pytest.raises(ValueError, match="Symlinks"):
        verify_snapshot(root, path)


@pytest.mark.parametrize("key,value", [("revision", "main"), ("model_id", "other/model")])
def test_identity(snapshot, key, value):
    root, path, manifest = snapshot
    manifest[key] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        verify_snapshot(root, path)


def test_config_shape(snapshot):
    root, path, manifest = snapshot
    raw = json.dumps({"model_type": "qwen3_5", "text_config": {"hidden_size": 512}}).encode()
    (root / "config.json").write_bytes(raw)
    manifest["files"]["config.json"] = hashlib.sha256(raw).hexdigest()
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="configuration"):
        verify_snapshot(root, path)
