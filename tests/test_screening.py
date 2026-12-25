from pathlib import Path
import pytest
from zuim.screening import load_jsonl, validate, score

CASES = Path(__file__).resolve().parents[1] / "datasets" / "g0_public_smoke.jsonl"

def test_public_smoke_inventory():
    cases = load_jsonl(CASES)
    assert len(validate(cases)) == 8
    assert sum(c["kind"] == "human_review" for c in cases) == 1

def test_scoring_oracle_is_not_qualification():
    cases = load_jsonl(CASES)
    preds = [{"id": c["id"], "output": c["answer"]} for c in cases if c["kind"] == "choice"]
    result = score(cases, preds)
    assert sum(d["correct"] for d in result["domains"].values()) == 7
    assert not result["quality_qualified"]
    assert not result["native_writing_qualified"]

def test_missing_and_invalid_are_incorrect():
    cases = load_jsonl(CASES)
    result = score(cases, [{"id": cases[0]["id"], "output": "not a letter"}])
    assert result["domains"]["burmese"]["invalid"] == 1
    assert sum(d["missing"] for d in result["domains"].values()) == 6

def test_duplicate_prediction_rejected():
    cases = load_jsonl(CASES)
    row = {"id": cases[0]["id"], "output": "B"}
    with pytest.raises(ValueError):
        score(cases, [row, row])

def test_duplicate_case_rejected():
    cases = load_jsonl(CASES)
    with pytest.raises(ValueError):
        validate(cases + [cases[0]])
