"""Public development smoke scorer. Never a model release qualification."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

def validate(cases):
    ids = set()
    for row in cases:
        if not isinstance(row["id"], str) or not row["id"] or row["id"] in ids:
            raise ValueError("Invalid or duplicate case ID")
        ids.add(row["id"])
        if not isinstance(row["prompt"], str) or not row["prompt"].strip():
            raise ValueError("Missing prompt")
        if row["kind"] == "choice":
            if len(row["options"]) != 4 or len(set(row["options"])) != 4 or row["answer"] not in ("A", "B", "C", "D"):
                raise ValueError("Invalid choice case")
        elif row["kind"] == "human_review":
            if not row.get("rubric"):
                raise ValueError("Missing rubric")
        else:
            raise ValueError("Unknown kind")
    if not cases:
        raise ValueError("Empty dataset")
    return ids

def score(cases, predictions):
    ids = validate(cases)
    by_id = {}
    for row in predictions:
        if row["id"] not in ids or row["id"] in by_id or not isinstance(row["output"], str):
            raise ValueError("Unexpected, duplicate or malformed prediction")
        by_id[row["id"]] = row["output"]
    domains = {}
    for case in cases:
        d = domains.setdefault(case["domain"], dict(total=0, correct=0, missing=0, invalid=0, review_required=0, review_output_present=0))
        output = by_id.get(case["id"])
        if case["kind"] == "human_review":
            d["review_required"] += 1
            d["review_output_present"] += int(bool(output and output.strip()))
            continue
        d["total"] += 1
        if output is None:
            d["missing"] += 1
            continue
        match = re.fullmatch(r"\s*([ABCD])\.?\s*", output)
        if not match:
            d["invalid"] += 1
            continue
        d["correct"] += int(match.group(1) == case["answer"])
    for d in domains.values():
        d["accuracy"] = d["correct"] / d["total"] if d["total"] else None
    return dict(status="development_screen_only", quality_qualified=False,
                native_writing_qualified=False, domains=domains, case_count=len(cases),
                prediction_count=len(predictions))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("predictions", type=Path, nargs="?")
    a = p.parse_args()
    cases = load_jsonl(a.cases)
    validate(cases)
    report = score(cases, load_jsonl(a.predictions)) if a.predictions else dict(
        status="dataset_validated_not_model_tested", case_count=len(cases), quality_qualified=False)
    report["dataset_sha256"] = hashlib.sha256(a.cases.read_bytes()).hexdigest()
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
