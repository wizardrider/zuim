"""Bounded offline dataset admission for public-safe multi-task experiments.

A reviewed source catalog is a trust input, not proof of licensing or absence
of personal information. No network access or automatic source approval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

MAX_BYTES = 32 * 1024 * 1024
MAX_ROWS = 100_000
MAX_LINE = 64 * 1024
MAX_TEXT = 8192
TASKS = {"semantic", "automation", "analytical", "generation"}
LANGUAGES = {"en", "my", "mixed"}
SPLITS = {"train", "validation", "test"}
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")


def _json(raw: str):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def reject(value):
        raise ValueError("Nonfinite JSON constant")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)


def _identifier(value):
    return isinstance(value, str) and bool(IDENTIFIER.fullmatch(value))


def _text(value):
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT:
        raise ValueError("Invalid text")
    # Permit normal writing whitespace and Burmese Unicode, but not NUL or
    # other ASCII control characters. Preserve the original source text.
    if any(ord(c) < 32 and c not in "\n\r\t" for c in value):
        raise ValueError("Disallowed control character")
    return value


def _normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _fingerprint(value):
    return hashlib.sha256(_normalized(value).encode("utf-8")).hexdigest()


def _catalog(path: Path):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_BYTES:
        raise ValueError("Invalid source catalog")
    raw = path.read_bytes()
    catalog = _json(raw.decode("utf-8"))
    if not isinstance(catalog, dict) or set(catalog) != {"schema_version", "sources"} or catalog["schema_version"] != 1:
        raise ValueError("Invalid catalog schema")
    if not isinstance(catalog["sources"], dict) or not catalog["sources"]:
        raise ValueError("Empty source catalog")
    for key, value in catalog["sources"].items():
        if not _identifier(key) or not isinstance(value, dict):
            raise ValueError("Invalid catalog entry")
        if set(value) != {"license", "provenance", "review_ref", "training_allowed", "public_safe"}:
            raise ValueError("Invalid catalog entry fields")
        for field in ("license", "provenance", "review_ref"):
            _text(value[field])
        if value["training_allowed"] is not True or value["public_safe"] is not True:
            raise ValueError("Source lacks affirmative review")
    return catalog["sources"], hashlib.sha256(raw).hexdigest()


def validate_dataset(path: Path, source_catalog: Path) -> dict:
    sources, source_digest = _catalog(source_catalog)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_BYTES:
        raise ValueError("Invalid dataset file")
    ids, groups, prompts, examples = set(), {}, {}, set()
    counts, language_counts, task_counts = Counter(), Counter(), Counter()
    digest = hashlib.sha256()
    size, count = 0, 0
    with path.open("rb") as stream:
        while raw := stream.readline(MAX_LINE + 1):
            count += 1
            size += len(raw)
            if count > MAX_ROWS or size > MAX_BYTES or len(raw) > MAX_LINE:
                raise ValueError("Dataset exceeds admission limits")
            digest.update(raw)
            try:
                row = _json(raw.decode("utf-8"))
                if not isinstance(row, dict) or set(row) != {
                    "id", "group_id", "source_id", "split", "task", "language", "input", "target"
                }:
                    raise ValueError("Invalid row fields")
                for field in ("id", "group_id", "source_id"):
                    if not _identifier(row[field]):
                        raise ValueError("Invalid identifier")
                split, task, language = row["split"], row["task"], row["language"]
                if split not in SPLITS or task not in TASKS or language not in LANGUAGES:
                    raise ValueError("Invalid split, task or language")
                if row["source_id"] not in sources:
                    raise ValueError("Unknown source")
                prompt, target = _text(row["input"]), _text(row["target"])
                if task in {"automation", "analytical"} and not _identifier(target):
                    raise ValueError("Expected a class identifier")
                if row["id"] in ids:
                    raise ValueError("Duplicate example ID")
                if groups.setdefault(row["group_id"], split) != split:
                    raise ValueError("Group crosses dataset splits")
                key = _fingerprint(prompt)
                if prompts.setdefault(key, split) != split:
                    raise ValueError("Input crosses dataset splits")
                pair = (task, key, _fingerprint(target))
                if pair in examples:
                    raise ValueError("Duplicate normalized example")
                ids.add(row["id"])
                examples.add(pair)
                counts[split] += 1
                language_counts[language] += 1
                task_counts[task] += 1
            except (TypeError, ValueError, UnicodeError) as exc:
                # Do not log raw examples or sensitive text.
                raise ValueError(f"Dataset row {count} rejected: {type(exc).__name__}") from exc
    if set(counts) != SPLITS:
        raise ValueError("All three frozen splits must be present")
    return {
        "status": "structural_admission_only",
        "dataset_sha256": digest.hexdigest(),
        "source_catalog_sha256": source_digest,
        "rows": count,
        "splits": dict(sorted(counts.items())),
        "languages": dict(sorted(language_counts.items())),
        "tasks": dict(sorted(task_counts.items())),
        "license_and_privacy_independently_verified": False,
        "quality_qualified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("source_catalog", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate_dataset(args.dataset, args.source_catalog), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
