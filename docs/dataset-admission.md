# Public dataset admission protocol

ZUIM training is offline by default. This stage validates local JSONL examples before a future training job. It does not scrape, download, generate or approve sources.

## Source catalog

The separate catalog uses schema_version 1 and a sources mapping. Each source has license, provenance, review_ref, training_allowed and public_safe fields. An authorized reviewer must verify the real source rights, privacy and provenance before entering affirmative values. A review reference is an identifier, not a cryptographic approval. Do not use the synthetic fixture as a production license.

## Example contract

Each JSONL object has id, group_id, source_id, split (train/validation/test), task (semantic/automation/analytical/generation), language (en/my/mixed), input and target. Semantic targets are related texts; automation and analytical targets are class identifiers; generation targets are desired text. Group translated/paraphrased variants and originating documents together before assigning a frozen split. Grouping and exact normalized duplicate checks complement, but do not replace, semantic near-duplicate audits and human quality review.

Run:

    python -m zuim.dataset /approved/examples.jsonl /approved/catalog.json

The report includes input and source hashes and task/language/split counts. It never declares privacy, licensing or model quality verified. Do not commit private examples or unreviewed data. Do not select teachers, tune or train on test examples. Label maps, task-specific teacher adapters, signed provenance, near-duplicate scanning, minimum coverage and frozen-feature extraction are separate work.

No model weights or real training corpus are included in this change.
