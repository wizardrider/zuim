# Public evaluation protocol

Use frozen train/validation/test splits and record model revision, tokenizer revision, head weights, data hashes, seed, software versions, CPU model and thread count. Keep test examples out of training and teacher selection. Report sample counts, confidence intervals where practical, and per-language/per-task results; do not average away failure modes.

- Retrieval: Recall@k, MRR and nDCG on Burmese, English and mixed queries with hard negatives.
- Automation: intent and tool selection accuracy, invalid tool rate, schema validity and abstention.
- Analysis: macro F1, per-class precision/recall, calibration and false-positive/negative rates.
- Generation: task-specific correctness, safety and regression against the unchanged base.
- Runtime: isolated cgroup peak memory including model, SDK, tokenizer, caches and buffers; cold start, p50/p95 latency, tokens/sec, concurrency and OOM behavior at defined context lengths.
- Release: publish actual test evidence and artifact hashes, license/data provenance, known failure cases and a rollback strategy. No release merely because a synthetic unit test passed.

Results are not yet available. Preferred RAM target: 1024 MiB; compatibility upper target: 2048 MiB. These are hypotheses until measured.
