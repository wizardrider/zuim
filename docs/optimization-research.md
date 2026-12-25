# Text-first optimization experiments

Status: proposed research policy and arithmetic helpers, not trained weights, measured results, or a production runtime.

Retain the original text backbone and tokenizer as a control. Exclude unused vision/projector artifacts from text-only exports only after tensor inventory and text-output parity. Inventory MTP and tied/untied matrices; compare supported configurations before removing auxiliary tensors. Do not prune core layers in this study.

Order experiments:
1. Pin upstream checkpoint, tokenizer, runtime build, weight checksum and rights; reproduce bounded single-slot baseline. Record cold and warm total memory, not GGUF size or server RSS alone. Keep the full inference envelope under 2 GiB and prefer 1 GiB. No swap workaround.
2. Compare Q8_0 reference with Q6_K, Q5_K_M and Q4_K_M on matched inputs, calibration and hardware. Use representative admitted bilingual/code/structured data for importance-matrix calibration if supported. Evaluate sensitive tensor precision separately; verify tied tensors are counted once. Check logits/output and head-export parity.
3. Benchmark optional direct output and constrained decoding, including schema validity separately from semantic correctness, reasoning on demand, context 1024/2048 and longer tasks only within budget. Deterministic host tools handle exact operations; learned capabilities are measured separately.
4. Compare frozen semantic projection sizes 256/384/512 and nested contrastive (Matryoshka) objectives with full-dimensional baseline. Measure retrieval quality, storage and latency, not just nominal dimensions.
5. Only after original-tokenizer baseline and adaptation evidence, try 128k then 96k then 80k vocabulary as separate experimental branches. Never select tokens by script alone. Preserve required special tokens, bytes, code, Unicode, multilingual security inputs, merges/normalization, ID mappings and tied weights. Test round trips, token inflation, Burmese graphemes, mixed-script/code, prompt templates, logits, export and recovery training. Roll back on quality regression or absent net benefit. No in-place mutation of the source checkpoint.

For a verified tied 248,320 x 1,024 embedding/output matrix, 80k retains 81,920,000 entries and removes 172,359,680 entries. These are arithmetic estimates, not a measured complete model size or end-to-end speedup. The smaller output projection alone does not imply proportionate decode acceleration.

Train only with licensed, quality-screened examples and independent held-out evaluation; retain English/code/general capability through replay. Keep checkpoints immutable and record base/tokenizer/dataset/teacher/license/config/commit hashes, optimizer and RNG state, quantization/export provenance and evaluation. Do not publish unqualified weights or enable paid compute. The reference policy gate is not a substitute for evidence review or release approval.
