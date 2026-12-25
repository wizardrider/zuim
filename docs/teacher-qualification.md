# Teacher and adaptation qualification

Research only. No teacher is selected, trained, downloaded or approved by this document. The original-tokenizer student is the control.

## Priority and sequence

1. Reproduce the exact native CPU baseline and cold/warm isolated memory envelope with pinned model, runtime, prompt template, hardware and workload. Confirm sustained memory stability on a predeclared repeated-request test, recording timeouts, errors and memory trajectory. Peak total inference memory must not exceed 2 GiB; prefer 1 GiB. Include all heads and host processes in the envelope; no swap workaround.
2. Qualify teachers separately for Burmese writing and mixed technical text, business/analytical reasoning, software engineering, defensive cybersecurity, automation and semantic/knowledge tasks. Qwen4-35B-A3B is a proposed generative teacher label, not an approved artifact: verify exact official model identifier, immutable revision, availability and rights first. SEA-LION and Qwen embedding candidates are separate retrieval experiments; embedding scores do not qualify a generative writing teacher.
3. Admit human-reviewed Burmese and business examples first. Establish a small original-tokenizer adaptation pilot with matched English, code and general-retention replay. Compare against the frozen student and reject catastrophic forgetting. No test-set training or teacher selection.
4. Refine other domains and specialized heads using paired task objectives. Quantization comparisons may run independently on the unmodified control. Vocabulary pruning and recovery remain deferred until the original-tokenizer adaptation control passes and a net benefit can be demonstrated.
5. Re-evaluate the selected checkpoint, tokenizer, custom heads and export together. A research pass does not authorize release.

## Teacher evidence record

For each task, record exact model ID/revision, checksum, license and source links, execution method, API terms if applicable, input provenance, output-use permission, dataset/split hash, prompt and decoding settings, evaluator version, per-domain score and failure examples. Distinguish generation from retrieval. Record human blind review of Burmese spelling, grammar, naturalness, meaning and technical terminology; evaluate business answers for arithmetic, evidence and abstention. Compare against the student on identical development examples. Reject or restrict teachers that fail the task-specific criteria; do not train all candidates automatically.

## Dataset and student controls

Group related examples before splitting; audit near-duplicates and contamination. Screen output for factual and schema errors, Unicode corruption, personal data, secrets, unsafe or unlicensed material. Human-review representative samples and critical failure cases. Store corpus and teacher-output hashes, rights decisions and immutable checkpoint manifests. Keep test data isolated and report per-domain results and confidence intervals where appropriate. For defensive security, measure false positives and negatives and use independent tools; no autonomous enforcement or antivirus replacement claim.

All data must pass the existing admission protocol. No paid compute, external API calls, training activation or publication is enabled by this plan. See [dataset admission](dataset-admission.md), [offline embedding teachers](teacher-distillation.md) and [optimization research](optimization-research.md).
