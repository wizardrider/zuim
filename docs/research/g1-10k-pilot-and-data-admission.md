# G1 micro-pilot evidence and next data admission gate

The owner-operated Kaggle run reports 117 FP32 LoRA updates on a pinned post-trained Qwen3.5-0.8B revision. This is reported experimental evidence, not independent reproduction or model qualification. See the aggregate JSON alongside this document. No raw prompts, private paths, checkpoint bytes, or internal planning are published.

Combined exact match rose 5/24 to 13/24; the separate synthetic holdout rose 4/12 to 7/12. Two previously correct objective answers regressed. EOS termination rose 14/32 to 32/32. Burmese writing and translation remain inadequate: prompt echo and off-task output persist even when EOS termination improves. Do not interpret output length or tiny-sample accuracy as general capability. No independent native review or teacher qualification occurred. GPU memory is not CPU inference RAM.

## Next experiment
Keep the original tokenizer, frozen backbone and FP32 LoRA initially. Compare fresh base adapter and warm-start adapter under identical frozen validation, if the checkpoint is available and its SHA-256 matches. Warm start is not exact resume (optimizer state was not saved). Do not publish weights. Use a bounded 100,000 processed-token budget, with separately counted unique and supervised tokens. Do not pad the budget by repeating the 56-row micro-corpus. Preserve original evaluation and use a new frozen test set grouped by semantic/template family.

Proposed processed-token mix: Burmese writing/grammar/translation 35%; English retention 20%; mathematical/logical reasoning 15%; software/defensive cybersecurity 10%; business, automation, semantic and knowledge tasks 5% each. Adjust against measured validation results, not test scores. Train generation first; head training requires separate labeled objectives and evaluations.

## Admission gates
- Source-specific immutable revision, license and upstream provenance review, attribution and permission for intended model training/distribution. Dataset card license alone is not sufficient.
- Preserve original text, validate Unicode and flag possible Zawgyi for human review; reject corrupt text, private data, secrets and untrusted markup. No private repository or customer data.
- Exact and near-duplicate review; group-related prompts, translations, source documents and variants into a single split; compare with existing historical/holdout prompts. Do not train on benchmark answers.
- Native Burmese review of writing and translation, balanced yes/no and positive/negative cases, evidence-grounded labels and deterministic tests for arithmetic/code. Teacher output is candidate-only until independently verified.
- Run existing structural dataset admission. Require per-source and per-row quality evidence; structural pass is not quality approval.
- Evaluate exact and semantic correctness separately; report per-language/domain, EOS, writing fidelity, retention and high-risk false positives/negatives. Preserve baseline and best validation checkpoint. No automatic promotion, spending, deployment or publication.
- Candidate sources (not admitted): freococo/myanmar-written-corpus (declared CC0; not fully clean), DatarrX/Myanmar-Written-Spoken-Parallel-Corpus (declared CC-BY-4.0; upstream review needed), SEA-LION public research datasets/teacher (exact revision/license and native evaluation required). Use original deterministic examples for verifiable technical tasks; no uncontrolled crawling or teacher generation.
