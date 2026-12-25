# Foundation qualification (M1)

The preferred research candidate, subject to qualification, is Qwen/Qwen3.5-0.8B-Base. Its published architecture is multimodal and has a separate text configuration; generic causal-LM loading is not assumed to work against the original full checkpoint.

References: [official model card](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) and [Transformers model documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5).

## Offline first

This tool does not download any models or run remote code. An authorized maintainer must obtain the reviewed original snapshot, verify the license and immutable upstream revision, then prepare a trusted manifest outside the model directory. Copy regular files instead of using cache symlinks. The manifest must have model_id, revision (40-character upstream commit), and files (relative path to SHA-256 of every file). Include the tokenizer, config and safetensors. Do not include executable code, pickle files, private data or credentials. Hashes detect changes against a trusted manifest; they do not prove upstream provenance on their own.

Install reviewed compatible dependencies from a controlled environment. The probe requires Linux and the upstream Qwen3.5 conditional generation class available in Transformers 5. The exact dependency lock and real model load remain qualification tasks.

    python -m zuim.qualification /approved/model /approved/manifest.json --verify-only
    python -m zuim.qualification /approved/model /approved/manifest.json --threads 2

The real probe attempts CPU float32 load, rejects loading diagnostics, checks finite 1024-dimensional hidden states and bounded greedy generation on three public English/Burmese/mixed prompts. It records timings and Linux process peak RSS. The full upstream architecture is used for compatibility; vision is not invoked. No claim of optimized text-only loading or 1 GiB memory is made. Use a sufficiently provisioned isolated runner. Do not run the float32 probe on production.

## Acceptance

- Integrity-only output is not model compatibility evidence.
- Smoke-pass is not retrieval, generation or classification accuracy.
- Process RSS is not isolated service cgroup peak memory.
- Exact revision and dependency versions must accompany actual evidence.
- The current adapter, quantized native runtime, specialized heads and public model weights remain unqualified until separately tested.
- No automated download, scheduled compute or publication is enabled here.

Reference tests use synthetic files and verify integrity rejection; they do not instantiate the real model.

## G0 development screening

See [screening instructions](g0-screening.md). The existing smoke probe remains separate from the development score and native-runtime measurements.
