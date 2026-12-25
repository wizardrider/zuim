# Developer guide

Install in an isolated Python environment using the README. The reference package exposes `UnifiedModel`, `HeadConfig`, `SpecializedHeads`, objective functions and a token-budget policy. Run `python -m zuim status` for explicit unqualified status; `python -m zuim memory` reports the current cgroup only, not an isolated benchmark. `examples/reference_demo.py` illustrates shapes and task routing with synthetic tokens.

To investigate the real foundation, install `.[foundation]`, obtain a redistribution/usage-cleared, revision-pinned local snapshot independently, verify its manifest and pass its directory to `LocalFoundation`. The adapter will not fetch remote code or weights. It is a research probe and does not enforce a 1 GiB memory cap. Actual checkpoint support and real candidate compatibility are open tasks.

Experimental HTTP developer surface: embed, classify, rank, select-tool, extract, generate, capabilities and health. A tool result is only a proposal; the caller must validate the schema, allowlist, permissions and user approval before execution. Classifiers require task-specific training and calibration. The loopback REST server and multi-language source clients are implemented; no trained backend or registry package is available. See [integration guide](integration-guide.md). Application data stays under application control.

Do not use outputs from untrained heads, mix vector spaces, load untrusted serialized weights, or turn a research demo into a production service without qualification.

The `zuim.adapter` module supplies a provider-neutral `UniversalEmbeddingAdapter`. It checks a versioned embedding-space fingerprint, request limits, dimensions, finite values and normalization. It does not load a real provider or authorize production use. Applications should preserve the expected space ID with every index and rebuild before switching spaces.
