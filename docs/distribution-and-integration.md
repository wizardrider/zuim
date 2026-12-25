# Distribution and integration principles

ZUIM is an experimental embeddable intelligence engine, not a qualified general-purpose chatbot. The intended design is CPU-first, offline-capable and bilingual (Burmese and English), with software, cybersecurity, semantic, business, automation and knowledge intelligence. The target is at most 1.5 billion total parameters and 2 GiB total inference memory, preferably 1 GiB. These are design limits, not measured production claims. A 2 GiB process envelope does not establish suitability for a 2 GB host with operating-system overhead.

## Integration

Prioritize a native local SDK, ARM64 and x86-64, and reproducible offline installation. Integrators can evaluate local intent/classification, grounded retrieval, writing and structured triage. Use deterministic parsers, validators and independently verified scanners for exact operations. The host retains authority for permissions, moderation and consequential decisions. Measure task success, false positives, latency, peak memory, battery and thermal behavior as applicable. Do not describe a model risk score as definitive.

Local-only operation must not silently send prompts, files or logs to third parties. Any future remote fallback is optional, off by default, explicitly authorized for the data and provider, visible to the host and subject to separate privacy, security, cost and license review. Do not implement or activate a cloud fallback in this change.

## Rights and release

Maintain separate inventories for original code, dependencies, base and teacher weights, tokenizers, corpus and generated examples. Verify the exact revision and applicable license for each. Apache-2.0 derivative distribution may permit commercial use but does not confer exclusive ownership of upstream material or clear third-party data and API terms. Retain the license and applicable notices, indicate modifications and preserve provenance; verify any trademark restrictions. Publish only reviewed artifacts with model card, checksums, supported platform matrix, limitations and independent evaluations. Original project licensing remains subject to the existing owner approval rule in [LICENSE-STATUS](../LICENSE-STATUS.md).

No trained weights or production deployment are released by this document. No competitive, cost-saving, accuracy or capacity claims are established.
