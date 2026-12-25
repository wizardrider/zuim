# Frozen-feature cache

Install the optional cache extra (safetensors) in the reviewed offline training environment. The reference cache stores CPU float32 features in immutable, bounded shards of at most 4096 rows (1024 features each). It is not loaded by the inference service.

FeatureKey binds the admitted dataset and source catalog SHA-256, exact foundation revision and manifest, tokenizer SHA-256, extractor commit, pooling policy, maximum sequence length and ordered training row IDs. The extraction helper rejects evaluation rows, rechecks dataset bytes, requires a frozen backbone and extracts input features in bounded batches. The caller must independently bind actual model/tokenizer objects to the recorded reviewed snapshot identities. Semantic paired target extraction and classifier label maps are follow-on work.

write_cache publishes a new safetensors file without overwriting an existing shard and returns the exact file digest. Keep that digest in a separately trusted training-run record. read_cache verifies the digest, metadata, shape and finite tensor values. A digest by itself is not a signature or authorization. Use an owner-controlled local directory and immutable input snapshots; do not accept arbitrary untrusted filesystem paths.

The cache contains derived information from training examples. Keep it offline unless a separate data rights and privacy review explicitly approves publication. Synthetic tests cover structural behavior, not model feature quality or measured performance savings. Actual extraction with the approved 800M model remains pending.
