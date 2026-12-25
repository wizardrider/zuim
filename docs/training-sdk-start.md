# First training and SDK implementation slice

Status: experimental reference code; no real model trained or deployed.

Two parallel tracks preserve one shared backbone. Training gates: reproduce baseline and isolated peak/stress memory; qualify domain teachers and rights; admit human-reviewed Burmese and business data; adapt with original tokenizer and English/code/general retention; fit specialized heads; test controlled vocabulary recovery; quantize and verify native export. Stop on regression, inadequate rights or resource evidence. The native SDK track starts with a model-free ABI; it does not claim inference.

## Training budget (proposal, not runtime measurements)

Start with a 2 million-token adaptation pilot (including input, target and template tokens), then measure actual tokenization. At 256/512 average tokens per example, that is approximately 7,812/3,906 examples respectively. At 512 sequence length, microbatch 1, accumulation 8 and perfectly packed examples, 2M tokens is about 489 optimizer updates per epoch; padding, masking, incomplete batches and packing change this. One epoch first, at most a second after development evaluation. Proposed initial LoRA rank 8, alpha 16, LR 1e-4; tune on development data only; verify actual target modules and trainable parameter count. These are initial research choices, not approved hyperparameters or resource guarantees. Training memory is separate from the 2 GiB inference cap: BF16 800M weights alone are about 1.49 GiB, excluding optimizer, gradients, activation and runtime. Use a reviewed available free runner only; no automatic compute or external teacher API. No downloading unapproved weights.

For semantic training, the new nested contrastive objective independently normalizes each prefix, uses the full width as a control, and computes symmetric contrastive losses. Start with 512 full dimensions and 256/384/512 prefixes as a proposed experiment; existing 384-dimension head remains unchanged. Avoid false negatives and group leakage; paired admitted training samples required. Evaluate independent recall@k, MRR/nDCG, bilingual retrieval and embedding-space ID changes. Synthetic test exercises optimizer updates only. Neither model quality nor trained artifact is established.

## Native SDK milestones

The model-free C ABI in native/include and native/src exports version, design budgets, overflow-safe token/slot preflight and explicit model-unavailable status. It compiles in reference CI and checks parity with Python profile limits. It does not allocate a model, enforce actual memory, tokenize, run inference or claim a supported mobile binary. Build on Linux with a C compiler using:
    
    cc -std=c11 -shared -fPIC -I native/include native/src/zuim_preflight.c -o libzuim_preflight.so

Next: immutable bundle manifest and verified tokenizer accounting; native backend parity (including head export); cancellation/lifecycle and resource measurement; Android JNI/Kotlin, Swift/XCFramework, Flutter FFI; host bindings and platform-specific tests. Keep network disabled by default, expose unavailable rather than silently fall back. A successful preflight is never permission to load or release a model. Existing HTTP clients are not replaced.
