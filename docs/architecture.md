# Public architecture

## Goal and scope
A single pretrained backbone provides shared representations and a generative path. Explicit task modes select small heads; the application, not the model, retains authority over actions. Text-first inference is the initial scope. Vision, audio, mobile packaging and autonomous execution are not part of the reference implementation.

| Mode | Reference implementation | Future qualified capability |
| --- | --- | --- |
| Semantic | Pooled feature projection + L2 normalization | Bilingual search, similarity, retrieval |
| Automation | Intent logits + candidate tool similarity | Task routing and validated tool proposals |
| Analytical | Classification logits and scoring layer | Task-specific calibrated analysis and ranking |
| Generation | Delegates to supplied backbone | Short generation, code explanation and summarization |

The candidate foundation is Qwen3.5-0.8B; exact model revision, text-only compatibility, licensing, hidden-state access and quantized runtime must be verified. The reference uses a 1024-wide feature contract, 384-dimensional embedding proposal, and a ≤5M head parameter budget. No promise is made that every pretrained capability survives specialization.

## Learning and inference
Start with a frozen backbone and train task-specific projections, then compare LoRA and multi-task training if warranted. Teacher similarity distillation matches relationships between examples rather than assuming different embedding coordinates are interchangeable. Use fixed test splits, replay data and per-task regressions. SEA-LION and Qwen3 Embedding are teacher candidates, subject to rights checks. Teachers are not required at inference time if transfer succeeds.

The target native runtime loads one backbone and executes only the selected head. A generic quantized LLM runtime may not expose the exact features required by custom heads; verify export parity before calling it supported. A file size is not a RAM measurement. Bound input and batch sizes, measure peak isolated service memory, and reject oversized requests. Embedding-space identifiers bind artifacts, tokenization, pooling, purpose and dimensions; different spaces must not share a vector index silently.

## References
- [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base)
- [SEA-LION project](https://docs.sea-lion.ai/)
- [Qwen3 Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- [LoRA](https://arxiv.org/abs/2106.09685)
- [QLoRA](https://arxiv.org/abs/2305.14314)
- [GRIT research](https://arxiv.org/abs/2402.09906)

These references motivate candidate designs; they do not establish ZUIM performance or license clearance.
