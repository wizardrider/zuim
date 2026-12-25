# Model status and limitations

| Component | v0.0.2 status |
| --- | --- |
| Shared backbone interface | Reference code; synthetic tests |
| Specialized heads | Random initialization; shape and gradient tests |
| Foundation adapter | Local-only candidate; real weights not tested |
| Distillation | Reference loss function, no trained checkpoint |
| Incremental training | Planned; checkpoint/resume not implemented |
| Quantized runtime | Planned; custom-head export parity unverified |
| SDK and REST | Loopback REST and source clients; trained inference unavailable |
| Memory and speed | No isolated benchmark or 1 GiB claim |
| Language quality | Burmese / English evaluation pending |
| Model distribution | No weights, data or production package released |

Do not use for medical, legal, financial, security enforcement, or other high-impact decisions without independent safeguards and validation. Risk labels are not definitive judgments. No accuracy, commercial model rights, throughput or competitive claims are made. A future model card will identify the exact base revision, dataset rights, training process, intended uses, limitations, results and artifact checksums.
