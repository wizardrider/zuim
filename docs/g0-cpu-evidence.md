# G0 CPU evidence — 2026-12-25

Exact source commit: 8b2027c391363ffe531aa2f5f20a4825f9979558.
[Hosted run 51770210233, job 160045504785](https://github.com/wizardrider/zuim/actions/runs/51770210233/job/160045504785).
[Reference CI](https://github.com/wizardrider/zuim/actions/runs/51770210106).

Pinned Base revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68.
Snapshot 1769908452 bytes; weights SHA256 c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c.
Linux x86-64, torch 2.9.1+cpu, transformers 5.15.0, FP32, 2 threads.
Snapshot integrity, loading, finite 1024-dimensional hidden-state checks and bounded generation passed.
Load time 1.08415 s. Peak process RSS 5675044 KiB (5.412 GiB).
English 8 tokens / 1.6758 s; Burmese 8 / 1.8295 s; mixed 8 / 1.7078 s.
Aggregate 24 / 5.2131 s = 4.60 tokens/s including prefill.
Strict public multiple-choice scoring 0/7, all invalid output format.
First-letter diagnostic (retrospective only) 5/7, Burmese spelling and semantic choice wrong.
Burmese free-writing output repeated the instruction; no native human score.
No trained ZUIM weights, no quality qualification, no memory qualification.
This is not a text-only native runtime or a mobile benchmark.

Next experiment: compare constrained next-token letter logits with the original
strict generation protocol, on the same seven public fixtures. This is a
separate diagnostic, not a replacement of the strict result or a held-out
benchmark. If tokenization changes the prefix, fail closed. The constrained
run excludes the human-writing case; human-review output remains missing
for that run. Neither protocol proves production readiness.
