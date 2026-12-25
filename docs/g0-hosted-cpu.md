# Hosted real-model G0 smoke test

This bounded job uses a standard GitHub-hosted CPU runner on the public
repository, with no GPU, paid inference service, model upload, secrets or
training. It runs on the same-repository research/g0-base-screening PR only,
on relevant changes. It checks the pinned official Apache-2.0 Base revision
dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68. The expected model-weight SHA256
is recorded from the official Hugging Face file page. Downloaded files are
checked against the exact revision's file metadata, then an ephemeral local
manifest is generated. This is not a publisher signature or final release
provenance. A fully independently reviewed manifest is still required for
release qualification.

See https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/commit/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68
and https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/blob/main/model.safetensors-00001-of-00001.safetensors.

The job uses float32 upstream model loading and two CPU threads. It runs
the existing compatibility probe and eight public synthetic screening cases.
It logs version, revision, timing, peak process RSS and per-case predictions.
No checkpoint or private data is published. A green job is smoke evidence only,
not a pass for Burmese writing, model quality, native/mobile RAM, or training.
No result is claimed until actual job logs are reviewed. Use the separately
reviewed offline protocol for full quality and production qualification.
