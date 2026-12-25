# G0 development screening (unqualified)

The preferred initial research foundation is [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base); MiniCPM5-1B-Base is a fallback, Qwen2.5-1.5B a quality reference. Do not train all three. No model weights or actual benchmark results are included.

## Quick software check

Python 3.11+; activate a virtual environment and install reviewed CPU PyTorch and the project's test extra as described in the root README.

    python -m pip install -e '.[test]'
    python -m pytest -q
    python -m zuim.screening datasets/g0_public_smoke.jsonl

The eight public synthetic fixtures (seven choices, one human-writing prompt) are only a software smoke set, not blind model evaluation. Do not train on these answers. The runner also accepts a separate local JSONL of the same schema (up to 120 cases per run). The larger private development draft is not part of this commit.

## Optional real inference

Use Linux with sufficient RAM for full float32 upstream weights. Obtain an independently reviewed exact Base snapshot and trusted hash manifest as described in [foundation qualification](foundation-qualification.md). Review and lock compatible Transformers 5 and PyTorch dependencies, then install the foundation extra. The tools do not download models, enable remote code or initiate paid compute.

    python -m pip install -e '.[foundation,test]'
    python -m zuim.qualification /approved/base /approved/manifest.json --verify-only
    python -m zuim.qualification /approved/base /approved/manifest.json --threads 2
    python -m zuim.screening_runner /approved/base /approved/manifest.json datasets/g0_public_smoke.jsonl predictions.jsonl --limit 8
    python -m zuim.screening datasets/g0_public_smoke.jsonl predictions.jsonl

Use a new output filename for every run. The Base completion prompt is not an instruction template; strict scoring may penalize formatting. The runner's load path has not yet been tested on real weights. A float32 smoke probe is not optimized native inference, and its peak RSS does not demonstrate the 2 GiB cap.

## Exit gates

Independent native Burmese review, disjoint held-out tests, code and English retention, real CPU speed/RAM measurements, text-only export compatibility and license/provenance review are required before training or deployment. Maximum deployed parameters 1.5B including heads/adapters; max total inference peak 2 GiB, preferred 1 GiB. No automated training, paid resources or model release. Mobile SDK is a future qualified integration, not a production feature.
