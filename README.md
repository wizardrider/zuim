# ZUIM — Zipt Universal Intelligence Model

**Intelligence for every software.** A research and engineering project by Zipt Systems.

ZUIM aims to make useful AI capabilities available locally to software developers, without requiring a large general-purpose model or an external inference service. Its proposed architecture is one approximately 800M-parameter pretrained neural backbone with three specialized intelligence modes and basic text generation. Burmese and English are priority languages.

> **Status: v0.0.2 — experimental reference implementation.** No trained ZUIM weights are included. The foundation candidate, teacher transfer, accuracy, native export and RAM targets are not yet qualified. Do not use the random reference heads for production decisions.

## Architecture at a glance

```text
Software / developer SDK
       | explicit task mode
       v
One shared neural backbone (Qwen3.5-0.8B candidate)
       +-- Semantic head: embedding and retrieval
       +-- Automation head: intent and tool proposals
       +-- Analytical head: classification / scoring
       +-- Original generation path: basic text and code
       |
       v
Typed output / application policy and authorization
```

The target is a single production backbone, not several permanently loaded models. SEA-LION and Qwen3 Embedding are candidate training teachers, not shipped dependencies. See [architecture](docs/architecture.md) and [model status](docs/model-status.md).

## Try the reference code

Python 3.11+ and PyTorch are required. This does not download any foundation model. For CPU-only environments install a compatible CPU PyTorch wheel first; see the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

```sh
python -m venv .venv
# Activate .venv for your OS before continuing.
python -m pip install -e '.[test]'
python -m pytest -q
python -m zuim status
python examples/reference_demo.py
```

The example uses a tiny synthetic backbone; outputs are random reference outputs, not semantic judgments. The optional `foundation` extra supports a local-only Transformers adapter experiment; see [developer guide](docs/developer-guide.md).

## Goals, not measured results

| Capability | Target |
| --- | --- |
| Shared foundation | Approximately 800M + compact heads |
| Runtime | CPU-first, offline text inference |
| Peak service RAM | Preferred ≤1 GiB; upper target ≤2 GiB |
| Languages | Burmese and English priority |
| Interfaces | Local REST + Python, PHP, Java, Go, Node.js / TypeScript reference clients |
| Training | Incremental, licensed data, reproducible evaluation |

## Project links

- [Public architecture](docs/architecture.md)
- [Developer guide](docs/developer-guide.md)
- [Multi-language integration guide](docs/integration-guide.md)
- [REST API](api/README.md)
- [Model status and limitations](docs/model-status.md)
- [Evaluation protocol](docs/evaluation.md)
- [Contribution guide](CONTRIBUTING.md) and [security policy](SECURITY.md)
- [License status](LICENSE-STATUS.md)

Source and qualified model releases are intended for public distribution. No package registry, downloadable ZUIM weights, production endpoint, or benchmark leaderboard is available from this initial scaffold. Internal planning, credentials, and private datasets are intentionally excluded.
