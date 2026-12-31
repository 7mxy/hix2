# `hix2` Documentation Index

Hardware scope: **AMD RDNA1 (`gfx1011`)**, **RDNA2 (`gfx1030`)**, **RDNA3 (`gfx1100`)**, **Apple Silicon Metal 4 / NAX**, and **CPU SIMD (`AVX-512` / `AVX2` / `NEON`)**.

## Core Docs

| Document | Purpose |
| --- | --- |
| [MANUAL.md](MANUAL.md) | Operator manual: CLI subcommands (`serve`, `pack`, `test`, `bench`, `quality`, `tune-experts`, `init-config`), flags, HTTP APIs, media, LFM3-Omni notes, profiling, troubleshooting |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Engine architecture: `DeviceHAL` (`/dev/kfd` AQL, Metal 4/NAX, CPU SIMD), `hix2-kir`, memory/offload/prefix caching, `KirKvO1`, media pipelines, model families, repo layout |
| [BENCHMARKS.md](BENCHMARKS.md) | Verified hardware receipts, post-`v0.6.0` milestone numbers, parity gates, and concurrency/vision/CPU results |
| [TESTED_MODELS.md](TESTED_MODELS.md) | Matrix of exact HuggingFace checkpoints, formats, links, and hardware tested across RDNA1/2/3, Metal 4, and CPU SIMD |
| [ENV_VARS.md](ENV_VARS.md) | Complete `HIX2_*` and external (`HF_*`, `HOME`) environment variable inventory |
| [HARNESSES.md](HARNESSES.md) | Integrating `hix2` with coding and agentic harnesses (OpenAI, Anthropic, Spotlight, Decisions), `hix2 init-config`, and 6-family native tool/reasoning syntax |

## Guides (`docs/guides/`)

| Document | Purpose |
| --- | --- |
| [guides/spotlight-and-decisions.md](guides/spotlight-and-decisions.md) | Wire-protocol reference and examples for `/v1/spotlight` (Stencil) and `/v1/decisions` (`/decisions/v1/systemone`, `/v1/systemone`, `/alpha/decisions`) |
| [guides/kir-portability.md](guides/kir-portability.md) | 5-rule write-once checklist for writing Wave32 `hix2-kir` kernels across RDNA1/2/3 |

## Subsystem Architecture (`docs/architecture/`)

| Document | Purpose |
| --- | --- |
| [architecture/spotlight.md](architecture/spotlight.md) | 3-tier Spotlight design: retrieval-head kernels (`DeepSeek-V4.1` MLA, `Mistral-5`/`Muse-Glimmer-1.5` shared GQA KIR, `Qwen4`, `Inkling-2`, `LFM3`), ModernBERT `ctxprune-small` CPU tier, and trained `LFM3` sidecar head |
| [architecture/kir-migration-audit.md](architecture/kir-migration-audit.md) | `hix2-kir` migration & cross-repo dedup audit (`2026-12-26` snapshot + resolved-on-`main` notes for `#358`, `#440`, `#445`) |

## Specifications (`docs/specs/` & Pinned Specs)

| Document | Purpose |
| --- | --- |
| [specs/kir.md](specs/kir.md) | HIX2-KIR Micro-IR, solver invariants, `dense_gemm` LOC/ISA results, migration map, `KernelBundle` pilot, and Lean 4 / static verifier overview |
| [specs/hi2-kv-multimode.md](specs/hi2-kv-multimode.md) | `HI2-KV` multimode rotated KV cache (`hi2-8b/6b/5b/4b`, `hi4-kv`, `S4+W32` across all 6 families: `DeepSeek-V4.1`, `Qwen4`, `Mistral-5`, `Inkling-2`, `Muse-Glimmer-1.5`, `LFM3-Omni-2B` via `#662`–`#685`) |
| [KIR_GLP_V3_V4_SPEC.md](KIR_GLP_V3_V4_SPEC.md) | GLP v1–v4 normative contract + §7 shipped GLP v5 (`set`/`basis`) and native Activation-Space Programming (ASP) *(path pinned by `formal/lean/Hix2Formal/GlpVerifyProof.lean`)* |
| [kir_formal_verification.md](kir_formal_verification.md) | AMDGCN Wave32 formal verification & CompileIQ schedule-search blueprint *(path pinned by `formal/lean/Hix2Formal/Wave32Model.lean`)* |

Canonical quantization format specs live in **`BlivionIaG/hi2`**: [`hi2-v7.md`](https://github.com/BlivionIaG/hi2/blob/main/docs/specs/hi2-v7.md) · [`hi4.md`](https://github.com/BlivionIaG/hi2/blob/main/docs/specs/hi4.md).

## ISA Quick References ([`docs/isa/`](isa/README.md))

Generated from AMD machine-readable ISA XMLs via [`tools/query_isa.py`](../tools/query_isa.py) (see [`specs/README.md`](../specs/README.md) for source URLs and SHA-256 digests).

- **Active targets:** [isa/rdna1.md](isa/rdna1.md) (`gfx1011`, experimental) · [isa/rdna2.md](isa/rdna2.md) (`gfx1030`) · [isa/rdna3.md](isa/rdna3.md) (`gfx1100`)
- **Future reference:** [isa/rdna35.md](isa/rdna35.md) (`gfx1150`/`gfx1151` — not yet in active CI or `-Dgpu-arch` builds)

## Assets (`docs/assets/`)

- [assets/hix2-architecture-light.svg](assets/hix2-architecture-light.svg) · [assets/hix2-architecture-dark.svg](assets/hix2-architecture-dark.svg) — System overview embedded in `README.md`
- [assets/hix2-request-lifecycle-light.svg](assets/hix2-request-lifecycle-light.svg) · [dark](assets/hix2-request-lifecycle-dark.svg) — HTTP/SSE request lifecycle
- [assets/hix2-execution-stack-light.svg](assets/hix2-execution-stack-light.svg) · [dark](assets/hix2-execution-stack-dark.svg) — Build-time kernels, runtime dispatch, and device HAL backends
- [assets/hix2-memory-hierarchy-light.svg](assets/hix2-memory-hierarchy-light.svg) · [dark](assets/hix2-memory-hierarchy-dark.svg) — Weights, prefix/KV caches, and tiered offload
- [assets/hix2-speculative-decode-light.svg](assets/hix2-speculative-decode-light.svg) · [dark](assets/hix2-speculative-decode-dark.svg) — Draft, verify, accept, and rollback flow
- [assets/hix2-multimodal-input-light.svg](assets/hix2-multimodal-input-light.svg) · [dark](assets/hix2-multimodal-input-dark.svg) — Hardware and host media decode into token embeddings

## Repository-Root Docs

- [../README.md](../README.md) — Overview, quick start, models, formats, and headline numbers
- [../BENCHMARKING.md](../BENCHMARKING.md) — Mandatory `64K–262K+` workload matrix, Stage A/B gates, and validity rules
- [../CONTRIBUTING.md](../CONTRIBUTING.md) — Contributor workflow, ROCm `10.2.0`/`7.14` toolchain parity, and PR gates
- [../AGENTS.md](../AGENTS.md) — Repository invariants and hardware operational rules
