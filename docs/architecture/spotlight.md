# Spotlight Architecture & 3-Tier Line-Scoring Roadmap (`hix2`)

## Overview

Spotlight provides fast, context-aware line/item relevance scoring inside coding-agent harnesses such as `oh-my-pi` via the **Stencil Cloud `/v1/spotlight` wire protocol** — returning calibrated per-item relevance scores in `[0.0, 1.0]` **with zero decode tokens (`0` generated tokens)** and native long-context support (`262K+`).

We adopt a three-tier cascade (**Option A -> Option B -> Option C**), with **`Qwen3.5-2B` explicitly deferred to later**:

| Tier | Architecture | Training Required | Context Window | Role |
|---|---|---|---|---|
| **Option A** *(implemented)* | Training-free Retrieval-Head Attention Extraction (`DeepSeek-V4.1`, `Mistral-5`, `Muse-Glimmer-1.5`, `Qwen4`, `Inkling-2`, `LFM3`) | None (`0` weights added; optional offline head calibration) | Native `262K+` | Immediate zero-decode Spotlight natively in `hix2` over already-loaded models |
| **Option B** *(implemented)* | Native `ctxprune-small` (`ModernBertForTokenClassification`) bidirectional encoder | Uses open `ctxprune-small` weights (`darioooooo0o/ctxprune-small`) | Sliding `8,192`-tok windows (`1,024` overlap) | CPU SIMD (`macOS` & `Linux`, zero GPU) low-cost scorer on `/v1/spotlight` |
| **Option C** *(implemented)* | `LFM3-Omni-2B` Spotlight Head & SWE Distillation Sidecar (`--spotlight-head`) | `97.9 KiB` (`[6, 16]` weights/temps + 2-layer MLP) | Native long context (`128K–262K+`) | Calibrated `[0.0, 1.0]` contextual scorer running natively in `hix2` |

---

## Option A: Training-Free Retrieval-Head Spotlight (`hix2`)

### 1. Stencil Wire Protocol (`/v1/spotlight`)

`hix2` implements the Stencil Spotlight wire contract (`src/server/io_uring_http.zig`, `src/server/spotlight.zig`):

- **Access Probe, Transport, Compression & Canonical Stencil Request/Response Schema**: See [guides/spotlight-and-decisions.md](../guides/spotlight-and-decisions.md) for the authoritative wire protocol (`GET /v1/spotlight` `204`, `zstd`/`gzip`/`identity`, `32 MiB` limit, request fields, `thinking` breadth, response JSON, and error codes).
- **Strict invariants**: every `<qid>` from `request.questions` appears in `answers`, `scores.length == request.items.length`, and every score is finite in `[0.0, 1.0]`.

### 2. Zero-Overhead Engine Integration & Shared Prefix Prefill

1. **Zero Impact on Normal Serving Paths**:
   - Normal `/v1/chat/completions`, `/v1/completions`, and `/v1/messages` leave `runner.spotlight == null`.
   - Production attention kernels (`hix2_lfm3_attn_tiled_f16`, `hix2_qwen4_qsa_attn_prefill_*`) are **completely untouched** (preserving exact VGPR budgets, `0v/0s` spills, and AQL graph capture).
2. **Dedicated Wave32 Spotlight Kernels (`0v/0s` spills)**:
   - **DeepSeek-V4.1** (`kernels/hip/deepseek41/dsv41_spotlight_mla.hip`, `abi/deepseek41/hix2_dsv41_spotlight_mla_abi.h`, `#406`): `hix2_ds41_spotlight_mla_lse_f16` and `hix2_ds41_spotlight_mla_accum_f16` compute exact zero-LDS, zero-atomic Wave32 Sparse MLA attention mass scoring over `(q_nope · c_kv + q_pe · k_pe)` with SWA window + DSA sparse selected compressed KV (`FP16`, `INT8 g32`, optional VRAM CLOCK ring), wired via `DeepSeek41Engine.spotlightScore`.
   - **Muse-Glimmer-1.5 & Mistral-5** (`#385`): Wired onto shared GQA KIR Spotlight kernels using split-KV planar-sym (`HIX2_SPOTLIGHT_GQA_KV_MODE_INT8_PLANAR_SYM`, `HIX2_SPOTLIGHT_GQA_KV_PLANAR_SPLIT`) with Mistral-5 DSA top-k masking applied inside the kernel.
   - **Inkling-2-Mini** (`src/model/inkling2/engine.zig::spotlightScore`): Uses shared GQA KIR token-major KV Spotlight (`FP16` and `INT8_PER32`).
   - **LFM3** (`kernels/hip/lfm3/lfm3_block.hip`): `hix2_lfm3_spotlight_lse_f16` computes causal LSE over `[0 .. q_pos]` (keeping BOS/sink tokens in the softmax denominator); `hix2_lfm3_spotlight_accum_f16` computes normalized query→context attention mass in Wave32 without atomics (`G_PTR`/`G_CPTR`, `v_dot2_f32_f16`). Hooked only on `.full_attn` layers (`2, 6, 10, 14, 18, 22`).
   - **Qwen4** (`kernels/hip/qwen4/qwen4_qsa.hip`): `hix2_qwen4_spotlight_lse_f16` and `hix2_qwen4_spotlight_accum_f16` run on QSA layers across all 3 KV storage paths (`kv_pager` VRAM blocks, `qsa_kvstream` hybrid host/VRAM residency ring, and `qsa_ws` RAM working set) in both `FP16` (512 B/rec) and `INT8_PER32` (288 B/rec) formats, with TP-sharded `.host_pinned` accumulation buffers (zero VRAM footprint).
3. **Shared `(state + source + items)` Prefill Across `1..32` Questions**:
   - `buildSpotlightPrompt` tokenizes `(state + source + items)` **once** with byte-exact token spans (`BpeTokenizer.encodeWithSpans`), building a `LineSpanMap` that distributes cross-line token spans proportionally across item byte ranges.
   - Each supported engine's `spotlightScore` prefills the shared prefix **once**, snapshots recurrent/conv/KV state at `prefix_len`, and evaluates each question `q_0 .. q_{N-1}` against that single warm prefix (`0` decode tokens).
4. **Offline Head Calibration (`BlivionIaG/hi2`, `tools/spotlight/calibrate_heads.py`)**:
   - Sends multi-depth needle probes with `per_head: true`, ranks `(layer, head)` retrieval accuracy via `MRR * log1p(contrast)`, and exports a weighted `heads` profile for any model family without training. (Superseded in-tree training scripts were removed in `#427`.)

### 3. Native Apple Silicon (`hix2-kir-metal`) Support

Because `EngineBackend.spotlightScore`, `Lfm3Engine.spotlightScore`, and `runner.SpotlightCapture` communicate exclusively through `hal.DeviceHAL` (`getKernel`, `allocMem(..., .host_pinned)`, `submitKernelEx`) and `Hix2Lfm3SpotlightArgs` / `Hix2Qwen4SpotlightArgs`, Apple Silicon Metal reuses `src/server/spotlight.zig`, `src/server/io_uring_http.zig`, `src/model/lfm3/runner.zig`, and `src/model/lfm3/engine.zig` with **zero host duplication**:

1. `kernels/metal/lfm3/lfm3_block.metal` implements `hix2_lfm3_spotlight_lse_f16` and `hix2_lfm3_spotlight_accum_f16` using Metal `simd_max` / `simd_sum`, `half2` dot products (`hix2_dot_u4_f16`), and `exp2((...) * HIX2_LOG2E)` over the shared `Hix2Lfm3SpotlightArgs` ABI struct.
2. `host_pinned` allocations map directly to Apple Silicon unified shared memory (`MTLResourceStorageModeShared`), eliminating host↔device copies on `lse` / `out_scores` / `head_weights` buffers.
3. Dispatched through `metal_hal` (`lfm3_block.metallib`) on `hix2-kir-metal` and validated via `hix2 test lfm3` (`lfm3_spotlight_weighted_f16`, `lfm3_spotlight_per_head_f16`) plus live `hix2 serve` on Apple M4 Pro.

---

## Option B: Native `ctxprune-small` (`ModernBertForTokenClassification`) Encoder Tier

Implemented in [`src/model/modernbert/`](../../src/model/modernbert/) and wired into `hix2 serve` (`--backend cpu` auto-selected on Linux & macOS, zero GPU required). Runs multi-threaded CPU SIMD bidirectional attention (`8,192`-token sliding windows with `1,024`-token overlap, keeping header + active query inside every chunk for >8K inputs) and exposes the exact same `/v1/spotlight` Stencil contract. See [docs/guides/spotlight-and-decisions.md](../guides/spotlight-and-decisions.md) for API usage.

---

## Option C: `LFM3-Omni-2B` Spotlight Head & SWE Distillation Sidecar

Implemented via [`src/model/lfm3/spotlight_head.zig`](../../src/model/lfm3/spotlight_head.zig), [`src/model/lfm3/loader.zig`](../../src/model/lfm3/loader.zig), and `BlivionIaG/hi2/tools/spotlight/train_adapter.py`:

1. **Architecture**:
   - Loads `LFM3-Omni-2B`'s 24-layer text backbone (`model.language_model.*`, skipping vision/audio/speech under `--spotlight`) alongside `LFM3-1.7B`/`2B` (`model.*`).
   - Attaches a compact `spotlight_head.safetensors` (`97.9 KiB`) over the 6 global full-attention layers (`[2, 6, 10, 14, 18, 22]` × `16` heads): per-head learned pre-softmax temperatures (`head_inv_temps`), linear weights (`head_weights`), and a 2-layer SiLU MLP over pooled `[mean, max, sum, log1p(100*sum)]` item features -> calibrated `[0.0, 1.0]` probabilities with `0` decode tokens.
2. **Training & Calibration (`BlivionIaG/hi2/tools/spotlight/train_adapter.py`)**:
   - Supports `cuda` (ROCm/HIP), `mps` (Apple Silicon), and `cpu`; freezes the text backbone (with optional Q/K LoRA on the 6 global layers) and trains on file-order-unbiased SWE git commits + optional Option A teacher scores (`--swe-jsonl`, `--from-git-repo`, `--option-a-url`).
   - Held-out future-commit SWE validation (`354` train / `98` eval across `hix2`, `vllm`, `radiance`): `hit@1: 0.276 -> 0.694`, `hit@5: 0.520 -> 0.857`, `mrr@10: 0.379 -> 0.767`, `macro_auroc: 0.623 -> 0.853` (`eval_bce: 0.696 -> 0.315`).
