# Spotlight Architecture & 3-Tier Line-Scoring Roadmap (`hix2`)

## Overview

Spotlight provides fast, context-aware line/item relevance scoring inside coding-agent harnesses such as `oh-my-pi` via the **Stencil Cloud `/v1/spotlight` wire protocol** — returning calibrated per-item relevance scores in `[0.0, 1.0]` **with zero decode tokens (`0` generated tokens)** and native long-context support (`262K+`).

We adopt a three-tier cascade (**Option A -> Option B -> Option C**), with **`Qwen3.5-2B` explicitly deferred to later**:

| Tier | Architecture | Training Required | Context Window | Role |
|---|---|---|---|---|
| **Option A** *(implemented here)* | Training-free Retrieval-Head Attention Extraction (`LFM3`, `Qwen4`) | None (`0` weights added; optional offline head calibration) | Native `262K+` | Immediate zero-decode Spotlight natively in `hix2` over already-loaded models |
| **Option B** *(next)* | Native `ctxprune-small` (`mmBERT-small`) bidirectional encoder | Uses open `ctxprune-small` weights (`~150M–300M`) | Chunked / sliding encoder windows | Sub-50 ms low-cost scorer for local diff hunks & short/medium files |
| **Option C** *(implemented)* | `LFM3-Omni-2B` Spotlight Head & SWE Distillation Sidecar (`--spotlight-head`) | `97.9 KiB` (`[6, 16]` weights/temps + 2-layer MLP) | Native long context (`128K–262K+`) | Calibrated `[0.0, 1.0]` contextual scorer running natively in `hix2` |

---

## Option A: Training-Free Retrieval-Head Spotlight (`hix2`)

### 1. Stencil Wire Protocol (`/v1/spotlight`)

`hix2` implements the Stencil Spotlight wire contract (`src/server/io_uring_http.zig`, `src/server/spotlight.zig`):

- **Access Probe**: `GET /v1/spotlight` returns `204 No Content` with zero body so `oh-my-pi` / `STENCIL_SPOTLIGHT_URL` immediately detects availability.
- **Transport & Compression**:
  - `POST /v1/spotlight` accepts `Content-Type: application/json`.
  - Supports `Content-Encoding: zstd` (used automatically by `oh-my-pi` for payloads `>= 16 KiB`), `gzip`, and `identity`.
  - Enforces `MAX_SPOTLIGHT_BODY_BYTES = 32 MiB` on both the wire `Content-Length` and the bounded decompression stream, returning HTTP `413` with `{"error":"payload_too_large","message":"..."}`.
  - Non-200 errors strictly use Stencil format: `{"error":"<code>","message":"<msg>"}`.
- **Canonical Stencil Request Payload**:
  ```json
  {
    "model": "whiskers-1.0.0",
    "state": {
      "task": "...",
      "commands": ["..."],
      "said": "...",
      "intent": "..."
    },
    "source": "...",
    "items": ["item 0 text", "item 1 text", "..."],
    "questions": {
      "<qid>": { "probe": "..." }
    },
    "thinking": "low"
  }
  ```
  - `questions` accepts `1..32` keyed probes (`<qid> -> {"probe": "..."}`).
  - `thinking` (`"low" | "med" | "high" | "max"`) modulates layer/head breadth when explicit `heads` are omitted (`low` = top ~1/3 full-attention layers, `med` = upper half, `high`/`max` = all full-attention layers).
  - Fallback support for legacy single-query `{query, text | lines, top_k, threshold, return_lines, heads, per_head}` requests is preserved via the same shared scorer.
- **Canonical Stencil Response (`200 OK`)**:
  - Headers: `Content-Type: application/json`, `Stencil-Cost-Usd: 0`, `X-Request-Id: sp-<hex>`.
  - Body:
    ```json
    {
      "answers": {
        "<qid>": { "scores": [0.91, 0.04, ...] }
      },
      "usage": {
        "input_tokens": 12345
      }
    }
    ```
  - **Strict invariants**: every `<qid>` from `request.questions` appears in `answers`, `scores.length == request.items.length`, and every score is finite in `[0.0, 1.0]`.

### 2. Zero-Overhead Engine Integration & Shared Prefix Prefill

1. **Zero Impact on Normal Serving Paths**:
   - Normal `/v1/chat/completions`, `/v1/completions`, and `/v1/messages` leave `runner.spotlight == null`.
   - Production attention kernels (`hix2_lfm3_attn_tiled_f16`, `hix2_qwen4_qsa_attn_prefill_*`) are **completely untouched** (preserving exact VGPR budgets, `0v/0s` spills, and AQL graph capture).
2. **Dedicated Wave32 Spotlight Kernels (`0v/0s` spills)**:
   - **LFM3** (`kernels/hip/lfm3/lfm3_block.hip`): `hix2_lfm3_spotlight_lse_f16` computes causal LSE over `[0 .. q_pos]` (keeping BOS/sink tokens in the softmax denominator); `hix2_lfm3_spotlight_accum_f16` computes normalized query→context attention mass in Wave32 without atomics (`G_PTR`/`G_CPTR`, `v_dot2_f32_f16`). Hooked only on `.full_attn` layers (`2, 6, 10, 14, 18, 22`).
   - **Qwen4** (`kernels/hip/qwen4/qwen4_qsa.hip`): `hix2_qwen4_spotlight_lse_f16` and `hix2_qwen4_spotlight_accum_f16` run on QSA layers across all 3 KV storage paths (`kv_pager` VRAM blocks, `qsa_kvstream` hybrid host/VRAM residency ring, and `qsa_ws` RAM working set) in both `FP16` (512 B/rec) and `INT8_PER32` (288 B/rec) formats, with TP-sharded `.host_pinned` accumulation buffers (zero VRAM footprint).
3. **Shared `(state + source + items)` Prefill Across `1..32` Questions**:
   - `buildSpotlightPrompt` tokenizes `(state + source + items)` **once** with byte-exact token spans (`BpeTokenizer.encodeWithSpans`), building a `LineSpanMap` that distributes cross-line token spans proportionally across item byte ranges.
   - `Lfm3Engine.spotlightScore` and `Qwen4Engine.spotlightScore` prefill the shared prefix **once**, snapshot recurrent/conv/KV state at `prefix_len`, and evaluate each question `q_0 .. q_{N-1}` against that single warm prefix (`0` decode tokens).
4. **Offline Head Calibration (`tools/calibrate_spotlight_heads.py`)**:
   - Sends multi-depth needle probes with `per_head: true`, ranks `(layer, head)` retrieval accuracy via `MRR * log1p(contrast)`, and exports a weighted `heads` profile for any model family without training.

### 3. Native Apple Silicon (`hix2-kir-metal`) Support

Because `EngineBackend.spotlightScore`, `Lfm3Engine.spotlightScore`, and `runner.SpotlightCapture` communicate exclusively through `hal.DeviceHAL` (`getKernel`, `allocMem(..., .host_pinned)`, `submitKernelEx`) and `Hix2Lfm3SpotlightArgs` / `Hix2Qwen4SpotlightArgs`, Apple Silicon Metal reuses `src/server/spotlight.zig`, `src/server/io_uring_http.zig`, `src/model/lfm3/runner.zig`, and `src/model/lfm3/engine.zig` with **zero host duplication**:

1. `kernels/metal/lfm3/lfm3_block.metal` implements `hix2_lfm3_spotlight_lse_f16` and `hix2_lfm3_spotlight_accum_f16` using Metal `simd_max` / `simd_sum`, `half2` dot products (`hix2_dot_u4_f16`), and `exp2((...) * HIX2_LOG2E)` over the shared `Hix2Lfm3SpotlightArgs` ABI struct.
2. `host_pinned` allocations map directly to Apple Silicon unified shared memory (`MTLResourceStorageModeShared`), eliminating host↔device copies on `lse` / `out_scores` / `head_weights` buffers.
3. Dispatched through `metal_hal` (`lfm3_block.metallib`) on `hix2-kir-metal` and validated via `hix2 test lfm3` (`lfm3_spotlight_weighted_f16`, `lfm3_spotlight_per_head_f16`) plus live `hix2 serve` on Apple M4 Pro.

---

## Option B: Native `ctxprune-small` (`mmBERT-small`) Encoder Tier

As the lightweight local scorer tier:
- Load `mmBERT-small` (`ctxprune-small`) weights natively in `hix2` (`FP16`/`INT8`) as a bidirectional contextual encoder with token-level relevance projection.
- **Routing rule**: When `request` total tokens fit within the encoder budget and `model` selects `ctxprune-small` (or under `thinking: "low"` cascade policies), score `[state; source; query; item_i]` chunks in parallel across batches; when context spans full-file / cross-repo `32K–262K+` files, fall back transparently to Option A/C on the same `/v1/spotlight` Stencil endpoint.

---

## Option C: `LFM3-Omni-2B` Spotlight Head & SWE Distillation Sidecar

Implemented via [`src/model/lfm3/spotlight_head.zig`](../src/model/lfm3/spotlight_head.zig), [`src/model/lfm3/loader.zig`](../src/model/lfm3/loader.zig), and [`tools/train_spotlight_lfm3.py`](../tools/train_spotlight_lfm3.py):

1. **Architecture**:
   - Loads `LFM3-Omni-2B`'s 24-layer text backbone (`model.language_model.*`, skipping vision/audio/speech under `--spotlight`) alongside `LFM3-1.7B`/`2B` (`model.*`).
   - Attaches a compact `spotlight_head.safetensors` (`97.9 KiB`) over the 6 global full-attention layers (`[2, 6, 10, 14, 18, 22]` × `16` heads): per-head learned pre-softmax temperatures (`head_inv_temps`), linear weights (`head_weights`), and a 2-layer SiLU MLP over pooled `[mean, max, sum, log1p(100*sum)]` item features -> calibrated `[0.0, 1.0]` probabilities with `0` decode tokens.
2. **Training & Calibration (`tools/train_spotlight_lfm3.py`)**:
   - Supports `cuda` (ROCm/HIP), `mps` (Apple Silicon), and `cpu`; freezes the text backbone (with optional Q/K LoRA on the 6 global layers) and trains on file-order-unbiased SWE git commits + optional Option A teacher scores (`--swe-jsonl`, `--from-git-repo`, `--option-a-url`).
   - Held-out future-commit SWE validation (`354` train / `98` eval across `hix2`, `vllm`, `radiance`): `hit@1: 0.276 -> 0.694`, `hit@5: 0.520 -> 0.857`, `mrr@10: 0.379 -> 0.767`, `macro_auroc: 0.623 -> 0.853` (`eval_bce: 0.696 -> 0.315`).
