# `hix2` Roadmap (Post-`v0.6.0`)

Hardware scope: **RDNA1 (`gfx1011`)**, **RDNA2 (`gfx1030`)**, **RDNA3 (`gfx1100`)**, **Apple Silicon Metal / NAX**, and **CPU SIMD (`AVX-512` / `AVX2` / `NEON`)**.

## Completed Post-`v0.6.0` Milestones

- **TrellisMX RDNA2 Round 3 (`hix2#319`, `50c54c76`):** `COLD_64K=1,102.68 tok/s`, `DEC_math512=49.85 tok/s`, `5/5` needles.
- **HI2 v7.0 runtime & kernels (`hix2#320`, `ec1617d4`):** Normative `HI2BLOB7` parser/validator + 9 Wave32 HIP (`0v/0s`, `0B` LDS) + 9 Metal 4/NAX kernels (`9/9` PASS on M5U & `par1-cs25`).
- **Qwen4 RDNA1 TP=2 offload (`hix2#321`, `28b2cb3e`):** `2.51–2.69×` PF default / `2.93–3.28×` `--sdma` (`2,497–3,011 tok/s`), `DEC_math512=97.32` (`+28.4%`), `DEC_code512=87.59` (`+37.0%`), `c4_4k +45.2% agg / -50.8% p95`, `15/15` needles, `ev=0`.
- **Qwen4 SoloSpec + LiteTree Phase 1/2 (`hix2#325`, `52a630bf`):** `solospec_kir 11/11`, `4/4` `64K..262K` needles, `litetree=on`, banked `block_w=8`, `C4_4K` bypass.
- **Wave 5B — `dsv41_megakernel` parity + TrellisMX R4 (`hix2#327`, `abb5d235`):** Opt-in `dsv41_megakernel` parity/P2P (`m=1` & `m=6` `6/6` parity) + split pure-`sdot4` `K2/K3` & fused quant (`COLD_64K=1,187.14 [+7.66%]`, `COLD_256K=1,165.55 [+7.17%]`, `DEC_math512=55.07 [+10.5%]`, `C4_4K=21.82 [+4.5%]`, `MIXED=1,040.28/20.07`, `10/10` needles, `ev=0`).
- **HI2 v7.0 spec + KFC + 6-pillar eval (`BlivionIaG/hi2#166`, `89c7717`):** Normative spec, KFC calibration, and 6-pillar eval harness (`LFM3-1.7B` beat `v6.2` on PPL `37.25 vs 38.58`, `ConfFlip`, `HPFlip`, `max_loop=0`).
- **`HI2BLOB7` `LFM3` loader & runtime (`hix2#330`, `b27d6653`):** Reusable `hi2_v7_loader.zig` + `LFM3` `Hi2V7Mat` integration (`par1-cs25` `36/36` PASS, `ev=0`).

## Active & Next-Wave Performance / Formats

- **SoloSpec One-Pass (`hix2#329`, Glimmer + Metal/NAX + LFM3):** Wire shared `solospec_core.zig`, One-Pass `[V verify (LoRA OFF) | D draft (LoRA ON)]` in `glimmer/` targeting `Muse-Glimmer-1.5-30B-SoloSpec-MLX`, Metal/NAX kernels, and `LFM3` `conv_all` hook.
- **`dsv41_megakernel` beat-AQL & default-ON (`hix2#328`):** Close `m=1` P2P `ar1/2_sync` (`45.28 vs 36.41 ms`) and `m=6` `moe_w13+w2` (`92.25 vs 47.20 ms`) gaps, then flip default ON with `262K` receipts.
- **HI2 v7 (Full KFC default, validated on `LFM3-1.7B`, `Qwen3.5-9B`, and `Muse-Glimmer-1.5-30B`, `BlivionIaG/hi2#167`):** Beat rate-matched `v6.2` at every bpw tier; expand `HI2BLOB7` loaders beyond `LFM3` (`hix2#330`) to `Glimmer` / `DSV4.1`.
- **TrellisMX R5 (`1,187 → 1,800+ tok/s` prefill, `55 → 75+ tok/s` decode):** Remove remaining EP skew & `qkv+ffn_sh` floor, cut `m=5` DSpark verify ALU cost.
- **RDNA1 `--sdma` `<4 MiB` decode blit split:** Follow-up to `#321`.
- **Native FITQ 2.0 (`hix2#331`, post-`#257`):** `fitq2_quant.hsaco` Wave32 RDNA1/2/3 + `fitq2_metal.metallib` Metal 4/NAX + `hix2 test fitq2` + Qwen4 `fitq2_loader.zig` + `MoeExpertPager` offload, followed by Glimmer/Mistral-5 Phase 2 on `Muse-Glimmer-1.5-30B-FITQ2-K6` and `NemoChonk-Flash-422B-FITQ2`.
- **Clean-room Apache-2.0 `O(1)` Fast-Weight + Salience KV-Cache (`KirKvO1`, `hix2#332`):** Inspired by open CLS / fast-weight memory / logit-salience literature (referencing `Symbolia-Assurance/hybrid-cls-v2` strictly conceptually — upstream is `MITNC-1.0` party-exclusion license, so zero code/prose/weights copied), combined natively with `hix2`'s existing `GDN`/`GDP` delta-rule state, sparse indexers (`QSA` / `Sparse MLA` / `DSA` / `SWA`), and fail-closed escalation into `kv_pager` + `radix_tree` / host-RAM `kv_offload`.

## Quantization & Compiler Foundations (`hix2-kir`)

- **`hix2-kir` Kernel & Loader Deduplication:** Consolidate shared cores (`fitq_loader`+`fitq2_loader`, `solospec_core.zig`, `hi2_v7_loader.zig`, `hix2_kir_{persistent,collectives,tiles,quant}.h`, `hix2_metal_{common,nax,tiles}.h`).
- **EXLR8 v5:** Advance `#256` manifest/codebook loading to full v5 runtime kernels and qheal overlay validation.
- **MALL cache-policy & register primitives:** Expose explicit non-temporal/SLC/DLC load hints and register-budget controls in `hix2-kir` so Wave32 kernels across RDNA1/2/3 preserve Infinity Cache residency and `0v/0s` spills without per-kernel inline asm.
- **Metal / NAX & CPU SIMD parity:** Propagate verified RDNA1/2/3 kernel, caching, and speculation wins to Apple Silicon (`M4 Pro` / `M5 Ultra` Metal 4 / NAX) and `--backend cpu` (`AVX-512` / `AVX2` / `NEON`).

## OMP (`19.8.12`) & Microsoft FreeHand Integration

Queued immediately after `#328`, `#329`, `#331`, and `#332` finish and validate:

- **OMP Spotlight (`/v1/spotlight`):** Already implements Stencil wire protocol (`GET|POST /v1/spotlight`, `Stencil-Cost-Usd: 0`, `zstd`/`gzip`, `ctxprune-small` CPU, `LFM3` Metal/RDNA, `Qwen4` RDNA). Gap: add `OPTIONS /v1/spotlight` CORS preflight headers (`content-encoding`) plus `Access-Control-Allow-Origin` on `GET`/`POST /v1/spotlight` responses, & verify unauthenticated local custom `spotlight.url` + `spotlight.model` in `~/.omp/agent/config.yml`.
- **OMP Decision Model (`d1-2B` / `d1-Omni-2B`):** Already implements full System One engine (`noul`/`choice`/`score`/`text`/`number`/`date`/`box`/`boxes`) on `/v1/decisions` & `/decisions/v1/systemone`. Gap: alias `GET|POST /v1/systemone` (and `/alpha/decisions`) in `src/server/openai_anthropic.zig` for OMP `19.8.12`'s `ollama-systemone` / `liquid-systemone` / `stencil-systemone` providers.
- **OMP & FreeHand Chat + Tools (`/v1/chat/completions`, `/v1/messages`):** `stream_options: {include_usage: true}` already parses generically in `parseApiRequestWithOpts` and emits the final usage chunk on stream finish (keep as a parity check); native `tools` / `tool_calls` / `role: "tool"` / `reasoning_content` currently wire only for `Mistral-5` on `/v1/chat/completions`. Gap: wire native tool injection + streamed `delta.tool_calls` + `finish_reason: "tool_calls"` + `reasoning_content` round-trip across `Qwen4`, `DeepSeek-V4.1`, `Muse-Glimmer-1.5`, and `LFM3`, plus `/v1/messages` Anthropic tool request/response handling across `Mistral-5`, `Qwen4`, `DeepSeek-V4.1`, `Muse-Glimmer-1.5`, and `LFM3` (unlocks FreeHand's single bash tool & OMP's coding loop).
- **Easy Setup / Config:** Add `/v1/models` capability metadata (`context_window`, `max_output_tokens`, `reasoning`) + one-command config snippets/generator for OMP (`~/.omp/agent/models.yml` + `config.yml` `modelRoles` & `spotlight.url`) and FreeHand (`~/.freehand/config.json` named local `auth: "none"` `openai-chat` connection, matching Ollama/LM Studio presets, verified with `freehand check`).
