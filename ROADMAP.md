# `hix2` Roadmap (Post-`v0.6.0`)

Hardware scope: **RDNA1 (`gfx1011`)**, **RDNA2 (`gfx1030`)**, **RDNA3 (`gfx1100`)**, **Apple Silicon Metal / NAX**, and **CPU SIMD (`AVX-512` / `AVX2` / `NEON`)**.

## Completed Post-`v0.6.0` Milestones

- **TrellisMX RDNA2 Round 3 (`hix2#319`, `50c54c76`):** `COLD_64K=1,102.68 tok/s`, `DEC_math512=49.85 tok/s`, `5/5` needles.
- **HI2 v7.0 runtime & kernels (`hix2#320`, `ec1617d4`):** Normative `HI2BLOB7` parser/validator + 9 Wave32 HIP (`0v/0s`, `0B` LDS) + 9 Metal 4/NAX kernels (`9/9` PASS on M5U & `par1-cs25`).
- **Qwen4 RDNA1 TP=2 offload (`hix2#321`, `28b2cb3e`):** `2.51–2.69×` PF default / `2.93–3.28×` `--sdma` (`2,497–3,011 tok/s`), `DEC_math512=97.32` (`+28.4%`), `DEC_code512=87.59` (`+37.0%`), `c4_4k +45.2% agg / -50.8% p95`, `15/15` needles, `ev=0`.
- **Qwen4 SoloSpec + LiteTree Phase 1/2 (`hix2#325`, `52a630bf`):** `solospec_kir 11/11`, `4/4` `64K..262K` needles, `litetree=on`, banked `block_w=8`, `C4_4K` bypass.
- **Wave 5B — `dsv41_megakernel` parity + TrellisMX R4 (`hix2#327`, `abb5d235`):** Opt-in `dsv41_megakernel` parity/P2P (`m=1` & `m=6` `6/6` parity) + split pure-`sdot4` `K2/K3` & fused quant (`COLD_64K=1,187.14 [+7.66%]`, `COLD_256K=1,165.55 [+7.17%]`, `DEC_math512=55.07 [+10.5%]`, `C4_4K=21.82 [+4.5%]`, `MIXED=1,040.28/20.07`, `10/10` needles, `ev=0`).
- **HI2 v7.0 spec + KFC + 6-pillar eval (`BlivionIaG/hi2#166`, `89c7717`):** Normative spec, KFC calibration, and 6-pillar eval harness (`LFM3-1.7B` beat `v6.2` on PPL `37.25 vs 38.58`, `ConfFlip`, `HPFlip`, `max_loop=0`).
- **`dsv41_megakernel` 1-hop flat AR push (`hix2#328`, `8430ced6`):** Fused 1-hop flat AR push (`m<=8`), register `acc_ex`, LDS-staged `v6` dispatch scalars, and per-rank skew telemetry.
- **SoloSpec One-Pass Glimmer & Metal/NAX (`hix2#329`, `d312a3c2`):** Shared `solospec_core.zig`, One-Pass Glimmer runtime (`Muse-Glimmer-1.5-30B-SoloSpec-MLX`, `V=3/D=5/M=8`), `AqlGraph` capture, and Metal/NAX kernels.
- **`HI2BLOB7` `LFM3` loader & runtime (`hix2#330`, `b27d6653`):** Reusable `hi2_v7_loader.zig` + `LFM3` `Hi2V7Mat` integration (`par1-cs25` `36/36` PASS, `ev=0`).
- **Native FITQ 2.0 runtime & Qwen4 serving (`hix2#331`, `2524806e`):** `fitq2_quant.hsaco` Wave32 RDNA1/2/3 + `fitq2_metal.metallib` Metal 4/NAX + `hix2 test fitq2` + Qwen4 `fitq2_loader.zig`, `MoeExpertPager` offload, `unrot_out` / MTP wiring, and `vpage.zig` RDNA1 `<4 MiB` H2D split.
- **Clean-room `O(1)` three-tier `KirKvO1` KV-cache (`hix2#332`, `b4047b83`):** Apache-2.0 Track 6 Phase 1 implementation inspired conceptually by open CLS / fast-weight / salience literature (zero code/prose/weights copied from `MITNC-1.0` sources), paired with `GDN`/`GDP` state, sparse indexers, and `kv_pager`/`radix_tree` escalation.
- **OMP `19.8.12`, FreeHand & 6-family tool/reasoning (`hix2#335`, `55b4b03f`):** CORS preflight/response headers on Spotlight/Decisions/API routes, `/v1/systemone` & `/alpha/decisions` aliases, `/v1/models` capability metadata, and native tool/reasoning round-trips across all 6 chat families on `/v1/chat/completions` & `/v1/messages` (`docs/OMP_AND_FREEHAND.md`).

## Active Draft PRs & Feature Branches

- **`#336` (`perf/fitq2-parity-with-hi2v6`, Draft):** FITQ 2.0 serving parity with HI2 v6 across RDNA1/2/3 & Metal (tight arena sizing, resident `w2.out_signs`, exact `slab_bytes` H2D + outlier pinning, `moe_unrot_reduce` fusion).
- **`#337` (`fix/align-ci-rocm-toolchain-314`, Draft):** Align ROCm `10.2.0` / `7.14` toolchain defaults across `CONTRIBUTING.md`, `build.zig`, `check_isa.py`, and `verify_isa.zig` (closes `#314`).
- **`#324` (`pr/ds41-tp4-offload-20261225`, Draft):** DeepSeek-V4.1 `TP=4` host-RAM expert offload for `4× V620`.
- **`feat/qwen4-spotlight-head`:** Trained Qwen4 Spotlight sidecar head serving integration.

## Active Roadmap Waves (A–D)

- **Wave A — RDNA1 `--sdma` `<4 MiB` blit split, `hix2 init-config` & Roadmap (`feat/roadmap-sdma-split-init-config`):** Route `<4 MiB` staged H2D/D2H transfers on RDNA1 (`gfx101x`) onto fast compute blit while keeping `>=4 MiB` bulk transfers on SDMA (leaving `gfx1030`/`gfx1100` policy intact), add `hix2 init-config <omp|freehand>` atomic config generator, and refresh `ROADMAP.md`.
- **Wave B — `hix2-kir` MALL cache-policy & register primitives (`feat/kir-mall-cache-register-primitives`):** Expose explicit non-temporal/SLC/DLC load hints and register-budget controls in `hix2-kir` so Wave32 kernels across RDNA1/2/3 preserve Infinity Cache residency and `0v/0s` spills without per-kernel inline asm.
- **Wave C — EXLR8 v5 runtime kernels (`feat/exlr8-v5-runtime-kernels`):** Advance `#256` manifest/codebook loading to full v5 runtime kernels and `qheal` overlay validation.
- **Wave D — Format & SoloSpec expansion (`feat/glimmer-hi2v7-fitq2-lfm3-solospec`):** Expand `HI2BLOB7` (`hix2#330`) and FITQ 2.0 Phase 2 (`Muse-Glimmer-1.5-30B-FITQ2-K6`, `NemoChonk-Flash-422B-FITQ2`) beyond `LFM3`/`Qwen4`, and wire `LFM3` `conv_all` SoloSpec hook.

## Remaining Performance & Parity Targets

- **`dsv41_megakernel` beat-AQL & default-ON:** Close remaining `m=1` P2P and `m=6` `moe_w13+w2` gaps past `#328`, then flip default ON with `262K` receipts.
- **HI2 v7 (Full KFC default, `BlivionIaG/hi2#167`):** Beat rate-matched `v6.2` at every bpw tier across `LFM3-1.7B`, `Qwen3.5-9B`, and `Muse-Glimmer-1.5-30B`.
- **TrellisMX R5 (`1,187 → 1,800+ tok/s` prefill, `55 → 75+ tok/s` decode):** Remove remaining EP skew & `qkv+ffn_sh` floor, cut `m=5` DSpark verify ALU cost.
- **`hix2-kir` Kernel & Loader Deduplication:** Consolidate remaining shared cores (`fitq_loader`+`fitq2_loader`, `hix2_kir_{persistent,collectives,tiles,quant}.h`, `hix2_metal_{common,nax,tiles}.h`).
- **Metal / NAX & CPU SIMD parity:** Propagate verified RDNA1/2/3 kernel, caching, and speculation wins to Apple Silicon (`M4 Pro` / `M5 Ultra` Metal 4 / NAX) and `--backend cpu` (`AVX-512` / `AVX2` / `NEON`).
