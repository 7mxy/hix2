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
- **ROCm `10.2.0` / `7.14` toolchain alignment (`hix2#337`, `63fe4c29`):** Aligned toolchain defaults across `CONTRIBUTING.md`, `build.zig`, `check_isa.py`, and `verify_isa.zig` (records LLVM version in `check_isa`, closes `#314`).
- **Wave A — RDNA1 `--sdma` `<4 MiB` blit split & `hix2 init-config` (`hix2#340`, `7252a2ec`):** Routed `<4 MiB` staged H2D/D2H transfers on RDNA1 (`gfx101x`) onto fast compute blit while keeping `>=4 MiB` bulk transfers on SDMA, added `hix2 init-config <omp|freehand>`, and refreshed `ROADMAP.md`.
- **Wave B — `hix2-kir` MALL cache-policy & Wave32 VGPR-budget primitives (`hix2#339`, `aea34b15`):** Exposed explicit non-temporal/SLC/DLC load hints and register-budget controls in `hix2-kir` with ISA lint/contract checks (`0v/0s` spills).
- **Wave C — `HI2BLOB7` + `FITQ 2.0` Glimmer & `LFM3` SoloSpec (`hix2#342`, `537a5e35`):** Added `HI2BLOB7` and FITQ 2.0 loaders/dispatch for `Muse-Glimmer-1.5` and wired the `LFM3` SoloSpec `conv_all` hook.
- **Wave D — EXLR8 v5 runtime kernels (`hix2#341`, `a4640288`):** Added EXLR8 v5 runtime HIP/Metal kernels, `qheal` overlay validation, and CPU oracle tests.
- **Write-once RDNA1/2/3 portability layer (`hix2#344`, `e0c2a2ed`):** Unified RDNA1/2/3 portability helpers in `hix2-kir` and fixed `gfx1102`/`gfx1103` target specs.
- **Unified GLP v1–v5 & native Activation-Space Programming (`hix2#343`, `8c4e165d`):** Unified GLP v1–v5 and added native ASP kernels on HIP + Metal.
- **`FITQ 2.0` inference parity with `HI2 v6` (`hix2#336`, `e0110577`):** Tight arena sizing, resident `w2.out_signs`, exact `slab_bytes` H2D + outlier pinning, `cta_sk4`, `grouped_m4`, `splitk_reduce_unrot`, `swiglu_quant_a8_blk128_dual`, static 4 KiB cross-wave FWHT (`rot_in >= 256`), `bm64_bn128`, `moe_unrot_reduce`, and dual-stage `expert_pager` trim — **3-rig Stage B `262K` PASS**.
- **Wave F — `KirKvO1` Phase 2 live runtime (`hix2#345`, `44736fe7`):** Default-off `EngineConfig.kv_o1` live engine integration on `Muse-Glimmer-1.5` (`src/mem/kv_o1.zig`), disjoint telemetry, causal multi-row `submitFusedDeltaRows`, hybrid snapshots, graph-replay parity, and SoloSpec/DFlash-2 gating.
- **Environment variable reference (`hix2#346`, `e04bcd52`):** Added `docs/ENV_VARS.md` covering all 97 verified env vars (`src/util/env.zig`, unregistered `src/` sites, HF/POSIX vars, and exact `resolveCacheDir` fallback order).
- **Wave E — Shared FITQ loader & Mistral-5 `FITQ 2.0` (`hix2#347`, `32d4a2b4`):** Shared `src/loader/fitq_loader_common.zig`, native `Mistral-5` `FITQ 2.0` loading/dispatch/resident rotation check (`SharedExpertSignIn`), `Glimmer` `#336` win propagation, and `fitq_loader.zig:973` ASLR fix.
- **Cross-model JSON tool-call recovery (`hix2#348`, `1a54aef4` / `29893f8d`):** Rebase-merged `@asrrin29`'s `#263` fix with preserved commit authorship and extracted shared engine-wide recovery across all 6 chat families.

## Active Draft PRs & Feature Branches

- **`#324` (`pr/ds41-tp4-offload-20261225`, Draft):** DeepSeek-V4.1 `TP=4` host-RAM expert offload for `4× V620`.
- **`#338` (`feat/qwen4-spotlight-head`, Draft):** All-in-One `Qwen4-35B-A3B` Vision + calibrated `SpotlightHead` + `qsa_kvstream` + continuous batching (`par1-cs25` `1× V620` + `rdna1` `TP=2` PASS, `234K` Spotlight NIAH + `253K` Chat NIAH + `6/6` burst).
- **`#349` (`perf/fitq2-bm64-vgpr-wave2`, Draft):** `FITQ 2.0` Wave 2 (`bm64_bn128` VGPR redesign + decode/verify micro-wins across RDNA1/2/3).
- **Endgoal RDNA + Metal tracks (in progress):**
  - `Muse-Glimmer-1.5` Metal 4 backend (`feat/glimmer-metal-hi2v7-fitq2`, `HI2 v7` + `FITQ 2.0` on Metal).
  - `BlivionIaG/hi2#167` (Draft): unified `HI2 v7` Full KFC + non-synthetic `Qwen4-35B-A3B` QAD (`3.9` / `3.5 bpw`) on M5U.
  - Native `BlivionIaG/hi2` `FITQ 2.0` `convert` + `--heal` port (`feat/fitq2-metal-kir-quantizer`): Zig + Metal 4 (`hix2-kir-metal`) + Accelerate IEEE FP64 (zero ROCm/Python dependency).

## Cross-Model Spotlight Support & Industrialized HuggingFace Adapter Heads

- **GQA models (`Muse-Glimmer-1.5`, `Mistral-5`, `Inkling-2`):** ~200 LoC in `engine.zig`/`runner.zig` + 2 small `lse`/`accum` kernels shared via `hix2-kir` across all GQA models (~half a day per model).
- **MLA models (`DeepSeek-V4.1`):** ~1 day — MLA `q_nope·c_kv + q_pe·k_pe` scoring kernel instead of plain `Q·K`, using DSA sparse selection (`O(q_m * n_sel)` like Qwen4).
- **Runtime overhead target:** ~`0 MiB` extra VRAM during chat (adapter is ~80 KB; scoring runs 1 prefill pass + ~30–50 ms sparse accumulation, zero decode tokens).
- **Calibrated per-base-model heads (quant-agnostic):** 1 tiny (~80 KB) calibrated head per base model family (not per quant: one head trained on `Qwen4-35B-A3B` works across `HI2 v6`, `HI2 v7`, `FITQ 2.0`, and `TP=1/2/4`, since retrieval-head specialization comes from the base weights).
- **Industrialization & HuggingFace publishing:** Standardize calibration via `hi2/tools/spotlight/` on real multi-domain diff/code/prose datasets, tighten calibration & quality gates (`ECE`, `Hit@1`, `nDCG@10`, `tokens_saved@95%/99%`, full-context NIAH), and ship validated HF-ready bundles (`adapters/<model-slug>-spotlight-v1/`: `spotlight_head.safetensors`, `adapter_config.json`, `eval_report.json`, `README.md`).

## `HI2 v7` + `FITQ 2.0` Across RDNA (1/2/3) & Metal (Endgoal Matrix)

| Model | `HI2 v7` RDNA | `HI2 v7` Metal | `FITQ 2.0` RDNA | `FITQ 2.0` Metal |
|---|---|---|---|---|
| **Glimmer-1.5** | Done (`#342`) | In progress (`feat/glimmer-metal-hi2v7-fitq2`) | Done (`#342`) | In progress (`feat/glimmer-metal-hi2v7-fitq2`) |
| **LFM3** | Done (`#330`) | Done (`#330`) | Planned (post-`#338`) | Planned (post-`#338`) |
| **Qwen4-35B-A3B** | Planned (post-`#338`) | Planned (post-`#338`) | Done (`#331`/`#336`; `#349` Wave 2) | Planned (post-`#338`) |
| **Mistral-5** | — | — | Partial (`#347` loader/dispatch; serve gate pending) | Follow-up |
| **DeepSeek-V4.1** | — | — | Follow-up (post-`#324`) | Follow-up (post-`#324`) |

Both quantizers (`HI2 v7` and `FITQ 2.0` `convert` + `--heal`) target native Apple Silicon execution in `BlivionIaG/hi2` (Metal 4 `hix2-kir-metal` + Accelerate IEEE FP64).

## Remaining Performance & Parity Targets

- **`FITQ 2.0` persistent decode/verify megakernel:** Fuse Q/K/V/GDN/MoE dispatch sequences across decode and MTP verify to cut host launch overhead and close remaining gap to `HI2 v6`.
- **`FITQ 2.0` `bm64_bn128` accumulator redesign:** Lower Wave32 VGPR pressure in `bm64_bn128` prefill tiles to lift occupancy across RDNA1/2/3 (and verify spill-free `0v/0s` ISA).
- **Wave E follow-ups:**
  - Enable `.fitq2` in `src/cli/serve.zig` `runMistral5Serve` `can_offload_moe` gate after `#324`/`#338` land.
  - Add fused `clamped_relu2_fitq2_quant_a8_blk128` (Mistral-5 uses `clamped_relu2`, not SwiGLU).
  - Wire `split_k` + `splitk_reduce_unrot` on Mistral-5 & Muse-Glimmer-1.5 FITQ 2.0 dense projections.
  - Optional FITQ 2.0 MTP/vision loading for Mistral-5 and Stage A/B GPU validation on `NemoChonk-Flash-422B-FITQ2` & `Muse-Glimmer-1.5-30B-FITQ2-K6`.
- **Env-var pruning (queued behind `#324`):** Retire settled default-ON A/B toggles, collapse profiler flags into unified `HIX2_PROF`, replace chunk env vars with `--prefill-chunk`, and add a drift test syncing `HIX2_ENV_DOCS` with `docs/ENV_VARS.md`.
- **Deferred / skipped:** `hix2#303` (sub-8-bit rotated 4/6-bit KV cache) is intentionally skipped.
- **`dsv41_megakernel` beat-AQL & default-ON:** Close remaining `m=1` P2P and `m=6` `moe_w13+w2` gaps past `#328`, then flip default ON with `262K` receipts.
- **HI2 v7 (Full KFC default, `BlivionIaG/hi2#167`):** Beat rate-matched `v6.2` at every bpw tier across `LFM3-1.7B`, `Qwen3.5-9B`, and `Muse-Glimmer-1.5-30B`.
- **TrellisMX R5 (`1,187 → 1,800+ tok/s` prefill, `55 → 75+ tok/s` decode):** Remove remaining EP skew & `qkv+ffn_sh` floor, cut `m=5` DSpark verify ALU cost.
- **`hix2-kir` Kernel & Loader Deduplication ([audit report](docs/architecture/kir-migration-audit.md)):** `~21.7k–31.4k` net LOC dedup opportunity inside `hix2` (`19.9k–28.8k` in `kernels/` + `1.8k–2.6k` Zig `KernelBundle` dispatch glue) plus `~64.5k` vendored mirror LOC in `hi2` (after upstreaming `hi2`'s 17 quantizer-owned files). Follow Waves 0–5 in [`docs/architecture/kir-migration-audit.md`](docs/architecture/kir-migration-audit.md) — **when touching any Category B (hybrid) or Category C (unmigrated) kernel, `#ifdef`, or dispatch site listed there (excluding Category D bespoke persistent/barrier kernels), migrate and deduplicate it into `hix2-kir` (`kTargetArch`, `hix2_kir_*.h`, `hix2_metal_*.h`) whenever safe and Gate 0 / occupancy clean.**
- **Metal / NAX & CPU SIMD parity:** Propagate verified RDNA1/2/3 kernel, caching, and speculation wins to Apple Silicon (`M4 Pro` / `M5 Ultra` Metal 4 / NAX) and `--backend cpu` (`AVX-512` / `AVX2` / `NEON`).

## Next-Gen `hix2-kir` Evolution (Pillars 1–5)

Governance rules live in [AGENTS.md](AGENTS.md) (Invariant #5) and [CONTRIBUTING.md](CONTRIBUTING.md); design contract lives in [docs/specs/kir.md §8](docs/specs/kir.md#8-next-gen-hix2-kir-evolution-pillars-15):

1. **Pillar 1 — Declarative Single-Source ABI + `KernelBundle` Emitter:** Generate typed Zig `KernelBundle` dispatch structs and shared ABI headers from `tools/kir/emit.zig` (retiring manual `*Args` / `getKernel` boilerplate).
2. **Pillar 2 — Thin Wave32 / SIMD32 Micro-Kernel IR (`emit_hip` + `emit_metal`):** Single semantic description for core non-megakernel ops lowering cleanly to AMD Wave32 HIP and Apple Silicon SIMD32 / NAX Metal 4.
3. **Pillar 3 — Occupancy-Cliff & `#ifdef`/Raw-Intrinsic Ratchet + Targeted Pinned Inner K-Loops:** Current CI gates (`kir emit --check`, `kir verify-graph`, `kir lint-sched`, and multi-arch `isa-audit` on `gfx1011`/`gfx1030`/`gfx1100` `.hsaco`s) cover drift, graphs, schedule lint, spills, scratch, and `kd`/occupancy cliffs; automated source-level `#ifdef HIX2_RDNA*` and raw `dot2`/`sdot4`/`ds_bpermute` ceiling checks land with `kir lint-sched --check-source-ceilings` (in flight in `#361`). Reserve pinned inner K-loops for proven wins.
4. **Pillar 4 — Composable Prologue/Mainloop/Epilogue Fusion Chains:** Unify quant decode, norm/RoPE, dual-weight activations, Split-K reductions, and residual/bias epilogues into composable fusion chains.
5. **Pillar 5 — Migration Waves 0–5 + `hi2` Cross-Repo Consolidation:** Deliver Waves 0–5 from [docs/architecture/kir-migration-audit.md](docs/architecture/kir-migration-audit.md) while keeping Category D megakernels/Lean-verified sync headers bespoke and consolidating `hi2`'s 71 vendored mirror files after upstreaming its quantizer-owned kernels.
