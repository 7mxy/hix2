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
- **Muse-Glimmer-1.5 Metal 4 backend (`hix2#350`, `ffee3a75`):** Added Metal 4 / NAX backend support (`HI2 v7` + `FITQ 2.0`) for `Muse-Glimmer-1.5`.
- **Docs reorganization & Spotlight/endgoal roadmap (`hix2#351`, `55980898`; `hix2#352`, `4d89fd7e`):** Pruned obsolete docs, reorganized `docs/` layout, and captured the cross-model Spotlight adapter heads + `HI2 v7`/`FITQ 2.0` endgoal matrix.
- **All-in-One `Qwen4-35B-A3B` Vision + SpotlightHead + continuous batching (`hix2#338`, `34d03464`):** Calibrated `SpotlightHead`, `qsa_kvstream`, async continuous batching, and zero-503 queue (`par1-cs25` `1× V620` + `rdna1` `TP=2` PASS, `234K` Spotlight NIAH + `253K` Chat NIAH + `6/6` burst).
- **`FITQ 2.0` Wave 2 (`hix2#349`, `953a0850`):** `bm64_bn128` Wave32 VGPR (`<=128v`) redesign and decode/verify microkernel wins across `gfx1011`/`gfx1030`/`gfx1100`.
- **`KirKvO1` Phase 3 GPU Tier-0 pool (`hix2#353`, `d5a0c6ba`):** True `O(1)` GPU Tier-0 bounded KV pool, block-eviction trust-region delta kernel (`hix2_kvo1_fw_delta_update_kv_block`) on HIP Wave32 and Metal 4, `KvPager` compaction helpers, and `.active_fuse` wiring in `Muse-Glimmer-1.5`.
- **`Qwen4` `HI2 v7` (`HI2BLOB7`) + Metal 4 backend (`hix2#354`, `1e94cfb3`):** Wave32 HIP (`hi2_v7.hip`) and Metal 4 (`hi2_v7.metal`) `HI2BLOB7` support for v7 lattice/`plain8` codecs `{5, 6, 9, 10, 17, 18, 23, 38}` and `Qwen4` Metal 4 backend.
- **`LFM3` `FITQ 2.0` runtime (`hix2#355`, `d2794ba7`):** Native `FITQ 2.0` (`fitq_manifest.json`) loader, VRAM estimation, runtime dispatch, and RDNA/Metal 4 parity tests for the 24-layer `LFM3` text backbone (reusing `fitq_loader_common.zig`).
- **`hix2-kir` migration audit & governance (`hix2#356`, `39db1a7f`; `hix2#360`, `e58810e0`):** Published `docs/architecture/kir-migration-audit.md` (190 files / 158,564 LOC across Buckets A–E) and codified the `hix2-kir` migration/dedup policy and 5-pillar evolution plan across `AGENTS.md`, `CONTRIBUTING.md`, `docs/specs/kir.md`, and `ROADMAP.md`.
- **KIR Wave 3A — `Inkling-2` HIP dedup (`hix2#357`, `30bcf767`):** Migrated `Inkling-2` glue, attention, batched decode, and DSpark HIP kernels onto `hix2_kir_{math,reduce,mma}` (8 files, zero ABI/VGPR regression).
- **KIR Wave 0 + 1A — quant `#ifdef` dedup (`hix2#358`, `0b930d51`):** Deleted dead `kernels/ir/test_hi4_golden.hip` (`-404` LOC), replaced `34` arch `#ifdef`s in `hi2_v6_gemm_emit.hip` + `hix2_kir_v6_twopass.h` with `kTargetArch`, and consolidated `hix2_kir_fq4.h` / `hix2_kir_mxfp.h` (`hi2_v6_gemm_emit.hip` dropped from `30` to `0` `#ifdef HIX2_RDNA*`).
- **KIR Wave 2A — comptime `KernelBundle` binder (`hix2#359`, `056dde87`):** Added comptime `KernelBundle` binder (`src/hal/kernel_bundle.zig`), piloted it on `LFM3`, and deduplicated `common_ops.hip` onto `hix2-kir`.
- **KIR Pillar 3 — occupancy-cliff & `#ifdef`/raw-intrinsic CI ratchets (`hix2#361`, `03bdb87f`):** Added `tools/kir/occupancy_ratchet.zig` and wired `kir lint-sched --check-source-ceilings` / `--check-occupancy-log` for deterministic multi-arch regression gating.
- **KIR Pillar 1 — declarative single-source ABI emitter (`hix2#362`, `995cd1f6`):** Added `tools/kir/abi_spec.zig` and `tools/kir/abi_emit.zig` (`kir emit-abi`) generating C/Metal/Zig ABI structs and `KernelBundle` declarations from a single validated Zig spec.
- **KIR Pillar 2 — Wave32 / SIMD32 micro-kernel IR (`hix2#363`, `4e3e0077`):** Added `tools/kir/ir/` lowering typed 32-lane micro-kernel IR cleanly to Wave32 HIP (`hix2_kir_*`, `0` arch `#ifdef`s, `0` `flat_*`) and Metal 4.
- **Native `FITQ 2.0` quantizer (`BlivionIaG/hi2#169`, `f78db581`):** Zig + Metal 4 (`hix2-kir-metal`) + Accelerate IEEE FP64 `fitq2-convert` + `--heal` quantizer (zero ROCm/Python dependency, verified round-trip with `hix2` `fitq2.open`).

## Active Draft PRs & Feature Branches

- **`#324` (`pr/ds41-tp4-offload-20261225`, Draft):** DeepSeek-V4.1 `TP=4` host-RAM expert offload for `4× V620`.
- **`BlivionIaG/hi2#167` (Draft):** unified `HI2 v7` Full KFC + non-synthetic `Qwen4-35B-A3B` QAD (`3.9` / `3.5 bpw`) on M5U.

## Cross-Model Spotlight Support & Industrialized HuggingFace Adapter Heads

- **GQA models (`Muse-Glimmer-1.5`, `Mistral-5`, `Inkling-2`):** ~200 LoC in `engine.zig`/`runner.zig` + 2 small `lse`/`accum` kernels shared via `hix2-kir` across all GQA models (~half a day per model).
- **MLA models (`DeepSeek-V4.1`):** ~1 day — MLA `q_nope·c_kv + q_pe·k_pe` scoring kernel instead of plain `Q·K`, using DSA sparse selection (`O(q_m * n_sel)` like Qwen4).
- **Runtime overhead target:** ~`0 MiB` extra VRAM during chat (adapter is ~80 KB; scoring runs 1 prefill pass + ~30–50 ms sparse accumulation, zero decode tokens).
- **Calibrated per-base-model heads (quant-agnostic):** 1 tiny (~80 KB) calibrated head per base model family (not per quant: one head trained on `Qwen4-35B-A3B` works across `HI2 v6`, `HI2 v7`, `FITQ 2.0`, and `TP=1/2/4`, since retrieval-head specialization comes from the base weights).
- **Industrialization & HuggingFace publishing:** Standardize calibration via `hi2/tools/spotlight/` on real multi-domain diff/code/prose datasets, tighten calibration & quality gates (`ECE`, `Hit@1`, `nDCG@10`, `tokens_saved@95%/99%`, full-context NIAH), and ship validated HF-ready bundles (`adapters/<model-slug>-spotlight-v1/`: `spotlight_head.safetensors`, `adapter_config.json`, `eval_report.json`, `README.md`).

## `HI2 v7` + `FITQ 2.0` Across RDNA (1/2/3) & Metal (Endgoal Matrix)

| Model | `HI2 v7` RDNA | `HI2 v7` Metal | `FITQ 2.0` RDNA | `FITQ 2.0` Metal |
|---|---|---|---|---|
| **Glimmer-1.5** | Done (`#342`) | Done (`#350`) | Done (`#342`/`#347`) | Done (`#350`) |
| **LFM3** | Done (`#330`) | Done (`#330`) | Done (`#355`) | Done (`#355`) |
| **Qwen4-35B-A3B** | Done (`#354`) | Done (`#354`) | Done (`#331`/`#336`/`#349`) | Planned |
| **Mistral-5** | — | — | Partial (`#347` loader/dispatch; serve gate pending) | Follow-up |
| **DeepSeek-V4.1** | — | — | Follow-up (post-`#324`) | Follow-up (post-`#324`) |

Both quantizers (`HI2 v7` in `BlivionIaG/hi2#167` Draft and `FITQ 2.0` `convert` + `--heal` merged in `BlivionIaG/hi2#169`) target native Apple Silicon execution (Metal 4 `hix2-kir-metal` + Accelerate IEEE FP64).

## Remaining Performance & Parity Targets

- **`FITQ 2.0` persistent decode/verify megakernel:** Fuse Q/K/V/GDN/MoE dispatch sequences across decode and MTP verify to cut host launch overhead and close remaining gap to `HI2 v6`.
- **`Qwen4-35B-A3B` `FITQ 2.0` Metal 4 backend:** Propagate `FITQ 2.0` Metal 4 execution alongside the merged `HI2 v7` Metal 4 backend (`#354`).
- **`KirKvO1` Phase 3 Commit 2:** CLI + cross-model wiring (`Qwen4`, `LFM3`, `Mistral-5`, `DeepSeek-V4.1`) building on the merged GPU Tier-0 pool and block-eviction delta kernel (`#353`).
- **Wave E follow-ups:**
  - Enable `.fitq2` in `src/cli/serve.zig` `runMistral5Serve` `can_offload_moe` gate (post-`#324`).
  - Add fused `clamped_relu2_fitq2_quant_a8_blk128` (Mistral-5 uses `clamped_relu2`, not SwiGLU).
  - Wire `split_k` + `splitk_reduce_unrot` on Mistral-5 & Muse-Glimmer-1.5 FITQ 2.0 dense projections.
  - Optional FITQ 2.0 MTP/vision loading for Mistral-5 and Stage A/B GPU validation on `NemoChonk-Flash-422B-FITQ2` & `Muse-Glimmer-1.5-30B-FITQ2-K6`.
- **Env-var pruning (queued behind `#324`):** Retire settled default-ON A/B toggles, collapse profiler flags into unified `HIX2_PROF`, replace chunk env vars with `--prefill-chunk`, and add a drift test syncing `HIX2_ENV_DOCS` with `docs/ENV_VARS.md`.
- **Deferred / skipped:** `hix2#303` (sub-8-bit rotated 4/6-bit KV cache) is intentionally skipped.
- **`dsv41_megakernel` beat-AQL & default-ON:** Close remaining `m=1` P2P and `m=6` `moe_w13+w2` gaps past `#328`, then flip default ON with `262K` receipts.
- **HI2 v7 (Full KFC default, `BlivionIaG/hi2#167`):** Beat rate-matched `v6.2` at every bpw tier across `LFM3-1.7B`, `Qwen3.5-9B`, and `Muse-Glimmer-1.5-30B`.
- **TrellisMX R5 (`1,187 → 1,800+ tok/s` prefill, `55 → 75+ tok/s` decode):** Remove remaining EP skew & `qkv+ffn_sh` floor, cut `m=5` DSpark verify ALU cost.
- **`hix2-kir` Kernel & Loader Deduplication ([audit report](docs/architecture/kir-migration-audit.md)):** Waves 0, 1A (`#358`), 2A (`#359`), and 3A (`#357`) are merged; continue Waves 1B/2B/3B+/4/5 in [`docs/architecture/kir-migration-audit.md`](docs/architecture/kir-migration-audit.md) toward the remaining `~21.7k–31.4k` net LOC dedup opportunity inside `hix2` plus `~64.5k` vendored mirror LOC in `hi2` (after upstreaming `hi2`'s 17 quantizer-owned files). **When touching any Category B (hybrid) or Category C (unmigrated) kernel, `#ifdef`, or dispatch site listed there (excluding Category D bespoke persistent/barrier kernels), migrate and deduplicate it into `hix2-kir` (`kTargetArch`, `hix2_kir_*.h`, `hix2_metal_*.h`) whenever safe and Gate 0 / occupancy clean.**
- **Metal / NAX & CPU SIMD parity:** Propagate verified RDNA1/2/3 kernel, caching, and speculation wins to Apple Silicon (`M4 Pro` / `M5 Ultra` Metal 4 / NAX) and `--backend cpu` (`AVX-512` / `AVX2` / `NEON`).

## Next-Gen `hix2-kir` Evolution (Pillars 1–5)

Governance rules live in [AGENTS.md](AGENTS.md) (Invariant #5) and [CONTRIBUTING.md](CONTRIBUTING.md); design contract lives in [docs/specs/kir.md §8](docs/specs/kir.md#8-next-gen-hix2-kir-evolution-pillars-15):

1. **Pillar 1 — Declarative Single-Source ABI + `KernelBundle` Emitter (Merged: `#362`):** `tools/kir/abi_spec.zig` + `tools/kir/abi_emit.zig` (`kir emit-abi`) generate typed Zig `KernelBundle` dispatch structs and shared C/Metal ABI headers from a single validated Zig spec; next step is rolling it out beyond the initial pilot specs.
2. **Pillar 2 — Thin Wave32 / SIMD32 Micro-Kernel IR (Merged: `#363`):** `tools/kir/ir/` lowers a single typed 32-lane semantic description cleanly to AMD Wave32 HIP (`0` arch `#ifdef`s, `0` `flat_*`) and Apple Silicon SIMD32 / NAX Metal 4; next step is migrating core non-megakernel ops onto it.
3. **Pillar 3 — Occupancy-Cliff & `#ifdef`/Raw-Intrinsic Ratchet (Merged: `#361`):** `tools/kir/occupancy_ratchet.zig` and `kir lint-sched --check-source-ceilings` / `--check-occupancy-log` now enforce exact source ceilings (`#ifdef HIX2_RDNA*`, `v_dot2`, `sdot4`, `ds_bpermute`) and Wave32 occupancy/spill/scratch baselines alongside `kir emit --check`, `kir verify-graph`, `kir lint-sched`, and multi-arch `kir check-isa` (`gfx1011`/`gfx1030`/`gfx1100`). Reserve pinned inner K-loops for proven wins.
4. **Pillar 4 — Composable Prologue/Mainloop/Epilogue Fusion Chains:** Unify quant decode, norm/RoPE, dual-weight activations, Split-K reductions, and residual/bias epilogues into composable fusion chains.
5. **Pillar 5 — Migration Waves 0–5 + `hi2` Cross-Repo Consolidation (In progress):** Waves 0+1A (`#358`), 2A (`#359`), and 3A (`#357`) are merged; continue delivering Waves 1B–5 from [docs/architecture/kir-migration-audit.md](docs/architecture/kir-migration-audit.md) while keeping Category D megakernels/Lean-verified sync headers bespoke and consolidating `hi2`'s 71 vendored mirror files after upstreaming its quantizer-owned kernels.
