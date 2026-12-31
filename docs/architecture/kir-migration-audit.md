# HIX2-KIR Migration & Cross-Repo Deduplication Audit

**Snapshot:** 2026-12-26 (read-only audit against git objects only)
- `hix2` `origin/main` @ `34d03464ba0c5049dba8b625d8c13109f1e8e610` (`kernels/`: **190 files, 158,564 LOC** via `wc -l` semantics; `tools/kir/`: 10 files / 15,294 LOC; `tools/kir-metal/`: 17 files / 4,415 LOC; `abi/`: 18 files / 8,779 LOC; `build.zig`: 3,543 LOC)
- `hi2` `origin/main` @ `7daec70f47c1869a098bf23410891027ac06dd29` (`zig/kernels/`: **88 files, 72,596 LOC**)
- All 190 `hix2/kernels/` files are classified disjointly below; bucket sum verified `= 190 files / 158,564 LOC`.

> **Opportunistic Dedup Rule:** Before adding or editing any kernel, `#ifdef`, or model dispatch site listed in Categories B or C below, consult this audit and migrate the touched op/helper onto `hix2-kir` (`kTargetArch`, `hix2_kir_*.h`, `hix2_metal_*.h`) whenever it can be done cleanly without regressing Stage A Gate 0 (VGPR/SGPR/spill/reloc) or occupancy.

> **Resolved on `origin/main` since the 2026-12-26 snapshot (historical table counts below are preserved as measured):**
> - **Wave 0:** `kernels/ir/test_hi4_golden.hip` deleted (`#358`); `kernels/metal/hi2_v7.metal` moved to `kernels/metal/quant/hi2_v7.metal`.
> - **Zero-ROCm `hix2-kir` Tier 1 IR & Vulkan bundle (Waves K3a–K4d, `#626`/`#704`/`#706`/`#708`/`#710`/`#712`/`#714`):** **43 validated Tier 1 kernels** in `tools/kir/ir/` (`5` shared ops in `ops.zig` + `22` Wave K3a/K3b/K3c core & tiled GEMMs in `tier1_ops.zig` + `16` model blocks across `Qwen4`, `DeepSeek-V4.1`, `Mistral-5`, `LFM3`, `Glimmer`, `Inkling-2`, and `Hy4.1` in `model_blocks.zig`), `tools/kir/ir/vulkan_bundle.zig` (combined `175,396 B` SPIR-V 1.6 bundle + `hix2-kir-vulkan-bundle/1` BDA `PushConstant` manifest, `max_pc=76 B`, `max_lds=3,072 B`), and `src/hal/vulkan_hal.zig` (`KirTier1Bundle` loader). All 43 kernels pass `spirv-val --target-env vulkan1.3`, Metal 4 `-Wall -Werror`, and 3-arch ROCm 7.14 (`gfx1011`/`gfx1030`/`gfx1100`: `0` spills, `0` flats).
> - **`FITQ` unification (`#440`):** `kernels/hip/quant/hix2_kir_fitq.h` and `fitq_quant_emit.hip` folded into unified `hix2_kir_fitq2.h` / `fitq2_quant_emit.hip` (keeping `FITQ 1.x` compatibility).
> - **`raw_ds_swizzle` zeroed + Wave 2 pilot (`#445`):** Last 2 `raw_ds_swizzle` hits (`hix2_common.h:80`, `hix2_quant_compute.h:113`) extracted into `kernels/hip/common/hix2_kir_swz.h` (**0 `raw_ds_swizzle` repo-wide**); `src/model/mistral5/types.zig` and `src/model/glimmer/types.zig` migrated onto `src/hal/kernel_bundle.zig`.
> - **Dead `HI2 v4` CPU helpers removed (`#429`)** and **HI4 fused into single canonical format (`#428`)**.
> - **Collision fences resolved:** `#349`, `#353`, and `#355` have landed on `origin/main`.
> - **Note on `tools/quantizer/`:** The standalone quantizer lives in `BlivionIaG/hi2`, not in `hix2`.

---

## 1. Total LOC Breakdown (`hix2` `origin/main:kernels/`)

| Bucket | Description | Files | Exact LOC | % of `kernels/` | Est. Net LOC Saved |
| --- | --- | ---: | ---: | ---: | ---: |
| **A. Already on `hix2-kir`** | A1: HIP KIR core headers (36 / 14,818) · A2: `kir emit`/KIR-built & live KFD quantizer HIP (37 / 3,887) · A3: Metal KIR headers & composed kernels (11 / 5,014) · A4: `check_isa.py` + tests (2 / 937) | **86** | **24,656** | **15.5%** | 0 |
| **B. Hybrid / Partial KIR** | Uses KIR headers/primitives but retains hand-rolled loops, raw `ds_bpermute`/`dot`, or arch `#ifdef`s (B1 quant: 13 / 26,632 · B2 common: 2 / 5,605 · B3 model HIP: 16 / 28,754 · B4 Metal quant: 3 / 3,980) | **34** | **64,971** | **41.0%** | **10,300–15,200** (~20%) |
| **C. Not on KIR — Migrate** | Zero/minimal KIR usage across common support, model HIP, and Metal mirrors (C1–C7 HIP: 32 / 19,085 · C8–C11 Metal: 23 / 27,692) | **55** | **46,777** | **29.5%** | **9,210–13,240** (~24%) |
| **D. Keep Bespoke** | Persistent megakernels (`qwen4`/`dsv41`/`inkling2`), `hix2_mega_sync.h`, `hix2_p2p_common.h`, `kir_hw_probes.hip`, `blit_copy`, `doorbell_ping` | **14** | **21,756** | **13.7%** | 0 (intentionally bespoke) |
| **E. Dead in `hix2/kernels/`** | `kernels/ir/test_hi4_golden.hip` — **0 hits** across `build.zig`, `src/`, `tools/`, `kernels/`, docs | **1** | **404** | **0.3%** | **404** (100%) |
| **SUM** | **Verified exact match** | **190** | **158,564** | **100.0%** | **19,914–28,844** (in `hix2/kernels/`) |

### Additional Savings Outside `hix2/kernels/`

- **Zig host/dispatch glue (`src/model/` + `src/quant/`):** 145 `.zig` files / 220,712 LOC contain **1,401** `loadModule`/`getKernel`/`getFunction`/`loadHsaco` calls and **30** `extern struct` (20 `*Args`) defs. Top hotspots:
  - `src/model/qwen4/types.zig` (364 calls / 2,982 LOC)
  - `src/model/deepseek41/test_ops.zig` (235 / 12,960 LOC)
  - `src/model/deepseek41/runner.zig` (192 / 10,370 LOC)
  - `src/model/mistral5/types.zig` (101 / 749 LOC)
  - `src/model/glimmer/types.zig` (95 / 996 LOC)
  - `src/model/inkling2/prefill.zig` (59 / 4,155 LOC)
  - `src/model/deepseek41/mtp.zig` (50 / 4,812 LOC)
  - Emitting typed `KernelBundle` bindings from `tools/kir/emit.zig` saves an estimated **~1,800–2,600 LOC** (zero runtime cost).
- **Combined `hix2` total estimated dedup:** **~21,700–31,400 net LOC** (`19,914–28,844` in `kernels/` + `1,800–2,600` in Zig host/dispatch glue).
- **Cross-repo `hi2` (`zig/kernels/`: 88 files / 72,596 LOC vs `hix2`):**
  - **26 exact SHA-256 matches** (4,554 LOC) — incl. `ir/test_hi4_golden.hip` (404), `inkling2_prefill_glue.hip` (562), `qwen4_ple.hip` (426), `hix2_mega_sample.h` (344), `inkling2_glue.hip` (329), `hix2_quant_compute.h` (276), `preprocess_rows.hip` (261), `lfm3_audio.hip` (260).
  - **60 same-path diverged** (`hi2` 66,667 LOC vs `hix2` 66,599 LOC). Many `hi2` copies are pre-refactor stale snapshots: `hi2_v5.hip` (2,107 vs 27), `hi2_prefill_a8.hip` (898 vs 254), `hi2_prefill_a16.hip` (440 vs 5), `hix2_hi2_v5.h` (396 vs 90), `hix2_hi2_v4.h` (302 vs 67). 16+ model/common files are `sim >= 0.90` (`hix2_kir_gemm.h` 0.993, `hix2_moe_sort.h` 0.982, `inkling2_attn.hip` 0.979, `inkling2_dspark.hip` 0.978, `qwen4_vision.hip` 0.977, `hix2_kir_quant.h` 0.976, `hix2_qsa_prefill.h` 0.975, `lfm3_vision.hip` 0.971).
  - **2 `hi2`-only files** (1,375 LOC): `hi4_calib_accel.hip` (930), `hi4_calib_accel.metal` (445).
  - **Critical split:** **71 vendored `hix2` runtime/model/quant mirrors = 64,464 LOC** (removable/dedupable in `hi2` by consuming `hix2` directly) vs **17 quantizer-owned files = 8,132 LOC** (`viterbi_u24_*`, `hessian_*`, `preprocess_rows.*`, `fwht128.*`, `hi4_calib_accel.*`, `hix2_quant_compute.h`), where **`hi2` is ahead** on Metal Viterbi (`viterbi_u24_{generic,k2p5,f1_k2p75}.metal`: **4,260 LOC** in `hi2` vs **1,032 LOC** in `hix2`; `hessian_gemm.metal`: 389 vs 259; `hix2_viterbi_u24.h`: 846 vs 608).

---

## 2. Measured Raw Duplication Across Non-KIR Code

Measured outside `hix2_kir_*`, `hix2_rdna.h`, `hix2_wmma.h`, `hix2_hi4_codec.h` (and `hix2_metal_*` for op definitions):

- **201 arch `#ifdef`s across 42 files** — top offenders:
  - `hi2_v6_gemm_emit.hip` (30)
  - `hix2_kir_mxfp.h` (16)
  - `qwen4_hc.hip` (15)
  - `hix2_kir_v6_twopass.h` (15)
  - `hix2_qsa_prefill.h` (14)
  - `hix2_kir_hi2_legacy.h` (13)
  - `hix2_kir_fq4.h` (12)
  - `qwen4_qsa.hip` (10)
  - `qwen4_megakernel.hip` (9)
  - `hix2_qwen4.h` (9)
- **697 raw `dot2`/`sdot4`/`sudot4` hits** across 31 files
- **479 raw `wmma` hits** across 22 files
- **68 raw `ds_bpermute`/`ds_swizzle` hits** across 16 files
- **2 `__shfl_xor`/`__shfl_down` hits** in 1 file
- **Hand-rolled op definitions outside `hix2_kir_*`/`hix2_metal_*`:**
  - SwiGLU / SiLU: **17 files / 34 defs**
  - TopK / Router: **12 files / 19 defs**
  - RMSNorm: **8 files / 18 defs**
  - Argmax: **7 files / 17 defs**
  - RoPE: **6 files / 11 defs**
  - GEMV f16: **5 files / 13 defs**
- **28 HIP↔Metal mirror pairs:** HIP **24,790 LOC** ↔ Metal **33,786 LOC**.

---

## 3. Detailed Inventory by Category

### Category C — Not on `hix2-kir`, Should Migrate (55 files, 46,777 LOC)

| Subgroup | Files (LOC) | Exact File List | Duplicated Patterns | Target KIR Primitive | Est. Saved |
| --- | ---: | --- | --- | --- | ---: |
| **C1: Common HIP support** | 10 (2,518) | `hix2_common.h` (898), `hix2_kv_ring.h` (493), `hix2_mega_sample.h` (344), `hix2_moe_sort.h` (258), `hix2_conv2d.h` (171), `fwht128_dpp.hip` (104), `hix2_rdna.h` (83), `hix2_fwht.h` (64), `hix2_wmma.h` (61), `hix2_fq4_quant_util.h` (42) | Arch `#ifdef`s, raw shfl/argmax/bitonic sort, SiLU, FWHT, ring helpers | Existing: `hix2_kir_{math,reduce,mma,tiles}.h`, `kTargetArch`; **New:** `hix2_kir_kv_ring.h`, `hix2_kir_fwht.h`, `hix2_kir_moe_sort.h` | 450–650 |
| **C2: DeepSeek-V4.1 HIP** | 3 (1,773) | `dsv41_mhc.hip` (983), `dsv41_engram_mtp.hip` (553), `dsv41_mla_kvstream.hip` (237) | Hand-rolled RMSNorm, argmax/sample, kv-ring copies | Existing: `hix2_kir_{norm,math,reduce,kv_o1,tiles}.h` | 400–600 |
| **C3: Glimmer HIP** | 1 (1,705) | `glimmer_ops.hip` (1,705) | 26 RMSNorm refs, 21 KV refs, 8 SwiGLU, 7 `#ifdef`s (Metal mirror already on A3!) | Existing: `hix2_kir_{norm,epilogue,gemm,lean_attn,kv_o1}.h` | 600–800 |
| **C4: Inkling-2 HIP** | 8 (4,491) | `inkling2_prefill_attn.hip` (1,228), `inkling2_batched_decode.hip` (961), `inkling2_dspark.hip` (702), `inkling2_prefill_glue.hip` (562), `inkling2_glue.hip` (329), `hix2_inkling2_attn.h` (305), `inkling2_attn.hip` (241), `inkling2_paged_attn.hip` (163) | RMSNorm, softmax, paged KV scatter/gather, 5 `#ifdef`s in `prefill_attn` | Existing: `hix2_kir_{norm,lean_attn,kv_o1,gemm,math,reduce}.h`; **New:** shared paged-attn prefill tile | 1,200–1,600 |
| **C5: LFM3 HIP (audio)** | 1 (260) | `lfm3_audio.hip` (260) | RMSNorm, RoPE, softmax | Existing: `hix2_kir_{norm,math,reduce}.h` | 60–90 |
| **C6: Mistral-5 HIP (ops)** | 1 (3,039) | `mistral5_ops.hip` (3,039) | 21 RMSNorm, 15 softmax, 15 SwiGLU, 41 topk/router, 14 KV | Existing: `hix2_kir_{norm,moe_router,moe_combine,lean_attn,kv_o1,chain}.h` | 900–1,200 |
| **C7: Qwen4 HIP** | 8 (5,299) | `qwen4_gdn.hip` (2,599), `qwen4_qsa.hip` (1,097), `hix2_qwen4_verify_helpers.h` (578), `qwen4_ple.hip` (426), `qwen4_qsa_ws.hip` (226), `hix2_qsa_kvstream.h` (186), `qwen4_qsa_kvstream.hip` (117), `hix2_qwen4_phase_quant.h` (70) | 10 `#ifdef`s in `qsa`, RMSNorm/SiLU/softmax, 34 KV refs in `qsa`, quant phase wrappers | Existing: `hix2_kir_{norm,kv_o1,math,reduce,sched}.h`; **New:** `hix2_kir_gdn.h` (delta-rule scan) | 1,100–1,500 |
| **C8: Metal common** | 5 (2,361) | `common_ops.metal` (944), `glp_common.metal` (838), `dense_gemm.metal` (364), `vision_media.metal` (140), `grammar_mask_metal.metal` (75) | Raw `simd_sum`/argmax/GEMV/GLP/GEMM mirroring HIP without `hix2_metal_{reduce,tiles,epilogue}` | Existing: `hix2_metal_{reduce,tiles,epilogue,nax}.h`; **New:** `kir-metal` emit for `glp`/`dense_gemm`/`grammar_mask` | — |
| **C9: Metal DSv41** | 5 (9,611) | `dsv41_trellismx_metal.metal` (4,355), `dsv41_sparse_mla.metal` (3,223), `dsv41_moe.metal` (748), `dsv41_engram_mtp.metal` (690), `dsv41_mhc.metal` (595) | 37 raw `simd_*` calls, RMSNorm, softmax, RoPE, topk | Existing: `hix2_metal_{reduce,tiles,nax,epilogue}.h` | C8–C10: 2,500–3,800 |
| **C10: Metal LFM3** | 3 (1,744) | `lfm3_block.metal` (990), `lfm3_vision.metal` (485), `lfm3_audio.metal` (269) | 11 raw `simd_*`, 20 RMSNorm, 4 RoPE, 19 KV | Existing: `hix2_metal_{reduce,tiles,nax}.h` | (incl. above) |
| **C11: Metal quant** | 10 (13,976) | `hi2_v6_metal.metal` (8,666), `mxfp_metal.metal` (2,645), `hix2_metal_hi2_v6.h` (973), `viterbi_u24_k2p5.metal` (392), `viterbi_u24_generic.metal` (354), `viterbi_u24_f1_k2p75.metal` (286), `hessian_gemm.metal` (259), `hessian_accum.metal` (191), `preprocess_rows.metal` (172), `fwht128.metal` (38) | 28 raw `simd_*`, 63 SwiGLU, GEMM epilogues, plus stale Viterbi/Hessian snapshots vs `hi2` | Existing: `hix2_metal_{nax,tiles,reduce,epilogue}.h`; sync Viterbi/Hessian **from** `hi2` | 2,000–3,000 |

*Assumptions:* conservative 20–28% reduction on C8–C11 since MSL remains a distinct target language absent a shared IR codegen backend; 25–35% on C2–C7 HIP where existing `hix2_kir_*` headers already implement the Wave32 primitives.

### Category B — Hybrid / Partial KIR (34 files, 64,971 LOC — est. 10,300–15,200 saved)

- **B1 Quant (13 files, 26,632 LOC — est. 4,000–6,000 saved):**
  - `hi2_v6.hip` (6,363 LOC, 34 raw `ds_bpermute`, 175 raw `dot`)
  - `hix2_kir_hi2_legacy.h` (3,438 LOC, 13 `#ifdef`s)
  - `hix2_kir_mxfp.h` (3,414 LOC, 16 `#ifdef`s)
  - `hix2_kir_fitq2.h` (2,799 LOC, 6 `#ifdef`s)
  - `hix2_kir_v6_twopass.h` (2,624 LOC, 15 `#ifdef`s)
  - `hix2_kir_fq4.h` (1,793 LOC, 12 `#ifdef`s)
  - `hix2_hi2_v6.h` (1,794 LOC)
  - `hix2_kir_fitq.h` (1,545 LOC, 4 `#ifdef`s)
  - `hix2_kir_ggml.h` (1,052 LOC, 4 `#ifdef`s)
  - `hi2_v7.hip` (599 LOC)
  - `hi2_v6_gemm_emit.hip` (546 LOC, **30 `#ifdef`s**)
  - `w4a4_prefill.hip` (411 LOC, 4 `#ifdef`s)
  - `hi2_prefill_a8.hip` (254 LOC)
- **B2 Common (2 files, 5,605 LOC — est. 1,200–1,800 saved):**
  - `p2p_allreduce.hip` (4,311 LOC, only 13 `kir_` refs — move remaining variants to `p2p_allreduce_emit.hip`)
  - `common_ops.hip` (1,294 LOC — fold RMSNorm/GEMV/argmax/topk into `hix2_kir_{norm,reduce,gemm}.h`)
- **B3 Model HIP (16 files, 28,754 LOC — est. 4,500–6,500 saved):**
  - `hix2_qsa_prefill.h` (5,199 LOC, 14 `#ifdef`s)
  - `dsv41_sparse_mla.hip` (3,427 LOC, 7 `#ifdef`s)
  - `qwen4_hc.hip` (3,311 LOC, 15 `#ifdef`s)
  - `lfm3_block.hip` (2,887 LOC, 5 `#ifdef`s)
  - `hix2_qwen4.h` (2,665 LOC, 9 `#ifdef`s)
  - `dsv41_trellismx.hip` (2,274 LOC)
  - `dsv41_moe.hip` (1,955 LOC)
  - `qwen4_moe.hip` (1,570 LOC)
  - `dflash2.hip` (1,403 LOC)
  - `qwen4_mtp.hip` (816 LOC)
  - `inkling2_vit.hip` (736 LOC, 7 `#ifdef`s)
  - `hix2_qwen4_phase_hc.h` (657 LOC)
  - `mistral5_vision.hip` (651 LOC)
  - `lfm3_vision.hip` (587 LOC)
  - `qwen4_vision.hip` (541 LOC)
  - `inkling2_moe_ops.hip` (75 LOC)
- **B4 Metal quant (3 files, 3,980 LOC — est. 600–900 saved):**
  - `fitq2_metal.metal` (2,434 LOC)
  - `exlr8_metal.metal` (947 LOC)
  - `hi2_v7.metal` (599 LOC — currently misplaced directly under `kernels/metal/` instead of `kernels/metal/quant/`)

### Category D — Keep Bespoke (14 files, 21,756 LOC)

Do **not** abstract persistent loop or barrier state machines; allow only surgical `kTargetArch` `#ifdef` cleanup where proven safe and VGPR-neutral:
- `qwen4_megakernel.hip` (9,169 LOC, 9 `#ifdef`s)
- `hix2_dsv41_mega_phases.h` (3,556 LOC)
- `inkling2_megakernel.hip` (3,045 LOC)
- `qwen4_mtp_megakernel.hip` (1,760 LOC)
- `qwen4_verify_moe.hip` (1,459 LOC)
- `dsv41_megakernel.hip` (958 LOC)
- `hix2_p2p_common.h` (673 LOC — Lean-verified)
- `hix2_mega_sync.h` (626 LOC — Lean-verified)
- `kir_hw_probes.hip` (212 LOC)
- `qwen4_verify_megakernel.hip` (156 LOC)
- `blit_copy.hip` (56 LOC), `blit_copy.metal` (55 LOC)
- `doorbell_ping.hip` (21 LOC), `doorbell_ping.metal` (10 LOC)

### Category E — Dead Code & Live KFD Note

- **Dead (`hix2` + exact duplicate in `hi2`):** `kernels/ir/test_hi4_golden.hip` (**404 LOC**) — **0 references** across `build.zig`, `src/`, `tools/`, `kernels/`, and docs.
- **Not dead (live outside `build.zig`):** 7 HIP quantizer files (`fwht128.hip`, `preprocess_rows.hip`, `hix2_quant_compute.h`, `hix2_viterbi_u24.h`, `viterbi_u24_{f1,generic,k2p5,k3}.hip`) are built via `tools/quantizer/build_kfd_hsaco.sh` and loaded by `kfd_encoder.zig` / `kfd_backend.zig` — counted in Category A, not E.

---

## 4. Recommended Migration Waves (Ranked by ROI)

| Wave | Scope | Est. Net LOC Saved | Bug-Surface / Portability Impact | Effort |
| --- | --- | ---: | --- | --- |
| **Wave 0 (Immediate)** | Delete dead `kernels/ir/test_hi4_golden.hip` in both repos; move `kernels/metal/hi2_v7.metal` → `kernels/metal/quant/`; sync `hi2`'s newer Metal Viterbi/Hessian into `hix2`, then drop `hi2`'s 71 vendored mirror files | **404** (`hix2`) + **~64.5k** (`hi2`) | Eliminates silent cross-repo drift (incl. stale `hi2_v5.hip` 2,107 LOC in `hi2`) | Low |
| **Wave 1 (`#ifdef` & quant emit)** | Replace 104 arch `#ifdef`s + raw `ds_bpermute`/`dot` in B1 (`hi2_v6_gemm_emit.hip`, `hi2_v6.hip`, `hix2_kir_{mxfp,fq4,v6_twopass,hi2_legacy}.h`) with `kTargetArch` + `hix2_kir_{mma,reduce,sched}.h` | **4,000–6,000** | Highest RDNA1/2/3/4 portability ROI; shrinks `hi2_v6` regression surface | Medium |
| **Wave 2 (`kir emit` Zig `KernelBundle` + B2)** | Emit typed Zig `KernelBundle` structs from `tools/kir/emit.zig` (pilot on `mistral5/types.zig` + `glimmer/types.zig` → `qwen4/types.zig`); move `common_ops.hip` + remaining `p2p_allreduce.hip` into `emit` | **3,000–4,400** (1.8–2.6k Zig + 1.2–1.8k HIP) | Kills ABI mismatch & missing-symbol runtime panics across all models | Medium |
| **Wave 3 (Unmigrated model HIP)** | Migrate C3 `glimmer_ops.hip` (Metal twin already on KIR!), C6 `mistral5_ops.hip`, C4 Inkling-2 (8 files), C7 Qwen4 (non-mega), C2 DSv41 (non-mega), C5 `lfm3_audio.hip` | **4,260–5,790** | Unifies RMSNorm/RoPE/softmax/SwiGLU/KV/router; removes duplicated bug-prone paths | Med–High |
| **Wave 4 (Hybrid model HIP cleanup)** | Finish B3 (`hix2_qsa_prefill.h`, `qwen4_hc.hip`, `dsv41_sparse_mla.hip`, `lfm3_block.hip`, `hix2_qwen4.h`, `inkling2_vit.hip`) | **4,500–6,500** | Removes ~60 remaining model-level arch `#ifdef`s; aligns RDNA3 WMMA vs RDNA1/2 dot2 | High |
| **Wave 5 (Metal KIR convergence)** | Converge Metal mirrors onto `hix2_metal_{reduce,tiles,epilogue,nax}.h` + `kir-metal` (`common_ops`, `glp_common`, `dsv41_*`, `lfm3_*`, `hi2_v6_metal`, `mxfp_metal`, `fitq2_metal`, `exlr8_metal`) | **5,100–7,700** | Single semantic contract across AMD Wave32 & Apple SIMD32/NAX | High |

### Top 5 Concrete Quick Wins

1. **Delete `kernels/ir/test_hi4_golden.hip`** (404 LOC in `hix2` + 404 LOC exact duplicate in `hi2`): zero references repo-wide.
2. **Replace `hi2_v6_gemm_emit.hip`'s 30 arch `#ifdef`s** via `tools/kir/emit.zig` capability predicates (`kTargetArch.has_dot4_i8` / `has_wmma_*`), setting the template for Wave 1.
3. **Migrate `glimmer_ops.hip`** (1,705 LOC, 7 `#ifdef`s, 26 RMSNorm, 21 KV) — its Metal twin `glimmer_ops.metal` (1,574 LOC) is **already** composed on all 4 `hix2_metal_*` KIR headers.
4. **Dedup `hi2`'s 71 vendored mirror files (64,464 LOC)** — start with the 26 exact SHA-256 matches (4,554 LOC) and stale pre-`#168` `hi2_v5` / `hi2_prefill_a8` / `hi2_prefill_a16` / `hix2_hi2_v4` / `hix2_hi2_v5` copies (`4,241 LOC` in `hi2` vs `443 LOC` in `hix2`).
5. **Emit `KernelBundle` for `mistral5/types.zig` (101 calls in 749 LOC) & `glimmer/types.zig` (95 calls in 996 LOC)** as the minimal pilot before `qwen4/types.zig` (364 calls).

---

## 5. Collision Fences (Historical — 2026-12-26 Snapshot)

- **`hix2#349` (`fitq2` Wave 2), `hix2#355` (`LFM3 FITQ 2.0`), and `hix2#353` (`KirKvO1` full runtime):** Resolved on `origin/main`.
- **Qwen4 `HI2 v7` + Metal 4:** `kernels/metal/hi2_v7.metal` has moved to `kernels/metal/quant/hi2_v7.metal`.
- **`hi2#167` / `hi2#169`:** **Do NOT remove `hi2/zig/kernels/` wholesale.** Reconcile/upstream `hi2`'s 17 quantizer-owned files (8,132 LOC — especially `viterbi_u24_{generic,k2p5,f1_k2p75}.metal` where `hi2` is ahead by +3,228 LOC, plus `hi4_calib_accel.{hip,metal}` 1,375 LOC) before dropping the 71 vendored `hix2` mirrors.

---

## 6. Related Docs

- [`../specs/kir.md`](../specs/kir.md) — HIX2-KIR Micro-IR, solver invariants, and migration map
- [`../guides/kir-portability.md`](../guides/kir-portability.md) — 5-rule write-once checklist for Wave32 `hix2-kir` kernels
- [`../kir_formal_verification.md`](../kir_formal_verification.md) — AMDGCN Wave32 formal verification blueprint
