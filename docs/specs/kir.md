# HIX2-KIR Specification & Architecture

> **Design Invariant:** **Zero Python at runtime, zero Lean runtime, zero JIT overhead in production.** Every hardware-schedule calculation, ISA audit, static happens-before verification, and Lean 4 formal proof executes ahead of time at build/CI time. Production inference runs in native Zig over pre-compiled, audited AMDGCN Wave32 `.hsaco` binaries talking directly to Linux `/dev/kfd`.

HIX2-KIR is the hardware-aware Kernel Micro-IR, build-time planner/verifier, header-only HIP template library, and native Zig runtime scheduling architecture for `hix2`. Active `build.zig` compilation scope is **AMD RDNA1 (`gfx1011`, experimental)**, **RDNA2 (`gfx1030`)**, and **RDNA3 (`gfx1100`)** (plus `hix2-kir-metal` on Apple Silicon Metal 4/NAX); `tools/kir/targets.zig` additionally stores target metadata entries offline.

Companion notes: [docs/guides/kir-portability.md](../guides/kir-portability.md) · [docs/kir_formal_verification.md](../kir_formal_verification.md) · [docs/KIR_GLP_V3_V4_SPEC.md](../KIR_GLP_V3_V4_SPEC.md) · [docs/specs/hi2-kv-multimode.md](./hi2-kv-multimode.md)

---

## 1. End-to-End Architecture

```mermaid
flowchart TD
    Targets["tools/kir/targets.zig<br/>8 RDNA targets (gfx1030..gfx1201)"]
    KirZig["tools/kir/ (Pure-Zig build CLI)<br/>emit · check-isa · verify-isa · pareto"]
    Lean["formal/lean/Hix2Formal (Lean 4 v4.36.0)<br/>Wave32 · P2P Ring · MegaSync · KIR LDS"]

    ArchH["kernels/hip/common/hix2_arch_spec.h<br/>constexpr ArchSpec kTargetArch"]
    KirHdrs["kernels/hip/common/hix2_kir_*.h<br/>sched · mma · epilogue · gemm"]
    HipKernels["Family .hip kernels -> ROCm LLVM<br/>common/ · quant/ · qwen4/ · inkling2/ · lfm3/"]

    Hsaco["Verified Wave32 .hsaco ELF64 binaries<br/>0v/0s spill · scratch=0B · HB verified"]
    ZigRt["Runtime Native Zig (zero Python)<br/>src/gpu/arch_spec.zig · live_autotune.zig"]
    Kfd["Linux /dev/kfd AQL Dispatch"]

    Targets --> KirZig
    KirZig -->|"kir emit"| ArchH
    ArchH --> KirHdrs
    KirHdrs --> HipKernels
    HipKernels --> Hsaco
    Hsaco -->|"kir check-isa / verify-isa"| KirZig
    KirZig -.->|"CI gate (main)"| Lean

    Targets -->|"emit"| ZigRt
    Hsaco --> ZigRt
    ZigRt --> Kfd
```

### Core Separation of Responsibilities

| Phase | Language / Tooling | Artifacts | Runtime Footprint |
| --- | --- | --- | --- |
| **Hardware Spec & Build CLI** | Pure Zig `0.17.1` (`tools/kir/`) | `hix2_arch_spec.h`, `src/gpu/arch_spec.zig`, `dense_gemm.hip`, `.hsaco` audits | **0 B** shipped; build-time only |
| **Offline Solver & ISA Audit** | Pure Zig (`tools/kir/{planner,verify_isa,emit}.zig`) | Pareto schedules, `.hsaco` ISA receipts | **0 B**; never imported at serve time |
| **Formal Verification** | Lean 4 `v4.36.0` (`formal/lean/`) | Machine-checked proofs over Wave32, P2P, MegaSync, LDS swizzle | **0 B**; CI-gated |
| **Kernel Templates** | Header-only HIP C++ (`kernels/hip/common/`) | `hix2_kir_{sched,mma,epilogue,gemm}.h` | Static Wave32 `.hsaco` code objects |
| **Runtime Scheduling** | Pure Zig (`src/gpu/{arch_spec,live_autotune}.zig`) | Dynamic `split_k`, `rast_m`, `use_slc`, optional SKU bandit/calibration | `O(1)` lookup when `.off` (default) |

---

## 2. Layer 1 — Target Hardware Specification

Single source of truth: [`tools/kir/targets.zig`](../../tools/kir/targets.zig), emitted via `kir emit` into C++ (`kernels/hip/common/hix2_arch_spec.h`) and Zig (`src/gpu/arch_spec.zig`).

| Arch | Family | Default CUs | Wave | VGPRs/SIMD (Granule) | Max Waves/SIMD | LDS / CU | L0 / L1 / L2 / L3 Infinity Cache | `dot4` / `dot2` | `wmma` (`mnk`) |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- | --- |
| `gfx1030` | `rdna2` | 72 | 32 | 1024 (`16`) | 16 | 64 KiB (32 banks) | 16K / 128K / 4M / 128M | `yes` / `yes` | `no` |
| `gfx1031` | `rdna2` | 40 | 32 | 1024 (`16`) | 16 | 64 KiB (32 banks) | 16K / 128K / 3M / 96M | `yes` / `yes` | `no` |
| `gfx1100` | `rdna3` | 96 | 32 | 1536 (`24`) | 16 | 64 KiB (32 banks) | 32K / 256K / 6M / 96M | `yes` / `yes` | `f16,bf16,i8,i4` (`16x16x16`) |
| `gfx1101` | `rdna3` | 60 | 32 | 1536 (`24`) | 16 | 64 KiB (32 banks) | 32K / 256K / 4M / 64M | `yes` / `yes` | `f16,bf16,i8,i4` (`16x16x16`) |
| `gfx1150` | `rdna3` | 16 | 32 | 1024 (`16`) | 16 | 64 KiB (32 banks) | 32K / 256K / 2M / 0M | `yes` / `yes` | `f16,bf16,i8,i4` (`16x16x16`) |
| `gfx1151` | `rdna3` | 40 | 32 | 1536 (`24`) | 16 | 64 KiB (32 banks) | 32K / 256K / 4M / 32M | `yes` / `yes` | `f16,bf16,i8,i4` (`16x16x16`) |
| `gfx1200` | `rdna4` | 32 | 32 | 1536 (`24`) | 16 | 64 KiB (32 banks) | 32K / 256K / 4M / 32M | `yes` / `yes` | `f16,bf16,i8,i4` (`16x16x16`) |
| `gfx1201` | `rdna4` | 64 | 32 | 1536 (`24`) | 16 | 64 KiB (32 banks) | 32K / 256K / 8M / 64M | `yes` / `yes` | `f16,bf16,i8,i4` (`16x16x16`) |

**Live SKU Overrides:** `default_cus` provides compile-time defaults, while runtime helpers (`src/gpu/arch_spec.zig::planGemmSchedule` and `src/gpu/live_autotune.zig::SkuKey`) read live `cu_count`, `l2_kb`, `l3_kb`, and `power_cap_w` directly from KFD topology and sysfs — accommodating harvested SKUs (for example, 60-CU Radeon PRO W7800 / 72-CU V620 vs 72-CU RX 6900 XT on `gfx1030`) without recompiling.

---

## 3. Layer 2 — Micro-IR Schema & Analytical Solver

Defined in [`tools/kir/targets.zig`](../../tools/kir/targets.zig), [`tools/kir/planner.zig`](../../tools/kir/planner.zig), and [`tools/kir/emit.zig`](../../tools/kir/emit.zig):

### 3.1 Core IR Types

| Type | Fields | Purpose |
| --- | --- | --- |
| `TargetSpec` | `name`, `family`, `default_cus`, `wave_size`, `simds_per_cu`, `vgprs_per_simd`, `vgpr_granule`, `lds_per_cu_bytes`, `l0/l1/l2/l3`, `has_dot*`/`has_wmma*`, `wmma_mnk` | Target silicon constraints and MMA capabilities |
| `TileProblem` | `name`, `bm`, `bn`, `bk`, `tm`, `tn`, `nbuf`, `pad`, `swizzle`, `b_rot`, `srp_override`, `rast_m`, `split_k`, `k_tailed`, `dtype_{a,b,acc,out}` | Tile geometry, double-buffering, swizzle, and data types |
| `QuantDecoderSpec` | `scheme` (`none \| hi2_v5 \| hi2_v6 \| i8 \| i4`), `bits`, `group_size`, `hadamard_len`, `use_sdot4`, `use_lut` | Models extra decoder/dequant/FWHT VGPR budget |
| `CachePolicy` | `rast_m`, `use_slc`, `use_glc`, `use_dlc`, `recommended_split_k`, `working_set_bytes`, `fits_l1`, `fits_l2`, `fits_l3` | L1/L2/L3 cache hierarchy & streaming policy |
| `EpilogueDAG` | Ordered `EpilogueOp`s (`store_f16 \| store_f32 \| bias \| residual \| gelu_erf \| gelu_tanh \| silu \| scale \| swiglu`) | Composable output transformations and extra VGPRs |
| `IsaConstraint` | `kernel_name`, `max_vgprs`, `require_insns`, `forbid_insns`, `min_waves_per_simd`, `lds_bytes` | Machine-checkable ELF64 `.hsaco` acceptance gate |
| `KernelSchedule` | Resolved `mma_op`, `threads`, `waves`, `mwaves`/`nwaves`, `wm`/`wn`, `srp`, `stage_bytes`, `lds_bytes`, `bank_conflict_free`, `vgpr_alloc`, `waves_per_simd`, `cache_policy`, `isa_manifest` | Complete solved schedule ready for emission |

### 3.2 Solver Invariants & Scheduling Rules

1. **Wave32 Geometry:**
   - Workgroup thread count `T = (BN / TN) * (BM / TM)` (`TX * TY`), `WAVES = T / 32`.
   - Wave partition `MWAVES = (WAVES == 8 && BM >= BN) ? 4 : 2`, `NWAVES = WAVES / MWAVES`, `WM = (BM / MWAVES) / 16`, `WN = (BN / NWAVES) / 16`.
2. **LDS XOR Swizzle & Conflict Freedom:**
   - Bank-conflict-free XOR swizzle requires `PAD == 0`, `CPR = BK / 8 ∈ {2, 4, 8}`, `TX % 8 == 0`, and `TY % 8 == 0` (enforced via `static_assert` in `KirTileSchedule` and formally proven in Lean 4).
   - Non-swizzled schedules rely on non-32-bank-multiple padding (`PAD != 0`).
   - Double-buffering capacity checks `LDS_BYTES = NBUF * (BM + BN) * (BK + PAD) * 2 <= lds_per_cu_bytes / min_blocks`.
3. **VGPR Granule & Occupancy Cliffs:**
   - Estimates accumulators + prefetch (`raw_buffer_load_b128`) + fragments + epilogue + quant decoder VGPRs, rounds up to `vgpr_granule` (`16` on `gfx1030`/`gfx1031`/`gfx1150`, `24` on `gfx1100`/`gfx1101`/`gfx1151`/`gfx1200`/`gfx1201`), and derives `waves_per_simd = min(max_waves_per_simd, vgprs_per_simd / vgpr_alloc)` and `__launch_bounds__`.
4. **Automatic MMA Lowering:**
   - RDNA3 / RDNA3.5 / RDNA4: `v_wmma_f32_16x16x16_f16` / `bf16` / `iu8` / `iu4`.
   - RDNA2 (`gfx103x`): `v_dot2_f32_f16` / `v_dot4_i32_i8`.
5. **Dynamic CU/Cache Scaling (`src/gpu/arch_spec.zig::planGemmSchedule`):**
   - **Split-K:** When `spatial < 2 * cus` and `nk >= 4`, scales `split_k` up to fill `2 * cus` subject to partial buffer memory while avoiding 4 KiB stride aliasing (`(stride_b & 4095) == 0`).
   - **L2/L3 Rasterization Width (`rast_m`):** Halves candidate `rast_m` (`8 -> 4 -> 2`) until active tile group working set `(active_m + active_n) * k * elem_bytes <= llc_bytes` (`l3_infinity_cache_mb` if non-zero, else `l2_mb`).
   - **Non-Temporal Streaming (`use_slc`):** Enabled when `weight_bytes > 0.75 * llc_bytes` and `m <= tile_bm` (cold decode weights bypass L2/L3 cache).

---

## 4. Layer 3 — Pure-Zig Build CLI (`tools/kir/`) & Code Generation

Built automatically during `zig build` via `buildHostKirTool` in `build.zig` (`tools/kir/main.zig`), providing zero-Python host tooling:

| Subcommand | Role | Key Flags |
| --- | --- | --- |
| `kir emit` | Emits / checks `hix2_arch_spec.h`, `src/gpu/arch_spec.zig`, `dense_gemm.hip` | `--check`, `--root`, `--hip-dir`, `--common-dir`, `--zig-dir` |
| `kir check-isa` | Audits ELF64 `.kd` (`vgpr_count`, `sgpr_count`, `lds`, `private_segment_fixed_size`) + `NT_AMDGPU_METADATA` + required/forbidden ISA regexes | `--hsaco`, `--kernel`, `--max-vgprs`, `--threads-per-wg`, `--max-occupancy-delta` |
| `kir verify-isa` | Runs Tier-1 static AMDGCN CFG, `EXEC`, barrier, LDS, and P2P happens-before verifier | `--asm` \| `--hsaco`, `--kernel`, `--mcpu`, `--check-p2p`, `--json` |
| `kir pareto` | Solves and ranks Pareto-optimal tile schedules for a target architecture & problem shape | `--arch`, `--m`, `--n`, `--k`, `--num-cus`, `--top-k`, `--json` |

All generated artifacts and HIP headers use bare `#include "..."` directives (`#include "hix2_arch_spec.h"`, `#include "hix2_kir_gemm.h"`), compatible with family-scoped kernel directories (`kernels/hip/{common,quant,qwen4,inkling2,lfm3}/`).

---

## 5. Layer 4 — Header-Only HIP Templates & `dense_gemm` Reference Slice

Located under [`kernels/hip/common/`](../../kernels/hip/common/):

- [`hix2_kir_sched.h`](../../kernels/hip/common/hix2_kir_sched.h): `KirTileSchedule`, `kir_rasterize_tile`, `kir_split_k_range`, `kir_make_buffer_rsrc`, `kir_buffer_load_b128`, `kir_load_tile_ab`, `kir_store_tile_ab_lds`, `kir_run_k_loop`
- [`hix2_kir_mma.h`](../../kernels/hip/common/hix2_kir_mma.h): `KirMmaTile` unifying RDNA2 (`v_dot2_f32_f16`) and RDNA3+ (`v_wmma_f32_16x16x16_f16`) behind `zero`, `compute_stage`, `for_each_elem`, `for_each_with`
- [`hix2_kir_epilogue.h`](../../kernels/hip/common/hix2_kir_epilogue.h): `KirDenseStoreEpilogue`, `KirVitEpilogue`, `kir_gelu_erf`, `kir_silu_round_f16`
- [`hix2_kir_gemm.h`](../../kernels/hip/common/hix2_kir_gemm.h): `kir_dense_gemm_run`, `kir_dense_gemm_dispatch`, `kir_dense_gemm_sk_reduce_run`

**Reference Slice Results (`dense_gemm`):**
- Reduced `dense_gemm.hip` (`178 -> 63` LOC, generated via `kir emit`) + `hix2_dense_gemm.h` (`847 -> 137` LOC) from **1,025 LOC → 200 LOC (-80.5%)** while preserving 100% of ABI kernel symbols (`abi/hix2_abi.h`). Shared KIR infrastructure (`tools/kir/*`, `hix2_arch_spec.h`, `hix2_kir_*.h`, `src/gpu/arch_spec.zig`) initially added 2,415 LOC reusable across all prefill/decode/MoE kernels.
- Audited on ROCm `7.14` LLVM for both `gfx1030` (`v_dot2c_f32_f16`) and `gfx1100` (`v_wmma_f32_16x16x16_f16`) with **`spill=0v/0s`, `scratch=0B`**, zero `flat_*` / `v_movrel` / `s_atomic_*` / `buffer_wbinvl1` instructions:

| Kernel | `gfx1030` (`v_dot2c_f32_f16`) | `gfx1100` (`v_wmma_f32_16x16x16_f16`) |
| --- | --- | --- |
| `hix2_dense_gemm_128x128` | `vgpr=238/256 kd=240 4w/simd sgpr=42 spill=0v/0s lds=32768B scratch=0B` | `vgpr=256/256 kd=256 5w/simd sgpr=42 spill=0v/0s lds=32768B scratch=0B` |
| `hix2_dense_gemm_64x128` | `vgpr=197/256 kd=200 4w/simd sgpr=42 spill=0v/0s lds=49152B scratch=0B` | `vgpr=215/256 kd=248 5w/simd sgpr=42 spill=0v/0s lds=49152B scratch=0B` |
| `hix2_dense_gemm_64x64` | `vgpr=140/256 kd=200 4w/simd sgpr=40 spill=0v/0s lds=32768B scratch=0B` | `vgpr=128/256 kd=248 5w/simd sgpr=38 spill=0v/0s lds=32768B scratch=0B` |
| `hix2_dense_gemm_32x64` | `vgpr=90/256 kd=168 5w/simd sgpr=36 spill=0v/0s lds=24576B scratch=0B` | `vgpr=86/256 kd=248 5w/simd sgpr=36 spill=0v/0s lds=24576B scratch=0B` |
| `hix2_dense_gemm_64x128_sk` | `vgpr=212/256 kd=216 4w/simd sgpr=36 spill=0v/0s lds=24576B scratch=0B` | `vgpr=196/256 kd=248 5w/simd sgpr=34 spill=0v/0s lds=24576B scratch=0B` |
| `hix2_dense_gemm_64x64_sk` | `vgpr=140/256 kd=200 4w/simd sgpr=37 spill=0v/0s lds=32768B scratch=0B` | `vgpr=128/256 kd=248 5w/simd sgpr=38 spill=0v/0s lds=32768B scratch=0B` |
| `hix2_dense_gemm_32x64_sk` | `vgpr=90/256 kd=168 5w/simd sgpr=36 spill=0v/0s lds=24576B scratch=0B` | `vgpr=86/256 kd=248 5w/simd sgpr=36 spill=0v/0s lds=24576B scratch=0B` |
| `hix2_dense_gemm_sk_reduce` | `vgpr=30/48 kd=32 16w/simd sgpr=22 spill=0v/0s lds=0B scratch=0B` | `vgpr=30/48 kd=32 16w/simd sgpr=22 spill=0v/0s lds=0B scratch=0B` |

**Kernel Family Migration Map:**

| Target File | Pre-Migration Baseline LOC | Duplicated Patterns to Extract | KIR Extension |
| --- | ---: | --- | --- |
| `kernels/hip/quant/hi2_v5.hip` | 1,617 | `sdot4_i8` / `v_perm_b32` 2/3/4/8-bit unpack, Split-K LDS reduction (`s_red`), GEMV vs BM16/BM64 loops | `KirQuantDecoder<hi2_v5>` + `KirSplitKReduce` in `hix2_kir_quant.h` |
| `kernels/hip/quant/hi2_v6.hip` | 1,210 | `bm16`/`m4`/`cta_sk4`/`grouped` dispatch loops, row-scale epilogue, RDNA2/RDNA3 `__launch_bounds__` | `KirQuantDecoder<hi2_v6>` (`QuantDecoderSpec`) + planner bounds |
| `kernels/hip/qwen4/qwen4_hc.hip` | 922 | Norm/SiLU/combine row-reduce boilerplate (GEMM already delegates to `hix2_dense_gemm.h`) | `hix2_kir_epilogue.h` + `hix2_kir_reduce.h` |
| `kernels/hip/lfm3/lfm3_block.hip` | 2,842 | `hix2_lfm3_mlp_swiglu_gemm_64x64` dual-weight `(W1, W3)` tile loop | `kir_dual_weight_gemm_run<P>` in `hix2_kir_gemm.h` |
| `kernels/hip/qwen4/qwen4_megakernel.hip` | 3,771 | Hand-maintained LDS union sizing, per-arch VGPR caps (`<= 128`), GDN/QSA/MoE inner dot loops | Planner-driven LDS/VGPR checks + `KirMmaTile` / `sdot4_i8` helpers |
| `kernels/hip/common/glp_common.hip` *(migrated)* | 256 (old `qwen4_steer.hip`) | Previously Qwen4-only `Hix2Qwen4SteerArgs` (v1–v3, 48-VGPR cap) | Promoted to `hix2_kir_glp.h` + `abi/common/hix2_glp_abi.h` + `glp_common.metal` (GLP v1–v5 + ASP) |

---

## 6. Layer 5 — Three-Tier Verification & Autotuning Stack

### Tier 1 — Static AMDGCN CFG & Happens-Before Verifier (`tools/kir/verify_isa.zig`, `kir verify-isa`)

Runs deterministically over LLVM AMDGCN disassembly (`llvm-objdump -d`) partitioned into scalar-branch basic blocks, tracking abstract state:

$$\sigma = \langle \text{exec\_state}, \; \text{vcnt}, \; \text{vscnt}, \; \text{lgkmcnt}, \; \text{lds\_epoch}, \; \text{gl0\_dirty}, \; \text{gl1\_dirty}, \; \text{smem\_dirty}, \; \text{in\_spin} \rangle$$

Enforces three mandatory invariants on `.hsaco` binaries:
1. **Uniform Barrier & `EXEC` Safety:** Every `s_barrier` (and RDNA4 `s_barrier_signal`/`s_barrier_wait`) must be reached with `exec_state == FULL_UNIFORM` (never nested inside lane-divergent `v_cmp_*` → `s_and_saveexec_b32`).
2. **LDS Producer-Consumer Barrier Pairing:** Addressable LDS writes (`ds_write_*`/`ds_store_*`/`ds_add_*`) followed by addressable LDS reads (`ds_read_*`/`ds_load_*`) require `lgkmcnt(0)` (RDNA4 `s_wait_dscnt 0`) + barrier separation across non-disjoint stages. Intra-wave crossbar instructions (`ds_bpermute_*`, `ds_swizzle_*`) are explicitly excluded from addressable LDS barrier checks.
3. **P2P / Megakernel Release-Acquire & Spin Liveness:**
   - *Release:* Prior payload stores must drain (`s_waitcnt_vscnt null, 0` / RDNA4 `s_wait_storecnt 0`) before coherent `glc` / atomic publication.
   - *Acquire:* Waiting on a coherent global flag must pair `glc` loads with explicit cache invalidation (`buffer_gl1_inv` + `buffer_gl0_inv`, plus `s_dcache_inv` for SMEM) before payload reads.
   - *Liveness:* Poll loops over global coherent flags must include `s_sleep` and a bounded timeout/abort exit.

Mandatory ISA blocklist enforced across all compiled `.hsaco` modules (`zig build isa-audit`): `\bs_atomic_`, `\bbuffer_wbinvl1\b`, `\bv_movrel`, `flat_load_|flat_store_`.

### Tier 2 — Offline Pareto / CompileIQ Search & Opt-In Live Autotuner

- **Offline Analytical Pareto Search (`kir pareto`, implemented in `tools/kir/planner.zig`):**
  1. `kir pareto [--arch ...] [--m ...] [--n ...] [--k ...] [--top-k ...] [--json]`: Enumerates and ranks Pareto-optimal schedules across `(BM, BN, BK, TM, TN, NBUF, SRP, BROT, split_k)` using `tools/kir/targets.zig`.
  2. Scores each candidate's `effective_waves_per_simd`, `vgpr_headroom_to_cliff`, tile arithmetic intensity, L1/L2/L3 Infinity Cache fit, and CU utilization, then prunes strictly dominated configurations. `--json` emits a machine-readable ranking.
- **Build-Time ISA & Occupancy Gate (`zig build isa-audit`):**
  1. Compiles all Wave32 `.hsaco` modules via ROCm LLVM and runs `kir emit --check` for generated-artifact drift.
  2. Runs `kir check-isa` per kernel with `--max-vgprs`, required/forbidden ISA patterns, and occupancy checks; `kir verify-isa` provides Tier-1 happens-before verification on disassembly or `.hsaco`.
- **Runtime Selector (`src/gpu/live_autotune.zig`):**
  - Partitioned by live `SkuKey` (`arch_id`, `cu_count`, `l2_kb`, `l3_kb`, `power_cap_w`), `OpKind` (`dense_gemm`, `hi2_v6_gemm`, `hi2_v6_gemv`, `qsa_prefill`), and `MBucket` (`m1`..`m257_plus`), over up to `MAX_CANDIDATES = 8` pre-compiled, ISA-audited kernels.
  - `AutotuneMode.off` (default): `O(1)` analytical dispatch with zero allocation, zero disk I/O, and zero measurement overhead.
  - `AutotuneMode.calibrate` / `.bandit`: Opt-in per-SKU UCB1 calibration persisted to `tune_<arch>_cu<N>_l2<K>_l3<K>_p<W>.json` with thermal-shift re-exploration (`reopenOnThermalShift`).

### Tier 3 — Real Lean 4 Formal Proofs (`.github/workflows/lean4-verify.yml`, `formal/lean/`)

Pinned to **`leanprover/lean4:v4.36.0`** with **zero Mathlib**, zero `sorry`/`admit`, zero custom axioms, and CI enforcement via `#print axioms` verifying dependencies only on standard Lean axioms (`{propext, Classical.choice, Quot.sound}`):

| Module | Proved Invariants & Key Theorems | Grounded HIP / Zig Targets |
| --- | --- | --- |
| `Hix2Formal.Wave32Model` | `EXEC` save/restore (`push_pop_exec_restores`), uniform barrier reachability (`barrier_requires_full_uniform`), wait+cache invalidation necessity (`wait_alone_leaves_caches_dirty`, `fullAcquireInv_clean_and_drained`), and happens-before transitivity (`release_acquire_forms_hb`) | `hix2_mega_sync.h`, `hix2_rdna.h`, `hix2_common.h` |
| `Hix2Formal.P2pRingProof` | Push-only 2-slot ring non-aliasing (`stageAddr_disjoint`, `ring_no_overwrite_unread_slot`), 32-bit sequence wraparound (`p2pBefore_forward_step`), peer-first/self-last announce (`announceOrder_peers_before_self`), `vscnt(0)` drain (`ring_announce_requires_vscnt_zero`), reader acquire visibility (`ring_reader_acquire_visibility`), and abort lockout (`ring_abort_blocks_new_round`) | `hix2_p2p_common.h`, `p2p_allreduce.hip` |
| `Hix2Formal.MegaSyncProof` | Generation/abort bit encoding (`nextGen32_not_aborted`, `withAbortBit_preserves_gen`), flat ticket uniqueness (`flat_unique_last_cta`), 8-group striped tree barrier conservation & deadlock freedom (`stripeGrpSz_sum_eq_nCtas`, `striped_barrier_no_premature_release`, `striped_barrier_progress`), cache invalidation (`mega_sync_cache_invalidation`), and bounded abort (`mega_abort_bounded_observation`) | `hix2_mega_sync.h` |
| `Hix2Formal.KirLdsProof` | XOR LDS swizzle injectivity & alignment (`storeOffSwz_bijective`, `storeOffSwz_bounds_and_aligned`), producer/consumer offset agreement (`fragOff_matches_storeOff`), 32-bank conflict freedom (`storeOff_row_bank_conflict_free`, `storeOff_col_bank_conflict_free`), and `NBUF=2` double-buffer race freedom (`pingPongBase_disjoint`, `kirRunKLoop_nbuf2_race_free`) | `hix2_kir_sched.h`, `hix2_kir_gemm.h` |
| `Hix2Formal.Qwen4Invariants` | Qwen3.8-Flash-Next HC TP-sharding partition bounds/disjointness/coverage (`hcShard_in_bounds`, `hcShard_disjoint`, `hcShard_covers`), HI2 v6.1 `cid=18`/`cid=20` bitstream wraparound bounds (`bitStreamStep_lt_bc`, `bitStreamWi_lt_wc`, `cid18_cid20_all_slices_valid`), and 262K pooled-KV VRAM budget invariants | `qwen4_megakernel.hip`, `hix2_hi2_v6.h`, `src/cli/serve.zig` |
| `Hix2Formal.GraphExecProof` | Strict zero-eager decode gate (`serve_decode_never_eager`, `strict_sink_rejects_ungoverned_eager`, `strict_sink_rejects_empty_capture`), 64B-aligned kernarg slab / `PatchSlot` bounds, and AQL replay ring non-overwrite | `src/hal/aql_graph.zig`, `src/cli/serve.zig`, `tools/kir/graph_contract.zig` |
| `Hix2Formal.VcnVisionProof` | VCN NV12 surface alignment (`256B` `y_pitch`, `16px` `aligned_h`, `yBytes + uvBytes <= surfaceBytes`), 2x2 merge-block bijection (`merge_block_yx_2x2` ↔ `merge_block_token_2x2`), and `cellWordOff` / 2-slot ping-pong non-aliasing | `src/hal/vcn.zig`, `src/model/vcn_vision_pool.zig`, `kernels/hip/common/hix2_kir_vision.h` |
| `Hix2Formal.GlpVerifyProof` | Projection idempotence (`W V^T = I_k`, `α = 1`, `b = 0`), ReLU half-space non-negativity & v1–v3 bit-exact recovery, and zero-eager pointer / double-buffered slot-control bounds stability | `abi/common/hix2_glp_abi.h`, `kernels/hip/common/hix2_kir_glp.h`, `src/loader/glp.zig` |
| `Hix2Formal.Cid9Proof` & `Hix2Formal.KirGgmlProof` | Unified GGML K-first `ROW_GROUP=64` plane bounds/injectivity, 6-kind layout validity, GDN V-head bijection, `x_sum` equivalence, and `cta_sk4` split-K coverage | `hix2_kir_ggml.h`, `src/loader/ggml_quant.zig` |
| `Hix2Formal.DFlash2VerifyProof` & `Hix2Formal.SpecVerifyProof` | Exact discrete rejection sampling conservation, `q = p` identity, speculative prefix verification bounds, and rollback safety | `src/spec/` |
| `Hix2Formal.PpHandoffProof` | Monotone 32-bit wraparound `ppSeqBefore`, double-buffer slot non-aliasing, acyclic `S`-stage pipeline DAG deadlock freedom & progress, and balanced `TP=N` remainder sharding | `src/sched/pp_plan.zig`, `src/sched/pp_coord.zig` |
| `Hix2Formal.KvRingArbiterProof` | SWA speculative ring anti-aliasing (`C >= W + D`), `KirKvO1` Tier-0/Tier-1 disjointness, and `VramBudgetArbiter` ledger conservation | `src/mem/kv_o1.zig` |
| `Hix2Formal.CodecLayoutProof` & `Hix2Formal.Hi4V2Proof` | `HI2 v7` / `FITQ 2.0` `input_major` AoS & uniform SoA bijections, `K_out` uniqueness, `W4A4` LDS addressing, `midrise16 × sym15` & asymmetric `zp` identities, `swz_off` bijection, and `HI2BLOB7` `TP=N` sharding (`#421`) | `hix2_hi2_v7_abi.h`, `hi4_fused.hip`, `src/quant/hi2_v7.zig` |

---

## 7. Native GLP v3/v4 Steering (`HIX2-KIR` & `HIX2-KIR-Metal`)

Full normative contract: **[docs/KIR_GLP_V3_V4_SPEC.md](../KIR_GLP_V3_V4_SPEC.md)** (weightle.ss `glp.spec_version = 1–5` and native ASP; v1–v4 by Matt Suiche `@msuiche` and Duncan Ogilvie `@mrexodia`).

- **Model-Agnostic KIR Op Family & ABI:** Promotes GLP steering from `qwen4_steer.hip` / `Hix2Qwen4SteerArgs` to `kir.glp_project`, `kir.glp_hc_fold_project`, `kir.glp_attn_writer_project`, and `kir.glp_add`, backed by a shared `GlpHookTable` and `abi/common/hix2_glp_abi.h` (`Hix2GlpArgs`, `Hix2GlpSlotControl`) across Qwen4, Mistral-5, DeepSeek-V4.1, LFM3, Inkling-2, and future models.
- **v3/v4 Math & Fail-Closed Container Rules:** Covers rank-$k$ orthonormal bases, `hc_fold_pre_engram` mean-projection + atomic companion attention-writer pairing, v4 `glp.clamp` (`none` / `relu`), `glp.stream_convention` (`single` / `mean` / `per_stream` / `concat`), oblique `probe.*` + `glp.layer_biases` with biorthogonality gate $\max|W V^T - I_k| \le 10^{-3}$, grouped `glp.content_sha256`, and full `SteerCacheSalt` radix prefix-cache salting.
- **Zero-Eager Graph Invariance:** Double-buffered GPU-resident `tok_alphas_va` and `tok_layer_masks_va` tables (`.host_pinned` for `AqlGraphCache`; `MTLResourceStorageModeShared` for `HIX2-KIR-Metal` replay/ICB) eliminate graph recompilation/recapture across per-request `steer_alpha` and layer-mask changes while preserving `alpha = 0` stock bit-identity.
- **Silicon & Formal Gates:** `HIX2-KIR` targets `<= 32` VGPRs, `0v/0s` spills, `0B` scratch, `kir verify-isa` uniformity/LDS HB checks, and `kir verify-graph` structural compliance; `HIX2-KIR-Metal` targets Apple Silicon SIMD32 `simd_sum` with FP32 accumulation and CPU `f64` parity (`<= 1e-5` FP32, `<= 2 ULP` FP16, `<= 1 ULP` BF16 against dtype-rounded CPU `f64` reference).

---

## 8. Next-Gen `hix2-kir` Evolution (Pillars 1–5)

Tracked alongside the file-level inventory in [docs/architecture/kir-migration-audit.md](../architecture/kir-migration-audit.md), the next generation of `hix2-kir` evolves along five orthogonal pillars:

1. **Pillar 1 — Declarative Single-Source ABI + `KernelBundle` Emitter:** Replace hand-maintained `extern struct` `*Args` definitions and repetitive `loadModule`/`getKernel`/`loadHsaco` glue in Zig (`src/model/`, `src/quant/`) with typed `KernelBundle` structs (`src/hal/kernel_bundle.zig`; pilot landed on `mistral5/types.zig` and `glimmer/types.zig` in `#445`) and ABI headers emitted from `tools/kir/{abi_spec,abi_emit}.zig`.
2. **Pillar 2 — Thin Wave32 / SIMD32 Micro-Kernel IR (`emit_hip` + `emit_metal`):** Lower shared op descriptions (RMSNorm, RoPE, softmax, SwiGLU, quant unpack, reductions, small dense tiles) through thin dual backends targeting AMD Wave32 AMDGCN HIP and Apple Silicon SIMD32 / NAX Metal 4 so the 28 HIP↔Metal mirror pairs share one semantic contract without adding runtime overhead.
3. **Pillar 3 — Occupancy-Cliff & `#ifdef`/Raw-Intrinsic Ratchet + Targeted Pinned Inner K-Loops:** Enforce zero new spill, scratch, or `kd`/occupancy-cliff regressions today via `kir emit --check`, `kir verify-graph`, `kir lint-sched` (`0` `raw_ds_swizzle` repo-wide since `#445`), and multi-arch `kir check-isa` on compiled `.hsaco` files (`gfx1011`/`gfx1030`/`gfx1100`).
4. **Pillar 4 — Composable Prologue/Mainloop/Epilogue Fusion Chains:** Extend `EpilogueDAG` and `KirTileSchedule` into composable prologue → mainloop → epilogue fusion chains (quant decode, FWHT, norm/RoPE, dual-weight SwiGLU/clamped-ReLU², Split-K reduce, residual/bias) to replace copy-pasted fused kernel variants across model families.
5. **Pillar 5 — Migration Waves 0–5 + `hi2` Cross-Repo Consolidation:** Execute Waves 0–5 from [docs/architecture/kir-migration-audit.md](../architecture/kir-migration-audit.md) — `test_hi4_golden.hip` deleted (`#358`), `hi2_v7.metal` moved to `kernels/metal/quant/`, `FITQ 1.x` folded into `hix2_kir_fitq2.h` (`#440`), continuing incrementally under the no-regression boy-scout rule.

---

## 9. Quick Verification Commands

```bash
# 1. Check generated KIR artifacts for drift, structural zero-eager graph contract, schedule lint, and host tests
zig run tools/kir/main.zig -- emit --check
zig build verify-graph
zig run tools/kir/main.zig -- lint-sched --path <changed-hip-file-or-dir>  # full-tree audit: --root . --warn-only (0 raw_ds_swizzle hits since #445 extracted hix2_kir_swz.h)
zig build test

# 2. Build Wave32 .hsaco kernels across RDNA1/2/3 & run ISA audit (also runs emit --check and verify-graph)
zig build -Doptimize=ReleaseFast isa-audit -Dgpu-arch=gfx1011,gfx1030,gfx1100

# 3. Run Tier-1 happens-before verifier or Pareto solver directly via pure-Zig KIR CLI
#    (build.zig runs kir internally and does not install a standalone kir binary)
zig run tools/kir/main.zig -- verify-isa --hsaco <path.hsaco> [--kernel <name>] [--mcpu <arch>] [--llvm-bin <dir>] [--check-p2p]
zig run tools/kir/main.zig -- pareto --arch gfx1030 --m 2048 --n 2560 --k 2560 --top-k 5

# 4. Verify all Lean 4 proofs offline (zero sorry/admit/custom axioms)
(cd formal/lean && lake build)
```
