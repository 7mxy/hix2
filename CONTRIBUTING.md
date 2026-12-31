# Contributing to `hix2`

> **Hard rule:** Every code or kernel change must be validated on target `gfx1030` hardware before (`base`) and after (`head`) on the same machine, same GPUs (`--backend kfd`), and same setup. Something you did not run is not a pass.

> **Non-negotiable invariant:** Never trade quality for speed. Optimizations must preserve mathematical, numerical, and distributional fidelity across the full context range (**minimum max-context target: `>= 100K` tokens — `131,072` TP=1 floor, `180,000` TP=1 target, `1,048,576` TP=2/4 target**). **Non-lossless / approximate serving features MUST be opt-in only (default OFF):** `--approx-prefill` / layer-skipping, `< 60 dB` quantized KV tiers (`--kv-cache int8|fp8-e4m3|fp8-e5m2|hi2-6b|hi2-5b|hi2-4b|hi4-kv`), lossy cold-expert precision downgrade (`PrecisionDowngradePolicy`), or anything altering default full-depth numerics. **Near-lossless `hi2-8b` (`lb12`) exception (Option B):** `hi2-8b` (`lb12`, `>= 60 dB` SQNR / `63.37 dB` MLA, `KL <= 1e-4`, exact FP16 `k_pe` + `S4+W32`, gated by `256K` needles) is acceptable as an eligible default KV tier on HIP/RDNA (especially VRAM-constrained / MoE-offload presets like `DSv4.1` `TP=4`), while `--kv-cache fp16` remains default on Metal 4 / Windows Vulkan (until `rkv` kernels are ported) and for strict depth-0 parity verification. **This does NOT override our `sdot4` `W?A8` philosophy:** (a) dynamic per-token symmetric INT8 activations (`A8`, `FWHT-128`) via `v_dot4_i32_i8` (`sdot4`) is the canonical default execution path for quantized checkpoints (`HI2 v7`, `FITQ 2.0`, `plain8` `W8A8` + `W2.5–4.25A8`); (b) `sdot4` `INT8-P` prefill attention is default inside already opted-in quantized KV tiers (`--kv-cache int8` / `hi2-8b`, never on lossless `--kv-cache fp16`); and (c) target-verified speculative decoding (`DSpark`, `DSpine2`, `DFlash2`) with exact rejection sampling is lossless.

## Contributor Workflow

```mermaid
flowchart LR
  Build["Build + ISA Audit"] --> Tests["Unit & Parity Tests"]
  Tests --> Abba["ABBA Hardware Receipt"]
  Abba --> Gate["PR Gate"]
```

Open a Draft PR (`gh pr create --draft`) as soon as GPU qualification starts, and mark Ready (`gh pr ready`) once the full receipt passes. See [docs/MANUAL.md](docs/MANUAL.md) for full `hix2` CLI syntax and [docs/README.md](docs/README.md) for the documentation index.

Hardware scope: **RDNA1 (`gfx1011`, experimental)**, **RDNA2 (`gfx1030`)**, **RDNA3 (`gfx1100`)**, **Apple Silicon Metal 4 / NAX**, and **CPU SIMD (`AVX-512` / `AVX2` / `NEON`)**.

## Quick Hardware & Runtime Rules

- **GPU selection:** Select V620s explicitly via `--backend kfd --gpus <N>` (or `--gpus <csv>` for TP). Verify idle GPUs before launching and avoid GPUs reserved for other workloads (see [AGENTS.md](AGENTS.md)).
- **Zero-ROCm runtime:** `ldd ./zig-out/bin/hix2-smoke` (and `./zig-out/bin/hix2`) must link only `libc.so.6` / `linux-vdso.so.1` / `ld-linux-x86-64.so.2`; static `musl` `./zig-out/bin/hix2` must report `statically linked`, and runtime `/proc/self/maps` must report `zero_rocm_maps=true`.
- **Zero KFD evictions:** Every benchmark and parity cell requires `kfd_evicted_ms_delta=0 ms`. Any non-zero eviction invalidates the measurement.
- **Wave32 & zero scratch:** All offline `.hsaco` kernels must pass `kernels/check_isa.py` (and `kir check-isa` / `kir verify-isa` where wired) with `wave=32` and `scratch=0B` (`hix2_decode_megakernel` budget: `vgpr <= 128`, `>= 2` waves/SIMD). Follow [docs/guides/kir-portability.md](docs/guides/kir-portability.md) when adding shared `hix2-kir` kernels across RDNA1/2/3.

## Required Checks by Change Class

| Change class | Required checks |
|---|---|
| **Docs / tools / CI only** | Host unit tests (`zig build test`) + tool sanity check (`python3 tools/pr_receipt.py --help`). |
| **New or changed kernel / `.hip` / `.s`** | Offline ISA audit (`wave=32`, `scratch=0B`, VGPR cap) + standalone FP64/FP32 CPU oracle test across every dispatched shape (`max_abs`, `rel_l2`) + `KfdAql` vs `HipThin` `0 differing bytes` parity; bug fixes add a regression test failing on `base` and passing on `head`. |
| **Default runtime / decode / prefill path (unchanged numerics)** | **Token-Exact Gate** + **Speed Receipt** (`1K`, `16K`, `32K`, and **`128K`** = `131,072` minimum context). |
| **Default runtime path (changed numerics)** | **Quality Gate** (noise-relative KL + fixed PPL/NLL/needle bounds) + **Speed Receipt** (up to `128K` minimum). |
| **Lossy / non-lossless feature (`--approx-prefill`, `< 60 dB` quantized KV, precision downgrade, approximations)** | **Opt-in only (default OFF)** — near-lossless `hi2-8b` (`lb12`, `>= 60 dB` SQNR, `KL <= 1e-4`, exact FP16 `k_pe`, `256K` needle-gated) is eligible on HIP/RDNA; does not restrict canonical `sdot4` `W?A8` on quantized checkpoints, `INT8-P` inside opted-in quantized KV tiers, or exact speculative decoding + **Quality Gate** + task-eval A/B + explicit maintainer sign-off. |
| **Speculative decoding / DSpark** | **Quality Gate** + **Speed Receipt** + reported mean acceptance length (`> 1` with 100% lossless rejection sampling). |

## Gate Definitions

### 1. Offline Build, Linkage & Host Unit Gate

```bash
zig build verify-graph
zig build isa-audit
zig build cpu-isa-audit
zig build -Doptimize=ReleaseFast
zig build test --summary all
ldd ./zig-out/bin/hix2-smoke   # no libamdhip64 / libhsa-runtime64 / librocblas / librccl
```

- All host unit tests, `hix2-kir` structural checks (`zig build verify-graph`, plus `emit --check` inside `zig build isa-audit`), and offline ISA audits (`wave=32`, `scratch=0B`, zero `vgpr_spill_count` / `sgpr_spill_count`, zero `flat_load_` on audited prefill attention, L3 combine, L3 multi-query decode, P2P collective, and ViT cell-packing kernels) must pass. `build.zig` runs `kir` internally (it does not install a standalone `kir` binary); for Tier-1 static CFG / `EXEC` / barrier / P2P happens-before verification on a specific artifact or disassembly, run:
  `zig run tools/kir/main.zig -- verify-isa (--hsaco <path.hsaco> | --asm <path.s>) [--kernel <name>] [--mcpu <arch>] [--llvm-bin <dir>] [--check-p2p]`
- **Compiler parity (`-Drocm-path` / `-Dllvm-bin`):** CI builds inside `ghcr.io/blivioniag/hix2-ci:rocm10.2.0-zig0.17.1` (from `rocm/dev-ubuntu-24.04:10.2.0-full`, `/opt/rocm/core-10.2`, LLVM 24). ROCm `7.14` (`/opt/rocm/core-7.14`, LLVM 23) is also allowed. `build.zig` automatically prefers an installed ROCm `10.2.x` toolchain (`/opt/rocm/core-10.2`, `/opt/rocm-10.2.0`, or `/opt/rocm` when its `.info/version` is `10.2.x`), then ROCm `7.14.x` (`/opt/rocm/core-7.14`, `/opt/rocm-7.14.0`, or `/opt/rocm` when `7.14.x`), before falling back to `/opt/rocm`. Pass `-Drocm-path=<root> -Dllvm-bin=<root>/llvm/bin` explicitly when overriding auto-detection.
- Static `x86_64-linux-musl` builds (`zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl -Dcpu=x86_64_v3`) must produce a statically linked `hix2` binary and `hix2:distroless` container ([Dockerfile](Dockerfile), `gcr.io/distroless/static-debian13:nonroot`; published to GHCR on `v*` tags via [release.yml](.github/workflows/release.yml)) with zero ROCm libraries.
- `--backend hip` is strictly for profiler (`rocprofv3`/`rocprof`) and debugger (`rocgdb`) compatibility until a native `hix2` profiler/debugger exists, and is disabled in static `musl`/distroless builds.

### `hix2-kir` Migration & Dedup Gate

All new and touched non-megakernel GPU ops are governed by the `hix2-kir` migration and deduplication policy (see [AGENTS.md](AGENTS.md) Invariant #5):

- **Authoritative references:** [docs/architecture/kir-migration-audit.md](docs/architecture/kir-migration-audit.md) (file-by-file Category A–E inventory & collision fences), [docs/guides/kir-portability.md](docs/guides/kir-portability.md) (5-rule write-once portability checklist), and [docs/specs/kir.md](docs/specs/kir.md) (Micro-IR spec & architecture).
- **No new raw arch branches or intrinsics:** Do not introduce new `#ifdef HIX2_RDNA*` guards or raw `dot2` / `sdot4` / `ds_bpermute` calls outside `hix2_kir_*.h` and Category D bespoke kernels (persistent megakernels and Lean-verified sync headers).
- **Boy-scout migration rule:** PRs modifying any **Category B (hybrid)** or **Category C (unmigrated)** file in [docs/architecture/kir-migration-audit.md](docs/architecture/kir-migration-audit.md) should migrate the touched helpers onto `hix2-kir` (`kTargetArch`, `hix2_kir_*.h`, `hix2_metal_*.h`, and `KernelBundle` / declarative emitters as they land) with **zero perf/occupancy regression** (`wave=32`, `0v/0s` spills, `0B` scratch, `0` `flat_*`, no `kd`/occupancy cliff).
- **Required ratchet checks:** Run all three checks alongside multi-arch ISA audit (`-Dgpu-arch=gfx1011,gfx1030,gfx1100`):
  ```bash
  zig run tools/kir/main.zig -- emit --check
  zig run tools/kir/main.zig -- verify-graph --root .
  zig run tools/kir/main.zig -- lint-sched --path <changed-hip-file-or-dir>
  zig build isa-audit -Dgpu-arch=gfx1011,gfx1030,gfx1100
  ```
  Scope `lint-sched` via `--path` to touched HIP files so it passes cleanly on the current tree (full-tree `zig run tools/kir/main.zig -- lint-sched --root . --warn-only` reports `0` `raw_ds_swizzle` hits since `#445` extracted `kernels/hip/common/hix2_kir_swz.h`). Automated source-level ceiling checks for raw `#ifdef HIX2_RDNA*` and raw `dot2`/`sdot4`/`ds_bpermute` are tracked under Pillar 3 (`kir lint-sched --check-source-ceilings`).
- **5-pillar evolution plan:** Incremental dedup and IR work follows the five pillars documented in [docs/specs/kir.md §8](docs/specs/kir.md#8-next-gen-hix2-kir-evolution-pillars-15) and [docs/architecture/kir-migration-audit.md](docs/architecture/kir-migration-audit.md) (single-source ABI + `KernelBundle` emitter, thin Wave32/SIMD32 micro-kernel IR, occupancy-cliff & `#ifdef`/intrinsic ratchets, composable prologue/mainloop/epilogue fusion chains, and Migration Waves 0–5 + `hi2` cross-repo consolidation).

### 2. Token-Exact Deterministic Gate (Unchanged Numerics)

1. `./zig-out/bin/hix2 test decode contract --backend kfd --gpus <N>` must pass with **0 differing bytes** on:
   - `paged_split_kv batch_invariance` (`M=1` vs `M=2` at `pos=1200`)
   - `contract_det_repeat` (two independent persistent megakernel runs x 4 greedy steps at `ctx = 131,072` across `fp16`, `w8a16_fp16kv`, `int8_per32`, `w8a16_i8kv`)
   - `KfdAql` vs `HipThin` cross-backend parity (`0 differing bytes`)
2. For `.hix2pack` serving, greedy output token hashes (`base` vs `head`) must match on `1024:128:1:4`, `16384:128:1:2`, and **`131072:128:1:2`**, and concurrent batch replies (`c=4, 8`) must equal solo replies (`0 FAIL`).

### 3. Quality Gate (Changed Numerics — Both Required)

1. **Noise-relative (`topk_kl`):** Keep log-prob KL divergence (`head` vs `base`) within the `base`-vs-`base` bootstrap noise floor.
2. **Fixed bounds & Long-Context Needle:**
   - **Kernel / 48-visit parity (`hix2 test decode contract`):** `long_ctx_128k_needle` (`pos=131,072`, `needle_cos >= 0.99`, `rel_l2 <= 5.0e-3` `fp16` / `1.5e-2` `int8_per32`); `contract_48v_parity` (`ctx=131,072`, exact greedy match + `cos_sim >= 0.9985`); `megakernel_48v` (`ctx=2048`, exact greedy match + `cos_sim >= 0.998`).
   - **Full-model serving gate (Inkling-2-Mini real weights):** perplexity rise `<= 2%`, teacher-forced NLL `mean |dlogp| <= 0.1027`, Needle-In-A-Haystack `FOUND` at `32K, 64K, 128K` and `162K` (TP=1) / `1M` (TP=2, 4).

### 4. Speed Receipt Matrix & ABBA Rule

Report the full context matrix (`1K / 16K / 32K / 128K`, greedy `temp=0`, fresh state, `kfd_evicted_ms_delta=0 ms`) via `python3 tools/pr_receipt.py --mode check --gpu <N> --prefill-len 32768,131072`.

Run ABBA comparisons (`python3 tools/pr_receipt.py --mode abba --gpu <N> --base-bin <base> --head-bin <head>`) as 4 fresh executions in **`base, head, head, base`** order:

- **IMPROVED:** Both `head` runs beat both `base` runs (`min(head_tok_s) > max(base_tok_s)`).
- **REGRESSED:** Both `head` runs lose to both `base` runs (`max(head_tok_s) < min(base_tok_s)`).
- **NO MEASURABLE DIFFERENCE:** Anything else.

### 5. Concurrency & Server E2E Gate

- `hix2 bench sched` (`TP=1, 2, 4`, `c=4, 8`) must show `0` KV leaks and exact parity vs solo prefill/decode.
- `hix2 test server` (`TP=1` & `TP=2`) must pass `10/10` E2E loopback checks (`health+models+large_rx+img_sse+video_sse+anthropic_sse+400+413+422+cancel_metrics`, `vision_calls=2`, `vcn_decodes=2`, `cancelled=1`, `kv_leaks=0`).
- Under concurrent decode + chunked prefill overlap (`c=4, 8` with injected `4096`/`16384` prefills), active decoders must make forward progress with aggregate `tok/s > c=1`.

---

## Reference Baselines

Full `vllm-rdna` reference baselines, post-`v0.6.0` verified milestone numbers, and `hix2` single-GPU / multi-GPU (`TP=1, 2, 4, 8`) benchmarks live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Follow [BENCHMARKING.md](BENCHMARKING.md) for the mandatory `64K–262K+` Stage A/B qualification protocol.
