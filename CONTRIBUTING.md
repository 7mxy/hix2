# Contributing to `hix2`

> **Hard rule:** Every code or kernel change must be validated on target hardware before (`base`) and after (`head`) on the same machine, same GPUs, same backend, and same setup (Linux AMD: `--backend kfd`; Windows: Vulkan; macOS: Metal; CPU: native SIMD). Something you did not run is not a pass.

Browse the Collaborator Roadmap Index ([`BlivionIaG/hix2#813`](https://github.com/BlivionIaG/hix2/issues/813)) to pick up open work, and comment on the issue before starting so contributors avoid overlapping edits. See [AGENTS.md](AGENTS.md) for operational rules, [BENCHMARKING.md](BENCHMARKING.md) for the serving benchmark standard, [docs/MANUAL.md](docs/MANUAL.md) for CLI syntax, and [docs/README.md](docs/README.md) for the full docs index.

## Engine Philosophy & Platform Boundaries

- **Quality first, zero silent regressions:** Preserve FP32 accumulation, deterministic fixed-order TP reductions (left-to-right flat; ascending island-tree `rank_diff_bytes == 0` hierarchical), exact `HI2`/`FITQ` alignment and codebooks, and the `128K` (`131,072`) minimum supported model-context contract (`200K` acceptable / `262K+` target production serving tier).
- **Primary quantization targets:** Optimize **`HI2 v7`** and **`FITQ 2.0`** first across all models and backends while keeping legacy format compatibility (`HI2 v4.1`/`v5`/`v6`, `MXFP4`/`MXFP8`, `BF16`/`FP16`).
- **Strict platform boundaries:**
  - **Linux AMD:** Strictly zero-ROCm and zero-Vulkan — `/dev/kfd` + AQL + SDMA + offline `.hsaco` (`zero_rocm_maps=true`; native `ldd` links only `libc.so.6` / `linux-vdso.so.1` / `ld-linux-x86-64.so.2`, no `libvulkan`). `--backend hip` (`HipThin`) is profiler/debugger/cross-backend-oracle-parity only — not a production target and excluded from static `musl`/distroless builds.
  - **Windows:** Native `vulkan-1.dll` + SPIR-V 1.6 via `hix2-kir`.
  - **macOS:** Native Metal 4 / SIMD32 / NAX.
  - **CPU:** Native SIMD (`AVX-512` / `AVX2` / `NEON`).
- **Target hardware profiles:** **RDNA1 (`gfx1011`, `8 GiB` HBM2)**, **RDNA2 (`gfx1030`, `32 GiB` @ fixed `175 W` envelope)**, **RDNA3 (`gfx1100`, `24 GiB`)**, **Apple Silicon Metal 4**, and **Windows Vulkan 1.3**.
- **Clean CLI surface:** Prefer tri-state CLI flags (e.g., `--p2p-cached <auto|on|off>`, documented in [docs/MANUAL.md](docs/MANUAL.md), [docs/ENV_VARS.md](docs/ENV_VARS.md), and `--help`) over proliferating redundant `HIX2_*` env vars. Remove slow fallback paths once the faster default is qualified.
- **Cross-model propagation:** When an optimization wins on one model or arch, audit and propagate it across supported model families (`Qwen4`, `DeepSeek-V4.1`, `Mistral-5`, `Muse-Glimmer-1.5`, `Inkling-2`, `LFM3`) and configs (`TP=1/2/4`, resident/offload, KV tiers, RDNA1/2/3, Metal 4).

### Non-Lossless & Quantized Path Policy

- **Non-lossless / approximate features MUST be opt-in only (default OFF):** `--approx-prefill` / layer-skipping, `< 60 dB` quantized KV tiers (`--kv-cache int8|fp8-e4m3|fp8-e5m2|hi2-6b|hi2-5b|hi2-4b|hi4-kv`), lossy cold-expert precision downgrade (`PrecisionDowngradePolicy`), or anything that alters default full-depth numerics.
- **Near-lossless `hi2-8b` (`lb12`) exception (Option B):** `hi2-8b` (`lb12`, `>= 60 dB` SQNR / `63.37 dB` MLA, `KL <= 1e-4`, exact FP16 `k_pe` + `S4+W32`, gated by `256K` needles) is eligible as a default KV tier on KFD/RDNA (especially VRAM-constrained / MoE-offload presets like `DeepSeek-V4.1` `TP=4`). `--kv-cache fp16` remains default on Metal 4 / Windows Vulkan (until `rkv` kernels are ported) and for strict depth-0 parity verification.
- **Canonical `sdot4` `W?A8` & exact speculative decoding are NOT restricted:**
  1. Dynamic per-token symmetric INT8 activations (`A8`, `FWHT-128`) via `v_dot4_i32_i8` (`sdot4`) is the canonical default execution path for quantized checkpoints (`HI2 v7`, `FITQ 2.0`, `plain8` `W8A8` + `W2.5–4.25A8`).
  2. Inside already opted-in quantized KV tiers (`--kv-cache int8` / `hi2-8b`), `sdot4` `INT8-P` prefill attention (`~42–48 dB`, gated by SQNR + `262K` needles) is default and is **never** used on lossless `--kv-cache fp16`.
  3. Target-verified speculative decoding (`DSpark`, `DSpine2`, `DFlash2`) with exact rejection sampling is lossless.

## Contributor Workflow

```mermaid
flowchart LR
  Roof["Roofline Triage"] --> Isa["3-Arch ISA Audit"]
  Isa --> Draft["Draft PR"]
  Draft --> Micro["<10s Microbench + Oracle"]
  Micro --> Qual["Stage A/B Receipt"]
  Qual --> Gate["5-Gate Merge"]
```

1. **Branch in a fresh worktree** off `origin/main` and bundle related changes into one Wave PR with **one clean, revertible commit per feature**.
2. **Triage the roofline first** (HBM bandwidth vs VALU/`sdot4` vs LDS vs PCIe/barrier stalls), then pass the **3-arch offline ISA audit**.
3. **Open a Draft PR (`gh pr create --draft`) before any GPU work** (microbenches or qualification), so collaborators see touched files.
4. **Pass `<10 s` standalone microbench + FP64/FP32 oracle** before reloading full models; drop and honestly record non-wins so nobody repeats them.
5. **Post the required receipt for your change class** (see [Required Checks by Change Class](#required-checks-by-change-class): Stage A screening + Stage B `262K` receipts for kernel/runtime/perf/speculator changes; explicit docs-only note + host checks for docs/tools/CI-only changes, exempt from `262K`), preserve `Co-authored-by:` trailers, and mark Ready (`gh pr ready`) once all gates pass.

### PR Style, Deduplication & Anti-Drift

- **No fluff, facts only:** Use [`.github/pull_request_template.md`](.github/pull_request_template.md) — 2–3 sentence summary, optional `<= 78`-col ```` ```text ```` schematic (replaces long prose), 1 short bullet per logical change with file paths, and strictly factual verification (mark skipped/unrun checks explicitly; put raw logs inside `<details>`).
- **Mandatory code deduplication:** Never copy-paste kernels, headers, codecs, loaders, or host scheduling/speculator logic across models, arches, or `hix2`↔`hi2`. Reuse `hix2-kir` (`kernels/hip/common/hix2_kir_*.h`, `hix2_rdna.h`, `tools/kir/`) and shared Zig modules (`src/spec/`, `src/mem/`, `src/quant/`, `src/sched/`); migrate touched duplicates onto the shared primitive with zero perf/ISA regression.
- **Anti-drift (single source of truth):** Keep one canonical home per policy and cross-link instead of repeating prose walls. Same-PR sync: CLI/env changes → `docs/MANUAL.md` + `docs/ENV_VARS.md` + `--help`; ABI/KIR changes → `kir emit --check` + `kir verify-graph`; merged PRs → update/close linked issues.

## Required Checks by Change Class

| Change class | Required checks |
|---|---|
| **Docs / tools / CI only** | Host unit tests (`zig build test -Dbuild-hip=false -Dbuild-ebpf=false -Dbuild-metal=false`) + tool sanity check (`python3 tools/pr_receipt.py --help`). |
| **New or changed kernel / `.hip` / `.s`** | 3-arch offline ISA audit (`gfx1011`, `gfx1030`, `gfx1100`: `wave=32`, `0v/0s` spills, `0B` scratch, `flat_*=0`, `0` `.rela.dyn`) + `<10 s` standalone FP64/FP32 CPU oracle test (`diffs=0` or exact tolerance proof across every dispatched shape) + `KfdAql` vs `HipThin` `0 differing bytes` parity; bug fixes add a regression test failing on `base` and passing on `head`. |
| **Default runtime / decode / prefill path (unchanged numerics)** | **Token-Exact Gate** + **Stage B Speed Receipt** (`64K–262K+` cold prefill + sustained decode + `c=4`/mixed ITL guards, `--no-expert-profile-save`). |
| **Default runtime path (changed numerics)** | **Quality Gate** (noise-relative KL + fixed PPL/NLL/`262K` needle bounds) + **Stage B Speed Receipt**. |
| **Opt-in lossy / approximate feature** | Default OFF (see policy above) + **Quality Gate** + task-eval A/B + explicit maintainer sign-off. |
| **Speculative decoding (`DSpark` / `DSpine2` / `DFlash2`)** | **Quality Gate** + **Speed Receipt** + reported mean acceptance length (`> 1` with 100% lossless rejection sampling). |

## Gate Definitions

### 1. Offline Build, Linkage & Host Unit Gate

```bash
zig build verify-graph
zig build isa-audit -Dgpu-arch=gfx1011,gfx1030,gfx1100
zig build cpu-isa-audit
zig build -Doptimize=ReleaseFast
zig build test --summary all
ldd ./zig-out/bin/hix2-smoke   # no libamdhip64 / libhsa-runtime64 / librocblas / librccl
```

- **Incremental KFD builds:** For Zig-only edits running on KFD, build with **`-Dbuild-hip=true -Dgpu-arch=<arch> -Dmodule=blit_copy`** (without `-Donly-models`, which panics with `-Dmodule=blit_copy`; plain `-Dbuild-hip=false` embeds `empty_blit.hsaco` and crashes `KfdAql` on first `copyH2D`) and pass `--hsaco-dir <baseline_or_overlay>`.
- **Tier-1 static verifier:** For CFG / `EXEC` / barrier / P2P happens-before verification on a specific artifact, run:
  `zig run tools/kir/main.zig -- verify-isa (--hsaco <path.hsaco> | --asm <path.s>) [--kernel <name>] [--mcpu <arch>] [--llvm-bin <dir>] [--check-p2p]`
- **Compiler parity:** CI builds inside `ghcr.io/blivioniag/hix2-ci:rocm10.2.0-zig0.17.1` (LLVM 24). ROCm `7.14` (LLVM 23) is also supported. `build.zig` auto-detects ROCm `10.2.x`, then `7.14.x`, then `/opt/rocm`; override explicitly with `-Drocm-path=<root> -Dllvm-bin=<root>/llvm/bin`.
- **Static `musl` & distroless:** `zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl -Dcpu=x86_64_v3` must produce a statically linked binary for `hix2:distroless` ([Dockerfile](Dockerfile), published on `v*` tags via [release.yml](.github/workflows/release.yml)) with zero ROCm libraries.

### 2. `hix2-kir` Portability, Barrier & Dedup Gate

- **Authoritative references:** [docs/architecture/kir-migration-audit.md](docs/architecture/kir-migration-audit.md) (Category A–E inventory), [docs/guides/kir-portability.md](docs/guides/kir-portability.md) (write-once portability checklist), and [docs/specs/kir.md](docs/specs/kir.md) (Micro-IR spec & 5-pillar plan).
- **Pure-LDS barrier rule:** Use **`hix2_kir::kir_lds_barrier()`** (`buffer_gl0_inv == 0`) on verified pure-LDS barriers; strictly keep global-memory ordering barriers intact.
- **No new raw arch guards or intrinsics:** Do not introduce new `#ifdef HIX2_RDNA*` guards or raw `dot2`/`sdot4`/`ds_bpermute` calls outside `hix2_kir_*.h` and Category D bespoke kernels. When touching Category B/C files, migrate touched helpers onto `hix2-kir` with zero perf/occupancy regression.
- **Required ratchet checks:**
  ```bash
  zig run tools/kir/main.zig -- emit --check
  zig run tools/kir/main.zig -- verify-graph --root .
  zig run tools/kir/main.zig -- lint-sched --path <changed-hip-file-or-dir>
  zig build isa-audit -Dgpu-arch=gfx1011,gfx1030,gfx1100
  ```

### 3. Token-Exact Deterministic Gate (Unchanged Numerics)

1. `./zig-out/bin/hix2 test decode contract --backend kfd --gpus <N>` must pass with **0 differing bytes** on:
   - `paged_split_kv batch_invariance` (`M=1` vs `M=2` at `pos=1200`)
   - `contract_det_repeat` (two independent persistent megakernel runs × 4 greedy steps at `ctx=131,072` across `fp16`, `w8a16_fp16kv`, `int8_per32`, `w8a16_i8kv`)
   - `KfdAql` vs `HipThin` cross-backend parity (`0 differing bytes`)
2. For `.hix2pack` serving, greedy output token hashes (`base` vs `head`) must match on `1024:128:1:4`, `16384:128:1:2`, and `131072:128:1:2`, and concurrent batch replies (`c=4, 8`) must equal solo replies (`0 FAIL`).

### 4. Quality Gate (Changed Numerics — Both Required)

1. **Noise-relative (`topk_kl`):** Keep log-prob KL divergence (`head` vs `base`) within the `base`-vs-`base` bootstrap noise floor.
2. **Fixed bounds & long-context needles:**
   - Kernel / 48-visit parity (`hix2 test decode contract`): `long_ctx_128k_needle` (`pos=131,072`, `needle_cos >= 0.99`, `rel_l2 <= 5.0e-3` `fp16` / `1.5e-2` `int8_per32`); `contract_48v_parity` (`ctx=131,072`, exact greedy match + `cos_sim >= 0.9985`); `megakernel_48v` (`ctx=2048`, exact greedy match + `cos_sim >= 0.998`).
   - Full-model serving gate: perplexity rise `<= 2%`, teacher-forced NLL `mean |dlogp| <= 0.1027`, Needle-In-A-Haystack `FOUND` through the highest tested tier (`64K–262K+` / `1M` where supported).

### 5. Speed Receipt, Zero Leakage & ABBA Rule

Full rules live in [BENCHMARKING.md](BENCHMARKING.md). Every serving/eval run must pass **`--no-expert-profile-save`** (and never `--expert-profile-save <path>`) and use a **strictly disjoint calibration corpus (`5GRAM_OVERLAP == 0`)** for any `--expert-profile` or auto-tuner artifact.

Run ABBA comparisons (`python3 tools/pr_receipt.py --mode abba --gpu <N> --base-bin <base> --head-bin <head>`) as 4 fresh executions in **`base, head, head, base`** order:

- **IMPROVED:** `min(head_tok_s) > max(base_tok_s)`.
- **REGRESSED:** `max(head_tok_s) < min(base_tok_s)`.
- **NO MEASURABLE DIFFERENCE:** Anything else.

### 6. Concurrency & Server E2E Gate

- `hix2 bench sched` (`TP=1, 2, 4`, `c=4, 8`) must show `0` KV leaks and exact parity vs solo prefill/decode.
- `hix2 test server` (`TP=1` & `TP=2`) must pass `10/10` E2E loopback checks (`health+models+large_rx+img_sse+video_sse+anthropic_sse+400+413+422+cancel_metrics`, `kv_leaks=0`).
- Under concurrent decode + chunked prefill overlap (`c=4, 8`), active decoders must make forward progress with aggregate `tok/s > c=1`.

---

## Reference Baselines

Verified single-GPU and multi-GPU (`TP=1, 2, 4, 8`) baselines live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Follow [BENCHMARKING.md](BENCHMARKING.md) for the mandatory `64K–262K+` Stage A/B qualification protocol, and [AGENTS.md](AGENTS.md#5-gate-merge-protocol) for the 5-gate merge checklist.
