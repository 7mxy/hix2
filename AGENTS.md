# Agent & Developer Operational Guide (`hix2`)

Operational rules for contributors and coding agents modifying, building, and qualifying `hix2`. See [`CONTRIBUTING.md`](./CONTRIBUTING.md) for required gate checks and [`BENCHMARKING.md`](./BENCHMARKING.md) for the full serving benchmark standard.

## Non-Negotiable Invariants

1. **Never Trade Quality for Speed:**
   - Keep FP32 accumulation (`v_dot2_f32_f16`, `v_dot4_i32_i8`/`sdot4`, RMSNorm, AttnRes, MessageGate, softmax/log-scaling, Sconv, DSpark, softcap `30.0`).
   - Preserve deterministic fixed-order FP32 TP reduction: left-to-right rank order (`rank 0 -> 1 -> ... -> W-1`) for flat collectives, and deterministic ascending island-tree order (`rank 0..G-1` per island in FP32, then island `0..N-1` in FP32, `rank_diff_bytes == 0`) for multi-island hierarchical collectives (`HIX2_P2P_HIER=auto`: FP16 cross-island wire with FP32 accumulation and per-vector overflow ballot mask `mode=3` by default; strict FP32 wire `mode=2` via `HIX2_P2P_HIER_PREFILL_MODE=raw`).
   - Preserve exact `HI2 v4.1`/`v7` and `FITQ 2.0` alignment and codebooks, lossless target-verified speculative decoding (`DSpark`, `DSpine2`, `DFlash2`), and the `128K` (`131,072`) minimum supported model-context contract (`200K` acceptable / `262K+` target production serving tier — see [`BENCHMARKING.md`](./BENCHMARKING.md#context-length-tiers---max-seq-len)).
   - **Opt-in non-lossless policy + near-lossless `hi2-8b` exception (canonical statement in [`CONTRIBUTING.md`](./CONTRIBUTING.md#non-lossless--quantized-path-policy)):** Non-lossless or approximate features (`--approx-prefill`, `< 60 dB` quantized KV tiers, cold-expert precision downgrade) MUST default OFF. Near-lossless `hi2-8b` (`lb12`, `>= 60 dB` SQNR / `63.37 dB` MLA, `KL <= 1e-4`, exact FP16 `k_pe`, `256K` needle-gated) is eligible on KFD/RDNA. This does not restrict canonical `sdot4` `W?A8` (`FWHT-128` dynamic INT8 activations) on quantized checkpoints (`HI2 v7`, `FITQ 2.0`, `plain8`), `INT8-P` prefill inside already opted-in quantized KV tiers, or exact rejection-sampled speculative decoding.
2. **Primary Quantization Targets:**
   - Target **`HI2 v7`** and **`FITQ 2.0`** first across all supported models and backends while preserving backward compatibility with legacy formats (`HI2 v4.1`/`v5`/`v6`, `MXFP4`/`MXFP8`, `BF16`/`FP16`).
3. **Strict Platform Boundaries (Zero ROCm / Zero Vulkan on Linux AMD):**
   - **Linux AMD:** Strictly `/dev/kfd` + AQL + SDMA + offline `.hsaco` — zero ROCm runtime libs and zero Vulkan. Native `ldd ./zig-out/bin/hix2-smoke` must link only `linux-vdso.so.1`, `libc.so.6`, and `/lib64/ld-linux-x86-64.so.2`; static `x86_64-linux-musl` builds must report `statically linked`; runtime `/proc/self/maps` must report `zero_rocm_maps=true`. `--backend hip` (`HipThin`) is kept strictly for profiler (`rocprofv3`/`rocprof`), debugger (`rocgdb`), and cross-backend-oracle-parity use and is disabled in static `musl`/distroless builds.
   - **Windows:** Native `vulkan-1.dll` + SPIR-V 1.6 emitted by `hix2-kir`.
   - **macOS:** Native Metal 4 / SIMD32.
   - **CPU:** Native SIMD (`AVX-512` / `AVX2` / `NEON`).
4. **RDNA Wave32 & Zero-Scratch ISA Rules (`kernels/check_isa.py`):**
   - Every offline `.hsaco` kernel across `gfx1011`, `gfx1030`, and `gfx1100` must pass `wave=32`, `spill=0v/0s`, `scratch=0B`, `0` `.rela.dyn` relocations, and `flat_*=0` in audited prefill attention, L3 combine, L3 multi-query decode, P2P collective, and ViT cell-packing kernels.
   - Keep `hix2_decode_megakernel` at `vgpr <= 128` (`>= 2` waves/SIMD) and watch `kd`/occupancy cliffs across all three arches.
   - Use **`hix2_kir::kir_lds_barrier()`** (`buffer_gl0_inv == 0`) on verified pure-LDS barriers; strictly keep global-memory ordering barriers intact.
5. **Cross-Model & Cross-Config Propagation:**
   - Whenever an optimization wins on one model or architecture, audit and propagate it (or a stronger generalization) across all supported model families (`Qwen4`, `DeepSeek-V4.1`, `Mistral-5`, `Muse-Glimmer-1.5`, `Inkling-2`, `LFM3`) and configs (`TP=1/2/4`, resident/offload, KV tiers, `gfx1011`/`gfx1030`/`gfx1100`, Metal 4).
6. **Honest Telemetry, Zero Leakage & Release Hygiene:**
   - Follow [`BENCHMARKING.md`](./BENCHMARKING.md) for every serving benchmark: cold `64K–262K+` prefill with needle checks, sustained `c=1` (`512`-tok + `16K`/`64K`) decode, `c=4` + mixed ITL guards, `env -u HIX2_MTP_PROF`, loopback `127.0.0.1`, **`--no-expert-profile-save`** on all eval runs, strictly disjoint calibration data (`5GRAM_OVERLAP == 0`), `kfd_evicted_ms_delta == 0 ms`, and `zero_rocm_maps == true`.
   - Never claim `DMESG_CLEAN` without actually running `dmesg` (unprivileged accounts cannot read kernel ring buffers; rely on `evicted_ms` + `ebpf_monitor`).
   - Follow [`RELEASE.md`](./RELEASE.md) for GitHub Releases (plain-English summary, highlights table, `<= 78`-column Unicode box-drawing ```` ```text ```` schematics instead of Mermaid, verified human `## Contributors` attribution; never rewrite published tags or assets).
7. **`hix2-kir` First & Clean CLI Surface:**
   - All new non-megakernel GPU ops **MUST** use `hix2-kir` (`kTargetArch`, `hix2_kir_*.h`, `hix2_metal_*.h`, `KernelBundle`). Ban new raw `#ifdef HIX2_RDNA*` guards or raw `dot2`/`sdot4`/`ds_bpermute` calls outside `hix2_kir_*.h` and Category D bespoke kernels (see [`docs/specs/kir.md`](./docs/specs/kir.md), [`docs/guides/kir-portability.md`](./docs/guides/kir-portability.md), and [`docs/architecture/kir-migration-audit.md`](./docs/architecture/kir-migration-audit.md)).
   - Boy-scout rule: when editing Category B/C files, migrate touched helpers onto `hix2-kir` with zero perf/occupancy regression. Keep Category D persistent megakernels and Lean-verified sync headers bespoke unless formally proven VGPR/occupancy-neutral.
   - **Clean CLI surface:** Prefer tri-state CLI flags (e.g., `--p2p-cached <auto|on|off>`, documented in [`docs/MANUAL.md`](./docs/MANUAL.md), [`docs/ENV_VARS.md`](./docs/ENV_VARS.md), and `--help`) over proliferating redundant `HIX2_*` env vars. Remove slow fallbacks once the fast path is qualified.

## Target Architecture Profiles

| Profile | VRAM / Memory | Notes |
|---|---|---|
| **RDNA1 (`gfx1011`)** | `8 GiB` HBM2 | Experimental / offload + Optane/NVMe; `l3_infinity_cache_mb == 0` |
| **RDNA2 (`gfx1030`)** | `32 GiB` GDDR6 | Primary testbed at a fixed **`175 W`** power envelope — never raise or alter GPU power caps |
| **RDNA3 (`gfx1100`)** | `24 GiB` GDDR6 | Wave32 + WMMA target |
| **Apple Silicon (Metal 4)** | Unified memory | Native Metal 4 / SIMD32 / NAX |
| **Windows (Vulkan 1.3)** | Discrete / iGPU | Native `vulkan-1.dll` + SPIR-V 1.6 via `hix2-kir` |

**One GPU owner per testbed at a time:** Check idle GPUs before launching and never overlap GPU runs or heavy CPU builds (`zig`/`hipcc`/`cmake`) during timed benchmark windows. On mixed-GPU hosts, filter explicitly by device index or arch so runs never touch unrelated workloads.

## Worktree, Build Cache & Incremental `.hsaco` Workflow

- **Worktrees only:** Never edit a canonical checkout directly. Always branch in a fresh git worktree off `origin/main` and inspect upstream via `git show origin/main:<path>`.
- **Preserve `.zig-cache`:** Keep one persistent build directory per active wave (sync with `rsync --exclude='.git/' --exclude='.zig-cache/' --exclude='zig-out/'`). Do not wipe `.zig-cache` between incremental builds.
- **Fast Zig-only rebuilds + `.hsaco` overlay hot-swaps:** Keep a baseline `.hsaco` directory (tagged with its HIP commit SHA) and pass `--hsaco-dir <dir>` (`HIX2_HSACO_DIR`). For Zig-only edits running on KFD, build with **`-Dbuild-hip=true -Dgpu-arch=<arch> -Dmodule=blit_copy`** (without `-Donly-models`, which panics with `-Dmodule=blit_copy`; plain `-Dbuild-hip=false` embeds `empty_blit.hsaco` and crashes `KfdAql` on first `copyH2D`). For single-kernel `.hip` edits, compile only that `.hsaco` into an overlay dir copied from baseline.

## Verification Checklist

```bash
# 1. KIR ratchets, 3-arch ISA audit, native release build, unit tests, and linkage check
zig run tools/kir/main.zig -- emit --check
zig build verify-graph
zig run tools/kir/main.zig -- lint-sched --path <changed-hip-file-or-dir>
zig build isa-audit -Dgpu-arch=gfx1011,gfx1030,gfx1100
zig build -Doptimize=ReleaseFast
zig build test --summary all
ldd ./zig-out/bin/hix2-smoke

# 2. Core CLI & parity/ABBA checks (substitute your idle V620/target GPU IDs)
./zig-out/bin/hix2 --help
./zig-out/bin/hix2 test smoke --gpus <N>
./zig-out/bin/hix2 test ebpf --gpus <N>
./zig-out/bin/hix2 test decode contract --gpus <N>
./zig-out/bin/hix2 test prefill --gpus <N>
./zig-out/bin/hix2 test server --gpus <N>
./zig-out/bin/hix2 test p2p --gpus <i,j>
./zig-out/bin/hix2 test tp --gpus <i,j>
./zig-out/bin/hix2 bench sched --gpus <i,j>
python3 tools/pr_receipt.py --mode check --gpu <N> --prefill-len 65536,131072

# 3. Static musl + distroless container verification
zig build ebpf
zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl -Dcpu=x86_64_v3
file ./zig-out/bin/hix2
docker build --target prebuilt -t hix2:distroless .
docker run --rm hix2:distroless --help
```

Restore native glibc binaries (`zig build -Doptimize=ReleaseFast`) if continuing native dev runs after a `musl` build.

## Silicon-First Delivery & Open Collaboration

- **Roadmap & claiming work:** Check the Collaborator Roadmap Index ([`BlivionIaG/hix2#813`](https://github.com/BlivionIaG/hix2/issues/813)) and comment on an issue before starting so collaborators avoid colliding on the same files.
- **Wave PRs + Draft PR before GPU work:** Consolidate related features into one Wave PR with **one self-contained, revertible commit per feature**. Push and open a **Draft PR** (`gh pr create --draft`) before starting GPU qualification so everyone has visibility into touched files.
- **Silicon-first 3-stage funnel** (details in [`BENCHMARKING.md` §3](./BENCHMARKING.md#3-silicon-first-funnel-stage-a-screening-vs-stage-b-qualification)):
  1. **Gate 0 — Offline 3-arch ISA & reloc audit (~10–30 s):** `gfx1011`/`gfx1030`/`gfx1100` (`wave=32`, `0v/0s` spills, `0B` scratch, `flat_*=0`, `0` `.rela.dyn`, VGPR/occupancy cliff check).
  2. **Gate 1+2 — `<10 s` standalone microbench + oracle gate (~2–3 min total):** Validate against FP64/FP32 CPU oracle (`diffs=0` or proven tolerance) and hot-swap `--hsaco-dir` before reloading full models. Drop and honestly document non-wins so nobody repeats them.
  3. **Gate 3 — One abort-fast Stage B receipt:** `math512` → `64K` needle first (abort immediately on regression or miss), then full `64K–262K+` + decode + `c=4`/mixed + 60s `[PROF-KERNELS]` tail (plus `[MTP-PROF]` when MTP is active; `N/A` for `--speculator none`), with `--no-expert-profile-save` (and no explicit `--expert-profile-save`), `kfd_evicted_ms_delta == 0`, and `zero_rocm_maps == true`.
- **Preserve attribution:** Always keep `Author:` and `Co-authored-by:` trailers intact on squash merges.
- **PR style (no fluff, facts only):** Follow [`.github/pull_request_template.md`](./.github/pull_request_template.md) — 2–3 sentence summary, optional `<= 78`-col ```` ```text ```` box-drawing schematic, 1 short bullet per change with file paths, factual verification only (mark skipped/unrun checks explicitly, raw logs in `<details>`).
- **Mandatory code deduplication (no copy-paste drift):** Never copy-paste kernels, headers, codecs, loaders, or host scheduling/speculator logic across models, arches, or `hix2`↔`hi2`. Share GPU primitives via `hix2-kir` (`kernels/hip/common/hix2_kir_*.h`, `hix2_rdna.h`, `tools/kir/`) and Zig modules (`src/spec/`, `src/mem/`, `src/quant/`, `src/sched/`). Migrate touched legacy duplicates instead of cloning.
- **Anti-drift discipline (single source of truth):** Keep one canonical doc home per policy and cross-link instead of copying prose walls. Sync in the same PR: CLI/env → `docs/MANUAL.md` + `docs/ENV_VARS.md` + `--help`; ABI/KIR → `kir emit --check` + `kir verify-graph`; merged PRs → update/close linked issues.

## 5-Gate Merge Protocol

Before merging any parent PR, retarget all child PRs based on it onto `main` and confirm `0` remain targeting the parent branch. Merge **only** when all 5 gates pass:

1. `isDraft=false` with the required qualification receipt (or an explicit docs-only note when no code/kernel files change).
2. `MERGEABLE` / `CLEAN` merge state against `main`.
3. All CI checks `SUCCESS`, `SKIPPED`, or `NEUTRAL`.
4. Exact-tip automated review (`@codex review` / CodeRabbit) clean with zero P0/P1/P2 findings.
5. `0` unresolved GraphQL review threads.

After merging, delete the remote branch and prune temporary worktrees.
