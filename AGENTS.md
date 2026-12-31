# Agent & Developer Operational Guide (`hix2`)

Operational rules for agents and contributors modifying, building, and qualifying `hix2` on target `gfx1030` hardware.

## Non-Negotiable Invariants

1. **Never Trade Quality for Speed:**
   - Keep FP32 accumulation (`v_dot2_f32_f16`, `v_dot4_i32_i8`/`sdot4`, RMSNorm, AttnRes, MessageGate, softmax/log-scaling, Sconv, DSpark, softcap `30.0`).
   - Preserve deterministic fixed-order FP32 TP reduction: left-to-right rank order (`rank 0 -> 1 -> ... -> W-1`) for flat collectives, and deterministic ascending island-tree order (`rank 0..G-1` per island in FP32, then island `0..N-1` in FP32, `rank_diff_bytes == 0`) for multi-island hierarchical collectives (`HIX2_P2P_HIER=auto`: FP16 cross-island wire with FP32 accumulation and a per-vector overflow ballot mask (scaled FP16 values) `mode=3` by default; strict FP32 wire `mode=2` via `HIX2_P2P_HIER_PREFILL_MODE=raw`).
   - Preserve exact `HI2 v4.1` `col_off` / `act_offset` 128-tile alignment and codebooks, lossless DSpark rejection sampling, and the `>= 100K` (`131,072` `128K`) minimum context contract.
   - **Non-lossless features must be opt-in only (near-lossless `hi2-8b` `lb12` eligible & preserving `sdot4` `W?A8` philosophy):** Any non-lossless or approximate serving feature **MUST default to OFF** (opt-in only): `--approx-prefill` / layer-skipping, `< 60 dB` quantized KV tiers (`--kv-cache int8|fp8-e4m3|fp8-e5m2|hi2-6b|hi2-5b|hi2-4b|hi4-kv`), lossy cold-expert precision downgrade (`PrecisionDowngradePolicy`), or any approximation that alters default full-depth numerics. **Near-lossless `hi2-8b` (`lb12`) exception (Option B):** `hi2-8b` (`lb12`, `>= 60 dB` SQNR / `63.37 dB` MLA, `KL <= 1e-4`, exact FP16 `k_pe` + `S4+W32`, gated by `256K` needles) is acceptable as an eligible default KV tier on HIP/RDNA (especially VRAM-constrained / MoE-offload presets like `DSv4.1` `TP=4`), while `--kv-cache fp16` remains default on Metal 4 / Windows Vulkan (until `rkv` kernels are ported) and for strict depth-0 parity verification. **This does NOT override our `sdot4` `W?A8` philosophy:** (a) for quantized checkpoints (`HI2 v7`, `FITQ 2.0`, `plain8` `W8A8` + `W2.5–4.25A8`), dynamic per-token symmetric INT8 activations (`A8`, `FWHT-128`) via `v_dot4_i32_i8` (`sdot4`) is the canonical default execution path, not an extra lossy opt-in; (b) inside already opted-in quantized KV tiers (`--kv-cache int8` / `hi2-8b`), `sdot4` `INT8-P` prefill attention (`~42–48 dB`, gated by SQNR + `262K` needles) is default and is **never** used on lossless `--kv-cache fp16`; and (c) target-verified speculative decoding (`DSpark`, `DSpine2`, `DFlash2`) with exact rejection sampling is lossless and not covered by the opt-in restriction.
2. **Zero ROCm in Production Runtime:**
   - Native `./zig-out/bin/hix2-smoke` (`ldd`) must link **only** `linux-vdso.so.1`, `libc.so.6`, and `/lib64/ld-linux-x86-64.so.2`.
   - Static `x86_64-linux-musl` builds (`./zig-out/bin/hix2`) must report `statically linked`, and runtime `/proc/self/maps` must report `zero_rocm_maps=true`.
   - **Policy on `--backend hip` (`HipThin`):** Kept **strictly for profiler (`rocprofv3`/`rocprof`) and debugger (`rocgdb`) compatibility** until a native `hix2` profiler/debugger exists; it is not a production target and is disabled in static `musl` / distroless builds.
3. **RDNA2 (`gfx1030`) ISA Rules (`kernels/check_isa.py`):**
   - Every offline `.hsaco` kernel must pass `wave=32` and `scratch=0B`.
   - Zero `flat_load_` in prefill attention, L3 combine, L3 multi-query decode, P2P kernels, and ViT cell-packing kernels (`hix2_vit_rgb_to_cells`, `hix2_vit_nv12_to_cells`).
   - Keep `hix2_decode_megakernel` at `vgpr <= 128` (`>= 2` waves/SIMD).
4. **Honest Telemetry, Proper Benchmarks & Eviction Gate:**
   - **Follow [`BENCHMARKING.md`](./BENCHMARKING.md) for all serving & performance benchmarks:** never use toy `512`–`4K`-only prefill or short bursts as headline results; require **`64K–128K` cold prefill** (unique nonce + needle check), sustained **`512`-tok + long-context (`16K`/`64K`) `c=1` decode**, and **`c=4` + mixed prefill/decode ITL guards** under `env -u HIX2_MTP_PROF`, loopback `127.0.0.1`, and `>= 2` repeats (`ABBA` for perf PRs).
   - **Follow [`RELEASE.md`](./RELEASE.md) for all GitHub releases:** keep release notes scannable with a summary, highlights table, optional `<= 78`-column Unicode box-drawing ```` ```text ```` schematic (never ```` ```mermaid ```` — GitHub Releases render Mermaid as raw code), collapsible Quick Start / PR list, and verified human `## Contributors` attribution (never rewrite published tags or assets).
   - Every GPU verification run must pass `kfd_evicted_ms_delta=0 ms`.
   - Never claim `DMESG_CLEAN` without actually running `dmesg` (unprivileged accounts cannot read kernel ring buffers; rely on `evicted_ms` + `ebpf_monitor`).
5. **`hix2-kir` First, No-Regression Migration & Dedup Policy:**
   - All new non-megakernel GPU ops **MUST** use `hix2-kir` (`kTargetArch`, `hix2_kir_*.h`, `hix2_metal_*.h`, `KernelBundle`, and declarative ABI/IR emitters as they land). See [`docs/specs/kir.md`](./docs/specs/kir.md) and [`docs/guides/kir-portability.md`](./docs/guides/kir-portability.md).
   - **No new raw arch guards or intrinsics:** Ban new raw `#ifdef HIX2_RDNA*` or raw `dot2` / `sdot4` / `ds_bpermute` calls outside `hix2_kir_*.h` and Category D bespoke kernels (review-enforced today; automated source-level ceiling checks land with Pillar 3's `kir lint-sched --check-source-ceilings`, in flight in `#361`, not yet covered by current `lintSourceText` or `.hsaco`-based `check-isa`).
   - **Boy-scout rule (Categories B & C):** When editing any **Category B (hybrid)** or **Category C (unmigrated)** file listed in [`docs/architecture/kir-migration-audit.md`](./docs/architecture/kir-migration-audit.md), migrate the touched helpers onto `hix2-kir` with **zero perf/occupancy regression** (`wave=32`, `0v/0s` spills, `0B` scratch, `0` `flat_*`, no `kd`/occupancy cliff).
   - **Category D protection:** Keep persistent megakernels and Lean-verified sync headers (`qwen4_megakernel.hip`, `dsv41_megakernel.hip`, `hix2_dsv41_mega_phases.h`, `inkling2_megakernel.hip`, `qwen4_mtp_megakernel.hip`, `qwen4_verify_*.hip`, `hix2_mega_sync.h`, `hix2_p2p_common.h`, probes/blit/doorbell) bespoke unless formally proven VGPR/occupancy-neutral.

## Test Server & Sync Workflow (`par1-cs25`)

- **Build & GPU host:** `par1-cs25` (`192.168.1.84`), SSH key `~/.ssh/id_ed25519_ansible`. **Never connect to `192.168.1.176`** (different host, not ours).
- **GPU selection on `par1-cs25`:** Always check idle GPUs first and **never run on HIP 0 or HIP 5** (W7800s on that machine). Use V620s via `--gpus <N>` (e.g. `2`, `3`, `4`) or `--gpus <csv>` for TP (e.g. `4,5` or `4,5,6,7`).
- **Local-first workflow:** Edit locally in this repo, then sync and run remotely with Zig `0.17.1` (`/home/chenco_adm/Apps/zig/0.17.1/zig`):

```bash
rsync -avz --delete \
  --exclude='.git/' --exclude='zig-out/' --exclude='.zig-cache/' \
  -e "ssh -i ~/.ssh/id_ed25519_ansible" \
  ./ chenco_adm@par1-cs25:/home/chenco_adm/hix2/
```

## Verification Checklist

```bash
# 1. KIR ratchets, multi-arch ISA audit, native release build, unit tests, and linkage check
zig run tools/kir/main.zig -- emit --check
zig build verify-graph                          # or: zig run tools/kir/main.zig -- verify-graph --root .
zig run tools/kir/main.zig -- lint-sched --path <changed-hip-file-or-dir>  # full-tree audit: --root . --warn-only (2 pre-existing ds_swizzle hits: hix2_common.h:80, hix2_quant_compute.h:113 until Waves 1-2)
zig build isa-audit -Dgpu-arch=gfx1011,gfx1030,gfx1100
zig build -Doptimize=ReleaseFast
zig build test --summary all
ldd ./zig-out/bin/hix2-smoke

# 2. Core CLI & single/multi-GPU parity + ABBA gates (never HIP 0/5 on par1-cs25)
./zig-out/bin/hix2 --help
./zig-out/bin/hix2 test smoke --gpus 4
./zig-out/bin/hix2 test ebpf --gpus 4
./zig-out/bin/hix2 test decode contract --gpus 2
./zig-out/bin/hix2 test prefill --gpus 2
./zig-out/bin/hix2 test vision --gpus 2
./zig-out/bin/hix2 bench sched --gpus 2
./zig-out/bin/hix2 test server --gpus 2
./zig-out/bin/hix2 test server --gpus 2 --max-active-seqs 12 --prefill-chunk 512
./zig-out/bin/hix2 test spec --gpus 4
./zig-out/bin/hix2 test p2p --gpus 4,5
./zig-out/bin/hix2 test p2p --gpus 4,5,6,7
./zig-out/bin/hix2 test tp --gpus 4,5
./zig-out/bin/hix2 test tp --gpus 4,5,6,7
./zig-out/bin/hix2 bench sched --gpus 4,5
./zig-out/bin/hix2 bench sched --gpus 4,5,6,7
./zig-out/bin/hix2 test server --gpus 4,5
python3 tools/pr_receipt.py --mode check --gpu 3 --prefill-len 32768,131072

# 3. Static musl + distroless container verification
zig build ebpf
zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl
file ./zig-out/bin/hix2
docker build --target prebuilt -t hix2:distroless .
docker run --rm hix2:distroless --help
VID_GID=$(getent group video | cut -d: -f3); REN_GID=$(getent group render | cut -d: -f3)
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add "$VID_GID" --group-add "$REN_GID" --ulimit memlock=-1:-1 hix2:distroless test spec --gpus 4
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add "$VID_GID" --group-add "$REN_GID" --ulimit memlock=-1:-1 hix2:distroless test vision --gpus 2
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add "$VID_GID" --group-add "$REN_GID" --ulimit memlock=-1:-1 hix2:distroless test tp --gpus 4,5
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add "$VID_GID" --group-add "$REN_GID" --ulimit memlock=-1:-1 --security-opt seccomp=unconfined hix2:distroless test server --gpus 4,5
```

Restore native glibc binaries in `zig-out/` (`zig build -Doptimize=ReleaseFast`) if continuing native dev runs after a `musl` build.

## Multi-Host Fleet & Hardware Envelope

- **`par1-cs25` (`192.168.1.84`):** `8× Radeon PRO V620 (gfx1030)` running at a fixed **`175 W`** power cap by policy. **Never raise or modify GPU power caps** — optimize strictly within `175 W`. `hix2 --gpus` enumerates `/dev/kfd` indices `0..7` (the `8× V620`s); HIP/vLLM tools must **never** touch HIP `0/5` (W7800s). **Never connect to `192.168.1.176`.**
- **`rdna1` (SSH alias `rdna1`, `gputest-xl`):** `3× Radeon PRO V520 (gfx1011)` (`8 GiB` HBM2/GPU, host RAM + Optane SSD offload).
- **`M5U` (`100.122.95.94`):** Apple Silicon Metal 4 NAX (`AGXMetalG17X`).
- **One GPU owner per host at a time:** Never overlap GPU runs or heavy remote `hipcc`/`zig` builds during timed benchmark windows.

## Persistent Build Cache & Worktree Discipline

- **Worktrees only:** Never edit the canonical `hix2/` checkout directly. Always create fresh worktrees off `origin/main` and inspect upstream files via `git show origin/main:<path>`.
- **Preserve remote `.zig-cache`:** Keep one persistent remote build directory per active wave (e.g., `~/hix2_build_<wave>`) and sync with `rsync --exclude='.zig-cache/' --exclude='zig-out/'` — do not wipe `.zig-cache` between incremental builds.
- **Keep a baseline `.hsaco` directory:** Save baseline code objects (e.g., `~/hix2_hsaco_base/`) so candidate `.hsaco` builds can be A/B hot-swapped via `--hsaco-dir` (`HIX2_HSACO_DIR`) without Zig rebuilds or full-model weight reloads.

## Fast, Clean Multi-Feature Delivery Workflow

- **Wave PRs + revertible commits:** Bundle related multi-feature optimizations into **one consolidated Wave PR** with **one clean, self-contained, revertible commit per feature**. Push as a **Draft PR** (`gh pr create --draft`) before starting GPU work so collaborators and concurrent agents can see touched files.
- **3-stage gate funnel** (full criteria in [`BENCHMARKING.md` §3](./BENCHMARKING.md#3-fast-iteration-screening-vs-final-qualification-gate)):
  1. **Gate 0 — Batched ISA & reloc audit (~10–30 s):** Single batched ROCm `7.14` (`/opt/rocm/core-7.14/`) `hipcc` + `kernels/check_isa.py` + `readelf -r` pass across all modified `.hip` modules (`wave=32`, `scratch=0B`, `0v/0s` spills, VGPR caps, `0` `.rela.dyn` relocations).
  2. **Gate 1 + Gate 2 — Hot-swap `--hsaco-dir` parity & kernel microbenches (~2–3 min):** Run targeted parity tests and kernel microbenches (`test deepseek41`, `test p2p`, `bench *-kernels`, optional 1-chunk `KTRACE` A/B) without full-model reloads; immediately `git revert` or fix any flat/regressive commit.
  3. **Gate 3 — ONE consolidated `BENCHMARKING.md` qualification:** Run the full `64K–262K+` prefill + needle suite, sustained decode (`--speculator auto` and `--speculator none` where applicable), `c=4`/mixed ITL guards, `ABBA` repeats, `kfd_evicted_ms_delta == 0`, and `zero_rocm_maps == true` once on the pruned Wave PR. Post both the Stage A per-feature screening table and the Stage B `262K` receipt.
- **Clean-surface rules:** Eliminate slow fallbacks directly (graphs/megakernels default-on once qualified) instead of proliferating redundant `HIX2_*` env vars. Never change strict FP32 `.auto` reduction modes without explicit user approval and `262K` needle/KLD verification.

## PR Merge & Stack Hygiene (5-Gate Merge Protocol)

Before merging any parent PR, retarget all child PRs based on it onto `main` and verify `0` remain targeting the parent branch. Merge **only** when all 5 gates pass:

1. `isDraft=false` with the required qualification receipt (or an explicit docs-only note when no code/kernel files change).
2. `MERGEABLE` / `CLEAN` merge state against `main`.
3. All CI checks `SUCCESS`, `SKIPPED`, or `NEUTRAL`.
4. Exact-tip automated review (`@codex review` / CodeRabbit) clean with zero P0/P1/P2 findings.
5. `0` unresolved GraphQL review threads.

After passing all 5 gates, squash-merge, delete the remote branch, and prune temporary worktrees.
