# `hix2` Architecture Guide

`hix2` is a zero-ROCm inference engine written in Zig `0.17.1` for AMD **RDNA1 (`gfx1011`, experimental)**, **RDNA2 (`gfx1030`–`gfx1036`)**, **RDNA3 (`gfx1100`–`gfx1103`)**, **Apple Silicon Metal 4 / NAX (`hix2-kir-metal`)**, and **CPU SIMD (`AVX-512` / `AVX2` / ARM64 `NEON`)**.

On Linux it removes Python, PyTorch, HIP-CLR, `rocBLAS`, `RCCL`, and Triton from the serving path. A single static binary talks directly to `/dev/kfd` and `/dev/dri`, runs tensor parallelism (`TP=1, 2, 4, 8`) inside one OS process, and serves OpenAI, Anthropic, Stencil Spotlight (`/v1/spotlight`), and System One Decision (`/v1/decisions`, `/v1/systemone`, `/alpha/decisions`) HTTP/SSE APIs.

---

## 1. System Overview

The one-page component map (adapters, watchdog, weight loader, caches, speculator, media path) is embedded in the [project README](../README.md#architecture) and available full size as [docs/assets/hix2-architecture-light.svg](assets/hix2-architecture-light.svg) (and [dark](assets/hix2-architecture-dark.svg)).

```mermaid
flowchart LR
    Client["OpenAI / Anthropic / Spotlight / d1 Client"] -->|"HTTP or SSE"| Server["io_uring HTTP Server"]
    Watch["eBPF Watchdog & Prof"] -.->|"KFD Reclaim / USDT"| Sched["Batch Scheduler & Caches"]
    Server -->|"Requests & Media"| Sched
    Sched -->|"Media Jobs"| Media["VCN / VideoToolbox & ViT / Audio"]
    Media -->|"Queue 1 Embeddings"| Engine["DeviceHAL (KFD AQL / Metal / CPU)"]
    Sched -->|"Batched Steps"| Engine
    Engine -->|"Logits"| Sample["GPU Sampling"]
    Sample -->|"Token Deltas"| Server
    Server -->|"SSE Stream"| Client
```

- **HTTP and SSE Ingress ([`src/server/io_uring_http.zig`](../src/server/io_uring_http.zig)):** Runs a Linux `io_uring` loop handling up to 32 concurrent connections (`64 KiB` max headers, `64 MiB` max request body; `32 MiB` Spotlight limit). Protocol handlers in [`src/server/openai_anthropic.zig`](../src/server/openai_anthropic.zig), [`src/server/spotlight.zig`](../src/server/spotlight.zig), and [`src/server/systemone_api.zig`](../src/server/systemone_api.zig) expose `/health`, `/metrics`, `/debug/profile`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/v1/messages`, `/v1/spotlight`, and `/v1/decisions` (with `/decisions/v1/systemone`, `/v1/systemone`, and `/alpha/decisions` aliases plus CORS headers). Tool calling and reasoning round-trips across all 6 chat families use [`src/server/tool_calls.zig`](../src/server/tool_calls.zig), [`src/server/reasoning.zig`](../src/server/reasoning.zig), and unified JSON recovery ([`src/server/tool_json_recovery.zig`](../src/server/tool_json_recovery.zig)).
- **Scheduler and Prefix Cache:** Continuous batching slots track 16-token KV prefix blocks in `RadixTree`, and run GPU-side sampling (`hix2_sample_logits_f32`, `hix2_batched_softcap_argmax`).
- **Observability & Optional eBPF Watchdog ([`ebpf/kfd_watch.bpf.c`](../ebpf/kfd_watch.bpf.c), [`src/sched/ebpf_monitor.zig`](../src/sched/ebpf_monitor.zig), [`src/sched/prof.zig`](../src/sched/prof.zig)):** Opt-in `--profile <step|phase|full>` uses unprivileged KFD `AMDKFD_IOC_GET_CLOCK_COUNTERS`, `AMDKFD_IOC_SMI_EVENTS`, hardware `AmdSignal` timestamps, and single-byte `0x90` `nop` USDT markers (`0.00%` overhead when off). The non-BTF eBPF object (`zig build ebpf`) carries 13 tracepoints/kprobes covering `vmscan`, `compaction`, `amdgpu_bo_*`, `io_uring_*`, `evict_process_queues_cpsch`, and `ttm_bo_evict`.

---

## 2. Hardware Abstraction and Execution Backends

### 2.1 `DeviceHAL` Backends

[`DeviceHAL`](../src/hal/hal.zig) abstracts device discovery, VRAM/GTT/unified memory allocation, DMA-BUF import, peer BAR mapping, HSACO/metallib loading, queue management, kernel/barrier/copy submission, signals, topology queries, and graph capture/replay:

| Backend | Source | Target | Purpose |
| --- | --- | --- | --- |
| **KFD AQL** (`--backend kfd`) | [`src/hal/kfd_aql.zig`](../src/hal/kfd_aql.zig) | Linux `/dev/kfd` + `/dev/dri` | Primary zero-ROCm AMD GPU runtime (`RDNA1/2/3`) |
| **Metal 4 / NAX** (`--backend metal`) | [`src/hal/metal_hal.zig`](../src/hal/metal_hal.zig), [`src/hal/metal_bridge.m`](../src/hal/metal_bridge.m) | macOS Apple Silicon (`M4 Pro`, `M5 Ultra`) | Unified-memory SIMD32 & NAX runtime (`hix2-kir-metal`) |
| **HIP Thin** (`--backend hip`) | [`src/hal/hip_thin.zig`](../src/hal/hip_thin.zig) | `dlopen("libamdhip64.so")` | Native glibc parity & `rocprofv3` / `rocgdb` profiling |
| **CPU SIMD** (`--backend cpu`) | [`src/hal/cpu_hal.zig`](../src/hal/cpu_hal.zig) | Host `x86_64` / `aarch64` | GPU-free `serve` (`ctxprune-small`, `LFM3`, `d1`), `test`, and `bench` |

`KfdAql` maps 64-byte AQL packet rings (`QUEUE_PACKETS = 65536`) and kernarg rings (`64 MiB`), rings 64-bit PCIe doorbells, and loads offline `.hsaco` ELF64 code objects via [`src/hal/elf_hsaco.zig`](../src/hal/elf_hsaco.zig) (or embedded bundles via [`src/hal/hsaco_bundle.zig`](../src/hal/hsaco_bundle.zig)). By default, H2D/D2D copies use compute blit kernels ([`kernels/hip/common/blit_copy.hip`](../kernels/hip/common/blit_copy.hip)); usermode KFD SDMA queues ([`src/hal/sdma.zig`](../src/hal/sdma.zig)) are opt-in via `--sdma` / `HIX2_SDMA=1` (with `<4 MiB` copies routed to compute blit on RDNA1 `gfx101x`).

### 2.2 `hix2-kir`, Offline Kernels, Toolchain & Formal Verification

[`build.zig`](../build.zig) compiles HIP modules under [`kernels/hip/`](../kernels/hip/) offline through `clang --cuda-device-only` → `llvm-mc` → `ld.lld` into Wave32 `.hsaco` objects (and Metal modules under [`kernels/metal/`](../kernels/metal/) into `.metallib`).

- **Toolchain parity (`-Drocm-path` / `-Dllvm-bin`):** CI uses `ghcr.io/blivioniag/hix2-ci:rocm10.2.0-zig0.17.1` (ROCm `10.2.0` / LLVM 24); ROCm `7.14` (LLVM 23) is also supported. `build.zig` auto-prefers ROCm `10.2.x`, then `7.14.x`, then `/opt/rocm`.
- **Target selection (`-Dgpu-arch`):** Accepts `auto`, `both` (`gfx1030,gfx1100`), or comma-separated `gfx1011..gfx1012`, `gfx1030..gfx1036`, `gfx1100..gfx1103`. Per-arch objects install under `zig-out/hsaco/<arch>/`.
- **Write-once portability & `hix2-kir` ([`tools/kir/`](../tools/kir/), [docs/specs/kir.md](specs/kir.md), [docs/guides/kir-portability.md](guides/kir-portability.md)):**
  - Single target database [`tools/kir/targets.zig`](../tools/kir/targets.zig) emits [`kernels/hip/common/hix2_arch_spec.h`](../kernels/hip/common/hix2_arch_spec.h) and [`src/gpu/arch_spec.zig`](../src/gpu/arch_spec.zig) (`kir emit --check`).
  - Shared templates cover scheduling/LDS swizzle (`hix2_kir_sched.h`), MMA/dot primitives (`hix2_kir_mma.h`), epilogues (`hix2_kir_epilogue.h`), GEMM (`hix2_kir_gemm.h`), MALL cache hints & VGPR budgets (`hix2_kir_mall.h`), GLP/ASP (`hix2_kir_glp.h`), `KirKvO1` (`hix2_kir_kv_o1.h`), and vision (`hix2_kir_vision.h`).
  - [`kernels/hip/common/kir_portable_probe.hip`](../kernels/hip/common/kir_portable_probe.hip) validates zero-`#ifdef` compilation across `gfx1011`, `gfx1030`, and `gfx1100`.
- **Static & formal gates:**
  - `zig build isa-audit` runs [`kernels/check_isa.py`](../kernels/check_isa.py) + `kir check-isa` (`wave=32`, `scratch=0B`, `0v/0s` spills, VGPR caps, zero `flat_load_`/`flat_store_`/`v_movrel`/`s_atomic_`/`buffer_wbinvl1`).
  - `kir verify-isa` ([`tools/kir/verify_isa.zig`](../tools/kir/verify_isa.zig)) performs Tier-1 static CFG, `EXEC`, barrier, LDS, and P2P happens-before verification.
  - `zig build verify-graph` ([`tools/kir/graph_contract.zig`](../tools/kir/graph_contract.zig)) enforces strict zero-eager decode graphs.
  - Lean 4 proofs ([`formal/lean/Hix2Formal/`](../formal/lean/Hix2Formal/), `.github/workflows/lean4-verify.yml`) machine-check all 16 modules: `Wave32Model`, `GlpVerifyProof`, `P2pRingProof`, `MegaSyncProof`, `KirLdsProof`, `Qwen4Invariants`, `Cid9Proof`, `KirGgmlProof`, `DFlash2VerifyProof`, `GraphExecProof`, `VcnVisionProof`, `SpecVerifyProof`, `PpHandoffProof`, `KvRingArbiterProof`, `CodecLayoutProof`, and `Hi4V2Proof`.

### 2.3 Decode Execution: Persistent Megakernels, `AqlGraphCache` & Speculators

```mermaid
flowchart TD
    Step["Decode Step Request"] --> Check{"Single Seq and TP=1?"}
    Check -->|"Yes"| Mega["Persistent Megakernel Grid"]
    Mega --> Ring["Write StepPacket Doorbell"]
    Ring --> Poll["Poll complete_seq on Host"]
    Poll --> Out["Sampled Token"]
    Check -->|"No (Batched or TP)"| Cache{"AqlGraphCache Hit?"}
    Cache -->|"Miss"| Capture["Record AQL Packets & Patches"]
    Capture --> Replay["Patch Kernargs & Single Doorbell"]
    Cache -->|"Hit"| Replay
    Replay --> TP{"Multi-GPU TP?"}
    TP -->|"Yes (TP=2, 4, 8)"| BAR["Peer BAR Push All-Reduce"]
    TP -->|"No"| Out
    BAR --> Out
```

- **Persistent megakernels:** Single-sequence decode megakernels exist for Inkling-2-Mini ([`kernels/hip/inkling2/inkling2_megakernel.hip`](../kernels/hip/inkling2/inkling2_megakernel.hip)), Qwen4 ([`kernels/hip/qwen4/qwen4_megakernel.hip`](../kernels/hip/qwen4/qwen4_megakernel.hip), plus verify/MTP megakernels), and opt-in DeepSeek-V4.1 ([`kernels/hip/deepseek41/dsv41_megakernel.hip`](../kernels/hip/deepseek41/dsv41_megakernel.hip)).
- **Zero-eager `AqlGraphCache` ([`src/hal/aql_graph.zig`](../src/hal/aql_graph.zig)):** Captures raw 64-byte AQL packets and patches dynamic `PatchSlot`s on replay (and lowers to `MTLComputeCommandEncoder` replay on Metal).
- **Single-process Peer BAR `TP=1, 2, 4, 8` & unified `PP=N` / `TP×PP` ([`src/sched/p2p_tp.zig`](../src/sched/p2p_tp.zig), [`src/sched/pp_coord.zig`](../src/sched/pp_coord.zig), [`src/sched/pp_plan.zig`](../src/sched/pp_plan.zig), [`kernels/hip/common/p2p_allreduce.hip`](../kernels/hip/common/p2p_allreduce.hip)):** Cross-maps peer staging/flag buffers via `AMDKFD_IOC_MAP_MEMORY_TO_GPU` with push-only writes, hierarchical `4×2` PLX support for `TP=8`, coded `u4` / `ti8` modes, and init-time autotuning (`--p2p`). Unified `PpCoordinator` drives `PP=N` / `TP×PP` interleaved mixed steps on `Qwen4` (`#432`), `Mistral-5` (`#441`), and `Muse-Glimmer-1.5` (`#446`); `Inkling-2-Mini` supports `PP=N` layer-range partitioning (`#422`).
- **Unified speculative core ([`src/spec/`](../src/spec/)):** `driver.zig` (`SpeculatorDriver`, `#431`), `spec.zig`, `verify_core.zig`, `rollback_core.zig`, `depth_controller.zig`, `solospec_core.zig`, and `litetree.zig` power **MTP** (`Mistral-5`, `Qwen4`, `DeepSeek-V4.1`), **DSpark** (`Inkling-2`, `DeepSeek-V4.1`), **DFly2.1** (`Hy4.1-Flash-INT4`), **DFlash-2** (`Qwen4`, `Muse-Glimmer-1.5`), and **SoloSpec + LiteTree** (`Qwen4`, `Muse-Glimmer-1.5`, `LFM3` `conv_all` hook).
- **v0.7.0 foundation modules (not yet CLI/serve-wired on `main`):** `XGrammar-2` mask engine ([`src/server/grammar_mask.zig`](../src/server/grammar_mask.zig)), `LeanAttention` Stream-K ([`src/gpu/lean_attn_sched.zig`](../src/gpu/lean_attn_sched.zig)), `nvme_pager` direct storage ([`src/mem/nvme_pager.zig`](../src/mem/nvme_pager.zig)), shared `DiT` backbone ([`src/model/dit/`](../src/model/dit/)), `ACE-Music-V1-Flash` scaffolding ([`src/model/ace_music/`](../src/model/ace_music/)), and `hw_encode` ([`src/media/hw_encode.zig`](../src/media/hw_encode.zig)).

### 2.4 CPU SIMD Backend (`--backend cpu`)

- [`src/cpu/isa.zig`](../src/cpu/isa.zig) detects `AVX2`, `FMA`, `F16C`, `AVX-512F/BW/VL/DQ`, `AVX-512VNNI` on `x86_64`, and `NEON` on `aarch64` (`--cpu-isa auto|scalar|avx2|avx512`).
- [`src/cpu/entry_avx2.zig`](../src/cpu/entry_avx2.zig) and [`src/cpu/entry_avx512.zig`](../src/cpu/entry_avx512.zig) compile into separate objects gated by `zig build cpu-isa-audit` ([`tools/check_cpu_isa.py`](../tools/check_cpu_isa.py)) to guarantee zero ZMM leakage on AVX2 hosts.
- [`src/cpu/pool.zig`](../src/cpu/pool.zig) provides a lock-free generation-wakeup `ThreadPool` (`--cpu-threads`), and [`src/cpu/cpu_tail.zig`](../src/cpu/cpu_tail.zig) evaluates cold MoE experts on CPU when enabled.

---

## 3. Memory Management, Caches, Steering & Quantization Formats

### 3.1 Arenas, Prefix Caching, `KirKvO1` & Tiered Offload

| Component | Source | Role |
| --- | --- | --- |
| **`VramArena`** | [`src/mem/arena.zig`](../src/mem/arena.zig) | Bump allocator with `mark()` / `reset()` for weights, KV pools, and scratch |
| **`HazardTracker`** | [`src/mem/hazards.zig`](../src/mem/hazards.zig) | Tracks active VA ranges; inserts AQL barriers only on RAW/WAR/WAW hazards |
| **`RadixTree`** | [`src/mem/radix_tree.zig`](../src/mem/radix_tree.zig) | 16-token prefix cache with exact `[16]u32` matching, SLRU eviction, and steering salt isolation |
| **`KvPager` & `SparseKvRing`** | [`src/mem/kv_pager.zig`](../src/mem/kv_pager.zig), [`src/mem/sparse_kv_ring.zig`](../src/mem/sparse_kv_ring.zig) | Paged `fp16` / `int8_per32` KV and host-authoritative streaming (`qsa_kvstream` / `dsa_kvstream`) |
| **`KirKvO1`** | [`src/mem/kv_o1.zig`](../src/mem/kv_o1.zig), [`kernels/hip/common/hix2_kir_kv_o1.h`](../kernels/hip/common/hix2_kir_kv_o1.h) | Clean-room Apache-2.0 `O(1)` three-tier KV-cache (Phase 2 live runtime + snapshot store + QSA bridge in `Muse-Glimmer-1.5`) |
| **`KvOffloadStore`** | [`src/mem/kv_offload.zig`](../src/mem/kv_offload.zig) | 3-tier KV offload (VRAM ↔ pinned RAM ↔ `O_DIRECT` + `io_uring` disk) |
| **`ExpertPager` & `SsdExpertStore`** | [`src/mem/expert_pager.zig`](../src/mem/expert_pager.zig), [`src/model/inkling2/expert_pager.zig`](../src/model/inkling2/expert_pager.zig), [`src/mem/ssd_expert_store.zig`](../src/mem/ssd_expert_store.zig) | Non-inclusive MoE expert paging across VRAM, host RAM, and optional NVMe `O_DIRECT` |
| **`QsaWorkingSet`** | [`src/model/qwen4/qsa_ws.zig`](../src/model/qwen4/qsa_ws.zig), [`src/model/qwen4/qsa_working_set.zig`](../src/model/qwen4/qsa_working_set.zig) | Sparse attention working-set pool and miss planner for Qwen4 QSA blocks |

### 3.2 Quantization & Archive Formats

- **`.hix2pack` ([`src/loader/hix2pack.zig`](../src/loader/hix2pack.zig)):** 104-byte header (`HIX2PACK`, SHA-256 over TOC + payload, `4096 B` payload / `128 B` entry alignment) with single-copy MoE storage.
- **`HI2 v4.1 / v5.0 / v6.x / v7.0`:**
  - `v4.1` (`HI2BLOB1`): [`src/loader/hi2_blob.zig`](../src/loader/hi2_blob.zig) (`Inkling-2-Mini`; dead `HI2 v4` CPU GEMV/expert helpers removed in `#429`).
  - `v5.0` (`HI2BLOB2`): [`src/loader/hi2_v5.zig`](../src/loader/hi2_v5.zig) (`Qwen4`).
  - `v6.0 / v6.1 / v6.2` (`HI2BLOB3`): [`src/loader/hi2_v6.zig`](../src/loader/hi2_v6.zig), [docs/specs/hi2-v6.md](specs/hi2-v6.md) (`Qwen4`, `Mistral-5`, `DeepSeek-V4.1`).
  - `v7.0` (`HI2BLOB7`, **primary**): [`src/quant/hi2_v7.zig`](../src/quant/hi2_v7.zig), [`src/quant/hi2_v7_loader.zig`](../src/quant/hi2_v7_loader.zig), [`abi/common/hix2_hi2_v7_abi.h`](../abi/common/hix2_hi2_v7_abi.h) (`<= 12 VALU/4w` RDNA2 ceiling, input-major uniform codec, preserves vision + MTP/speculator weights; wired into `Qwen4`, `LFM3`, and `Muse-Glimmer-1.5`).
- **`FITQ 2.0` (**primary**, w/ `FITQ 1.x` compat):** [`src/loader/fitq2.zig`](../src/loader/fitq2.zig), [`src/loader/fitq.zig`](../src/loader/fitq.zig), shared [`src/loader/fitq_loader_common.zig`](../src/loader/fitq_loader_common.zig), unified [`kernels/hip/quant/hix2_kir_fitq2.h`](../kernels/hip/quant/hix2_kir_fitq2.h) (`FITQ 1.x` folded in `#440`), [`kernels/hip/quant/fitq2_quant.hip`](../kernels/hip/quant/fitq2_quant.hip), [`kernels/metal/quant/fitq2_metal.metal`](../kernels/metal/quant/fitq2_metal.metal) (`Qwen4` persistent decode megakernel `#424`, `Muse-Glimmer-1.5`, `Mistral-5`).
- **`TrellisMX` & `MXFP4/MXFP8`:** [`src/quant/mxfp.zig`](../src/quant/mxfp.zig), [`kernels/hip/deepseek41/dsv41_trellismx.hip`](../kernels/hip/deepseek41/dsv41_trellismx.hip), [`kernels/metal/deepseek41/dsv41_trellismx_metal.metal`](../kernels/metal/deepseek41/dsv41_trellismx_metal.metal) (`DeepSeek-V4.1`).
- **`EXLR8 v5`:** [`src/loader/exlr8.zig`](../src/loader/exlr8.zig), [`kernels/hip/quant/exlr8_emit.hip`](../kernels/hip/quant/exlr8_emit.hip), [`kernels/metal/quant/exlr8_metal.metal`](../kernels/metal/quant/exlr8_metal.metal) (isolated runtime kernels, loader, `qheal` overlay validation, and CPU oracle tests; no model runner wiring yet).
- **`GGUF` / `IQ4` & canonical `HI4`:** [`src/loader/gguf.zig`](../src/loader/gguf.zig), [`src/loader/iq4.zig`](../src/loader/iq4.zig), [`src/loader/hi4_dequant.zig`](../src/loader/hi4_dequant.zig) (`Qwen4`; unified canonical `HI4` `#428` with persistent LFM3 decode megakernel `#425` and read-only `.hi4_v2_meta` alias).

### 3.3 Unified GLP v1–v5 & Activation-Space Programming (ASP)

[`src/loader/glp.zig`](../src/loader/glp.zig), [`src/model/glp_runtime.zig`](../src/model/glp_runtime.zig), [`abi/common/hix2_glp_abi.h`](../abi/common/hix2_glp_abi.h), [`kernels/hip/common/glp_common.hip`](../kernels/hip/common/glp_common.hip), and [`kernels/metal/common/glp_common.metal`](../kernels/metal/common/glp_common.metal) execute GLP v1–v4 (`add`, `project`, `hc_fold_pre_engram`, ReLU clamp, oblique probes), GLP v5 (`set` / `basis` with linear gates), and the 13-opcode Activation-Space Programming VM without breaking zero-eager graphs. See [docs/KIR_GLP_V3_V4_SPEC.md](KIR_GLP_V3_V4_SPEC.md).

---

## 4. Vision and Multimodal Media Pipeline

```mermaid
flowchart LR
    Input["JPEG / Media Input"] -->|"Baseline 4:2:0 or Gray"| VCN["DRM VCN (Linux) / VideoToolbox (macOS)"]
    VCN -->|"PRIME dma-buf / IOSurface"| Import["KFD importDmabuf / Metal Zero-Copy"]
    Import -->|"NV12 Device VA"| Pack["Queue 1 Cell Packing"]
    Input -->|"PNG or Fallback"| Host["Host Decode & Staging Copy"]
    Host -->|"RGB Buffer"| Pack
    Pack -->|"Patched Cells"| ViT["Queue 1 ViT Encoder"]
    ViT -->|"Submit Barrier"| Inject["Queue 0 Prefill Embed Inject"]
```

- **Linux hardware VCN zero-copy ([`src/hal/vcn.zig`](../src/hal/vcn.zig), [`src/model/vcn_vision_pool.zig`](../src/model/vcn_vision_pool.zig)):** Submits baseline JPEG/MJPEG decode to VCN 3.0 (RDNA2) or VCN 4.0 (RDNA3), exports via `DRM_IOCTL_PRIME_HANDLE_TO_FD`, and imports into KFD VM with double-buffered cell packing (`hix2_kir_vision.h`).
- **Apple Silicon zero-copy media ([`src/hal/metal_media.zig`](../src/hal/metal_media.zig), [`src/hal/metal_media.m`](../src/hal/metal_media.m)):** Uses `VideoToolbox`, `ImageIO`, and `IOSurface` directly into Metal unified memory.
- **Host media & containers:** [`src/server/multimodal_decode.zig`](../src/server/multimodal_decode.zig) and [`src/media/`](../src/media/) decode PNG, BMP, PPM, non-4:2:0 JPEG, MP4/MOV (`mp4.zig`, `h264.zig`), and WAV/AAC-LC audio (`aac.zig`).

---

## 5. Supported Model Families

| Model Family | Key Subsystems & Formats in `hix2` | Serving & Backends |
| --- | --- | --- |
| **DeepSeek-V4.1** (`deepseek41`) | `HI2 v6.x`, `TrellisMX`, native `MXFP4`/`MXFP8`, NVMe Engrams, `mHC`, sparse MLA, `dsv41_megakernel` (opt-in), DSpark MTP, Wave32 MLA `/v1/spotlight` (`#406`) | `TP=1, 2, 4, 8` (`RDNA2/3`), Metal (`M5 Ultra`) |
| **Hy4.1-Flash-INT4** (`hy41`) | `INT4` g128 + `FP8` E4M3 (`compressed-tensors`), disk-Engram (`0 GiB` VRAM), split-K MLA/indexer, `DFly2.1` | `TP=1, 2, 4, 8` (`RDNA2`, `TP=4`/`EP=4` primary) |
| **Mistral-5-Nano** (`mistral5`) | `HI2 v6.2`, `FITQ 2.0`, `MXFP4`, Wide Residual (`S=3`), GDP/DSA + `dsa_kvstream`, `KirKvO1`, `KernelBundle` (`#445`), MTP, Pixtral + VCN, split-KV planar-sym `/v1/spotlight` (`#385`) | `TP=1, 2, 4`, `PP=N` (`RDNA2/3`) |
| **Muse-Glimmer-1.5** (`muse_glimmer`) | `HI2 v7.0` (`HI2BLOB7`), `FITQ 2.0` (`FITQ 1.x` compat), `DFlash-2`, `SoloSpec`, live `KirKvO1` Phase 2, `KernelBundle` (`#445`), split-KV planar-sym `/v1/spotlight` (`#385`) | 1 GPU (`gfx1030`, `gfx1100`), `PP=N` (`#446`) |
| **Qwen4** (`qwen4_moe`) | `HI2 v7/v6/v5`, `FITQ 2.0` (`FITQ 1.x` compat, megakernel `#424`), `GGUF IQ4`, GDN + QSA (`qsa_kvstream` / `qsa_ws`), async PLE, megakernels, MTP / `DFlash-2` / `SoloSpec` + `LiteTree`, 27L ViT, `/v1/spotlight` | `TP=1, 2, 4`, `PP=N` (`RDNA1/2/3`), Metal (`M5 Ultra`) |
| **Inkling-2-Mini** (`inkling2_loop`) | 48-visit looped core, `HI2 v4.1`, persistent megakernel, Wave32 router, L3 MQ decode, 23L ViT, DSpark, `/v1/spotlight` | `TP=1, 2, 4`, `PP=N` (`RDNA1/2/3`) |
| **LFM3-Omni / LFM3-2B** (`lfm3`) | 24L hybrid backbone, `HI2 v7.0`, canonical `HI4` (megakernel `#425`), `SoloSpec` `conv_all` hook, vision + audio + Depthformer/LiquidCodec, `/v1/spotlight` sidecar head | 1 GPU (`RDNA1/2/3`, Metal), CPU SIMD |
| **`d1-Omni-2B` / `d1-2B`** (`d1`) | Shared `LFM3` backbone + single-forward-pass System One `/v1/decisions` API (`noul`, `choice`, `score`, `text`, `number`, `date`, `box`, `boxes`) | 1 GPU (`RDNA1/2/3`, Metal), CPU SIMD |
| **`ctxprune-small`** (`modernbert`) | `ModernBertForTokenClassification` bidirectional encoder (`8,192`-tok sliding windows, `1,024` overlap) for `/v1/spotlight` | Auto CPU SIMD (Linux & macOS) |
| **Vektor-1** (`vektor1`) | 12L CPU SIMD self-test runner | `test vektor1 --backend cpu` |

---

## 6. Repository Directory Layout

```text
.
├── build.zig                      # Zig build, offline HIP->HSACO / Metal, eBPF, ISA & graph audits
├── abi/                           # Shared C/Zig/HIP/Metal ABI headers (umbrella: abi/hix2_abi.h)
│   ├── common/                    # Common ops, GLP/ASP, HI2 v7, FITQ/FQ4, EXLR8, KirKvO1, SoloSpec
│   ├── deepseek41/  glimmer/  hy41/  inkling2/  lfm3/  mistral5/  qwen4/
├── docs/                          # Documentation (index: docs/README.md)
│   ├── architecture/  assets/  guides/  isa/  specs/
├── ebpf/kfd_watch.bpf.c           # GPL-2.0-only non-BTF eBPF KFD eviction & reclaim probes
├── formal/lean/Hix2Formal/        # 16 Lean 4 machine-checked proofs (zero Mathlib, zero sorry)
├── kernels/
│   ├── check_isa.py               # Build-time VGPR, spill, scratch & forbidden-ISA audit
│   ├── hip/{common,quant,deepseek41,glimmer,hy41,inkling2,lfm3,mistral5,qwen4}/
│   └── metal/{common,quant,deepseek41,glimmer,lfm3,qwen4}/
├── specs/                         # Official AMD RDNA ISA XML/PDF manifest (see specs/README.md)
├── tools/                         # kir, kir-metal, query_isa, check_cpu_isa, quality, lfm3, pr_receipt
└── src/
    ├── main.zig                   # CLI entry (serve, pack, test, bench, quality, init-config)
    ├── cli/                       # Arg parsing, HF/local resolution, serve sizing, init-config, test/bench suites
    ├── cpu/                       # CPUID/ISA dispatch, AVX2/AVX-512 entries, ThreadPool, cpu_tail
    ├── gpu/                       # Emitted arch_spec, cache-hint policy, autotuner, telemetry, LeanAttention sched, Metal arch
    ├── hal/                       # DeviceHAL, KfdAql, MetalHal/media, HipThin, CpuHal, AqlGraph, KernelBundle, SDMA, VCN
    ├── loader/                    # .hix2pack, HI2 v4/v5/v6, FITQ 1/2 shared loader, EXLR8, GGUF, GLP, SoloSpec, tiktoken/BPE, HF Hub
    ├── media/                     # MP4/MOV, H.264, AAC-LC decoders, hw_encode foundation
    ├── mem/                       # VramArena, Hazards, RadixTree, KvPager, KirKvO1, nvme_pager, KV/MoE/SSD offload
    ├── model/                     # ace_music, d1, deepseek41, dit, glimmer, hy41, inkling2, lfm3, mistral5, modernbert, qwen4, vektor1
    ├── quant/                     # HI2 v7.0 parser/loader, MXFP helpers
    ├── sched/                     # P2P TP, PpCoordinator/pp_plan, step pipeline, chunk policy, eBPF monitor, profiler/USDT
    ├── server/                    # io_uring HTTP/SSE, OpenAI/Anthropic, Spotlight, System One, grammar_mask, tool/reasoning recovery, media
    ├── spec/                      # Shared SpeculatorDriver, verify, rollback, depth controller, SoloSpec, LiteTree
    └── util/                      # Env registry (src/util/env.zig), I/O, math, sampling helpers
```
