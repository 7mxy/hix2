# `hix2` Architecture Guide

`hix2` is an inference engine written in Zig for AMD RDNA1/RDNA2/RDNA3 GPUs, Apple Silicon Metal 4/NAX, and CPU SIMD. A single Linux process talks directly to `/dev/kfd` and `/dev/dri`, so serving does not load Python, PyTorch, ROCm, `rocBLAS`, `RCCL`, or Triton. On macOS the same architecture uses Metal 4 with unified memory. The engine serves generation, vision, video, audio, speech, relevance scoring, and single-forward-pass decisions over OpenAI, Anthropic, Spotlight, and System One HTTP/SSE APIs.

The full component map lives in the [README architecture section](../README.md#architecture) and in [docs/assets](assets/).

## A request in one example

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-hi2-v6-4bpw","max_tokens":64,"messages":[{"role":"user","content":"Hello hix2"}]}'
```

The request enters the HTTP server, is normalized and tokenized, and is enqueued on the selected model engine. A worker thread runs prefill and decode through the device HAL, samples tokens, and streams them back. Image, video, and audio attachments take the same request path: media is decoded first and its embeddings are injected into the token graph before prefill.

## Design principles

1. **One process, direct hardware control.** The HTTP server, model engines, tensor-parallel ranks, and pipeline stages share one process. This removes inter-process coordination and gives the runtime direct control over GPU queues, memory, and peer links.
2. **Kernels are prepared before launch.** A build-time kernel planner resolves tile shapes, shared-memory layout, register budgets, and cache policy. Runtime code reads the resulting architecture tables and dispatches precompiled `.hsaco` or Metal binaries, so serving never invokes a compiler or Python.
3. **Execution strategy follows the workload.** Single-stream decode uses a persistent megakernel; batched, tensor-parallel, or pipeline-parallel work replays captured GPU command graphs; speculative verification uses a multi-token kernel. Every path submits through one device abstraction layer.
4. **Memory and state are explicit.** One VRAM arena owns device allocations, pagers manage prefix, KV, and expert caches, and speculative rollback snapshots only the state it can mutate. Allocation and rollback behavior stay predictable.

## 1. Request and control plane

![Request lifecycle: clients reach the HTTP server and model engine, which streams token deltas back as SSE while a worker thread owns prefill and decode](assets/hix2-request-lifecycle-light.svg#gh-light-mode-only)
![Request lifecycle: clients reach the HTTP server and model engine, which streams token deltas back as SSE while a worker thread owns prefill and decode](assets/hix2-request-lifecycle-dark.svg#gh-dark-mode-only)

The HTTP server in `src/server/io_uring_http.zig` handles requests with Linux `io_uring` and falls back to POSIX sockets on macOS. It bounds headers, request bodies, and concurrent connections so an oversized request fails before touching model state. Protocol adapters in `src/server/openai_anthropic.zig`, `src/server/spotlight.zig`, and `src/server/systemone_api.zig` translate wire formats into one internal request. The model engines stay independent of API dialects.

- **Generation:** `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, and `/v1/messages` stream SSE token deltas. The same path accepts text, image, video, and audio content and serves LFM3 speech output.
- **Music reference path:** `/v1/audio/generations` invokes the ACE-Music reference pipeline when an ACE-Music model is loaded and returns `501` otherwise; its text embedding and PCM synthesis are deterministic placeholders until the neural components are integrated.
- **Scoring and decisions:** `/v1/spotlight` scores candidate items without generating tokens; `/v1/decisions` (and its System One aliases) runs one forward pass and returns structured output.
- **Operations:** `/health`, `/v1/models`, `/metrics`, and `/debug/profile` report model, device, and profiling state. The wire protocols and limits are in [guides/spotlight-and-decisions.md](guides/spotlight-and-decisions.md) and [MANUAL.md](MANUAL.md).

One dedicated worker thread owns the enqueue, step, sampling, and delta loop. Blocking work such as HTTP parsing and SSE writes stays on the server side of the queue. When a client disconnects, the server posts a cancellation request; the engine frees the slot and its cache references on the next safe boundary.

## 2. Execution stack

![Execution stack: build-time KIR planning compiles kernels offline, runtime dispatch selects megakernels or captured graphs, and one DeviceHAL reaches KFD AQL, Metal 4, HIP Thin, or CPU backends](assets/hix2-execution-stack-light.svg#gh-light-mode-only)
![Execution stack: build-time KIR planning compiles kernels offline, runtime dispatch selects megakernels or captured graphs, and one DeviceHAL reaches KFD AQL, Metal 4, HIP Thin, or CPU backends](assets/hix2-execution-stack-dark.svg#gh-dark-mode-only)

### Build time: plan, compile, and verify kernels

The kernel planner in `tools/kir/` holds one target database for each RDNA architecture and generates the architecture tables used by both HIP headers and Zig runtime code. It solves tile sizes, local-memory layout, register pressure, split-K choices, and cache hints before the compiler runs. `build.zig` compiles HIP kernels with `clang`, `llvm-mc`, and `ld.lld` into Wave32 `.hsaco` objects, and Metal kernels into `.metallib` objects.

Build gates reject kernels that violate the architecture contract. The instruction audit checks wave size, register spills, scratch use, and forbidden instructions; static verification checks control flow and memory ordering; Lean proofs cover the Wave32 model, synchronisation, pipeline handoff, and several model invariants. Details live in [specs/kir.md](specs/kir.md), [guides/kir-portability.md](guides/kir-portability.md), and [kir_formal_verification.md](kir_formal_verification.md).

### Runtime: choosing an execution path

Execution paths are model-specific and some are opt-in. By default, persistent and verify megakernels run Inkling-2 and Qwen4; DeepSeek-V4.1 opts into its M1 decode and M6/M8 verify megakernels with `HIX2_DSV41_MEGA=1`. Mistral-5 routes decode and MTP verification through `GraphCaptureSink` with `forwardTokens` instead.

| Workload | Execution path | Why it is used |
| --- | --- | --- |
| Single-sequence decode at `TP=1` (Inkling-2, Qwen4; DeepSeek-V4.1 via `HIX2_DSV41_MEGA=1`) | Persistent megakernel | One resident grid polls a step packet, avoiding per-kernel launch overhead. |
| Batched, multi-GPU, or pipeline-parallel decode; Mistral-5 decode | Captured graph (`AqlGraphCache`, Metal encoder replay) | Replays command packets with per-step patches and one submission. |
| Speculative verification (Inkling-2, Qwen4; DeepSeek-V4.1 via `HIX2_DSV41_MEGA=1`) | Verify megakernel | Checks `K+1` target positions in one launch. |
| Prefill | Eager chunked kernels | Handles variable prompt shapes and chunk sizes without graph capture. |
| GPU-free diagnostics | CPU SIMD backend | Runs the same diagnostic flows with AVX2, AVX-512, or NEON. |

Tensor parallelism (`TP=1, 2, 4, 8`) and pipeline parallelism (`PP=N`, including `TP×PP`) run inside the same process. `src/sched/p2p_tp.zig` maps peer staging buffers and flags with `AMDKFD_IOC_MAP_MEMORY_TO_GPU` and pushes partial results through peer BAR mappings instead of staging through host memory. `src/sched/pp_coord.zig` coordinates pipeline stages and their step schedules.

### One device HAL, four backends

All execution paths submit work through the `DeviceHAL` interface in `src/hal/hal.zig`. It covers discovery, memory allocation, buffer import, peer mappings, module loading, queues, kernels, barriers, copies, signals, topology, and graph capture.

| Backend | Target | Role |
| --- | --- | --- |
| KFD AQL (`--backend kfd`) | Linux `/dev/kfd` + `/dev/dri` | Primary zero-ROCm AMD GPU runtime; opens AQL packet rings, loads `.hsaco`, and rings PCIe doorbells. |
| Metal 4 / NAX (`--backend metal`) | macOS Apple Silicon | Unified-memory runtime for `hix2-kir-metal` kernels and Metal command replay. |
| HIP Thin (`--backend hip`) | `dlopen("libamdhip64.so")` on glibc | Profiler/debugger compatibility only (`rocprofv3` / `rocgdb`); not a production serving backend and omitted from static musl/distroless builds. |
| CPU SIMD (`--backend cpu`) | Linux and macOS hosts | GPU-free serving, tests, and benchmarks with separate AVX2, AVX-512, and NEON entry points. |

Additional generators currently run as CPU reference paths rather than through `DeviceHAL`: `ACE-Music-V1-Flash` runs through `hix2 music` and `/v1/audio/generations` with placeholder text embedding and PCM synthesis, while `minimax_h3` video generation with `hw_encode` runs through `hix2 video`.

## 3. Memory, weights, and caches

![Memory hierarchy: checkpoint files pass through a loader into a VRAM arena; prefix, KV, KV-offload, and MoE expert caches share explicit block ownership across VRAM, host RAM, and disk](assets/hix2-memory-hierarchy-light.svg#gh-light-mode-only)
![Memory hierarchy: checkpoint files pass through a loader into a VRAM arena; prefix, KV, KV-offload, and MoE expert caches share explicit block ownership across VRAM, host RAM, and disk](assets/hix2-memory-hierarchy-dark.svg#gh-dark-mode-only)

**Arena and hazards.** `VramArena` owns device allocations for weights, KV pools, and scratch with mark/reset reuse. `HazardTracker` tracks live address ranges and inserts a barrier only when a read/write, write/read, or write/write dependency requires ordering.

**Prefixes and KV.** `RadixTree` matches exact 16-token prefix blocks and shares them with `KvPager`, which allocates `fp16` or `int8_per32` KV blocks and keeps reference counts consistent across sequences. `KirKvO1` adds a clean-room `O(1)` three-tier KV path with snapshot storage for long-context models. Sparse-attention models use a streaming ring or working-set pool in front of the same allocator.

**Offload.** `KvOffloadStore` and `ExpertPager` page cold KV blocks and MoE experts between VRAM, pinned host RAM, and optional `O_DIRECT` storage. `SsdExpertStore` backs the disk tier with aligned, checksummed slabs. The pager decides which pages are live, so model kernels do not manage tier movement.

**Weights and formats.** `.hix2pack` stores a deterministic, SHA-256-checked package with aligned entries and optional single-copy MoE storage. The loaders parse and load quantized weight formats directly into VRAM, and kernels dequantize tiles on the fly: `HI2` v4.1 through v7.0 (`HI2BLOB7` is the primary format), `FITQ 2.0` with `FITQ 1.x` compatibility, canonical `HI4`, `GGUF`/`IQ4`, `TrellisMX`, and `MXFP4`/`MXFP8`. One quantized weight layout is shared by prefill and decode; tensor-parallel shards are selected while loading. GLP v1–v5 and Activation-Space Programming evaluate compact weight programs inside the same zero-eager graph pipeline; the contract is in [KIR_GLP_V3_V4_SPEC.md](KIR_GLP_V3_V4_SPEC.md). The full format matrix is in [TESTED_MODELS.md](TESTED_MODELS.md).

## 4. Speculative decoding

![Speculative decode: a draft model proposes K tokens, the target verifies K+1 rows, accepted tokens commit, and partial acceptance restores a snapshot before continuing](assets/hix2-speculative-decode-light.svg#gh-light-mode-only)
![Speculative decode: a draft model proposes K tokens, the target verifies K+1 rows, accepted tokens commit, and partial acceptance restores a snapshot before continuing](assets/hix2-speculative-decode-dark.svg#gh-dark-mode-only)

Decode reads weights and KV blocks for every generated token, so it is often bandwidth-bound. Speculative decoding spends a cheaper drafter to propose several future tokens, then verifies them together on the target model. A shared driver in `src/spec/driver.zig` owns depth control, verification, and token output for every model family.

| Strategy | Model families | Draft mechanism |
| --- | --- | --- |
| `DSpark` | Inkling-2, DeepSeek-V4.1 | Small three-layer drafter that proposes a short block. |
| `MTP` | Mistral-5, Qwen4, DeepSeek-V4.1 | Multi-token prediction heads propose up to `K` tokens. |
| `DFlash-2` | Qwen4, Muse-Glimmer-1.5 | Parallel block-diffusion drafter proposes a block and verifies `K+1` target rows. |
| `DFly2.1` | Hy4.1-Flash-INT4 | Model-specific draft and verify path through the same driver. |
| `SoloSpec` + `LiteTree` | Qwen4, Muse-Glimmer-1.5, LFM3 | Tree-structured candidate verification with adaptive depth. |

Verification preserves the target model's output distribution for both greedy and stochastic sampling. If all drafted tokens are accepted, the slot advances and discards the snapshot. On partial acceptance, the engine accepts the valid prefix, restores the pre-verify state, and keeps the first corrected target token. Hybrid and recurrent models can have state beyond the KV cache, so `src/spec/rollback_core.zig` snapshots those state buffers as well as the KV tail.

## 5. Multimodal media and vision

![Multimodal input: hardware and host decoders convert image, video, and audio inputs into buffers and embeddings that join the token graph before prefill](assets/hix2-multimodal-input-light.svg#gh-light-mode-only)
![Multimodal input: hardware and host decoders convert image, video, and audio inputs into buffers and embeddings that join the token graph before prefill](assets/hix2-multimodal-input-dark.svg#gh-dark-mode-only)

Media decoding is separate from token generation because images, video frames, and audio clips must become embeddings before prefill can start. The server chooses a hardware path when it is available and falls back to host decoders for formats the hardware does not cover. Both paths produce the same queue-ordered inputs for the model's vision or audio tower.

- **Linux hardware path.** `src/hal/vcn.zig` submits baseline JPEG and MJPEG frames to the GPU's VCN block, exports each frame as a PRIME `dma-buf`, and imports it into KFD memory without a host copy. Double-buffered cell packing feeds the vision encoder while the next frame decodes.
- **Apple Silicon hardware path.** `src/hal/metal_media.zig` uses `VideoToolbox`, `ImageIO`, and `IOSurface` so decoded frames stay in unified memory.
- **Host fallback.** `src/server/multimodal_decode.zig` and `src/media/` decode PNG, BMP, PPM, non-baseline JPEG, MP4/MOV, H.264, WAV, and AAC-LC. The resulting RGB or PCM buffers are staged into device memory.
- **Injection.** The prompt builder expands media markers into model-specific image, video, or audio token runs. Encoders write embeddings into per-slot buffers, and prefill consumes them in order. LFM3-Omni also has an audio input tower and a speech output path through a depth transformer and LiquidCodec; see [MANUAL.md](MANUAL.md#lfm3-omni-audio-speech--hi4-notes).

## 6. Model families

Each model family owns its kernels, state machines, and format rules under `src/model/<family>/`. Shared infrastructure is the device HAL, memory pagers, speculative driver, scheduler, and media pipeline. The exact checkpoint and hardware matrix lives in [TESTED_MODELS.md](TESTED_MODELS.md).

| Model group | Families | Execution profile |
| --- | --- | --- |
| Large MoE and hybrid decoders | DeepSeek-V4.1, Hy4.1-Flash-INT4, Mistral-5-Nano (Pixtral vision), Muse-Glimmer-1.5 | Tensor and pipeline parallelism; sparse attention or expert paging; `DSpark`, `MTP`, `DFlash-2`, or `DFly2.1`; Spotlight scoring. |
| Qwen4 | Qwen4-35B-A3B | Hybrid attention and recurrent state; persistent decode and verify megakernels; `MTP`, `DFlash-2`, `SoloSpec` + `LiteTree`; vision and Spotlight. |
| Inkling-2 | Inkling-2-Mini | Looped core with a persistent megakernel and DSpark; vision and Spotlight. |
| Omni and decision models | LFM3-Omni / LFM3-2B, `d1-Omni-2B` / `d1-2B` | Single-GPU multimodal path with vision, audio, speech, and System One decisions; CPU SIMD support for diagnostics. |
| Encoders and self-test | `ctxprune-small` (ModernBERT), Vektor-1 | CPU SIMD Spotlight scoring and deterministic self-test coverage. |

## 7. Observability and safe operation

Step and phase profiling is opt-in through `--profile <step|phase|full>`; it records KFD clock events, hardware signal timestamps, and USDT markers with no work when disabled, and exposes the result through `/debug/profile`. The optional eBPF watchdog in `ebpf/kfd_watch.bpf.c` and `src/sched/ebpf_monitor.zig` traces KFD queue eviction, host reclaim, and compaction events. Startup checks report memory-lock and host-reclaim prerequisites, while `/metrics` exposes process and device counters. KFD eviction counters help distinguish a slow request from an unhealthy host.

## Source map and further reading

Use the source map below as a starting point; the repository tree is intentionally summarized here so it does not drift from the code.

- [`src/server/`](../src/server/) — HTTP/SSE server, API adapters, media routing, grammar masks, tool and reasoning recovery.
- [`src/model/`](../src/model/) — model engines, vision and audio towers, depth transformers, codecs, and CPU tails.
- [`src/hal/`](../src/hal/) — device HAL, KFD AQL, Metal, HIP Thin, CPU backends, graph replay, VCN and Metal media.
- [`src/mem/`](../src/mem/) — VRAM arena, hazards, radix tree, KV pagers, `KirKvO1`, KV/MoE/SSD offload.
- [`src/loader/`](../src/loader/) and [`src/quant/`](../src/quant/) — `.hix2pack`, HI2, FITQ, GGUF/HI4, GLP, tokenizers, and quant codecs.
- [`src/spec/`](../src/spec/) — shared speculative driver, verification, rollback, depth control, SoloSpec, and LiteTree.
- [`src/sched/`](../src/sched/) — P2P tensor parallelism, pipeline coordination, step policy, eBPF monitor, and profiler/USDT.
- [`src/cpu/`](../src/cpu/) — CPU feature detection, AVX2/AVX-512/NEON entries, thread pool, and CPU expert tail.
- [`kernels/`](../kernels/), [`tools/kir/`](../tools/kir/), [`formal/`](../formal/) — HIP/Metal kernels, offline KIR tooling, ISA audit, and Lean proofs.

**Design references:** [specs/kir.md](specs/kir.md) · [specs/hi2-kv-multimode.md](specs/hi2-kv-multimode.md) · [guides/kir-portability.md](guides/kir-portability.md) · [kir_formal_verification.md](kir_formal_verification.md) · [KIR_GLP_V3_V4_SPEC.md](KIR_GLP_V3_V4_SPEC.md) · [architecture/spotlight.md](architecture/spotlight.md) · [guides/spotlight-and-decisions.md](guides/spotlight-and-decisions.md) · [HI2 v7 spec (`BlivionIaG/hi2`)](https://github.com/BlivionIaG/hi2/blob/main/docs/specs/hi2-v7.md) · [HI4 spec (`BlivionIaG/hi2`)](https://github.com/BlivionIaG/hi2/blob/main/docs/specs/hi4.md)

**Operations and data:** [MANUAL.md](MANUAL.md) · [ENV_VARS.md](ENV_VARS.md) · [TESTED_MODELS.md](TESTED_MODELS.md) · [BENCHMARKS.md](BENCHMARKS.md) · [../BENCHMARKING.md](../BENCHMARKING.md)
