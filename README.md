# hix2

Bare-metal Zig 0.17.1 inference engine for AMD RDNA1/2/3 GPUs (`gfx1011`, `gfx1030`, `gfx1100`), Apple Silicon Metal 4 / NAX (`hix2-kir-metal`), and CPU SIMD (`AVX-512` / `AVX2` / `NEON`), with no ROCm runtime required on Linux.
Serves text, vision, video, audio, speech, context-pruning, and decision models over OpenAI, Anthropic, Spotlight (`/v1/spotlight`), and System One Decision (`/v1/decisions`, `/v1/systemone`, `/alpha/decisions`) HTTP/SSE APIs for coding and agentic harnesses.

## Highlights

- **No ROCm runtime:** Talks directly to Linux `/dev/kfd` and ships as a `17 MB` static binary or `28.9 MB` distroless image.
- **Fast native execution:** Ahead-of-time Wave32 `HIX2-KIR` kernels, persistent decode megakernels, zero-eager AQL graphs, P2P `TP=1, 2, 4, 8`, unified `PP=N` / `TP×PP` (`PpCoordinator`), and Metal 4 / NAX (`M4 Pro`, `M5 Ultra`).
- **Quantization:** **`FITQ 2.0`** + **`HI2 v7`** (`HI2BLOB7`, preserving vision + MTP/speculator weights) as primary formats; `FITQ 1.x` compat folded into unified `fitq2` KIR, canonical **`HI4`**, `HI2 v4.1/v5/v6`, `TrellisMX`, `GGUF`, and `EXLR8 v5` (isolated kernels/loader/tests only).
- **Speculation:** Unified `SpeculatorDriver` across `MTP`, `DFlash-2`, `DFly2.1`, `DSpark`, and `SoloSpec` + `LiteTree`.
- **Caching, steering & hardware media:** RadixTree prefix caching, rotated **`HI2-KV`** (`--kv-cache hi2-8b|hi2-6b|hi2-5b|hi2-4b|hi4-kv` across `DeepSeek-V4.1`, `Qwen4`, `Mistral-5`, `Inkling-2`, `Muse-Glimmer-1.5`, and `LFM3-Omni-2B`), clean-room `O(1)` `KirKvO1` KV-cache, NVMe/RAM MoE offload, unified `GLP v1–v5` + native Activation-Space Programming (ASP), AMD VCN 3.0/4.0, and Apple Silicon `VideoToolbox` / `ImageIO` / `IOSurface` zero-copy vision.
- **Tokenizer, CPU SIMD & tooling:** Native `tiktoken.model` BPE discovery (fail-closed `MissingTokenizer`), `--backend cpu` (`AVX-512` / `AVX2` / `NEON`), `hix2 init-config <omp|freehand|pi|opencode>`, `hix2 tune-experts`, `hix2 quality`, opt-in `--profile` / `/debug/profile`, and zero-overhead eBPF KFD watchdog.
- **v0.7.0 modules:** `ACE-Music-V1-Flash` runs through `hix2 music` and `/v1/audio/generations` as a CPU reference pipeline with placeholder embedding and PCM synthesis; `minimax_h3` video generation with `hw_encode` runs through `hix2 video` as a CPU reference path; `XGrammar-2` mask engine (`response_format` and constrained `tool_choice` return HTTP 501 until wired), `LeanAttention` Stream-K, `nvme_pager` direct storage, and `EXLR8 v5` remain test/library paths.

## Architecture

![hix2 architecture: OpenAI/Anthropic clients reach the io_uring HTTP server and continuous batch engine, which own the RadixTree and paged KV caches, DSpark speculator, P2P TP group and eBPF KFD watchdog before the KFD AQL device HAL dispatches Wave32 .hsaco kernels and VCN media decode in one process without ROCm](docs/assets/hix2-architecture-light.svg#gh-light-mode-only)
![hix2 architecture: OpenAI/Anthropic clients reach the io_uring HTTP server and continuous batch engine, which own the RadixTree and paged KV caches, DSpark speculator, P2P TP group and eBPF KFD watchdog before the KFD AQL device HAL dispatches Wave32 .hsaco kernels and VCN media decode in one process without ROCm](docs/assets/hix2-architecture-dark.svg#gh-dark-mode-only)

Component layout, execution flow, caches, speculators, and media pipelines are documented in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Models & Hardware

| Model | Quant | GPU | Notes |
|---|---|---|---|
| **DeepSeek-V4.1** | `HI2 v6.x`, `TrellisMX`, native `MXFP4` / `MXFP8` | RDNA2/3 (`TP=1, 2, 4, 8`), Metal (`M5 Ultra`) | Text, NVMe Engrams, `DSpark`, Wave32 MLA Spotlight; CPU `pack`/tests |
| **Hy4.1-Flash-INT4** | `INT4` g128 + `FP8` E4M3 (`compressed-tensors`) | RDNA2 (`TP=1, 2, 4, 8`; `TP=4`/`EP=4` primary) | Text, disk-Engram (`0 GiB` VRAM), `DFly2.1` |
| **Mistral-5-Nano** (`95B-A7B`) | `HI2 v6.2`, `FITQ 2.0`, `MXFP4` | RDNA2/3 (`TP=1, 2, 4`, `PP=N`) | Text, Image (Pixtral), `MTP`, `KirKvO1`, Spotlight |
| **Muse-Glimmer-1.5** (`30B`) | `HI2 v7.0`, `FITQ 2.0` (`FITQ 1.x` compat) | RDNA2/3 (1 GPU, `PP=N`) | Text, `DFlash-2`, `SoloSpec`, `KirKvO1`, Spotlight |
| **Qwen4** | `HI2 v7/v6/v5`, `FITQ 2.0` (`FITQ 1.x` compat), `GGUF IQ4` | RDNA1/2/3 (`TP=1, 2, 4`, `PP=N`), Metal (`M5 Ultra`) | Text, Image, MJPEG; `MTP` / `DFlash-2` / `SoloSpec` + `LiteTree`, Spotlight *(Metal: text only, no spec/Spotlight)* |
| **Inkling-2-Mini** | `HI2 v4.1` | RDNA1/2/3 (`TP=1, 2, 4`, `PP=N`) | Text, Image, MJPEG, `DSpark`, Spotlight |
| **LFM3-Omni / LFM3-2B** | `FP16`, `HI2 v7.0`, canonical `HI4` | RDNA1/2/3, Metal (1 GPU) | Text, Image, Video, Audio, Speech; `256K` SWA, `SoloSpec`, Spotlight; CPU `serve`/test |
| **LiquidAI `d1-Omni-2B` / `d1-2B`** | `FP16` | RDNA1/2/3, Metal (1 GPU) | Text, Image, Video, Audio (`d1-Omni-2B`); `/v1/decisions`; CPU `serve`/test |
| **`ctxprune-small`** (ModernBERT) | Unquantized | CPU SIMD (auto) | Text; `/v1/spotlight`; CPU `serve`/test |

- **RDNA2 (`gfx1030`–`gfx1036`, qualified):** Radeon PRO V620 (`TP=1, 2, 4, 8`, L3 RAST, VCN 3.0).
- **RDNA3 (`gfx1100`–`gfx1103`, qualified):** RX 7900 XTX (WMMA prefill/ViT, L3 RAST, VCN 4.0).
- **RDNA1 (`gfx1011`, experimental):** `4×` / `2×` V520/BC-160 — `Qwen4` (`TP=4`/`TP=2` `262K`), `Inkling-2-Mini` (`TP=4`/`TP=2` `262K`), `LFM3`, `d1`, plus `GGUF`/`FITQ` MoE offload.
- **Apple Silicon & CPU:** Metal 4 / NAX (`M4 Pro`, `M5 Ultra`) with `VideoToolbox` / `ImageIO` / `IOSurface` vision; `--backend cpu` SIMD (`AVX-512` / `AVX2` / `NEON`) on Linux and macOS.
- **Formats & runtime modules:** `FITQ 2.0` + `HI2 v7` are the primary quant formats (`FITQ 1.x` compat lives inside unified `hix2_kir_fitq2.h`; dead `HI2 v4` CPU helpers are removed while `HI2BLOB1` stays for `Inkling-2-Mini`). `EXLR8 v5` ships isolated HIP/Metal kernels, loader, and CPU oracle tests (`src/loader/exlr8.zig`, `kernels/{hip,metal}/quant/exlr8_*`) with no model runner wiring yet. All 6 chat families support native tool calling & reasoning round-trips with unified JSON tool-call recovery.

## Quick Start

### Container

```bash
KFD_GID="$(stat -c '%g' /dev/kfd)" && DRI_GID="$(stat -c '%g' /dev/dri/renderD128)"
docker run --rm -p 8000:8000 --user "$(id -u):$(id -g)" \
  --device=/dev/kfd --device=/dev/dri --group-add "$KFD_GID" --group-add "$DRI_GID" \
  --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
  -v "$HOME/.cache/huggingface:/cache/huggingface" \
  ghcr.io/blivioniag/hix2:latest \
  serve BlivionIaG/Inkling-2-Mini-HI2-3.5bpw --prune-safetensors --gpus 0,1 --kv-cache int8
```

`:latest` ships kernels for `gfx1011,gfx1030,gfx1100` (Linux `x86_64`, `RLIMIT_MEMLOCK=unlimited`).

### Build from Source

```bash
zig build -Doptimize=ReleaseFast                 # auto-detect arch, or -Dgpu-arch=both
zig build isa-audit && zig build cpu-isa-audit
zig build test --summary all
zig build test-hal                               # or test-{mem,sched,spec,kir,pd} for fast subsystem loops
```

### Serve & Query

Auto-sizing defaults to `--gpu-memory-utilization 0.94` (override for tighter or wider VRAM budgets).

```bash
# Mistral-5-Nano (TP=4, 262K, int8 KV, vision + MTP)
./zig-out/bin/hix2 serve BlivionIaG/Mistral-5-Nano-95B-A7B-HI2-v6.2-3.9bpw --gpus 0,1,2,3 --kv-cache int8 --max-seq-len 262144

# DeepSeek-V4.1 on Apple Silicon Metal (NVMe Engrams + DSpark MTP) or 8x V620 (body-only)
./zig-out/bin/hix2 serve /path/to/DeepSeek-V4.1-Flash-1214-HI2-2.8-M5U-qad --max-seq-len 262144 --speculator auto
./zig-out/bin/hix2 serve /path/to/DeepSeek-V4.1-HI2-2.8bpw --allow-no-engram --gpus 0,1,2,3,4,5,6,7 --max-seq-len 262144

# Qwen4 (also accepts .gguf and .fitq files directly)
./zig-out/bin/hix2 serve /path/to/Qwen4-35B-A3B-hi2-v6-4bpw --gpus 0 --kv-cache int8

# Spotlight (/v1/spotlight, auto CPU SIMD) and Decision (/v1/decisions)
./zig-out/bin/hix2 serve darioooooo0o/ctxprune-small --cpu-threads 8 --port 8000
./zig-out/bin/hix2 serve LiquidAI/d1-Omni-2B --gpus 0 --port 8000
```

```bash
# Match "model" to the active id returned by GET /v1/models
curl -s http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-hi2-v6-4bpw","max_tokens":64,"messages":[{"role":"user","content":"Hello hix2"}]}'
```

Subcommands: `serve`, `router` (see `hix2 router --help` for `--worker` flags), `pack`, `test`, `bench`, `quality`, `tune-experts`, `init-config`. See [docs/MANUAL.md](docs/MANUAL.md) and [docs/HARNESSES.md](docs/HARNESSES.md) for all flags, harness setup, and endpoints.

## Headline Performance

AMD runs are verified with `0B` register scratch, `0 ms` KFD evictions, and no ROCm libraries loaded.

| Model | Hardware | Decode | Cold Prefill |
|---|---|---:|---:|
| **DeepSeek-V4.1** (`2.8bpw`, `262K`) | M5 Ultra (Metal, DSpark) | `42.9 / 36.9 tok/s` | `1,504 / 1,361 / 1,225 / 1,144 tok/s` (`64K–256K`) |
| **DeepSeek-V4.1** (`HI2 2.8bpw`, `262K` ctx, `#315`, partial, `max_seqs=1`) | `8×` V620 (`TP=8`, NVMe Engrams, DSpark) | `81.2 / 69.1 tok/s` | `2,163 / 2,124 / 2,109 / 2,095 tok/s` (`64K–238K`) |
| **DeepSeek-V4.1** (`TrellisMX 2.35bpw`, `262K` ctx, `#316`, partial) | `8×` V620 (`TP=8`, NVMe Engrams, DSpark) | `46.6 / 46.5 tok/s` | `1,060 / 1,048 / 1,047 / 1,047 tok/s` (`64K–238K`) |
| **Mistral-5-Nano** (`3.9bpw`, `262K` ctx, `#300`, partial) | `4×` V620 (`TP=4`, MTP) | `109.1 / 92.7 tok/s` | `5,072 / 3,484 tok/s` (`64K / 256K`) |
| **Mistral-5-Nano** (`3.9bpw`, `131K` ctx, `#300`, partial) | `2×` V620 (`TP=2`, `int8` KV, MTP) | `55.5 / 48.1 tok/s` | `1,115 tok/s` (`64K`) |
| **Qwen3.8-Flash-Next** (`3.9bpw`) | `4×` V620 (`TP=4`, MTP) | `186.4 / 128.7 tok/s` | `4,992 / 4,870 / 4,696 tok/s` (`16K–128K`) |
| **Qwen4-35B-A3B** (`HI2 v6`, `4bpw`) | `1×` V620 (MTP / no-spec) | `107.8 / 84.8 tok/s` (`65.5` off) | `3,344 / 3,258 / 3,167 tok/s` (`16K–128K`) |
| **Qwen4-35B-A3B** (`HI2 v5`, `262K`) | `4×` V520 (`gfx1011`, `TP=4`, no-vision) | `112.6 / 92.6 tok/s` | `3,371 / 3,139 / 2,926 / 2,818 tok/s` (`64K–256K`) |
| **Qwen4-35B-A3B** (`HI2 v5`, `262K`) | `2×` V520 (`gfx1011`, offload, no-vision) | `72.3 / 55.0 tok/s` | `792 / 779 / 762 / 757 tok/s` (`64K–256K`) |
| **Qwen4-35B-A3B** (`GGUF IQ4_NL`) | `1×` V620 (MTP) | `115.7 / 78.3 tok/s` | `1,711 / 1,687 / 1,669 tok/s` (`16K–128K`) |
| **Muse-Glimmer-1.5** (`30B`, `262K`) | RX 7900 XTX (`gfx1100`) | `60.8 tok/s` (`c=4` agg) | `636 tok/s` (`256K`) |
| **Inkling-2-Mini** (`3.5bpw`, `262K`) | RX 7900 XTX (`gfx1100`) | `99.8 / 99.0 tok/s` | `1,362 tok/s` (`256K`) |
| **Inkling-2-Mini** (`3.5bpw`, `262K`) | `4×` V520 (`gfx1011`, `TP=4`) | `64.8 / 65.0 tok/s` | `1,393 / 1,223 / 1,056 / 961 tok/s` (`64K–256K`) |

Decode pairs report `c=1` `math512 / code512` where measured (`#315`/`#316`/`#300` partial: `#315` `max_seqs=1` queued `C4_4K`/`MIXED`, all three omit sustained `16K`/`64K` `c=1` decode, and `#315`/`#316` top cold prompt is `~238K` tokens under `--max-seq-len 262144`; `#315`/`#316`/`#300` `8× V620` host runs left caps untouched: `GPU[1..7]=175 W`, pre-existing `GPU[0]=250 W` default, observed draw `93–121 W/GPU` on `#315`/`#316`; `#315`/`#316` with `--speculator auto`, `#300` with MTP active). Full receipts, `LFM3-Omni` / speech RT results, concurrency tables, needle checks, and methodology: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [BENCHMARKING.md](BENCHMARKING.md).

## Docs

Full directory map: [docs/README.md](docs/README.md)

- [MANUAL.md](docs/MANUAL.md) · [ENV_VARS.md](docs/ENV_VARS.md) — CLI flags, `HIX2_*` env vars, API endpoints, and troubleshooting
- [HARNESSES.md](docs/HARNESSES.md) — Coding & agentic harnesses setup, `hix2 init-config`, and 6-family tool/reasoning syntax
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — `DeviceHAL` (`/dev/kfd` AQL, Metal 4/NAX, CPU SIMD), `hix2-kir`, `KirKvO1`, caches, and media
- [BENCHMARKS.md](docs/BENCHMARKS.md) · [TESTED_MODELS.md](docs/TESTED_MODELS.md) · [BENCHMARKING.md](BENCHMARKING.md) — Full receipts, tested HF models & hardware matrix, and benchmark standard
- [guides/spotlight-and-decisions.md](docs/guides/spotlight-and-decisions.md) · [architecture/spotlight.md](docs/architecture/spotlight.md) — `/v1/spotlight` and `/v1/decisions`
- [specs/kir.md](docs/specs/kir.md) · [specs/hi2-kv-multimode.md](docs/specs/hi2-kv-multimode.md) · [guides/kir-portability.md](docs/guides/kir-portability.md) · [KIR_GLP_V3_V4_SPEC.md](docs/KIR_GLP_V3_V4_SPEC.md) — HIX2-KIR IR, `HI2-KV`, RDNA1/2/3 portability, and GLP v1–v5 / ASP
- Quantization specs (`BlivionIaG/hi2`): [hi2-v7.md](https://github.com/BlivionIaG/hi2/blob/main/docs/specs/hi2-v7.md) · [hi4.md](https://github.com/BlivionIaG/hi2/blob/main/docs/specs/hi4.md)
- [ISA Quick Refs](docs/isa/README.md): [RDNA1](docs/isa/rdna1.md) · [RDNA2](docs/isa/rdna2.md) · [RDNA3](docs/isa/rdna3.md) · [RDNA3.5 (future ref)](docs/isa/rdna35.md)
- [CONTRIBUTING.md](CONTRIBUTING.md) · [AGENTS.md](AGENTS.md)

## Credits & License

Credits: **GLP v1–v4** by Matthieu Suiche & Duncan Ogilvie ([`weightle.ss`](https://github.com/msuiche/weightless)) · **FITQ** by Morrowmake & contributors · **MoE Token-Alpha** by Ebing & Glavaš (`arXiv:2612.13386`).

Licensed under [Apache 2.0](LICENSE), except [`ebpf/kfd_watch.bpf.c`](ebpf/kfd_watch.bpf.c) (`GPL-2.0-only`).
