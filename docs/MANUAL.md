# `hix2` User and Operator Manual

`hix2` is a zero-ROCm bare-metal inference engine for AMD RDNA1 (`gfx1011`, experimental), RDNA2 (`gfx1030`–`gfx1036`), RDNA3 (`gfx1100`–`gfx1103`), Apple Silicon Metal (`hix2-kir-metal`), and CPU SIMD (`AVX-512` / `AVX2` / ARM64 `NEON`).
It serves **Mistral-5-Nano**, **Muse-Glimmer-1.5**, **DeepSeek-V4.1** (`Metal`), **Inkling-2-Mini**, **Qwen4**, **LFM3-Omni**, **LiquidAI `d1-Omni-2B` / `d1-2B`**, and **`ctxprune-small`** over unified OpenAI, Anthropic, Stencil Spotlight (`/v1/spotlight`), and System One Decision (`/v1/decisions`) HTTP/SSE APIs with no ROCm runtime libraries required.

```mermaid
flowchart LR
  Src["HF / Local / .hix2pack"] --> Prep["Auto-Pack & Loader"]
  Prep --> Exec["KFD AQL / Metal / CPU Backend"]
  Exec --> Api["OpenAI / Anthropic / Spotlight / Decisions API"]
```

---

## 1. Quick Start

### Distroless Container (Zero Host ROCm Dependencies)

Run on Linux x86_64 with `/dev/kfd` and `/dev/dri` access (`ghcr.io/blivioniag/hix2` builds from [Dockerfile](../Dockerfile) using `gcr.io/distroless/static-debian13:nonroot`):

```bash
KFD_GID=$(stat -c '%g' /dev/kfd)
DRI_GID=$(stat -c '%g' /dev/dri/renderD128)

docker run --rm -p 8000:8000 \
  --user "$(id -u):$(id -g)" \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$KFD_GID" --group-add "$DRI_GID" \
  --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined \
  -v "$HOME/.cache/huggingface:/cache/huggingface" \
  ghcr.io/blivioniag/hix2:latest \
  serve BlivionIaG/Inkling-2-Mini-HI2-3.5bpw --prune-safetensors \
  --gpus 0,1 --kv-cache int8
```

### Native Binary (`hix2 serve`)

```bash
./zig-out/bin/hix2 serve BlivionIaG/Inkling-2-Mini-HI2-3.5bpw \
  --prune-safetensors --gpus 0
```

### CPU Serving & Diagnostics (`--backend cpu`)

CPU SIMD (`AVX-512` / `AVX2` / ARM64 `NEON`) serves **`ctxprune-small`** (auto-selected without `--backend cpu`), **`LFM3` / `LFM3-Omni`**, and **`LiquidAI/d1-2B` / `d1-Omni-2B`** without a GPU, and also runs GPU-free diagnostic and benchmark suites:

```bash
./zig-out/bin/hix2 serve darioooooo0o/ctxprune-small --cpu-threads 8
./zig-out/bin/hix2 serve LiquidAI/d1-2B --backend cpu --cpu-threads 8
./zig-out/bin/hix2 test vektor1 --cpu-isa auto --cpu-threads 8
```

---

## 2. Supported Models

`hix2` reads `config.json` and `generation_config.json` (or `.hix2pack` metadata) to detect model family, stop tokens, and max context length.
Default context sizing:
- **Mistral-5-Nano:** `min(131072, model max)` (pass `--max-seq-len 262144` for `262K`; auto-fits KV / `dsa_kvstream` / chunk size to VRAM).
- **Muse-Glimmer-1.5 / DeepSeek-V4.1:** `min(262144, model max)` (Muse-Glimmer steps down to `131072` if needed to fit VRAM).
- **Inkling-2-Mini:** fits `--max-seq-len` to `--gpu-memory-utilization` (default `0.94`).
- **Qwen4:** `min(131072, model max)` (`TP=1`) or `min(262144, model max)` (`TP>=2`), auto-fit to VRAM.
- **LFM3-Omni / `d1-2B` / `d1-Omni-2B`:** `min(32768, model max)` (SWA ring KV supports up to `256K` via `--max-seq-len`).
- **`ctxprune-small` (`ModernBertForTokenClassification`):** `8,192`-token sliding windows with `1,024`-token overlap.

If the default exceeds available VRAM, `hix2` reports the shortfall and prompts for `--max-seq-len`.

| Model Family | Serving Backends & GPUs | CPU SIMD (`--backend cpu`) | Modalities | Memory Offload (`--ram-budget-mb`, `--spill-dir`) | Default `--kv-cache auto` |
|---|---|---|---|---|---|
| **DeepSeek-V4.1** (`deepseek41`) | 1 GPU on Apple Silicon Metal (`M5 Ultra`), 8× V620 RDNA2 (`TP=8`, `--host-embed`) | No (`pack` / KFD kernel suites) | Text (`HI2 v6.x`, `TrellisMX`, NVMe Engrams + DSpark MTP, Wave32 MLA Spotlight) | Hybrid NVMe LRU MoE pool (`--moe-offload-pct`) | MXFP / compressed MLA |
| **Hy4.1-Flash-INT4** (`hy41`) | 1, 2, 4, or 8 GPUs (`RDNA2`, `TP=4`/`EP=4` primary) | No | Text (`INT4` g128 + `FP8` E4M3, disk-Engram, `DFly2.1`) | Disk Engram (`0 GiB` VRAM) | dynamic (`fp16` / `int8`) |
| **Mistral-5-Nano** (`mistral5`) | 1, 2, or 4 GPUs (`RDNA2/3`, `TP=1, 2, 4`, `PP=N`) | No | Text, Image (VCN Pixtral; `HI2 v6.2`, `FITQ 2.0`, `KirKvO1`, Spotlight) | Yes (MoE + `dsa_kvstream`) | dynamic (`fp16` / `int8`) |
| **Muse-Glimmer-1.5** (`muse_glimmer`) | 1 GPU (`gfx1030`, `gfx1100`) or `PP=N` | No | Text (`HI2 v7.0`, `FITQ 2.0` / `FITQ 1.x` compat, `DFlash-2`, `SoloSpec`, `KirKvO1`, Spotlight) | No (rejected; supports `--host-embed`) | `int8` |
| **Inkling-2-Mini** (`inkling2_loop`) | 1–8 GPUs (`RDNA1/2/3`, `TP=1, 2, 4`, `PP=N` P2P) | No | Text, Image, MJPEG, Spotlight (`HI2 v4.1`) | Yes (KV + MoE + `--host-embed`) | `int8` |
| **Qwen4** (`qwen4_moe`) | 1, 2, or 4 GPUs (`RDNA1/2/3`, `PP=N`) | No | Text, Image, MJPEG, `/v1/spotlight` (`HI2 v7/v6/v5`, `FITQ 2.0` / `FITQ 1.x` compat, `GGUF`, `SoloSpec`) | Yes (KV + MoE + `qsa_kvstream` + `--host-embed`) | dynamic (`fp16` / `int8` by VRAM & ctx fit) |
| **LFM3-Omni / LFM3-2B** (`lfm3_omni`, `lfm3`) | 1 GPU (`RDNA1/2/3`, Metal) | Yes (`AVX-512` / `AVX2` / ARM64 `NEON`) | Text, Image, Video, Audio, Speech, `/v1/spotlight` (`HI2 v7.0`, canonical `HI4`, `SoloSpec`) | No (rejected) | `fp16` |
| **LiquidAI `d1-Omni-2B` / `d1-2B`** (`D1Model`: `lfm3_omni`, `lfm3_vl`) | 1 GPU (`gfx1011`, `gfx1030`, `gfx1100`, Metal) | Yes (`AVX-512` / `AVX2` / ARM64 `NEON`) | Text, Image/Video (`VCN`), Audio (`d1-Omni-2B`), `/v1/decisions` | No (rejected) | `fp16` |
| **ctxprune-small** (`modernbert`) | CPU SIMD only (auto-selected on Linux & macOS) | Yes (`--cpu-threads`) | Text (`/v1/spotlight`) | N/A | — |
| **Vektor-1** (`vektor1`) | No (`test` only) | `test vektor1` only | Text self-test | No | — |

> **Tokenizer discovery & fail-closed guard:** `hix2` discovers `tokenizer.json`, `tekken.json`, `tokenizer-compat/tokenizer.json`, native `tiktoken.model` / `tiktoken/tokenizer.model` (`#417`), embedded `meta.tokenizer_json`, or explicit `--tokenizer <path>`. When real weights lack a tokenizer, `serve` fails closed with `MissingTokenizer` (`#411`) instead of falling back to raw bytes.
> **v0.7.0 module status:** `hix2 music` and `/v1/audio/generations` expose the ACE-Music CPU reference pipeline (placeholder text embedding and PCM synthesis pending neural integration); `minimax_h3` video generation with `hw_encode` runs through `hix2 video` as a CPU reference path. `XGrammar-2` mask engine (`response_format` and constrained `tool_choice` return HTTP 501 until serving consumes masks), `LeanAttention` Stream-K, `nvme_pager` direct storage, and `EXLR8 v5` remain library/test paths.

---

## 3. Build and Packing

### Repack Checkpoints (`.hix2pack`)

`hix2` uses a single quantized weight layout on disk and in VRAM for both prefill and decode, saving ~10+ GiB on MoE checkpoints.
`hix2 serve` fetches prebuilt `.hix2pack` files from HuggingFace when available or auto-packs safetensors on first launch; legacy dual-copy `.hix2pack` files load cleanly with duplicates stripped automatically.

Repack a local checkpoint into a `128 B`-aligned, SHA-256-verified `.hix2pack` archive (defaults to `<model-dir>/model.hix2pack`):

```bash
./zig-out/bin/hix2 pack /path/to/checkpoint ./model.hix2pack --prune-safetensors
```

### Strict Zero-Eager AQL Decode & Memory Offload Tiers

```mermaid
flowchart TD
  VRAM["VRAM Weights & KV"] -->|"--ram-budget-mb > 0"| RAM["Host RAM Offload (Graph-Preserved)"]
  VRAM -.->|"Auto MoE / --moe-offload-pct"| RAM
  RAM -->|"--spill-dir (budget > 0)"| Disk["Private Disk Spill"]
```

- **Strict zero-eager decode graphs (`Hix2Formal.GraphExecProof` + `zig build verify-graph`):** Serving decode never falls back silently to eager submission. Both persistent decode megakernels and `AqlGraph` replay preserve full AQL graph capture/replay when `--ram-budget-mb > 0`, `expert_pager` (`--moe-offload-pct`), `qsa_kvstream` (`--kv-resident`), or vision/mRoPE are active.
- **Non-inclusive MoE paging & CPU cold tail:** By default (`HIX2_MOE_NON_INCLUSIVE=1`), VRAM-resident experts do not duplicate host RAM slabs, and FITQ checkpoints support dynamic MoE expert paging and AVX2/AVX-VNNI host evaluation of cold/missed experts.
- **KV disk spill** requires **both** `--ram-budget-mb > 0` and `--spill-dir` (setting `--ram-budget-mb 0` disables KV disk spill).
- **Auto MoE offload** (Inkling-2-Mini and Qwen4 when VRAM is exceeded with `--ram-budget-mb 0`) holds the offloaded expert set in host RAM; adding `--spill-dir` writes a disk copy without reducing that host RAM requirement.
- **Recommended Qwen4 serving command (`--kv-cache int8`):** `--kv-cache auto` dynamically picks `int8_per32` when it expands context capacity or avoids VRAM tightness and `fp16` when the requested `--max-seq-len` already fits in `fp16` (`resolveQwen4AutoKvMode`); pass `--kv-cache int8` explicitly to lock `int8_per32` at fixed context lengths (e.g. `128K`) for maximum concurrency headroom and Flash-Next prefill throughput (`--gpus 0,1,2,3 --kv-cache int8`).

```bash
./zig-out/bin/hix2 serve BlivionIaG/Qwen3.5-35B-A3B \
  --gpus 0 --ram-budget-mb 8192 --spill-dir /mnt/spill
```

### Build from Source

Building from source ([build.zig](../build.zig)) requires Zig `0.17.1`, AMDGPU LLVM tools (`clang`, `llvm-mc`, `ld.lld`, `llvm-objdump`, `llvm-readelf`), Python 3, and `libbpf-dev` / `linux-libc-dev` headers for the eBPF watchdog.

```bash
# 1. Native glibc binary + offline GPU kernels (-Dgpu-arch=auto) + unit tests + audits
zig build -Doptimize=ReleaseFast
zig build isa-audit
zig build cpu-isa-audit
zig build test --summary all

# 2. Target specific GPU architectures or custom toolchain paths
#    Supported -Dgpu-arch: auto | both | comma-separated gfx1011..gfx1012, gfx1030..gfx1036, gfx1100..gfx1103
zig build -Doptimize=ReleaseFast \
  -Dgpu-arch=gfx1100 \
  -Dllvm-bin=/opt/rocm/core-7.14/llvm/bin \
  -Drocm-path=/opt/rocm/core-7.14 \
  -Dbpf-clang=/usr/bin/clang

# 3. Static x86_64-linux-musl binary + distroless container image
zig build ebpf
zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl -Dcpu=x86_64_v3
docker build --target prebuilt -t hix2:distroless .
# Full source container build for RDNA3:
# docker build --build-arg GPU_ARCH=gfx1100 -t hix2:rdna3 .
```

Commits to `main` auto-build and push `ghcr.io/blivioniag/hix2:latest` (`:main`, `:sha-<short>`); tagged `v*` releases additionally publish versioned image tags and a standalone static tarball via [release.yml](../.github/workflows/release.yml).

---

## 4. CLI and Environment Reference

**Precedence:** `CLI flag > environment variable > built-in default`. Options accept `--flag value` or `--flag=value`.

### Environment Variables

- **Deployment:** `HIX2_MODEL`, `HIX2_HOST`, `HIX2_PORT`, `HIX2_GPUS`, `HIX2_HSACO_DIR`
- **HuggingFace Hub:** `HF_HOME`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_ENDPOINT`, `HF_HUB_OFFLINE` (`1` or `true`)
- **Full Reference:** See [ENV_VARS.md](./ENV_VARS.md) for all registered, unregistered, profiling, override, legacy, and external environment variables.

### `hix2 serve [<model>]` Options

| CLI Flag | Env Var | Default | Valid Values / Range | Purpose |
|---|---|---|---|---|
| `<model>` / `--model <spec>` | `HIX2_MODEL` | `null` | `org/repo` \| `hf://org/repo[@rev]` \| dir \| `.hix2pack` | Model source |
| `--revision <rev>` | — | `main` | branch, tag, or commit SHA | HuggingFace revision |
| `--cache-dir <dir>` | `HF_HOME` | `~/.cache/huggingface` | directory path | Snapshot and `.hix2pack` cache root (`/cache/huggingface` in container) |
| `--hf-token <tok>` | `HF_TOKEN` | `null` | token string | HuggingFace Hub auth token (also reads `HUGGING_FACE_HUB_TOKEN` or `$HF_HOME/token`) |
| `--offline` | `HF_HUB_OFFLINE` | `false` | flag | Resolve cached snapshot only without network access |
| `--prune-safetensors` | — | `false` | flag | Delete top-level `*.safetensors` after `.hix2pack` header opens (does not re-hash full payload; keep source backups until verified) |
| `--served-model-name <id>` | — | auto | string | Override model ID returned by `/v1/models` and completions |
| `--tokenizer <path>` | — | auto | file path | Override tokenizer path (`tokenizer.json`, `tekken.json`, or native `tiktoken.model`) |
| `--host <ip>` | `HIX2_HOST` | `0.0.0.0` | dotted IPv4 address | HTTP listener bind IP |
| `--port <port>` | `HIX2_PORT` | `8000` | `0..65535` | HTTP listener port |
| `--gpus <csv>` | `HIX2_GPUS` | `0` | 1–8 comma-separated GPU indices | GPU index or TP/PP GPU list |
| `--tp <n>` | — | auto | `1..8` | Explicit Tensor Parallel world size (must match `--gpus` / `--pp`) |
| `--pp <n>` | — | `1` | `1..MAX_PP_WORLD` | Pipeline parallel stages (`TP = num_gpus / PP`; unified `PpCoordinator` on `Qwen4`, `Mistral-5`, `Muse-Glimmer-1.5`) |
| `--pp-splits <csv>` | — | auto-balanced | comma-separated layer counts | Explicit per-stage layer counts (e.g. `14,13,13`) |
| `--pd-local` | — | `false` | flag | Single-instance intra-node SDMA PCIe PD split (`2×TP`, first half Prefill, second half Decode; zero TCP/SHM, no new `HIX2_*` env var). Incompatible with `--pp > 1` and `--kv-resident`. Milestone 1 supports `qwen4_moe` with resident `kv_pager` and `--speculator none`. |
| `--pd-transport <mode>` | — | `auto` | `auto` \| `local-sdma` \| `rdma-dmabuf` \| `zcrx-dmabuf` \| `homa` \| `tcp-uring` | PD transport backend (`auto` resolves strictly to qualified `local-sdma`). `rdma-dmabuf` (dynamic `libibverbs.so.1`), `zcrx-dmabuf` (Linux `6.15+` `io_uring zcrx`), `homa` (`IPPROTO_HOMA=146`), and `tcp-uring` (`io_uring` TCP `SEND_ZC`) are implemented as opt-in **experimental / test-later** backends behind `PdTransport`, print a startup warning banner, and fail loudly when host support or multi-node peer handshake is missing (no silent fallback; no new `HIX2_*` env var). |
| `--pd-threshold-tokens <n>` | — | `1024` | integer >= 0 | Cold text-prompt token threshold for routing to Prefill under `--pd-local` (short prompts, image requests, and warm Decode radix hits stay local on Decode). |
| `--arch <gfx...>` | — | auto | compiled arch (e.g. `gfx1030`, `gfx1100`) | Restrict runtime GPU architecture selection |
| `--backend <name>` | — | `metal` (macOS) / `kfd` (Linux) | `kfd` \| `hip` \| `metal` \| `cpu` | HAL backend (`kfd` zero-ROCm Linux, `metal` Apple Silicon, `cpu` SIMD serve/test, `hip` glibc profiler) |
| `--cpu-isa <isa>` | — | `auto` | `auto` \| `scalar` \| `avx2` \| `avx512` | Select CPU SIMD ISA for `--backend cpu` |
| `--cpu-threads <n>` | — | `0` (`auto`) | integer >= 0 | Worker threads for `--backend cpu` / ModernBERT |
| `--hsaco-dir <dir>` | `HIX2_HSACO_DIR` | `auto` | directory path | Override kernel dir (default order: on Metal, `zig-out/metallib`→`zig-out/hsaco`, falling back to `zig-out/metallib` without checking the embedded bundle; on other non-CPU backends, embedded bundle if present, else `zig-out/hsaco`→`/opt/hix2/hsaco`) |
| `--p2p <mode>` | `HIX2_P2P` | `auto` | `auto` \| `on` \| `off` | Peer-to-peer BAR transport or host-mailbox fallback |
| `--p2p-cached <mode>` | — | `auto` | `auto` \| `on` \| `off` | 3-kernel `.device_cached` `ti8_f16` `TP=4` prefill all-reduce using inter-kernel AQL `.system` barriers (no new `HIX2_*` env var). `auto`: ON on RDNA1 (`gfx101x`, `x16`, where `MTYPE_UC` throttles to `7.25 GB/s` and 3-kernel `.device_cached` hits `3.61×`), OFF on RDNA2/3+ (`gfx1030`/`gfx1100`, where `.device_uncached` is optimal on `par1-cs25` `x8` PEX switches and `MTYPE_NC/CC` regresses contended all-4 writes `1.16–2.35×`). `on`: opt-in on any `kfd_aql` `TP=4` GPU (e.g., `x16` RDNA2/3 rigs). `off`: opt-out everywhere (e.g., `x8` PEX switch / A/B fallback). Runtime guards: `world==4`, `kfd_aql`, `!host_mailbox`, `chunk >= 512 KiB`, `(chunk & 127) == 0`, `!isCapturingQueue` (zero staging VRAM allocated when OFF). |
| `--wmma <mode>` / `--no-wmma` | — | `auto` | `auto` \| `on` \| `off` | Toggle RDNA3 WMMA kernels vs Wave32 dot2/sdot4 fallback |
| `--max-seq-len <n>` | — | auto-fit per family | `>= 128` (up to model max) | Maximum context length |
| `--max-active-seqs <n>` | — | `8` | `1..64` (per-engine caps apply) | Maximum concurrent scheduler slots |
| `--prefill-chunk <n>` | — | auto | `32..4096` | Override prefill chunk size on `serve` (`deepseek41` and `hy41` only) |
| `--kv-cache <mode>` | — | `auto` | `auto` \| `fp16` \| `int8` \| `fp8-e4m3` \| `fp8-e5m2` \| `hi2-8b` \| `hi2-6b` \| `hi2-5b` \| `hi2-4b` \| `hi4-kv` | KV cache precision (`auto` selects per-family default, lossless `fp16` on DSv4.1; `fp8-*` DSv4.1 MLA only; `hi2-*/hi4-kv` all 6 families; see ladder table below) |
| `--kv-resident <tokens>` | — | `0` | integer >= 0 | VRAM KV ring tokens/layer for Qwen4 `qsa_kvstream` / Mistral-5 `dsa_kvstream` (`0` = all-VRAM) |
| `--kv-host-tokens <tokens>` | — | `0` (`auto`) | integer >= 0 | Host pinned KV mirror capacity for Qwen4 / Mistral-5 KV streaming |
| `--kv-o1 <mode>` | — | `off` | `off` \| `shadow` \| `on` | `KirKvO1` `O(1)` global KV tiering (`Muse-Glimmer` / `Mistral-5`) |
| `--kv-o1-budget <tokens>` | — | `4096` | `256..1048576` | Tier-0 exact VRAM KV token budget per seq when `--kv-o1 != off` |
| `--host-embed` / `--no-host-embed` | — | `auto` | flag | Keep token embeddings in host RAM vs VRAM (`Muse-Glimmer`, `Qwen4`, `Inkling-2`; `DeepSeek-V4.1` leaves it disabled on Metal and skips auto-sizing, and auto-enables on non-Metal backends only when RAM and residency checks pass) |
| `--cpu-tail` / `--no-cpu-tail` | `HIX2_CPU_TAIL` | `off` | flag | Opt-in lossless hybrid CPU cold-expert tail for `DeepSeek-V4.1` `FITQ 2.0` (`TP=1..8`, zero new env vars; `--no-cpu-tail` forces off even if `HIX2_CPU_TAIL=1`). Uses a hardware-signal closed-loop splitter that skips `LoanCache`/`KvLoan` HBM2 hits and auto-disables back to full GPU overlap if CPU trails GPU. Best for `200K–262K` ctx, `fp16` KV, `TP=2`, low-VRAM, or high-BW host-RAM rigs where VRAM `LoanCache` hit rate drops below `~80%`. |
| `--moe-act <mode>` | — | `a8` | `a8` \| `a16` | MoE prefill activation precision (Inkling-2-Mini only) |
| `--gpu-memory-utilization <f>` | — | `0.94` | `0.10..0.98` | Fraction of GPU VRAM used for sizing |
| `--ram-budget-mb <n>` | — | `0` | `0` or `>= TP world` (MiB) | Host RAM offload budget (Inkling-2-Mini / Qwen4 / Mistral-5; required `> 0` for KV disk spill) |
| `--moe-offload-pct <0..100>` | — | `auto` | `0..100` | Percentage of routed MoE experts to offload from VRAM (preserves AQL graphs) |
| `--spill-dir <dir>` | — | `null` | directory path | Parent directory for private disk spill (Inkling-2-Mini / Qwen4 / Mistral-5; unsupported on `lfm3_omni`) |
| `--speculator <mode>` | — | `auto` | `auto` \| `mtp` \| `dflash2` \| `dspark` \| `solospec` \| `none` | Speculative decoding mode (`auto` selects native draft weights where serve supports them: `mistral5`/`deepseek41` MTP/DSpark, `qwen4_moe` MTP or SoloSpec when `--solospec-adapter` is set, `muse_glimmer` DFlash-2 when `--dflash2-model` is set; Linux KFD `inkling2_loop` strict zero-eager serve forces `none`) |
| `--mtp-steps <mode>` | — | `auto` | `auto` \| `1` \| `2` \| `3` | MTP draft depth (`mistral5` and `deepseek41`; `auto` adapts to concurrency) |
| `--mtp-model <dir\|file>` | — | `null` | path | Companion/override MTP safetensors weights |
| `--dflash2-model <dir\|file>` | — | `null` | path | Companion DFlash-2 draft model weights |
| `--solospec-adapter <dir>` | — | `null` | directory path | NVIDIA SoloSpec LoRA adapter bundle dir (`NVlabs/SoloSpec`) |
| `--no-vision` | — | `false` | flag | Skip vision encoder weights and scratch arena (`mistral5`, `qwen4`, `lfm3`, `inkling2`) |
| `--lm-head-i8` | — | `false` | flag | Use load-time per-row symmetric INT8 `lm_head` shadow copy in LFM3 canonical `HI4` decode megakernel |
| `--allow-no-engram` | — | `false` | flag | Allow DeepSeek-V4.1 body-only execution when config sets `engram_layer_ids` |
| `--sdma` / `--no-sdma` | `HIX2_SDMA` | `off` | `0` \| `1` | Enable/disable usermode KFD SDMA DMA queues with 1 MiB hardware link-gate yielding (opt-in; RDNA1 routes `<4 MiB` copies to compute blit) |
| `--decode-qos <mode>` | — | `off` | `auto` \| `on` \| `off` | Multi-ACE realtime decode QoS & auto CU mask (serve queue split pending) |
| `--moe-ssd-cache <dir>` | — | `off` | directory path | NVMe/SSD cold MoE expert cache dir (`4 KiB` `O_DIRECT` + `io_uring` + P2PDMA probe) |
| `--spec-suffix <mode>` | — | `off` | `auto` \| `on` \| `off` | Zero-VRAM suffix automaton + token recycling cascade (serve wiring pending) |
| `--solospec-lossy-topk <u32>` | — | `0` | integer >= 0 | Cap active MoE experts during SoloSpec Pass 1 draft (`0` = full `top_k`; Pass 2 exact) |
| `--solospec-litetree <mode>` | — | `auto` | `auto` \| `on` \| `off` | Enable LiteTree head re-scoring & tree verification |
| `--solospec-block <size>` | — | `auto` | `auto` \| `4` \| `6` \| `8` \| `16` \| `32` | SoloSpec draft block size override (`auto` clamps to banked 2-pass `<= 8` when eligible) |
| `--moe-topk <1..16>` | `HIX2_MOE_TOPK` | trained `k` | `1..16` | Override active routed MoE experts per token on `qwen4_moe` |
| `--moe-token-alpha <mode>` | `HIX2_MOE_TOKEN_ALPHA` | `auto` | `auto` \| `on` \| `off` | Ebing & Glavaš (EMNLP 2026 Eq. 4) token-alpha norm rescaling (`auto` enables when `r != k_trained`) |
| `--moe-adaptive-skip <mode>` | `HIX2_MOE_SKIP_EID` | `off` | `off` \| `auto` | ACE/ASET entropy-weighted expert skipping |
| `--profile <mode>` | `HIX2_PROF` | `off` | `off` \| `step` \| `phase` \| `full` | Opt-in zero-ROCm AQL/KFD/USDT profiler & `/debug/profile` (`0.00%` overhead when `off`) |
| `--autotune <mode>` | `HIX2_AUTOTUNE` | `off` | `off` \| `calibrate` \| `bandit` | Opt-in pre-compiled kernel variant autotuner |
| `--tune-cache-dir <dir>` | `HIX2_TUNE_CACHE_DIR` | `~/.cache/hix2` | directory path | Autotune SKU JSON cache directory |
| `--steer-file <path.gguf>` | — | `null` | GGUF v3 file | Load weightle.ss GLP (`spec_version = 1–5`) steering directions (`qwen4_moe`, `mistral5`, `lfm3_omni`, `muse_glimmer`; zero overhead when unset) |
| `--steer-alpha <f32>` | — | `null` | finite float | Override GLP `glp.alpha_default` (`0.0` = no-op for `spec_version = 1–4` only; for v5 `set`/`basis`, `0.0` selects the midpoint of the positive and negative targets and still steers; default: file metadata or `1.0`) |
| `--steer-layers <spec>` | — | `null` | e.g. `12-24` or `10,12,14` | Filter active steering layers |
| `--steer-allow-hook-mismatch` | — | `false` | flag | Explicit opt-in to override `glp.hook_point` / `direction.0` conformance checks |
| `--spotlight` | — | `false` | flag | Spotlight-only mode on LFM3-Omni (skips vision/audio/speech towers for minimal VRAM) |
| `--spotlight-head <path\|dir>` | — | auto-detect sibling `spotlight_head.safetensors` | file or dir path | Load trained Spotlight sidecar head (`LFM3`, `Qwen4`, `DeepSeek-V4.1`; not loaded under `PP>1`) for calibrated `[0.0, 1.0]` `/v1/spotlight` scoring |
| `-h`, `--help` | — | — | flag | Print command usage and exit |

#### Fixed YOCO prefill with DSpine2

Full-depth prefill remains the default. To test the fixed schedule on
DeepSeek V4.1 Flash 1214 FITQ2, use four gfx1030 GPUs on KFD with FP16
KV. Set `HIX2_DS41_FITQ2_GREEDY_ORDER=1` and add these options to your
existing TP4 server command.

```sh
--preset ds41-fitq2-v620-tp4-c1 --speculator dspine2 --draft-model <dir> \
  --prefill-chunk 4096 --prefill-span 1 --approx-prefill
```

Use greedy requests. The engine keeps the original 4096-token boundaries.
It runs the first 21 layers on complete prefix chunks only when at least
2688 tokens remain for all 40 layers. Short prompts, cached prefixes and
requests ineligible for DSpine2 use full depth. The fixed schedule
overrides tail alignment, taper, shared tails, paired prefixes and KV-only
prefix execution. Verification runs one slot at a time with up to seven
proposals and one anchor. This can cost concurrent throughput.

For a parity check, keep the same prompt tokens, chunk size, model,
placement and sampler. Compare against cold full-depth greedy runs without
`--approx-prefill`. Check generated IDs and the complete target score
vector at each emitted position. Text equality alone cannot establish
bitwise parity. This opt-in path still needs qualification on each build.

#### DSpine2 verification width

On DeepSeek V4.1 Flash FITQ2 TP4 with FP16 or `hi2-8b` KV, use `--speculator dspine2 --draft-model <dir>` and [ordered verification](ENV_VARS.md#dspine2-ordered-verification). Set `"hix2_d7_min_confidence": 20` in a greedy chat completion request to try shorter verification. The field takes an integer percentage from 0 to 100. Omitting it or setting it to 0 keeps the existing width. The cap applies only to individual verification turns with the scored pick kernel and ordered FP16 or `hi2-8b` verification. Joint turns keep their own row budget even when the request sets a threshold.

The first proposal always goes to the target if the token budget allows. For each later proposal, multiply the running product by the winning softmax probability over its 1,024 corrected candidates. Stop before the first proposal that would take the product below the requested percentage. These estimates guide how many proposals to check. The target still decides all output tokens. Higher thresholds can increase the number of verification turns.

#### `--kv-cache` Tiers: Tradeoffs & Benefits (`DeepSeek-V4.1` MLA `512/64`, `0` new `HIX2_*` env vars)

Standalone `gfx1030` (`AMD Radeon Pro V620`, `sk=32`, 300 iters) + live `4× 175 W` V620 `TP=4` (`262K`, `ev_delta=0`, `zero_rocm_maps=true`, `joint_mla=true`):

| `--kv-cache` | Row bytes (`k_pe`) | vs `fp16` | `attn_us` | `SQNR_dB` / `max_abs` | Live `64K` / `256K` PF | Needles | Backend support | Best-use niche |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `fp16` *(default on DSv4.1)* | 1024 B (FP16) | 0.0% | **39.16** | ∞ / 0.0000 | — | — | All models | Lossless baseline & fastest raw attention |
| `fp8-e5m2` | **512 B** (quant) | **−50.0%** | **42.52** | 40.75 / 0.0410 | **1,408.6** / **1,338.5** | **4/4** | DSv4.1 MLA (`512/64`, non-Metal) | Fastest compressed KV (0 scales, `+10.1%` `64K` PF vs `hi2-8b`) |
| `fp8-e4m3` (`FWHT-32`) | **528 B** (quant) | **−48.4%** | **46.84** | **47.72** / **0.0088** | **1,359.7** / **1,315.3** | **4/4** | DSv4.1 MLA (`512/64`, non-Metal) | Outlier-safe balanced tier (1 `fp16` row scale; `4.89×` lower `max_abs` vs `int8`) |
| `int8` (`int8_per32`) | 576 B (int8; on DSv4.1 Metal primary rows stay FP16 w/ separate INT8 cache) | −43.8% | 50.48 | 42.25 / 0.0430 | — | — | All models | Legacy unrotated baseline |
| `hi2-8b` (`lb12`) | 608 B (FP16) | −40.6% | **52.56** | **63.37** / **0.0020** | 1,279.5 / 1,240.9 | **4/4** | All 6 families (non-Metal) | Near-lossless compressed KV (`−15.1%` faster via LDS-cached scales; `21.5×` lower `max_abs` vs `int8`) |
| `hi2-6b` | 496 B (FP16) | −51.6% | ~75–90 | ~52.7 / — | — | — | All 6 families (non-Metal) | High quality + `+32 exp/L` vs `int8` |
| `hi2-5b` | 448 B (FP16) | −56.3% | ~75–90 | ~46.5 / — | — | — | All 6 families (non-Metal) | DSv4.1 `u5` (`+44.8 exp/L`); GQA asym `K6/V4` |
| `hi2-4b` | 384 B (FP16) | −62.5% | ~65–80 | ~37.6 / — | — | — | All 6 families (non-Metal) | Maximum VRAM savings (`+57.6 exp/L` vs `int8`) |
| `hi4-kv` | 384 B (FP16) | −62.5% | ~55–68 | ~37.5 / — | — | — | All 6 families (non-Metal) | Fastest 4-bit KV (`2× v_dot8_i32_i4` on RDNA2 `has_dot8_i4`; `sdot4` fallback) |

**`k_pe` decision (`fp8-e4m3` / `fp8-e5m2`):** Quantized `k_pe` (`528 B` / `512 B`) passed all `4/4` live `64K`/`128K`/`200K`/`256K` needles on both modes, saving `64 B/row` (`−11%`) and `~3.1 µs` (`~6.5%`) over exact-FP16 `k_pe` (`592 B` / `576 B`) with only `0.34–0.78 dB` delta on strong-RoPE synthetic MLA. `hi2-8b` and `hi2-6b/5b/4b`/`hi4-kv` keep `k_pe` in exact FP16. See [`docs/specs/hi2-kv-multimode.md`](./specs/hi2-kv-multimode.md) for full details.

### `hix2 init-config <omp|freehand|pi|opencode>`

Generates local client configs for coding and agentic harnesses (`omp`, `freehand`, `pi`, `opencode`). See [HARNESSES.md](HARNESSES.md) for the full integration walkthrough, client examples, and 6-family tool/reasoning matrix.

```bash
hix2 init-config omp --url http://127.0.0.1:8000 --model qwen4-35b-a3b --spotlight-url http://127.0.0.1:8001/v1/spotlight --write
hix2 init-config pi --url http://127.0.0.1:8000 --model qwen4-35b-a3b --write
hix2 init-config opencode --url http://127.0.0.1:8000 --model qwen4-35b-a3b --write
hix2 init-config freehand --url http://127.0.0.1:8000 --model qwen4-35b-a3b --write
```

Flags: `--url <url>` (default `http://127.0.0.1:8000`), `--model <id>` (default `qwen4-35b-a3b`), `--model-profile <qwen4|hy41>` (`omp`/`pi`/`opencode`; `hy41` forces `temperature: 0`), `--spotlight-url <url>` (`omp`/`pi`/`opencode`), `--write` (atomic write under `$HOME`; refuses overwrite without `--force`), `--force`.

### `hix2 tune-experts`

Runs a balanced built-in 5-domain prompt set (code, math/reasoning, structured JSON, chat, long-context prefill) or `--corpus <file.txt|file.jsonl>` directly through `DeepSeek41Engine` (no HTTP server) and atomically writes a checkpoint-fingerprinted `hix2-expert-profile/1` JSON profile for MoE offload placement.

```bash
hix2 tune-experts --model /path/to/DeepSeek-V4.1 --gpus 0,1,2,3 [--corpus prompts.jsonl] [--out profile.json] [--max-tokens 64]
```

Flags: `--model <dir>` (required), `--gpus <csv>`, `--corpus <txt|jsonl>`, `--out <path.json>`, `--max-tokens <N>` (default `64`), `--kv-cache <fp16|int8|fp8-e4m3|fp8-e5m2|hi2-8b|hi2-6b|hi2-5b|hi2-4b|hi4-kv>`, `--host-embed` / `--no-host-embed`, `--host-vision` / `--no-host-vision`, `--ram-budget-mb <N>`, `--moe-offload-pct <0..100>`, `--gpu-memory-utilization <f>`, `--tokenizer <path>`.

### `hix2 quality`

Runs the LFM3 PPL / KL / top-1 quality gate comparing a base `.hix2pack` against a quantized `.hix2pack` (`--base`, `--quant`, `--tokenizer`, `--text`, `--gpus <N>`, plus `--target-bpw 2.75|3.0`, `--activation a16|a8`, `--gate-tier production|near`, `--bootstrap`, `--min-tokens`, `--out`). Run `hix2 quality --help` for full threshold tables.

### `hix2 pack <model-dir> [out.hix2pack]`

Repacks a safetensors directory into a `.hix2pack` archive (defaults to `<model-dir>/model.hix2pack`). Pass `--prune-safetensors` to delete top-level `*.safetensors` after `.hix2pack` header check (keep backups until payload integrity is independently verified).

This command supports the native DeepSeek-V4.1-Flash-1214 safetensors layout, with short tensor names such as `layers.*.attn.wq_a.weight` and routed/shared experts in every transformer layer. The archive preserves the indexed tensor names, dtypes, shapes, and values, including packed FP4 experts, 32×32 FP8 scale tiles, and per-row Engram scales. Configuration, tokenizer, and available generation metadata are embedded, and `--prune-safetensors` deletes only the exact archived shards recorded in `meta.source_shards`. Note that `hix2 serve` for DeepSeek-V4.1 loads directly from a safetensors directory or HF repo on both Apple Silicon Metal (`hix2-kir-metal`) and RDNA2 (`8× V620`), so retain the safetensors directory for serving.

---

## 5. HTTP API, Vision, and Metrics

### Endpoints

- `GET /health`: Returns runtime status JSON (`status`, `engine`, `backend`, `zero_rocm`).
- `GET /metrics`: Exports Prometheus gauges and counters (`text/plain; version=0.0.4`).
- `GET /debug/profile`: Opt-in JSON telemetry (per-request timelines, concurrency/async overlap, non-stalling AQL phase GPU durations, live/peak subsystem memory & radix context attribution, KFD SMI events, `io_uring` & TP skew). Returns `404 Not Found` unless started with `--profile <step|phase|full>` or `HIX2_PROF=step|phase|full`.
- `GET /v1/models`: Returns the active served model ID in OpenAI list format.
- `POST /v1/completions`: OpenAI text completions (`stream: false | true` SSE). Accepts optional `"steer_alpha": <float|null>` per-request override (`0.0` disables GLP steering for `spec_version = 1–4` only; for v5 `set`/`basis`, `0.0` selects the midpoint of the positive and negative targets and still steers).
- `POST /v1/chat/completions`: OpenAI chat completions (`stream: false | true` SSE, multimodal text, image, video, and audio). Accepts optional `"steer_alpha": <float|null>`.
- `POST /v1/messages`: Anthropic Messages API (`system`, text, base64 `image` blocks, `stream: false | true` SSE). Accepts optional `"steer_alpha": <float|null>`.
- `GET /v1/spotlight`: Capability probe (`204 No Content` when Spotlight is supported by the loaded engine, `501 Not Implemented` otherwise).
- `POST /v1/spotlight`: Zero-decode Stencil line/item scorer (`LFM3` / `LFM3-Omni` on Linux RDNA & macOS Apple Silicon `hix2-kir-metal`, `Qwen4` on Linux RDNA, `darioooooo0o/ctxprune-small` ModernBERT on CPU SIMD; `application/json`, `Content-Encoding: zstd` / `gzip`, `32 MiB` limit).
- `GET /v1/decisions` / `GET /decisions/v1/systemone` / `GET /v1/systemone` / `GET /alpha/decisions`: Capability probe (`204 No Content` when a `d1` model is loaded; `501 Not Implemented` otherwise).
- `POST /v1/decisions` / `POST /decisions/v1/systemone` / `POST /v1/systemone` / `POST /alpha/decisions`: Single-forward-pass System One decision evaluation (`d1-Omni-2B`, `d1-2B`).
- CORS preflight (`OPTIONS`) and response headers (`Access-Control-Allow-Origin`, `Access-Control-Allow-Headers`, `Access-Control-Expose-Headers: Stencil-Cost-Usd, X-Request-Id`) are enabled for coding harnesses and browser clients; see [HARNESSES.md](HARNESSES.md).

### DeepSeek V4.1 no-thinking chat history

For `/v1/chat/completions` conversations generated entirely with thinking disabled, set both `chat_template_kwargs.enable_thinking` to `false` and `chat_template_kwargs.preserve_no_think_history` to `true`. Send the original assistant text unchanged. The renderer restores the closing `</think>` delimiter that preceded each plain assistant answer during generation. This can enable prefix reuse when the corresponding KV state is still resident.

The history option defaults to `false`. Leave it off for mixed thinking modes. It skips explicit reasoning, tool calls, content arrays, empty answers and existing think markers. The top-level `enable_thinking` setting takes precedence.

### Spotlight (`/v1/spotlight`) & Decision (`/v1/decisions`) APIs

Full request/response schemas, error codes, and backend matrices are documented in [docs/guides/spotlight-and-decisions.md](guides/spotlight-and-decisions.md).

- **Spotlight (`GET/POST /v1/spotlight`):** Zero-decode Stencil line/item scorer (`application/json`, `identity`/`zstd`/`gzip`, `32 MiB` limit, returns `Stencil-Cost-Usd: 0` and `X-Request-Id: sp-<hex>`). Runs `darioooooo0o/ctxprune-small` (`ModernBertForTokenClassification`) on CPU SIMD (Linux & macOS, no GPU needed), `LFM3` / `LFM3-Omni-2B` on Linux RDNA & macOS Metal (`--spotlight`, `--spotlight-head`), and `Qwen4` on Linux RDNA.
- **Decision (`GET/POST /v1/decisions`, aliases `/decisions/v1/systemone`, `/v1/systemone`, `/alpha/decisions`):** Single-forward-pass System One evaluation (`output_tokens: 0`) for `LiquidAI/d1-Omni-2B` (text, image/video via native VCN, audio + spoken `instructions`) and `LiquidAI/d1-2B` (text, image/video via native VCN) across CPU (`AVX-512` / `AVX2` / ARM64 `NEON`), Apple Silicon Metal (`hix2-kir-metal`), and RDNA1/2/3 (`gfx1011`, `gfx1030`, `gfx1100`). Supported question types: `noul`, `choice` (single + `multiple`), `score`, `text`, `number` (pointer `Read` or 128-point `range` `Estimate`), `date`, `box`, and `boxes` (`text`, `number` `Read`, and `date` return JSON/text pointer `"span"` + optional `"path"`).

```bash
# Spotlight (ModernBERT CPU SIMD — no GPU needed)
hix2 serve darioooooo0o/ctxprune-small --host 127.0.0.1 --port 8000 --cpu-threads 8
curl -s http://127.0.0.1:8000/v1/spotlight -H 'Content-Type: application/json' \
  -d '{"state":{"task":"Fix retry test"},"source":"tests/test_retry.py","items":["def add(a, b): return a + b","AssertionError: expected OPEN got HALF_OPEN"],"questions":{"q0":{"probe":"Why did the test fail?"}}}'

# Decision API (d1-Omni-2B / d1-2B on RDNA, Metal, or --backend cpu)
hix2 serve LiquidAI/d1-Omni-2B --gpus 0 --host 127.0.0.1 --port 8000
curl -s http://127.0.0.1:8000/v1/decisions -H 'Content-Type: application/json' \
  -d '{"state":{"vendor":"Acme","total":"$42.50"},"questions":{"ok":{"type":"noul","instructions":"Is total under $100?"},"cat":{"type":"choice","instructions":"Pick category","criteria":{"hw":"Hardware","sw":"Software"}}}}'
```

### Attribution (GLP, FITQ, MoE Token-Alpha)

- **Activation Steering (`weightle.ss` GLP `spec_version = 3`):** Specification, format conventions, and [`weightle.ss`](https://weightless.msuiche.com) reference design by **Matthieu Suiche (`@msuiche`, Matt Suiche)** — [github.com/msuiche/weightless](https://github.com/msuiche/weightless) ([write-up](https://www.msuiche.com/posts/autoresearch-abliteration-without-redistributing-the-model/)), with acknowledgments to the `weightle.ss` contributors (`@mgdowd`, `@Thireus`, `@robertelee78`, `@othexmr`, `@mrexodia`, `@TysAIs`, `@loanengine99-jpg`).
- **FITQ (`Fewest-Instruction Trellis Quantization`):** Binary container specification (`FORMAT.md`, `CC-BY-4.0`) and codebooks/reference decoder (`Apache-2.0`) by **Morrowmake** ([github.com/Morrowmake/fitq](https://github.com/Morrowmake/fitq)) and contributors (`mattbelli`).
- **Test-Time MoE Top-k Scaling & Token-Alpha Rescaling:** Ebing & Glavaš — *"Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs"* (EMNLP 2026, Eq. 4, [`arXiv:2612.13386`](https://arxiv.org/abs/2612.13386)).

### Opt-In Runtime Flags (`HIX2_*`)

Quiet `BENCHMARKING.md` A/B sweeps on the `8× V620` host (`e1b5be5`) verified all opt-in runtime flags pass with canonical SHAs and `kfd_evicted_ms_delta = 0 ms`; they remain opt-in (`0` by default) to avoid non-target overhead:
- `HIX2_AQL_CHAIN=1`: Barrier-free AQL kernel chaining for `M <= 64` graphs (+0.2% TP=4 decode; within run variance).
- `HIX2_STEP_PIPELINE=1`: Overlaps host batch prep and SSE emission with in-flight GPU decode steps (+0.1% TP=4 decode).
- `HIX2_SDMA=1` (`--sdma`): Usermode KFD SDMA queues with 1 MiB hardware link-gate yielding (target for PCIe offload/KV-stream overlap; -0.3% when idle in resident mode).
- `HIX2_TWOPASS_PF=1`: Two-pass `HI2 v6` trellis-to-`int8` prefill GEMM (`HIX2_TWOPASS_PF_MIN_M=1024`, opt-in for ultra-large `M` / heavy trellis workloads).

When `--steer-file <path.gguf>` is omitted, zero steering kernels or AQL graph packets are emitted. When enabled on supported models (`qwen4_moe`, `mistral5`, `lfm3_omni`, `muse_glimmer`), `hix2` validates the GGUF v3 header, tensor SHA-256, hook point, and rank-`k` `f64` orthonormality, auto-disables decode/verify megakernels, and runs per-layer steering through the AQL graph/forward path (preserving TP replication and per-request `"steer_alpha"` overrides).

### Multimodal Media Inputs

```mermaid
flowchart LR
  In["Image / Video Input"] --> Check{"Baseline JPEG / MJPEG?"}
  Check -->|"Yes (VCN renderD*)"| VCN["VCN Zero-Copy Decode"]
  Check -->|"No / Fallback"| Host["Host Decode & Upload"]
  VCN --> ViT["Model Vision Pipeline"]
  Host --> ViT
```

- **Images:** Baseline 8-bit JPEG (VCN 3.0/4.0 zero-copy when `/dev/dri/renderD*` is available under `--backend kfd`, processed end-to-end inside `HIX2-KIR` via `hix2_kir_vision.h` / `Hix2Formal.VcnVisionProof` NV12/2x2-merge/40x40-cell kernels with zero host-side pixel repack on VCN hit, plus host fallback), 8-bit PNG (alpha composited over an 8x8 checkerboard), uncompressed 24/32-bit BMP, and binary PPM (`P6`).
- **Video (`POST /v1/chat/completions`):** MJPEG data URIs (`data:video/x-motion-jpeg`, `data:video/mjpeg`), `frames` arrays of image data URIs, and non-fragmented MP4/MOV (`data:video/mp4`, `data:video/quicktime`, `data:video/x-m4v` on LFM3-Omni with MJPEG or progressive H.264 video plus AAC-LC audio; HE-AAC decodes the AAC-LC core only; fragmented MP4s and interlaced H.264 return HTTP `422`).
- **Audio (`POST /v1/chat/completions` on LFM3-Omni):**
  - **Input:** WAV (`input_audio`, `audio_url`), resampled to 16 kHz mono.
  - **Output:** 24 kHz mono speech via `modalities` (`["text", "audio"]` or `["audio"]`). Non-streaming (`stream: false`) returns `message.audio.data` (base64 WAV with `format`, `sample_rate`, `transcript`); SSE streaming (`stream: true`) returns `delta.audio.data` (base64 little-endian `pcm16` with `format`, `sample_rate`).

#### LFM3-Omni Audio, Speech & HI4 Notes

- **Precision & quantization:** `hix2 pack` converts stock BF16 checkpoints (`LiquidAI/LFM3-Omni-2B`) to FP16 for `gfx1030`. Canonical **`HI4`** checkpoints (`quant_method: "hi4"`, `version: "hi4"` or legacy alias `"hi4-v2"`; `midrise16`, `group_size ∈ {32, 128}`, `had_block ∈ {32, 64, 128}`, optional pre-FWHT `esc_cols ≤ 16`; `"hi4-v0"`/`"hi4-v1"` rejected fail-closed) dispatch to the fused 2-kernel W4A4 pipeline (`kernels/hip/quant/hi4_fused.hip`). **`HI2 v7.0`** (`HI2BLOB7`) is also supported alongside `SoloSpec`. Canonical quantization specs live in [`BlivionIaG/hi2` (`hi2-v7.md`)](https://github.com/BlivionIaG/hi2/blob/main/docs/specs/hi2-v7.md) and [`hi4.md`](https://github.com/BlivionIaG/hi2/blob/main/docs/specs/hi4.md).
- **Audio input pipeline:** 16 kHz mono PCM → 128-bin Slaney log-mel (`n_fft=400` periodic Hann, `hop=160`, `0–8000 Hz`, `(clamp(log10(mel), min=-12.0) + 4) / 4`) → 3× stride-2 downsampler (`12.5 tok/s` `<|audio|>` tokens) → 17-layer encoder → projector.
- **Speech output pipeline:** 3-layer bidirectional Depthformer running MaskGIT (`[4, 4, 4]` over 12 codebooks of size `2017`, EOS = all `2016`; recommended `audio_temperature=0.4`, `audio_repetition_penalty=1.2`, window `64`) → LiquidCodec vocoder (`24 kHz`, `12.5 frames/s`). Interleaved generation uses `6` text / `12` audio slots. Use `--spotlight` to skip vision/audio/speech towers for minimal VRAM, or `--no-vision` / `--lm-head-i8` as needed.

### HTTP Limits and Error Codes

- **HTTP Request Defaults & Logging (`#299`):** When `max_tokens` / `max_completion_tokens` is omitted or `null` on OpenAI/Anthropic HTTP requests, `DEFAULT_API_MAX_TOKENS` defaults to **`16384`** (internal benches/tests keep `SamplingParams.max_tokens = 32`). Explicit `max_tokens: null` falls back to `max_completion_tokens` when present; oversized `max_tokens` / `top_k` clamp to `u32` max, and all engines bound generation by active `max_seq_len`. Concise 1-line `[hix2-serve] req=...` completion and error logs are enabled by default outside tests (`ServerConfig.log_requests`).
- **Limits:** `64 KiB` max headers, `64 MiB` max request body, `32` max concurrent connections.
- **`400 Bad Request`:** Malformed HTTP/JSON, invalid prompt, or headers exceeding `64 KiB`.
- **`404 Not Found`:** Unknown endpoint.
- **`413 Content Too Large`:** Request body exceeding `64 MiB`.
- **`422 Unprocessable Entity`:** Corrupt base64, unsupported/invalid media, or vision/audio input sent to a non-capable model.
- **`500 Internal Server Error`:** Engine execution failure.
- **Disconnect Cancellation:** Closing an active SSE stream immediately cancels the request and frees its KV cache blocks.

### Prometheus Metrics (`GET /metrics`)

- **Gauges:** `hix2_requests_active`, `hix2_requests_waiting`, `hix2_connections_active`, `hix2_tp_world_size`, `hix2_kv_blocks_free`, `hix2_kv_blocks_total`.
- **Requests and HTTP Counters:** `hix2_requests_completed_total`, `hix2_requests_cancelled_total`, `hix2_requests_preempted_total`, `hix2_http_errors_total{code="400|413|422|500"}`.
- **Prefix Cache Counters:** `hix2_radix_hits_total`, `hix2_radix_blocks_evicted_total`, `hix2_prefill_tokens_saved_total`, `hix2_prefill_tokens_computed_total`.
- **Execution and Speculation Counters:** `hix2_decode_steps_total`, `hix2_ragged_steps_total`, `hix2_megakernel_steps_total`, `hix2_spec_steps_total`, `hix2_spec_proposed_total`, `hix2_spec_accepted_total`.
- **Vision Counters:** `hix2_vision_calls_total`, `hix2_vcn_decodes_total`.

### Opt-In Profiling (`--profile`, `HIX2_PROF`, and eBPF Watchdog)

- **Default (`off`):** Only `.note.stapsdt` single-byte `0x90 nop` USDT markers remain in the binary (`0.00%` runtime overhead, `GET /debug/profile` returns `404`).
- **Modes (`--profile <mode>` on `serve`/`test` or `HIX2_PROF=<mode>`):**
  - `step`: Queue/TTFT/ITL timelines, step host/GPU latency (`AMDKFD_IOC_GET_CLOCK_COUNTERS` + `AmdSignal.start_ts`/`end_ts`), concurrency/ragged/`PleWorker`/`io_uring`/TP-skew stats, live+peak subsystem memory, and KFD SMI events (unprivileged).
  - `phase`: Adds non-stalling per-phase GPU durations (`embed_hc`, `hc_in`, `gdn`, `qsa`, `moe`, `lm_head`) via direct `CompletionSignal`s and interior `AqlGraph` signal patching (`replayGraphPhases`, zero extra barriers).
  - `full`: Enables all timelines, phase timestamps, `io_uring` flush ring entries, and full JSON snapshots via `GET /debug/profile` plus shutdown summary on `SIGINT`/`SIGTERM`.
  - `HIX2_QWEN4_MEGA_PROFILE=1`: Selects the profiled Qwen4 megakernel variant (`[MEGA-PROFILE]` per-block GPU cycle breakdown).
- **Kernel eBPF Probes (`zig build ebpf` -> `zig-out/ebpf/kfd_watch.bpf.o`):** Non-BTF tracepoints/kprobes (`vmscan`, `compaction`, `amdgpu_bo_*`, `io_uring_*`, `evict_process_queues_cpsch`, `ttm_bo_evict`) verified at compile/test time (`test ebpf`), with zero `libbpf` or ROCm runtime dependencies in `hix2`. Unprivileged userspace mode works with `CapEff=0`; attaching kernel eBPF programs externally (`bpftrace`/`bpftool`) requires `CAP_BPF` + `CAP_PERFMON` (or `CAP_SYS_ADMIN`). See [`ebpf/kfd_watch.bpf.c`](../ebpf/kfd_watch.bpf.c) and [`src/sched/prof.zig`](../src/sched/prof.zig).

---

## 6. Diagnostics (`test` and `bench`)

Run diagnostic or benchmark suites via `hix2 test <suite...> [options]` or `hix2 bench <suite...> [options]`.
`test` accepts all `serve` options plus `--iters <n>` (default `200`), `--prefill-len <n>` (default `16384`), `--prefill-chunk <32..4096>`, `--ref <path>`, `--golden-dir <dir>`, `--vision-golden-dir <dir>`, `--video-golden-dir <dir>`, `--audio-golden-dir <dir>`, and `--speech-golden-dir <dir>`. Run `test vektor1` separately from `test loader` and `test hf` (combining them skips `test vektor1`).
`bench` accepts the model and hardware options (`--model`, `--revision`, `--cache-dir`, `--hf-token`, `--offline`, `--tokenizer`, `--gpus`, `--arch`, `--backend`, `--cpu-isa`, `--cpu-threads`, `--hsaco-dir`), plus `--iters <n>`, `--prefill-len <n>`, and `--profile` for `bench lfm3` (`attn`, `decode-l3`, `sched`, and `16k1k` run fixed workloads).

| Subcommand / Suite | Scope | Key Companion Options |
|---|---|---|
| `test smoke` | Doorbell ping, Hadamard, and quantized GEMV kernel checks | `--backend`, `--gpus`, `--iters` |
| `test layer0`, `decode`, `contract` | Inkling-2-Mini layer-0, megakernel decode, and determinism parity | `--gpus`, `--iters`, `--ref` |
| `test prefill`, `concurrency`, `spec`, `vision` | Inkling-2-Mini prefill, multi-sequence decode, speculative verify, and VCN vision | `--gpus`, `--prefill-len`, `--prefill-chunk`, `--ref` |
| `test graphs`, `vpage`, `kv-offload`, `moe-offload`, `hi2v5`, `hi2-v7` | Graph capture, paging, KV/MoE offload, HI2 v5.0/v6.x, and HI2 v7.0 (`HI2BLOB7`) kernel suites | `--gpus` |
| `test iq4`, `fitq`, `fitq2` | GGUF `IQ4`, FITQ v1, and FITQ 2.0 kernel/conformance suites | `--gpus` |
| `test deepseek-mxfp`, `deepseek-mxfp-moe`, `deepseek41`, `deepseek41-trellismx`, `deepseek-engram-mtp` | DeepSeek-V4.1 dense MXFP, routed-expert MXFP4/MXFP8, full Metal/KFD ops, TrellisMX, and NVMe Engram + DSpark MTP parity suites | `--backend kfd\|metal`, `--gpus <id>`, `--model` |
| `test mistral5`, `mistral5-vision`, `glimmer` | Mistral-5-Nano (ops/vision) and Muse-Glimmer-1.5 kernel/parity suites | `--gpus`, `--model` |
| `test real-inkling2` | Full Inkling-2-Mini real-weight acceptance suite | `--gpus`, `--model`, `--tokenizer`, `--ref` |
| `test loader`, `hf [<org/repo>]` | Safetensors / `.hix2pack` / tokenizer and HuggingFace Hub resolution checks | `--model`, `--tokenizer`, `--revision`, `--cache-dir`, `--hf-token`, `--offline` |
| `test server` | End-to-end `io_uring` HTTP/SSE loopback suite | `--gpus` + `serve` options |
| `test p2p`, `tp` | Multi-GPU peer-to-peer all-reduce and TP parity | `--gpus <id,id,...>` (required), `--model` |
| `test ebpf` | eBPF watchdog ELF, `MEMLOCK`, and compaction sysctl checks | `--gpus` |
| `test qwen4`, `qwen4-e2e`, `qwen4-vision`, `qwen4-megakernel`, `qwen4-tp`, `real-qwen4` | Qwen4 kernel, E2E, vision (`--model <local-hf-dir>`), megakernel, TP (`--gpus <id,id,...>`), and real-weight suites | `--gpus`, `--model`, `--golden-dir`, `--max-seq-len`, `--kv-cache` |
| `test lfm3`, `lean-attn` | LFM3-Omni kernel ops/golden fixtures (golden checks require `--model` + a golden dir) and Lean attention checks | `--gpus`, `--backend`, `--model`, `--*-golden-dir` |
| `test vektor1` | Vektor-1 CPU SIMD self-tests and decode microbenchmark (no GPU required) | `--cpu-isa`, `--cpu-threads` |
| `bench attn`, `decode-l3`, `sched`, `16k1k` | Fixed workloads: `attn` (`16K`/`32K`/`128K`, 5 iters), `decode-l3` (`16K`–`128K`, 10 iters), `sched` (`2K` context), `16k1k` (`16,384` prefill + `1,024` decode) | `--gpus` |
| `bench lfm3`, `deepseek41`, `hi4` (`hi4-v2`), `metal-media` | Prefill/decode latency and per-op breakdown (`deepseek41` supports `--allow-no-engram`), canonical `HI4` microbench, and Metal media bench | `--model`, `--prefill-len`, `--iters`, `--profile`, `--backend`, `--gpus` |
| `bench qwen4-kernels`, `mistral5-kernels`, `glimmer-kernels`, `deepseek41-kernels`, `deepseek41-mega` | Standalone kernel & megakernel microbenchmark suites (non-qualification; see `BENCHMARKING.md`) | `--gpus`, `--iters`, `--wmma` |

---

## 7. Host Setup and Troubleshooting

- **Zero KFD evictions:** Set `RLIMIT_MEMLOCK=unlimited` (via `/etc/security/limits.d/` on host or `--ulimit memlock=-1:-1` in Docker) and run `sysctl -w vm.compact_unevictable_allowed=0`.
- **Resizable BAR (`Above 4G Decoding`):** Enable in host BIOS; small-BAR GPUs fall back to GPU blit staging, while multi-GPU peer-to-peer requires direct BAR mapping.
- **Docker `io_uring` `Operation not permitted`:** Pass `--security-opt seccomp=unconfined` (or a custom seccomp profile permitting `io_uring_setup` and `io_uring_enter`).
- **Container `/dev/kfd` or `/dev/dri/renderD*` permission denied:** Pass numeric host GIDs with `--group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)"`.
- **Multi-GPU selection:** Pass homogeneous GPU indices explicitly via `--gpus`; all GPUs in a multi-GPU run must share the same architecture, and runtime discovery filters to architectures compiled via `-Dgpu-arch`.
- **Profiling with `rocprofv3` / `rocgdb`:** Use a native glibc build (`zig build -Doptimize=ReleaseFast`) with `--backend hip`; static `musl` and distroless builds omit HIP support.
