# hix2

Bare-metal Zig 0.17.1 inference engine for AMD RDNA1/2/3 GPUs and Apple Silicon (`hix2-kir-metal`) — no ROCm runtime required on Linux.

Serves **Mistral-5-Nano**, **Muse-Glimmer-1.5**, **Inkling-2-Mini**, **Qwen4**, **LFM3-Omni**, **DeepSeek-V4.1** (`Metal`), **LiquidAI `d1-Omni-2B` / `d1-2B`** (Decision API), and **`ctxprune-small`** (Spotlight) over unified OpenAI (`/v1/chat/completions`, `/v1/completions`), Anthropic (`/v1/messages`), Stencil Spotlight (`/v1/spotlight`), and System One Decision (`/v1/decisions`) HTTP/SSE APIs.

## Highlights

- **No ROCm runtime:** Talks directly to Linux `/dev/kfd`. Ships as a `17MB` static binary or `28.9MB` distroless container.
- **Fast RDNA1/2/3 & Apple Silicon execution:** Ahead-of-time Wave32 `HIX2-KIR` kernels (`kTargetArch`), persistent decode megakernels, AQL graph cache, peer-to-peer `TP=1, 2, 4`, and native `hix2-kir-metal` (Metal 4 / NAX).
- **Unified HTTP engine:** Linux `io_uring` server for generation, zero-decode **Spotlight** (`/v1/spotlight`) and single-pass **Decision** (`/v1/decisions`) APIs, RadixTree prefix caching, memory offload, and hardware VCN 3.0/4.0 JPEG/MJPEG decode.
- **CPU SIMD backend:** Built-in `--backend cpu` (`AVX-512` / `AVX2` / ARM64 `NEON`) for GPU-free serving (`ctxprune-small`, `LFM3`, `d1`) and diagnostics.

## Architecture

![hix2 architecture: OpenAI/Anthropic clients reach the io_uring HTTP server and continuous batch engine, which own the RadixTree and paged KV caches, DSpark speculator, P2P TP group and eBPF KFD watchdog before the KFD AQL device HAL dispatches Wave32 .hsaco kernels and VCN media decode in one process without ROCm](docs/assets/hix2-architecture-light.svg#gh-light-mode-only)
![hix2 architecture: OpenAI/Anthropic clients reach the io_uring HTTP server and continuous batch engine, which own the RadixTree and paged KV caches, DSpark speculator, P2P TP group and eBPF KFD watchdog before the KFD AQL device HAL dispatches Wave32 .hsaco kernels and VCN media decode in one process without ROCm](docs/assets/hix2-architecture-dark.svg#gh-dark-mode-only)

The full component map, including the eBPF watchdog, weight loader, prefix and KV caches, speculator and media path. Execution sequences are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Supported Models & Hardware

| Model | Modalities | GPU Serve | CPU Diagnostics |
|---|---|---|---|
| **Mistral-5-Nano** (`95B-A7B`, `HI2 v6.2 + QAD` + native `MXFP4` + graphed/batched MTP + `dsa_kvstream` + Radix Prefix Cache + VCN Pixtral Vision + `GLP v1–v4`) | Text, Image | 1, 2, or 4 GPUs (`TP=1, 2, 4` P2P) | — |
| **Muse-Glimmer-1.5** (`30B`, `FITQ` + `DFlash-2` `block_size=16` + `GLP`) | Text | 1 GPU (`gfx1030` / `gfx1100`) | — |
| **DeepSeek-V4.1** (`HI2 v6.x` `2.8bpw` QAD + native `MXFP4`/`MXFP8`, NVMe lossless MXFP8 Engrams layers `1` & `14`, DSpark MTP, sparse MLA `262K`) | Text | Apple Silicon Metal (`M5U`; RDNA2 `8× V620` serve in-flight in `#218`) | `pack` / `test deepseek-mxfp*` / `test deepseek-engram-mtp` |
| **Inkling-2-Mini** (`HI2 v4.1` + DSpark) | Text, Image, MJPEG | 1–8 GPUs (`TP=1, 2, 4` P2P; `RDNA1/2/3`) | — |
| **Qwen4** (`HI2 v5` / `v6.0` / `v6.1` + `FITQ` + MTP / DFlash2 / SoloSpec + GLP v1–v4 + VCN Vision + `--moe-topk` + `/v1/spotlight`) | Text, Image, MJPEG | 1, 2, or 4 GPUs (`RDNA1/2/3`) | — |
| **Qwen4** (`GGUF IQ4`) | Text | 1 GPU | — |
| **LFM3-Omni / LFM3-2B** (`+ GLP v1–v4`, SWA ring `256K`, `/v1/spotlight` + `--spotlight-head`) | Text, Image, Video, Audio, Speech | 1 GPU (`RDNA1/2/3` & Apple Silicon Metal) | `serve` (`--backend cpu`: `AVX-512` / `AVX2` / ARM64 `NEON`) / `test` / `bench` |
| **LiquidAI `d1-Omni-2B` / `d1-2B`** (`D1Model`, `/v1/decisions`) | Text, Image, Video (`VCN`), Audio (`d1-Omni-2B`) | 1 GPU (`gfx1011`, `gfx1030`, `gfx1100`, Metal) | `serve --backend cpu` (`AVX-512` / `AVX2` / ARM64 `NEON`) / `test lfm3` |
| **ctxprune-small** (`ModernBertForTokenClassification`) | Text (`GET/POST /v1/spotlight`) | CPU SIMD (`--backend cpu` auto-selected on `macOS` & `Linux`, no GPU needed) | `zig build modernbert-test` |
| **Vektor-1** | Text self-test | — | `test vektor1` |

- **RDNA2 (qualified):** `gfx1030`–`gfx1036` — verified on Radeon PRO V620 (`TP=1, 2, 4`, VCN 3.0).
- **RDNA3 (qualified):** `gfx1100`–`gfx1103` — verified on RX 7900 XTX (WMMA prefill/ViT, L3 RAST, VCN 4.0).
- **RDNA1 (experimental):** `gfx1011` (Navi 12 / `4× Radeon Pro V520` / `BC-160`, `36` CUs, `8 GiB` HBM2; `HIX2-KIR` `kTargetArch` with verified `v_dot2_f32_f16` / `v_dot4_i32_i8`; build via `-Dgpu-arch=gfx1011` or default `:latest` image) — verified on `Qwen4` (`TP=4`/`TP=2` `262K`), `Inkling-2-Mini` (`TP=4`/`TP=2` + `--host-embed` + DSpark + `262K`), `LFM3` / `LFM3-Omni` (SWA ring `256K`), and `d1-2B` / `d1-Omni-2B`; `gfx1010` / `gfx1012` remain unverified.
- **Apple Silicon (`hix2-kir-metal`, macOS):** Native Metal 4 / NAX backend verified on `M4 Pro` (`LFM3-2B`, Spotlight `/v1/spotlight`, `d1`) and `M5 Ultra` (`DeepSeek-V4.1` `HI2 v6.2` `2.8 bpw` + native `MXFP4`/`MXFP8`, NVMe Engrams, DSpark MTP `262K`).
- **Observability:** Opt-in `--profile <step|phase|full>` + `/debug/profile` JSON telemetry and 13-probe zero-overhead eBPF KFD/vmscan watchdog (`0.00%` impact when `off`).
- **Host OS:** Linux `x86_64` with `/dev/kfd`, `/dev/dri`, and `RLIMIT_MEMLOCK=unlimited`.
- **Build deps:** Zig `0.17.1`, AMDGPU LLVM/clang toolchain, Python 3.

## Quick Start

### Container

```bash
KFD_GID="$(stat -c '%g' /dev/kfd)"
DRI_GID="$(stat -c '%g' /dev/dri/renderD128)"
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

`:latest` ships multi-arch kernels for `gfx1011,gfx1030,gfx1100` (override with `--build-arg GPU_ARCH=...` for a single target).

### Build from Source

```bash
zig build -Doptimize=ReleaseFast                 # auto-detect arch, or -Dgpu-arch=both
zig build isa-audit && zig build cpu-isa-audit
zig build test --summary all
```

### Serve & Query

```bash
# Serve Mistral-5-Nano-95B-A7B (TP=4 HI2 v6.2 3.9bpw + Vision, 262K, int8 KV, graphed/batched MTP)
./zig-out/bin/hix2 serve BlivionIaG/Mistral-5-Nano-95B-A7B-HI2-v6.2-3.9bpw --gpus 0,1,2,3 --kv-cache int8 --max-seq-len 262144

# Serve Mistral-5-Nano-95B-A7B on TP=2 (text-only 3.9bpw pack, 262K w/ dsa_kvstream host-RAM KV)
./zig-out/bin/hix2 serve /path/to/mistral5_text_only.hix2pack --gpus 0,1 --kv-cache int8 --kv-resident 65536 --max-seq-len 262144

# Serve Qwen3.8-Flash-Next (TP=4 HI2 v6.1, int8 KV, zero-eager AQL graphs + MTP)
./zig-out/bin/hix2 serve /path/to/Qwen3.8-Flash-Next-HI2-3.9bpw --gpus 0,1,2,3 --kv-cache int8

# Serve Qwen4-35B-A3B (TP=1 HI2 v6, int8 KV, zero-eager AQL graphs + MTP)
./zig-out/bin/hix2 serve /path/to/Qwen4-35B-A3B-hi2-v6-4bpw --gpus 0 --kv-cache int8

# Serve Qwen4-35B-A3B on dual-RDNA1 (TP=2, 2× 8 GiB gfx1011, 262K auto host_embed + qsa_kvstream + MoE offload)
./zig-out/bin/hix2 serve /path/to/Qwen4-35B-A3B-HI2-4bpw.hix2pack --tokenizer /path/to/tokenizer.json --gpus 0,1 --no-vision --kv-cache int8

# Direct from HuggingFace Hub (auto-packs .hix2pack)
./zig-out/bin/hix2 serve BlivionIaG/Inkling-2-Mini-HI2-3.5bpw --prune-safetensors --gpus 0

# Direct from GGUF IQ4 (auto-packs .gguf.hix2pack) or FITQ (.fitq served directly)
./zig-out/bin/hix2 serve /path/to/Qwen4-35B-A3B-UD-IQ4_NL.gguf --gpus 0 --kv-cache int8
./zig-out/bin/hix2 serve /path/to/Qwen4-35B-A3B.fitq --gpus 0 --kv-cache int8

# Or pre-pack locally
./zig-out/bin/hix2 pack /path/to/checkpoint /tmp/model.hix2pack --prune-safetensors
./zig-out/bin/hix2 serve /tmp/model.hix2pack --gpus 0 --kv-cache int8 --port 8000

# Serve DeepSeek-V4.1 on Apple Silicon Metal (HI2 v6.2 2.8bpw or native MXFP4/MXFP8 + NVMe Engrams + DSpark MTP)
./zig-out/bin/hix2 serve /path/to/DeepSeek-V4.1-Flash-1214-HI2-2.8-M5U-qad --max-seq-len 262144 --speculator auto

# Serve Spotlight (/v1/spotlight): ModernBERT ctxprune-small on CPU SIMD, or LFM3-Omni + sidecar head
./zig-out/bin/hix2 serve darioooooo0o/ctxprune-small --port 8000 --cpu-threads 8
./zig-out/bin/hix2 serve LiquidAI/LFM3-Omni-2B --gpus 0 --spotlight --spotlight-head spotlight_head.safetensors --port 8000

# Serve System One Decision API (/v1/decisions) on GPU (RDNA / Metal) or CPU SIMD
./zig-out/bin/hix2 serve LiquidAI/d1-Omni-2B --gpus 0 --port 8000
./zig-out/bin/hix2 serve LiquidAI/d1-2B --backend cpu --cpu-threads 8 --port 8000
```

```bash
# Query the server (match "model" to the active id returned by GET /v1/models)
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-UD-IQ4_NL.gguf","max_tokens":64,"messages":[{"role":"user","content":"Hello hix2"}]}'
```

Subcommands: `serve`, `pack`, `test`, `bench`, `quality`. CLI flags override env vars; see [docs/MANUAL.md](docs/MANUAL.md) and [docs/SPOTLIGHT_AND_DECISIONS.md](docs/SPOTLIGHT_AND_DECISIONS.md).

## Measured Performance

Verified with `0B` register scratch, `0 ms` KFD evictions, and no ROCm libraries loaded.

| Workload | V620 (`gfx1030`) / Target | RX 7900 XTX (`gfx1100`) | Notes |
|---|---:|---:|---|
| **DeepSeek-V4.1 (`HI2 v6.2 2.8bpw`, `M5U` Metal, `262K`)** `BENCHMARKING.md` (NVMe Engrams + DSpark MTP) | **`42.87 / 36.93 tok/s`** `math512/code512` (`37.00 / 36.97` MTP off) · **`1,643 / 1,504 / 1,361 / 1,225 / 1,144 tok/s`** cold pf `16K/64K/128K/200K/256K` · **`41.26 / 38.54 / 45.90 / 32.23 / 41.87 tok/s`** `16K–256K` dec (`33.45` `256K` MTP off) | — | Apple M5 Ultra (`hix2-kir-metal`, `PR #226` Wave 5, `222.7 GiB` unified VRAM), DSpark `58.74%` accept (`3.110 tok/step`), `128K/200K/256K` needles pass, `c4_4k` `28.74` agg, mixed `1,361 PF / 21.44 dec` (V620 `TP=8` runtime in-flight in `#218`) |
| **Mistral-5-Nano (`HI2 v6.2 3.9bpw + Vision`, `TP=4`, `262K`)** `BENCHMARKING.md` (`int8`/`fp16` KV, MTP) | **`105.47 / 98.42 tok/s`** `math512/code512` `int8` (`itl_p50 15.89/16.01 ms`; **`103.56 / 102.61`** `fp16`; **`72.63 / 72.51`** MTP off) · **`4,219 / 3,547 / 2,985 / 2,651 tok/s`** cold pf `64K/128K/200K/256K` · **`96.53 / 88.03 / 80.08 / 76.75 tok/s`** `64K–256K` dec (`int8`) · **`128.68`** `c4_4k` agg (`44.97` per-req) | — | `PRs #183–#190` (`c086b6c`), 4× V620 ABBA `2×2` (`A1/B1/B2/A2`), `128K/200K/256K` needles pass, mixed `3,037 PP / 53.61 dec` (`fp16` `during_pf` ITL p50 `134.38 ms`, `stalls=0`), Radix warm TTFT `637.8 / 624.2 ms` (`64K/128K`, `26x/60x`), `dsa_kvstream` `16,506 MiB/rank` (`int8`), VCN JPEG `0.89 ms`, `evicted=0 ms` |
| **Mistral-5-Nano (`HI2 v6.2 3.9bpw` text-only, `TP=2`, `262K`, `dsa_kvstream`)** | **`65.96 tok/s`** `math512` · **`1,548.0 tok/s`** `256K` cold pf · **`53.37 tok/s`** `256K` dec (`int8`, `1.28M` tok pool); **`1,541.6 / 49.41 tok/s`** `fp16` (`333K` tok pool) | — | `PR #187` (`5b931c0`, pre-`#190` decode opts), 2× V620, `--kv-resident 65536` (`99.82%` hit), `256K` needle pass, `evicted=0 ms` (vision `51 GiB` pack requires `TP=4`) |
| **Qwen3.8-Flash-Next (`HI2 v6.1 3.9bpw`, `TP=4`)** `BENCHMARKING.md` (`int8` KV, MTP) | **`186.42 / 128.70 tok/s`** `math512/code512` · **`4,992 / 4,870 / 4,696 tok/s`** cold pf `16K/64K/128K` · **`67.31`** `c4_4k` agg (`51.36` per-req, `p95 120.85 ms`) | — | `PRs #174–#179` (`e1b5be5`), 4× V620 (`4,5,6,7`), `--kv-cache int8` (`kv=int8_per32`), `verify_mega=true`, mixed `1,297.63 PP / 55.57 dec` (`p95 86.84 ms`, `stalls=0`, `evicted=0 ms`) |
| **Qwen4-35B-A3B (`HI2 v6 4bpw`, `TP=1`)** `BENCHMARKING.md` (`int8` KV, MTP) | **`107.83 / 84.80 tok/s`** `math512/code512` · **`3,344 / 3,258 / 3,167 tok/s`** cold pf `16K/64K/128K` · **`51.50`** `c4_4k` agg (`50.24` per-req, `p95 88.32 ms`) | — | `PRs #174–#179` (`e1b5be5`), V620 (`--gpus 4 --kv-cache int8`), `16K/64K/128K dec=86.49/75.91/100.33`, mixed `865.20 PP / 35.94 dec` (`p95 71.70 ms`, `stalls=0`, `evicted=0 ms`) |
| **Qwen4-35B-A3B (`HI2 v6 4bpw`, `TP=1`, `--speculator none`)** | **`65.49 / 65.38 tok/s`** `math512/code512` · **`3,403 / 3,306 / 3,232 tok/s`** cold pf `16K/64K/128K` · **`26.17`** `c4_4k` agg (`29.72` per-req, `p95 57.36 ms`) | — | `PRs #174–#179` (`e1b5be5`), same V620 without spec decode (`mixed 526.92 PP / 18.38 dec`, `p95 55.64 ms`, `stalls=0`, `evicted=0 ms`) |
| **Qwen4-35B-A3B (`GGUF UD-IQ4_NL`, `TP=1`)** `BENCHMARKING.md` suite | **`115.72 / 78.29`** `math512/code512` (`63.66/65.38` MTP off) / **`1,711 / 1,687 / 1,669 tok/s`** cold pf `16K/64K/128K` | — | `PR #149` (unified `IQ4` HIX2-KIR, `int8` KV, vs `llama.cpp` `59.37` dec & `1,384/952/669` pf, `128K` needle pass), `evicted=0 ms` |
| **Qwen4-35B-A3B (`HI2 v5 4bpw`, `TP=4` on `4× gfx1011` Navi 12 `8 GiB`, `262K`)** `BENCHMARKING.md` (`int8`/`fp16` KV, MTP) | **`105.20 / 90.75 tok/s`** `math512/code512` `int8` (**`105.35 / 95.40`** `fp16`; **`87.07 / 87.53`** MTP off) · **`3,377 / 3,186 / 2,975 / 2,831 tok/s`** cold pf `64K/128K/200K/256K` (`int8`, `2,858–2,210` `fp16`) · **`69.50 / 57.26 / 46.96 / 43.12 tok/s`** `64K–256K` dec (`int8`) · **`69.22 / 75.55`** `c4_4k` agg (`int8`/`fp16`) | — | Experimental `gfx1011` (`PR #206`), `4× V520/BC-160` ABBA `2×2` (`host_embed=true`, `qsa_kvstream`, `moe_offload=0`, `megakernel=true`, `v5_bm64_bn128`), vision-kept `int8` `107.37/93.78` dec & `2,143 tok/s` `256K` pf, all `128K/200K/256K` needles pass, `mixed` `0` stalls, `evicted=0 ms` |
| **Qwen4-35B-A3B (`HI2 v5 4bpw`, `TP=2` on `2× gfx1011` Navi 12 `8 GiB`, MoE offload, `262K`)** `BENCHMARKING.md` (`int8`/`fp16` KV, MTP) | **`70.02 / 53.22 tok/s`** `math512/code512` `int8` (**`65.19 / 54.97`** `fp16`; **`47.45 / 45.05`** MTP off) · **`737.4 / 735.3 / 714.4 / 702.7 tok/s`** cold pf `64K/128K/200K/256K` (`int8`, `630.8–615.9` `fp16`) · **`38.77 / 32.37 / 26.77 / 24.10 tok/s`** `64K–256K` dec (`int8`) · **`13.50 / 11.83`** `c4_4k` agg (`int8`/`fp16`) | — | Experimental `gfx1011` (`PR #221`), `2× V520/BC-160` ABBA `2×2` (`host_embed=true`, `qsa_kvstream`, `pool=3,071 MiB/rank`, `chunk=1024`), vision-kept `int8` (`198K` auto) `62.98/47.24` dec & `128K` needle pass, all `128K/200K/256K` needles pass, `evicted=0 ms` |
| **Qwen4-35B-A3B (`HI2 v5 4bpw`)** decode `c=1` (`T=0`) | **`87.9 tok/s`** (`11.38 ms/tok`; `14.18 ms/tok` `NO_MEGA`) | **`160.4 tok/s`** (`6.23 ms/tok`; `8.51 ms/tok` `NO_MEGA`) | `PR #95` ABBA, `0/34` diffs, `evicted=0 ms` |
| **Qwen4-35B-A3B** MTP Spec Decode (`v5` / `v6.0`) | **`113.18 tok/s`** `K=2` (`8.84 ms/tok`, `1.31x`) / **`74.92 tok/s`** `v6.0` | **`212.58 tok/s`** `K=3` (`4.70 ms/tok`, `1.30x`; `K=2` `211.7`) | `PR #90` (`7265c5d`), `64/64` exact greedy, `0 ms` evict |
| **Qwen4-35B-A3B (`4bpw`)** cold prefill `4K / 16K / 32K` | **`2,910 / 2,744 / 2,712 tok/s`** (`1.37s / 5.79s / 11.73s` TTFT) | **`6,531 / 5,913 / 5,673 tok/s`** (`0.63s / 2.75s / 5.73s` TTFT) | `PR #95` ABBA, `int8` KV, `evicted=0 ms` |
| **Qwen4-35B-A3B (`4bpw`)** warm Radix `16K` | **`0.148s` TTFT** (`108,685 tok/s` eff) | **`0.085s` TTFT** (`190,845 tok/s` eff) | `15,872+256` tokens, `int8` KV |
| **Qwen4-35B-A3B (`4bpw`)** serve `warm4k c=2 / c=4` agg | **`109.6 / 185.6 tok/s`** (`18.65 / 36.56 ms` p95) | **`185.8 / 342.6 tok/s`** (`10.84 ms` p95 `c=2`) | `PR #95` ABBA, `int8` KV; mixed `1dec/2dec` ITL `17.20 / 19.90 ms`, `1.24s / 1.28s` `4K` TTFT |
| **Inkling-2-Mini (`3.5bpw`)** decode `L=512` `T=0.7` | `56.71 tok/s` | `97.75 tok/s` | `42.03` / `64.04 tok/s` at `98K` `int8` KV |
| **Inkling-2-Mini (`3.5bpw`)** `TP=1 / 2 / 4` `2K` | `44.2` / `52.1` / `57.8 tok/s` | — | `24.1` / `13.0` / `7.4 GiB` per GPU |
| **Inkling-2-Mini** `128K` shared-prefix `c=8` | **`87.91 tok/s`** `fp16` (`1.56x`) / **`87.91`** `i8` (`1.61x`) | `75.77 tok/s` `fp16` / `74.55` `i8` | `PR #83` (`637a582`) L3 MQ; `c=4`: `65.23 / 63.38 tok/s` (`1.57x`); `16K dspark` `1.74–2.41x` |
| **Inkling-2-Mini (`3.5bpw`)** `--moe-act a16` cold prefill | **`1,206.6 / 1,184.8 tok/s`** (`4K / 16K`) | — | `PR #82` (`08774f5`) tiled `W3.5A16` MoE GEMM, `3.12–3.14x` vs batched A16 (`72–73%` of `W3.5A8`) |
| **Inkling-2-Mini (`HI2 v4.1 3.5bpw`, `TP=4` on `4× gfx1011` Navi 12 `8 GiB`, `262K`)** `BENCHMARKING.md` (`int8` KV) | **`64.83 / 65.04 tok/s`** `math512/code512` · **`1,392.6 / 1,222.6 / 1,055.6 / 960.9 tok/s`** cold pf `64K/128K/200K/256K` · **`55.25 / 42.39 / 32.80 tok/s`** `16K/64K/128K` dec · **`42.80`** `c4_4k` agg | — | Experimental `gfx1011` (`PR #224`), `4× V520/BC-160`, vision-kept `moe_offload=0` (`megakernel=true`, `chunk=768`), all `64K–256K` needles pass, `mixed` `16.53 tok/s`, `evicted=0 ms` |
| **Inkling-2-Mini (`HI2 v4.1 3.5bpw`, `TP=2` on `2× gfx1011` Navi 12 `8 GiB`, MoE offload, `262K`)** `BENCHMARKING.md` (`int8` KV) | **`10.75 / 8.92 tok/s`** `math512/code512` · **`407.1 / 385.8 / 357.9 / 339.4 tok/s`** cold pf `64K/128K/200K/256K` · **`8.78`** `c4_4k` agg | — | Experimental `gfx1011` (`PR #224`), `2× V520/BC-160` `--no-vision`, auto `host_embed=true` (`883 MiB` freed/rank), `pool=1,498 MiB/rank`, `chunk=1024`, AQL wave-graph `c=4`, all `64K–256K` needles pass, `evicted=0 ms` |
| **Prefill / Attention** `128K` attn & 48v prefill | `38.265 ms`; `1,990.6 tok/s` (`1K`) | `28.365 ms` (`29.02 TF`); `2,741.5 tok/s` (`16K`) | `fp16` |
| **LFM3-Omni** `1K` ctx & serving | **`7,815 tok/s`** pf; **`99.0 tok/s`** dec (`97.3` `c=1`) | **`23,304 tok/s`** pf; **`234.6 tok/s`** dec (`230.3` `c=1`; **`957.3`** `c=8` agg) | `PR #92` (`d2ab1d9`), speech `3.11x` V620 / `5.47x` XTX, `0 ms` evict |
| **DSpark Speculative Draft** `32K` vocab `K=2..7` | `2.774–3.199 ms` (`2K`) / `8.621–9.028 ms` (`128K`) | — | Lossless greedy |
| **Vision & VCN 3.0** `640×640` JPEG + 23L ViT | `0.64 ms` VCN (`2.79x` vs PNG); `52.48 ms` ViT | Qwen4 ViT `cos=0.999994` | Zero-copy `dma-buf` |
| **CPU SIMD (`AVX2`)** `Vektor-1-132M` | `209.17 tok/s` (EPYC) / `216.29 tok/s` (5800X3D, 8T) | — | No GPU |

Full receipts and methodology: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Docs

- [docs/MANUAL.md](docs/MANUAL.md) — CLI flags, env vars, API endpoints, metrics, troubleshooting
- [docs/SPOTLIGHT_AND_DECISIONS.md](docs/SPOTLIGHT_AND_DECISIONS.md) — Unified Spotlight (`/v1/spotlight`) & System One Decision (`/v1/decisions`) API reference
- [docs/spotlight_architecture.md](docs/spotlight_architecture.md) — Spotlight 3-tier architecture, retrieval-head kernels, and sidecar head training
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — HAL, `/dev/kfd` AQL, HI2 layout, megakernel, P2P TP
- [docs/KIR_SPEC.md](docs/KIR_SPEC.md) — HIX2-KIR specification, 3-tier verification (CFG/HB, CompileIQ autotune, Lean 4 proofs), and Pure-Zig build/runtime architecture
- [docs/KIR_GLP_V3_V4_SPEC.md](docs/KIR_GLP_V3_V4_SPEC.md) — Native Weightle.ss GLP v1–v4 activation steering specification for HIX2-KIR and HIX2-KIR-Metal
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Full benchmark matrices and parity receipts
- [BENCHMARKING.md](BENCHMARKING.md) — Serving benchmark standard, workload suite, and ABBA/KFD invariants
- [docs/DFLASH2_FEASIBILITY.md](docs/DFLASH2_FEASIBILITY.md) — Qwen4 MTP & DFlash2 speculative decoding architecture and tradeoffs
- [docs/LFM3_OMNI.md](docs/LFM3_OMNI.md) — LFM3-Omni multimodal and speech pipeline
- [docs/RDNA1_ISA_QUICKREF.md](docs/RDNA1_ISA_QUICKREF.md) · [RDNA2](docs/RDNA2_ISA_QUICKREF.md) · [RDNA3](docs/RDNA3_ISA_QUICKREF.md) · [RDNA3.5](docs/RDNA35_ISA_QUICKREF.md) — ISA quick references
- [CONTRIBUTING.md](CONTRIBUTING.md) · [AGENTS.md](AGENTS.md)

## Credits

- **GLP (`spec_version = 1–4`) Activation Steering:** Matthieu Suiche (`@msuiche`, v1–v3) and Duncan Ogilvie (`@mrexodia`, v4 RFC & merged revision) — [`weightle.ss`](https://github.com/msuiche/weightless) format specification and reference design.
- **FITQ (`Fewest-Instruction Trellis Quantization`):** Morrowmake (`github.com/Morrowmake/fitq`) and contributors (`mattbelli`) — FITQ v1 container specification (`CC-BY-4.0`) and codebooks (`Apache-2.0`).
- **MoE Token-Alpha Norm Rescaling:** Ebing & Glavaš — *"Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs"* (EMNLP 2026, Eq. 4, `arXiv:2612.13386`).

## License

[Apache 2.0](LICENSE), except [`ebpf/kfd_watch.bpf.c`](ebpf/kfd_watch.bpf.c) (`GPL-2.0-only`).
