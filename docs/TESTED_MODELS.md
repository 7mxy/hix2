# Tested Models & Hardware Matrix

Live HuggingFace checkpoints verified on `hix2` across **AMD RDNA1 (`gfx1011`)**, **RDNA2 (`gfx1030`)**, **RDNA3 (`gfx1100`)**, **Apple Silicon Metal 4 / NAX**, and **CPU SIMD (`AVX2` / `AVX-512`)**.

For full throughput receipts and parity numbers see [BENCHMARKS.md](BENCHMARKS.md); for mandatory `64K–262K+` measurement rules see [../BENCHMARKING.md](../BENCHMARKING.md).

## Primary Models

| Model Family | Exact HuggingFace Model | Format | Hardware Tested | Verified Topology / Context & Notes |
| --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** | [BlivionIaG/Qwen4-35B-A3B-HI2-v7-3.75bpw](https://huggingface.co/BlivionIaG/Qwen4-35B-A3B-HI2-v7-3.75bpw) | `HI2 v7.0` (`HI2BLOB7`, `plain8` dense + `lm_head`, vision + MTP) | RDNA1 (`4× V520`), RDNA2 (`1×`/`4× V620`), RDNA3 (`RX 7900 XTX`), Apple M5 Ultra (Metal 4) | Primary HI2 v7 target; `262K` ctx, needles PASS across `128K`/`200K`/`256K` (`PP=4`, plus `TP=4` and `TP=2×PP=2` pending PR `#459`) |
| **Qwen4-35B-A3B** | [Morrowmake/Qwen4-35B-A3B-FITQ2-3.75bpw](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ2-3.75bpw) | `FITQ 2.0` (`fitq_manifest.json`) | RDNA1 (`V520`), RDNA2 (`1×`/`2×`/`4× V620`), RDNA3 (`RX 7900 XTX`), Apple M4 Pro (Metal 4) | Primary FITQ 2.0 target; `262K` ctx (`TP=2`/`TP=4`), needles PASS through `250K–256K` (`PP=N` pending PR `#458`, two-pass wave pending PR `#455`) |
| **Qwen4-35B-A3B** | [Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake) | `FITQ 1.x` (compat via unified `fitq2` KIR) | RDNA2 (`4× V620`) | `TP=4`, `128K` needle PASS (`FITQ 1.x` backward compatibility) |
| **Qwen4-35B-A3B** | [BlivionIaG/Qwen4-35B-A3B-HI2-v6-4bpw](https://huggingface.co/BlivionIaG/Qwen4-35B-A3B-HI2-v6-4bpw) | `HI2 v6.0` (`HI2BLOB3`) | RDNA2 (`1×`/`4× V620`), Apple M5 Ultra (Metal 4) | Legacy v6 baseline & quality comparison (`262K` ctx) |
| **Qwen4-35B-A3B** | [BlivionIaG/Qwen4-35B-A3B-HI2-4bpw](https://huggingface.co/BlivionIaG/Qwen4-35B-A3B-HI2-4bpw) | `HI2 v5` | RDNA2 (`4× V620`), RDNA3 (`RX 7900 XTX`) | Historical v5 baseline (`262K` ctx, MTP + DFlash2 receipts) |
| **Qwen4-35B-A3B** | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `GGUF` (`UD-IQ4_NL`) | RDNA2 (`1× V620`) | Native GGUF loader & MTP (`128K` ctx) |
| **Qwen4-35B-A3B** | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | `BF16` (source / golden) | Apple M5 Ultra, CPU SIMD (`AVX2`) | Reference teacher / golden vision & logit parity |
| **Qwen3.8-Flash-Next** | [BlivionIaG/Qwen3.8-Flash-Next-HI2-3.9bpw](https://huggingface.co/BlivionIaG/Qwen3.8-Flash-Next-HI2-3.9bpw) | `HI2 v6` | RDNA2 (`4× V620`) | `TP=4`, `262K` ctx, `int8` KV, MTP + DFlash2 (`#156`/`#157`/`#160`) |
| **Mistral-5-Nano-95B-A7B** | [BlivionIaG/Mistral-5-Nano-95B-A7B-HI2-v6.2-3.9bpw](https://huggingface.co/BlivionIaG/Mistral-5-Nano-95B-A7B-HI2-v6.2-3.9bpw) | `HI2 v6.2` (vision + MTP) | RDNA2 (`4× V620`) | `TP=4`, `262K` ctx, `int8` KV, reasoning + tool calls + Spotlight |
| **Mistral-5-Nano-95B-A7B** | [BlivionIaG/Mistral-5-Nano-95B-A7B-HI2-v6.2-2.625bpw](https://huggingface.co/BlivionIaG/Mistral-5-Nano-95B-A7B-HI2-v6.2-2.625bpw) | `HI2 v6.2` (MoE offload) | RDNA1 (`4× V520`), RDNA2 (`4× V620`) | `TP=4` + host-RAM MoE offload, `262K` ctx, dynamic PCIe switch topo |
| **DeepSeek-V4.1-Flash-1214** | [BlivionIaG/DeepSeek-V4.1-Flash-1214-HI2-2.8bpw](https://huggingface.co/BlivionIaG/DeepSeek-V4.1-Flash-1214-HI2-2.8bpw) | `HI2 v6` (Engram + DSpark MTP) | RDNA2 (`8× V620`), Apple M5 Ultra (Metal 4) | `EP=8`/`TP=8` `262K` ctx (`8× V620` resident Engram) + NVMe Engram Metal |
| **DeepSeek-V4.1-Flash-1214** | [local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.35bpw-FLARE](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.35bpw-FLARE) | `TrellisMX` (`source` branch) | RDNA2 (`8× V620`), Apple M5 Ultra (Metal 4) | `EP=8` `262K` ctx, needles PASS (`#319`/`#327`/`#448`) |
| **DeepSeek-V4.1-Flash-1214** | [Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw) | `FITQ 2.0` (`fitq_manifest.json`) | RDNA2 (`4× V620` via Draft PRs `#438`/`#444`) | Packed Engram loader on `main` (`#410`); full serving in Draft PRs `#438`/`#444` |
| **Hy4.1-Flash-INT4** | [tencent/Hy4.1-flash-INT4](https://huggingface.co/tencent/Hy4.1-flash-INT4) | `INT4` + disk-Engram + `DFly2.1` | RDNA2 (`4× V620`) | `TP=4`/`EP=4`, `262K` ctx, `0 GiB` VRAM Engram (`#377`/`#380`/`#387`, Wave 2–3 in `#443`) |
| **Inkling-2-Mini** | [BlivionIaG/Inkling-2-Mini-HI2-3.5bpw](https://huggingface.co/BlivionIaG/Inkling-2-Mini-HI2-3.5bpw) | `HI2BLOB1` (legacy v4.1, vision + DSpark) | RDNA1 (`4× V520`), RDNA2 (`4× V620`), RDNA3 (`RX 7900 XTX`) | `TP=1`/`TP=4`/`PP=N`, `262K` ctx, Spotlight GQA pilot |
| **Inkling-2-Mini** | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | `BF16` (source) | Apple M5 Ultra | Reference source for native `HI2 v7` QAD migration (`hi2#185` / `hix2#430`) |
| **Muse-Glimmer-1.5-30B** | [meta-models/Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) | `GGUF` (`Q4_K`) / `INT4` | RDNA1 (`4× V520`), RDNA2 (`V620`), RDNA3 (`RX 7900 XTX`) | `PP=3`/`PP=4` on `8 GiB` RDNA1 (`#446`, `262K` needles PASS), `KirKvO1` + Spotlight GQA |
| **LFM3-Omni-2B** | [LiquidAI/LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B) | `BF16` / `HI4` (vision/audio/speech) | RDNA2 (`1× V620`), Apple M5 Ultra, CPU SIMD (`AVX2`) | End-to-end text + vision + audio-in + speech-out parity (`HI4` megakernel `#425`) |
| **LFM3-Omni-2B** | [BlivionIaG/LFM3-Omni-2B-PHOTON](https://huggingface.co/BlivionIaG/LFM3-Omni-2B-PHOTON) | `HI4` | RDNA2 (`1× V620`) | Quantized LFM3-Omni serving & parity |
| **LFM3-1.7B** | [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) | `BF16` / `HI4` | RDNA2 (`1× V620`), Apple M5 Ultra, CPU SIMD (`AVX2`) | Base golden parity & `HI4` joint-QAD target |
| **Vektor-1-132M** | [BlivionIaG/Vektor-1-132M-HI2-v5-8bpw](https://huggingface.co/BlivionIaG/Vektor-1-132M-HI2-v5-8bpw) / [Instruct](https://huggingface.co/BlivionIaG/Vektor-1-132M-Instruct-HI2-v5-8bpw) | `HI2 v5` (8 bpw) | CPU SIMD (`AVX2`), RDNA2 (`V620`) | `hix2 test vektor1` reference models (base: [BlivionIaG/Vektor-1-132M](https://huggingface.co/BlivionIaG/Vektor-1-132M)) |
| **ModernBERT (`ctxprune-small`)** | [darioooooo0o/ctxprune-small](https://huggingface.co/darioooooo0o/ctxprune-small) | Encoder (`FP16`/`FP32`) | CPU SIMD (`AVX2` / `NEON`) | Tier-2 Spotlight `/v1/spotlight` & `/v1/decisions` |

## Companion Speculators & Steering Vectors

| Type | Exact HuggingFace Repo | Hardware Tested | Notes |
| --- | --- | --- | --- |
| **SoloSpec Adapter** | [SharkQuant/Qwen4-35B-A3B-SoloSpec](https://huggingface.co/SharkQuant/Qwen4-35B-A3B-SoloSpec) | RDNA3 (`RX 7900 XTX`), RDNA2 (`V620`) | `262K` ctx ABBA + needles PASS (`#236`; `MAX_BLOCK=32` in `#450`) |
| **DFlash2 (FITQ)** | [Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake) | RDNA2 (`4× V620`) | `Qwen4` DFlash2 companion drafter |
| **DFlash2 (FITQ)** | [Morrowmake/Inkling-2-Mini-DFlash2-FITQ-6.00bpw-Morrowmake](https://huggingface.co/Morrowmake/Inkling-2-Mini-DFlash2-FITQ-6.00bpw-Morrowmake) | RDNA2 (`4× V620`) | `Inkling-2-Mini` DFlash2 companion drafter |
| **GLP Steering Vectors** | [msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39](https://huggingface.co/msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39) | RDNA2 (`1× V620`, gated HF repo) | Live GLP v1–v4 verification on `Qwen4-35B-A3B` |
| **GLP Steering Vectors** | [StillDeadcode/radiance-vectors](https://huggingface.co/StillDeadcode/radiance-vectors) | RDNA2 (`1× V620`) | `Qwen4-35B-A3B` 33-layer control vector verification |
| **GLP Steering Vectors** | [BlivionIaG/Qwen3.8-27B-refusal-cvec-GLP-49](https://huggingface.co/BlivionIaG/Qwen3.8-27B-refusal-cvec-GLP-49) | RDNA2 (`V620`) | GLP raw-byte SHA-256 & steering check |
| **GLP Steering Vectors** | [BlivionIaG/DeepSeek-V4.1-Flash-EXL3-cvec-GLP-27-L11-37](https://huggingface.co/BlivionIaG/DeepSeek-V4.1-Flash-EXL3-cvec-GLP-27-L11-37) | RDNA2 (`8× V620`) | GLP mHC / `hc_fold_pre_engram` validation |

## Maintenance Rules

- Only list exact HuggingFace repo IDs verified live via the HuggingFace API.
- Keep `Format` and `Notes` aligned with `origin/main` (explicitly flag any row whose topology or kernel path is still in an open PR).
- Never record internal hostnames, private IPs, or local filesystem paths in this file.
