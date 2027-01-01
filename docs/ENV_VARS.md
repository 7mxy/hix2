# `hix2` Environment Variable Reference

Complete runtime catalog verified against `src/util/env.zig` (`HIX2_ENV_DOCS`) and every `getenv` / `environ.get` call in `src/` at `e4d5b78e`.

**Precedence:** `explicit CLI flags > environment variables > built-in defaults`.

> **Maintenance note:** Settled default-ON A/B toggles (§5) are slated for removal, and standalone profiler toggles (§3) are planned to consolidate into `HIX2_PROF`. Variables marked *(unregistered)* are read directly via `std.c.getenv`, `util.env.getSlice`, or `parseEnvU32` without an entry in `HIX2_ENV_DOCS`.

---

## Inventory Summary

| Category | Count | Notes |
|---|---:|---|
| Registered `HIX2_*` (`HIX2_ENV_DOCS`) | 67 | Complete catalog in `src/util/env.zig` |
| Unregistered `HIX2_*` in `src/` | 24 | 18 direct `std.c.getenv` / `util.env.getSlice` + 6 `HIX2_CPU_TAIL_*` via `parseEnvU32` |
| External Hugging Face / POSIX (`Names`) | 6 | `HF_*`, `HUGGING_FACE_HUB_TOKEN`, `HOME` |
| **Total documented** | **97** | Zero omitted, zero invented |

---

## 1. Core CLI & Server Defaults

| Variable | Values | Default | CLI Equivalent | Purpose |
|---|---|---|---|---|
| `HIX2_MODEL` | `<org/repo\|dir\|pack>` | `null` | `--model` / positional | Model source |
| `HIX2_HOST` | `<ipv4>` | `0.0.0.0` | `--host` | HTTP server bind IPv4 address |
| `HIX2_PORT` | `<0..65535>` | `8000` | `--port` | HTTP server listen port |
| `HIX2_GPUS` | `<id\|id,id,...>` | `0` | `--gpus` | GPU index or comma-separated TP GPU list |
| `HIX2_HSACO_DIR` | `<dir>` | `auto` | `--hsaco-dir` | Override `.hsaco` / kernel directory |
| `HIX2_TUNE_CACHE_DIR` | `<dir>` | `~/.cache/hix2` | `--tune-cache-dir` | Autotune SKU JSON cache directory |
| `HIX2_MOE_TOPK` | `<1..16>` | unset (model trained `k`) | `--moe-topk` | Override active routed MoE experts per token |
| `HIX2_MOE_TOKEN_ALPHA` | `auto\|on\|off` | `auto` | `--moe-token-alpha` | Ebing & Glavaš token-alpha norm rescaling mode |

---

## 2. Hardware, Transport & Loader Controls

| Variable | Values | Default | CLI Equivalent | Purpose |
|---|---|---|---|---|
| `HIX2_P2P` | `auto\|on\|1\|true\|off\|0\|false` | `auto` | `--p2p` | P2P collective transport: BAR auto-probe, forced on, or coherent host-mailbox fallback (see also CLI-only `--p2p-cached <auto\|on\|off>`, no new `HIX2_*` env var: `auto` enables 3-kernel `.device_cached` `ti8_f16` on RDNA1 `gfx101x` only and keeps RDNA2/3+ on `.device_uncached`; `on`/`off` override with guards `world==4`, `kfd_aql`, `!host_mailbox`, `chunk >= 512 KiB`, `(chunk & 127) == 0`, `!isCapturingQueue`, zero staging VRAM when off; and CLI-only `--pd-local` / `--pd-threshold-tokens <n>`, no new `HIX2_*` env var, for single-instance intra-node SDMA PCIe `2×TP` PD handoff) |
| `HIX2_SDMA` | `0\|1\|false\|true\|on\|yes` | `0` (opt-in) | `--sdma` / `--no-sdma` | Enable usermode KFD SDMA DMA queues with 1 MiB link-gate yielding |
| `HIX2_AUTOTUNE` | `off\|calibrate\|bandit` | `off` | `--autotune` | Opt-in SKU kernel autotuner mode |
| `HIX2_STEP_PIPELINE` | `0\|1\|true` | `0` (opt-in) | — | Overlap host batch prep, slot retirement, and SSE emission with in-flight GPU decode steps |
| `HIX2_AQL_CHAIN` | `0\|1` | `0` | — | Barrier-free HIX2-KIR AQL kernel chaining for `M <= 64` graphs |
| `HIX2_KIR_PREFETCH` | `auto\|1\|on\|true\|0\|off\|false` | `auto` (off) | — | HIX2-KIR hardware cache-line prefetch in HI2 v6 decode/prefill loops (`auto` resolves off) |
| `HIX2_DROP_PAGE_CACHE` | `0\|1` | `auto` | — | Override `.hix2pack` `POSIX_FADV_DONTNEED` page-cache eviction |
| `HIX2_PACK_MMAP` | `0\|1` | `auto` (`!drop_page_cache`) | — | Force enable (`1`) or disable (`0`) zero-copy mmap for Qwen4 pack |
| `HIX2_PLE_PREFAULT` | `0\|1` | `1` | — | Set `0` to disable parallel PLE N-gram shard prefaulting |
| `HIX2_DFLASH2_FP16` | `1\|true\|0\|false` | `0` (`w8a16`) | — | Load DFlash2 drafter weights in FP16 instead of W8A16 |
| `HIX2_TP_PRIO_QUEUE` | `0\|off\|false\|1\|on\|true\|auto` | `auto` | — | High-priority TP collective AQL queue dispatch & non-capturing queue handoff |
| `HIX2_TP_AUTOTUNE` | `0\|off\|false\|1\|auto` | `auto` (on for opt-in models) | — | Init-time TP all-reduce autotune (BAR vs host mailbox, coded `u4` vs exact); only runs when `HIX2_P2P`, `HIX2_P2P_CODED`, `HIX2_TP_PRIO_QUEUE` are `auto` and `HIX2_P2P_HIER != 1` |
| `HIX2_FITQ_VERIFY_SHA256` *(unregistered)* | `0` disables; else verify | verify (`tp_rank==0`) | — | Skip FITQ/FITQ2 tensor/payload SHA-256 verification when `0` (`fitq_loader.zig`, `fitq2_loader.zig`) |
| `HIX2_METAL_MEDIA` *(unregistered)* | `0\|false\|off` disables; else on | `1` (macOS Metal builds) | — | Enable/disable native Metal media decode/encode (`hal/metal_media.zig`) |
| `HIX2_MOE_CPU_COLD` *(unregistered)* | `0` disables; else on | `1` | — | Enable AVX2/CPU evaluation of cold MoE experts (`serve.zig`, `qwen4/engine.zig`, `moe_offload_test.zig`) |
| `HIX2_CPU_TAIL` *(unregistered)* | `1\|true` enables; else off | `0` | `--cpu-tail` / `--no-cpu-tail` | Opt-in lossless CPU cold-expert tail for MoE (`cpu/cpu_tail.zig`, `deepseek41` `FITQ 2.0`). Default off; best for `200K–262K` ctx / `fp16` KV / `TP=2` / low-VRAM or high-BW host-RAM rigs where VRAM `LoanCache` hit rate drops below `~80%` |
| `HIX2_CPU_TAIL_ISA` *(unregistered)* | `avx512\|avx2\|scalar` | `auto` | — | Override CPU tail SIMD ISA (`cpu/cpu_tail.zig`) |
| `HIX2_CPU_TAIL_THREADS` *(unregistered)* | `<u32>` | `0` (`auto`) | — | Worker thread count for CPU tail pool (`cpu/cpu_tail.zig`, via `parseEnvU32`) |
| `HIX2_CPU_TAIL_MAX_M` *(unregistered)* | `<1..32>` (clamped) | `16` | — | Max batch `M` handled by CPU tail pool (`cpu/cpu_tail.zig`, via `parseEnvU32`) |
| `HIX2_CPU_TAIL_WATCHDOG_MS` *(unregistered)* | `<u32>` ms | `2000` | — | Per-dispatch watchdog timeout for CPU tail pool (`cpu/cpu_tail.zig`, via `parseEnvU32`) |
| `HIX2_CPU_TAIL_MAX_TIMEOUTS` *(unregistered)* | `<u32 >= 1>` | `3` | — | Consecutive watchdog timeouts before disabling CPU tail pool (`cpu/cpu_tail.zig`, via `parseEnvU32`) |
| `HIX2_CPU_TAIL_CPU0` *(unregistered)* | `<u32>` | unset (reserve `max(2, ep_world+1)`) | — | First physical CPU ID used when pinning CPU tail workers (`cpu/cpu_tail.zig`, via `parseEnvU32`) |
| `HIX2_KIR_DLC_BYPASS` *(unregistered)* | `auto\|1\|on\|true\|0\|off\|false` | `auto` (`M<=1` on L3 GPUs) | — | Override `use_slc` cache-hint policy (`0`, `SLC`, `DLC`-only) for Qwen4, Mistral-5, and DeepSeek-V4.1 (`gpu/hi2_cache_hint.zig`) |

---

## 3. Profiling & Diagnostics

All standalone profiling flags below are planned to consolidate under `HIX2_PROF`.

| Variable | Values | Default | CLI Equivalent | Purpose |
|---|---|---|---|---|
| `HIX2_PROF` | `off\|0\|false\|step\|1\|true\|phase\|2\|full\|3` | `off` | `--profile` | Opt-in zero-ROCm AQL/KFD/USDT profiler & `GET /debug/profile` |
| `HIX2_LOAD_PROF` | `<any>` (presence) | unset | — | Log detailed Qwen4 weight-load timing breakdown |
| `HIX2_MTP_PROF` | `<any>` (presence; DeepSeek-V4.1 treats `0` as off) | unset | — | Enable MTP & verify-megakernel profiling |
| `HIX2_DFLASH2_PROF` | `<any>` (presence) | unset | — | Enable DFlash2 speculative drafting profiler |
| `HIX2_QWEN4_MEGA_PROFILE` | `0\|1` | `0` | — | Select profiled Qwen4 megakernel variant |
| `HIX2_DSV41_PREFILL_PROFILE` | `0\|1\|true` | `0` | — | Print per-phase chunk latency breakdown (incl. AR1/AR2) for DeepSeek-V4.1 prefill `M >= 16` |
| `HIX2_DSV41_PHASE_PROF` *(unregistered)* | `0` disables; else on | `0` | — | Enable DeepSeek-V4.1 per-phase GPU timestamp profiling (`deepseek41/runner.zig`) |

---

## 4. Model & Speculator Overrides / Kill-Switches

| Variable | Values | Default | CLI Equivalent | Purpose |
|---|---|---|---|---|
| `HIX2_QWEN4_HC_SHARD` | `0\|1` (call sites treat any non-`0` as on) | `0` (`env.zig`); unset falls back to `hc_sharded_opt` or `offload_moe && (!is_rdna1 \|\| tp_world<=2)` | — | Override HyperConnection TP sharding (`serve.zig:4838`, `weights.zig:3139`) |
| `HIX2_QWEN4_MOE_EP` | `0\|1` | `1` (auto) | — | Set `0` to disable HI2 v6 / FITQ MoE expert parallelism on `TP > 1` |
| `HIX2_QWEN4_NO_MEGA` | `0\|1` | `0` | — | Set `1` to disable Qwen4 persistent decode megakernel |
| `HIX2_QWEN4_NO_GRAPHS` | `0\|1` | `0` | — | Set `1` to disable Qwen4 AQL graph capture/replay (errors with `EagerDecodeForbidden` under strict zero-eager serve) |
| `HIX2_QWEN4_MIXED_PREFILL_CHUNK` | `<u32 >= 1>` | `auto` | — | Override Qwen4 mixed-batch prefill chunk size (clamped to `max_chunk`) |
| `HIX2_QWEN4_HC_HYBRID` | `0\|1` | `1` (`!is_rdna1 \|\| tp_world<=2`) | — | Set `0` to disable Qwen4 HC hybrid prefill path |
| `HIX2_QWEN4_HC_UP_SHARD` | `0\|1` | `0` | — | Set `1` to enable Qwen4 HC up-projection TP sharding |
| `HIX2_QWEN4_MEGA_CTAS` | `<u32 >= 1>` | `auto` | — | Override Qwen4 megakernel persistent CTA count (clamped to HW cap) |
| `HIX2_QWEN4_GEN_TOKENS` | `<4..1024>` | `16` | — | Override token count generated by `test real-qwen4` |
| `HIX2_TWOPASS_PF` | `0\|false\|1\|true` | `0` | — | Enable two-pass HI2 v6 decode-to-int8 prefill GEMM (opt-in) |
| `HIX2_TWOPASS_PF_MIN_M` | `<u32 >= 1>` | `1024` | — | Minimum `M` tokens for two-pass HI2 v6 prefill GEMM |
| `HIX2_MTP_NO_MEGA` | `0\|1\|true` | `0` | — | Set `1` to disable Qwen4 MTP draft persistent monokernel |
| `HIX2_MTP_MAX_DRAFT` | `<1..MAX_MTP_DRAFT>` | `MAX_MTP_DRAFT` (`5` if not HI2 v6/FITQ2 or `max_chunk < VERIFY_MAX_M`) | — | Cap Qwen4 MTP speculative draft length |
| `HIX2_MTP_BATCH_SPEC` | `0\|false\|1\|true` | `1` | — | Set `0` or `false` to disable batched Qwen4 MTP speculation |
| `HIX2_GDN_NT_STATE` | `0\|false\|1\|true` | `0` | — | Opt-in non-temporal global stores & register state path for Qwen4 GDN recurrence |
| `HIX2_W4A4_PREFILL` | `0\|1\|true` | `0` | — | Experimental lossy W4A4 prefill GEMM on DeepSeek-V4.1 RDNA (non-Metal) |
| `HIX2_DSV41_SHARED_SHARD` | `auto\|exact\|padded` | `auto` | — | DeepSeek-V4.1 `shared_expert` TP sharding: `exact` (pow2 zero-repack) or `padded` (`rot_in`-aligned) |
| `HIX2_DSV41_MEGA` | `auto\|1\|on\|true\|0\|off\|false` | `auto` (off) | — | Persistent Wave32 decode megakernel on DeepSeek-V4.1 RDNA (`auto` resolves off in `runner.zig:8480`) |
| `HIX2_QWEN4_PREFILL_CHUNK` *(unregistered)* | `<256..8192>` (clamped) | `auto` | — | Override Qwen4 prefill chunk size (`cli/serve.zig:1251`) |
| `HIX2_QWEN4_AUTO_POOL_PCT` *(unregistered)* | `<25..95>` (clamped) | `auto` (`95`/`92`/`85`/`60`) | — | Override Qwen4 auto VRAM pool percentage (`cli/serve.zig:1544`) |
| `HIX2_QWEN4_VERIFY_NO_SPLIT_MOE` *(unregistered)* | `<any>` (presence) | unset | — | Disable split-MoE verify megakernel path (`qwen4/engine.zig:1680`, `megakernel.zig:1193`) |
| `HIX2_MTP_MEGA_CTAS` *(unregistered)* | `<u32 >= 1>` | `auto` | — | Override Qwen4 MTP draft monokernel CTA count (`qwen4/mtp.zig:3322`) |
| `HIX2_MTP_SWAP_ORDER` *(unregistered)* | `0` disables; else on | `true` (`opts.mtp_swap_order`) | — | Toggle Mistral-5 MTP swap-order mode (`cli/serve.zig:3352`) |
| `HIX2_M5_CHUNK` *(unregistered)* | `<64..8192>` (clamped) | `auto` (`2048` base) | — | Override Mistral-5 prefill chunk size (`cli/serve.zig:3348`) |
| `HIX2_DSV41_M1` *(unregistered)* | `sk16\|sk16_h4\|c32_h4` | unset (`0`) | — | Force DeepSeek-V4.1 `M=1` decode kernel variant (`deepseek41/runner.zig:1900`) |
| `HIX2_DS41_SERIAL_LOAD` *(unregistered)* | `1` disables parallel | `0` (parallel TP>1 GPU) | — | Force sequential per-rank DeepSeek-V4.1 weight loading (`deepseek41/engine.zig:211`) |
| `HIX2_DS41_FITQ2_GROUPED_PREFILL` | `auto`, `0`, `1` | `auto` | — | Sort routed pairs into 16-row expert tiles above eight rows. Automatic for homogeneous gfx1030 TP2 and TP4. Requires `qwen4_moe.hsaco`. Set `0` for the per-pair path. |
| `HIX2_DS41_FITQ2_STAGE_PREFILL` | `0`, `1` | `0` | — | With RAM offload, reserve two additional VRAM banks to stage experts during prefill. Check available VRAM before enabling. |
| `HIX2_A8_SIM` *(unregistered)* | `1` enables; else off | `0` | `--activation a8` (`ppl`) | Simulate symmetric per-token int8 activation quant/dequant on LFM3 (`lfm3/a8_sim.zig:14`) |
| `HIX2_BENCH_ONLY` *(unregistered)* | substring (`hi2`,`hc`,`gdn`,`qsa`,`p2p`,`mtp`) | unset (all) | — | Filter `bench qwen4-kernels` sections (`qwen4/kernel_bench.zig:3811`) |
| `HIX2_CPU_TAIL_TEST_STALL_MS` *(unregistered)* | `<u32>` ms | `0` | — | Synthetic CPU tail stall duration for watchdog testing (`cpu/cpu_tail.zig:48`, via `parseEnvU32`) |
| `HIX2_CPU_TAIL_TEST_STALL_LAYER` *(unregistered)* | `<i32>` layer index | `-1` (disabled) | — | Restrict synthetic CPU tail stall to one layer (`cpu/cpu_tail.zig:49`) |

---

## 5. Legacy Default-ON A/B Toggles (Slated for Removal)

All entries below are registered in `HIX2_ENV_DOCS` and enabled by default (or via `auto`). Do not rely on them in new scripts.

| Variable | Values | Default | CLI Equivalent | Purpose |
|---|---|---|---|---|
| `HIX2_M5_CID18_GEMV` | `0\|false\|1\|true` | `1` | — | HIX2-KIR `cid=18` SoA decode/grouped GEMV kernels for Mistral-5 |
| `HIX2_M5_FUSED_WR_FWHT` | `0\|false\|1\|true` | `1` | — | Fused `wide_read_rmsnorm+FWHT` and `wide_write_v4` kernels for Mistral-5 |
| `HIX2_M5_GDP_SPLIT` | `0\|false\|1\|true` | `1` | — | Split multi-CTA GDP decode recurrence across batches/banks for Mistral-5 |
| `HIX2_M5_DSA_4HEAD` | `0\|false\|1\|true` | `1` | — | 4-head Wave32 DSA MQA decode kernel for `sm<=2` on Mistral-5 |
| `HIX2_M5_MOE_DUAL_AR` | `0\|false\|1\|true` | `1` | — | Combine Shortcut MoE latent + `shared_out` all-reduce into one TP collective on Mistral-5 |
| `HIX2_M5_GRAPH_MTP` | `0\|false\|1\|true` | `1` | — | AQL graph capture/replay for Mistral-5 MTP draft and verify steps |
| `HIX2_M5_BATCH_MTP` | `0\|false\|1\|true` | `1` | — | Batched `c>=2` MTP verify/draft execution on Mistral-5 |
| `HIX2_M5_PLAIN8_GEMV` | `0\|false\|1\|true` | `1` | — | HIX2-KIR `plain8` SoA zero-LDS decode GEMV kernels for Mistral-5 |
| `HIX2_M5_SMALLN_GEMV` | `0\|false\|1\|true` | `1` | — | Small-`N` split-K F16 GEMV kernel on small batched Mistral-5 projections |
| `HIX2_P2P_NO_TI8` | `0\|1` | `0` (`ti8` on) | — | Set `1` to disable quantized `ti8` P2P all-reduce |
| `HIX2_P2P_SHARDS` | `auto\|even\|<w0,w1,...>` | `auto` | — | Two-shot TP collective shard weighting |
| `HIX2_P2P_PIECEWISE` | `auto\|on\|1\|true\|off\|0\|false` | `auto` | — | Piecewise pipelined two-shot TP collective mode |
| `HIX2_P2P_CODED` | `auto\|off\|0\|false\|u4\|coded_u4\|1\|true` | `auto` | — | Lossless coded (`u4`) TP collective transport selection |
| `HIX2_P2P_HIER` | `auto\|1\|on\|true\|0\|off\|false` | `auto` | — | 2-level hierarchical PCIe-switch PLX AllReduce |
| `HIX2_P2P_HIER_PREFILL_MODE` | `auto\|raw\|f32` | `auto` | — | Cross-island wire encoding for hierarchical prefill AllReduce (`auto`=scaled FP16 mode 3; `raw\|f32`=FP32 mode 2) |
| `HIX2_VOCAB_HEAD` | `0\|false\|1\|true` | `1` | — | Set `0` to disable HIX2-KIR vocab-weighted LM head dispatch |
| `HIX2_MOE_NON_INCLUSIVE` | `0\|false\|1\|true` | `1` | — | Set `0` to keep duplicate host RAM slabs for VRAM-resident MoE experts |
| `HIX2_DFLASH2_FUSED_CONV` | `0\|false\|1\|true` | `1` | — | Fused grouped-conv kernels in DFlash2 layers |
| `HIX2_QSA_SHARED_TOPK` | `0\|false\|1\|true` | `1` | — | Exact QSA dense limit and shared top-k index reuse across QSA layers |
| `HIX2_DSV41_I8_IDX` | `auto\|1\|on\|true\|0\|off\|false` | `auto` (on with `dot4_i8`) | — | INT8 `sdot4` BM64 indexer scoring on DeepSeek-V4.1 RDNA (non-Metal) |
| `HIX2_DSV41_KV_I8` | `auto\|1\|on\|true\|0\|off\|false` | `auto` (`cfg.kv_i8`; `serve.zig` requires `on`) | — | INT8 per-32 compressed main KV + split-K MQA8 MLA on DeepSeek-V4.1 RDNA (non-Metal) |
| `HIX2_DSV41_ROUTER_I8` | `auto\|1\|on\|true\|0\|off\|false` | `auto` (on for `M>=32`) | — | Load-time Q8 `router.gate_w` + `sdot4` int8 router GEMM on DeepSeek-V4.1 RDNA (non-Metal) |
| `HIX2_DSV41_MHC_TILE` | `auto\|1\|on\|true\|0\|off\|false` | `auto` (on, non-Metal) | — | Tiled `mhc_gates_p1` kernel path on DeepSeek-V4.1 RDNA |

---

## 6. External Hugging Face / System Variables

| Variable | Values | Default | CLI Equivalent | Purpose |
|---|---|---|---|---|
| `HF_TOKEN` | `<token>` | `null` | `--hf-token` | Hugging Face Hub auth token (takes precedence over `HUGGING_FACE_HUB_TOKEN` and token files) |
| `HUGGING_FACE_HUB_TOKEN` | `<token>` | `null` | `--hf-token` | Secondary Hugging Face Hub auth token fallback |
| `HF_HOME` | `<dir>` | `/cache/huggingface` → `/cache` → `$HOME/.cache/huggingface` → system temp `hix2-cache` | `--cache-dir` | Explicit HF snapshot/token root (used directly, except unwritable `/cache/huggingface` falls through); when unset, `resolveCacheDir` probes writable `/cache/huggingface`, then `/cache`, then `$HOME/.cache/huggingface`, then the system temp `hix2-cache` dir (`hf_hub.zig:185`) |
| `HF_HUB_OFFLINE` | `1\|true` | `false` | `--offline` | Resolve cached snapshots only without network access |
| `HF_ENDPOINT` | `<url>` | `https://huggingface.co` | — | Custom Hugging Face Hub base URL (trailing `/` trimmed) |
| `HOME` | `<dir>` | unset | — | Fallback root for `$HOME/.cache/huggingface` (after writable `/cache/huggingface` and `/cache`), `~/.cache/hix2`, and `init-config --write` |

> *Note:* The standalone quantizer (`BlivionIaG/hi2`, `zig/src/quantizer/port/pipeline.zig`) additionally reads `HI2_LAZY_HF_REPO`, `HI2_LAZY_HF_REV`, and `HI2_NGRAM_MMAP` and records `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, and `CUDA_VISIBLE_DEVICES` into job visibility metadata. `tools/kir-metal/batch_decode_check.zig` reads `HI2_METAL_MSL` and `HI2_METAL_F1_MSL` for offline Metal codec checks.

### DSpine2 ordered verification

`HIX2_DS41_FITQ2_GREEDY_ORDER=1` enables the existing ordered verifier on four gfx1030 ranks with FITQ2 and FP16 or `hi2-8b` KV. It defaults to off. The optional [DSpine2 confidence threshold](MANUAL.md#dspine2-verification-width) requires ordered verification. Enabling the verifier alone keeps the full draft width.

The ordered verifier is also required for [fixed YOCO prefill with DSpine2](MANUAL.md#fixed-yoco-prefill-with-dspine2). The preset and the environment variable alone leave DSpine2 prefill at full depth.
