# `hix2` Benchmarks & Verification Receipts

Measured on AMD **Radeon PRO V620 (`gfx1030`)**, **RX 7900 XTX (`gfx1100`)**, **Radeon PRO V520 / BC-160 (`gfx1011`, experimental)**, **Apple Silicon Metal (`M4 Pro` / `M5 Ultra`, `hix2-kir-metal`)**, and **CPU SIMD (`AVX-512` / `AVX2` / ARM64 `NEON`)**.
All GPU runs use zero-ROCm `/dev/kfd` usermode AQL queues (`zero_rocm_maps=true`, `wave=32`, `scratch=0B`, `kfd_evicted_ms_delta=0 ms`). See [docs/MANUAL.md](MANUAL.md) for CLI syntax and [docs/ARCHITECTURE.md](ARCHITECTURE.md) for design details.

- **Radeon PRO V620 (`gfx1030`):** 72 CUs / 144 SIMDs, 128 MiB Infinity Cache (L3), 512 GB/s peak GDDR6 (PEX88096 topology), VCN 3.0.
- **RX 7900 XTX (`gfx1100`):** >=96 CUs, 96 MiB L3, VCN 4.0, Wave32 WMMA prefill and ViT.
- **Radeon PRO V520 / BC-160 (`gfx1011`, experimental):** 36 CUs / 72 SIMDs, 4 MiB L2 (`0` L3 Infinity Cache), 8 GiB HBM2 (`2048-bit`, ~512 GB/s); dot-product ops (`v_dot2_f32_f16`, `v_dot4_i32_i8`) verified on live silicon (`gfx1010`/`gfx1012` remain unverified).
- **Apple Silicon (`hix2-kir-metal`, macOS):** Apple M5 Ultra (`AGXMetalG17X`, 64 GPU cores, `apple10`, Metal 4, `tensor_ops=true`, `nax=true`, `222.7 GiB` unified VRAM) and Apple M4 Pro.
- **CPU SIMD (`--backend cpu`):** EPYC 7K62 (`AVX2`) and Ryzen 7 5800X3D (`AVX2`).

---

## 1. Qualification Pipeline & Static Audits

Every change passes offline binary/ISA verification and parity gates before throughput numbers are recorded.

```mermaid
flowchart LR
    Build["ReleaseFast Dual-Arch Build"] --> Audit["Offline ISA, VGPR and 0B Scratch Audit"]
    Audit --> Parity["Host Tests, KFD and HF Golden Parity Gates"]
    Parity --> Receipts["Latency and Throughput Receipts"]
```

- **Build & Test (`zig build test --summary all`):** `27/27` steps succeeded, `239/239` tests passed (`213` main + sub-suites), `kernels/test_check_isa.py` verified across all `11` RDNA targets against `/opt/rocm/llvm/bin`, and GitHub Actions CI (`hix2-ci:rocm10.2.0-zig0.17.1` with `ROCm 10.2.0` / `clang 24` + `Zig 0.17.1` + `actions/cache@v4`, `PR #81` + `PR #84`) enforces zero `0v/0s` VGPR/SGPR spills (`PR #80`) across all 5 matrix targets (`gfx1030`, `gfx1033`, `gfx1100`, `gfx1102`, `both`) in `1m27s–3m30s` per single-arch job.
- **GPU ISA Audit (`zig build isa-audit`, `PR #84` + `PR #82` / `PR #83` / `PR #79`):** Passes across all audited kernels per architecture (`gfx1030`, `gfx1033`, `gfx1100`, `gfx1102`, `both`) with `wave=32`, `spill=0v/0s`, `scratch=0B`, and zero `flat_load_`/`flat_store_`:
  - `hix2_decode_megakernel`: `gfx1030` `vgpr=104/128 (kd=104, 9w/simd) sgpr=107 lds=13968B scratch=0B` | `gfx1100` `vgpr=103/128 (kd=104, 12w/simd) sgpr=107 lds=13968B scratch=0B`.
  - `hix2_qwen4_decode_megakernel`: `gfx1030` `vgpr=109/128 (kd=112, 9w/simd) sgpr=107 lds=20752B scratch=0B` | `gfx1100` `vgpr=111/144 (kd=112, 12w/simd) sgpr=107 lds=20752B scratch=0B`.
  - `hix2_sample_logits_f32`: `vgpr=30/64 (kd=32, 16w/simd) sgpr=40 lds=9304B scratch=0B` (`gfx1030` and `gfx1100`).
  - `hix2_qwen4_qsa_idx_topk` / `hix2_qwen4_qsa_idx_topk_select`: `vgpr=23/64` (`lds=2056B`) & `vgpr=39/64` (`lds=24628B`, `10w/simd`), `scratch=0B` (`gfx1030` and `gfx1100`).
  - `hix2_qwen4_qsa_attn_f16`: `gfx1030` `vgpr=56/64 (kd=56, 16w/simd) sgpr=85 lds=8200B scratch=0B` | `gfx1100` `vgpr=56/64 (kd=56, 16w/simd) sgpr=86 lds=8200B scratch=0B`.
  - `hix2_qwen4_qsa_attn_prefill_f16` (Wave 2 `<32 KiB` LDS): `gfx1030` `vgpr=134/160 (kd=136, 7w/simd) sgpr=107 lds=32496B scratch=0B` | `gfx1100` `vgpr=221/256 (kd=248, 5w/simd) sgpr=107 lds=31968B scratch=0B`.
  - `hix2_qwen4_gdn_recurrence_f32` / `hix2_qwen4_gdn_chunk_scan_32_f32`: `vgpr=60/64 (16w/simd, lds=8192B)` & `vgpr=77/80 (6w/simd, lds=20480B)`, `scratch=0B` (`gfx1030` and `gfx1100`).
  - `hix2_v5_gemm_a8_bm64` / `hix2_qwen4_moe_unrot_swiglu_fwht_i8`: `gfx1030` `vgpr=202/208` (`195/208` `gfx1100`, `lds=17152B`) & `vgpr=34/64 (lds=32B, 16w/simd)`, `scratch=0B`.
- **CPU ISA Audit (`zig build cpu-isa-audit`, CI run `48306886238`):** `cpu_avx2.o` (`18` AVX2 kernels, `ymm=2308`, `vfmadd=626`, `zmm=0`), `cpu_avx512.o` (`18` AVX-512 kernels, `zmm=2103`, `vfmadd=629`), `non_avx512_zmm=0` across `2,744` scanned functions.

---

## 1A. Post-`v0.6.0` Verified Milestones (from merged `origin/main` PRs)

Exact numbers recorded for merged `origin/main` PRs through `32d4a2b4`:

| Milestone / PR | Scope | Verified Result |
|---|---|---|
| **TrellisMX RDNA2 R3 (`#319`, `50c54c76`)** | DeepSeek-V4.1 `8× V620` | `COLD_64K=1,102.68 tok/s`, `DEC_math512=49.85 tok/s`, `5/5` needles |
| **HI2 v7.0 runtime (`#320`, `ec1617d4`)** | `HI2BLOB7` + 9 HIP + 9 Metal kernels | `0v/0s`, `0B` LDS; `9/9` PASS on Apple M5 Ultra & `8× V620` host |
| **Qwen4 RDNA1 `TP=2` offload (`#321`, `28b2cb3e`)** | `2× V520` (`gfx1011`) | `2.51–2.69×` PF default / `2.93–3.28×` `--sdma` (`2,497–3,011 tok/s`), `DEC_math512=97.32` (`+28.4%`), `DEC_code512=87.59` (`+37.0%`), `c4_4k +45.2% agg / -50.8% p95`, `15/15` needles, `ev=0` |
| **Qwen4 SoloSpec + LiteTree (`#325`, `52a630bf`)** | Phase 1/2 (`64K–262K`) | `solospec_kir 11/11`, `4/4` `64K..262K` needles, `litetree=on`, banked `block_w=8`, `C4_4K` bypass |
| **Wave 5B: `dsv41_megakernel` + TrellisMX R4 (`#327`, `abb5d235`)** | DeepSeek-V4.1 `8× V620` | `dsv41_megakernel` `m=1`/`m=6` `6/6` parity; TrellisMX R4: `COLD_64K=1,187.14` (`+7.66%`), `COLD_256K=1,165.55` (`+7.17%`), `DEC_math512=55.07` (`+10.5%`), `C4_4K=21.82` (`+4.5%`), `MIXED=1,040.28/20.07`, `10/10` needles, `ev=0` |
| **HI2 v7.0 `LFM3` loader (`#330`, `b27d6653`)** | `8× V620` host | `36/36` PASS, `ev=0` (spec/eval `BlivionIaG/hi2#166`: `LFM3-1.7B` PPL `37.25` vs `v6.2` `38.58`) |
| **FITQ 2.0 parity w/ HI2 v6 (`#336`, `e0110577`)** | RDNA1/2/3 & Metal | 3-rig Stage B `262K` PASS |

*Also landed on `origin/main` through `e4d5b78e` with unit/parity/ISA checks (no new headline serving table added here): `#385` (Muse-Glimmer-1.5 & Mistral-5 split-KV planar-sym Spotlight), `#406` (DeepSeek-V4.1 Wave32 MLA Spotlight), `#409` (VRAM ECC/RAS & VCN telemetry), `#411` (fail-closed `MissingTokenizer`), `#414` (`HI2 v7` vision + MTP packing), `#415` (RDNA1 dynamic PCIe topology & MTP lookahead prefetch), `#417` (native `tiktoken.model`), `#421` (Lean 4 `HI4 v2` / `HI2BLOB7` `TP=N` proofs), `#422` (`Inkling-2` `TP=N`/`PP=N`), `#424` (`Qwen4` `FITQ 2.0` persistent megakernel), `#425` (Wave32 `HI4` GEMV & LFM3 decode megakernel), `#426` (Metal 4 Wave 3 fusions & NAX prefill), `#427` (removed superseded Spotlight training scripts), `#428` (canonical `HI4` fuse), `#429` (removed dead `HI2 v4` CPU helpers), `#431` (unified `SpeculatorDriver`), `#432` (unified `PpCoordinator`), `#433` (`XGrammar-2` / `LeanAttention` / `nvme_pager` foundations), `#434` (`DiT` / `ACE-Music-V1-Flash` / `hw_encode` foundations), `#435` (P0 wave: Inkling-2 router, Hy4.1 split-K MLA/indexer, DSv41 Metal MoE), `#436` (RDNA2/3 native W4A8 `HI2 v7` stack), `#437` (`--prefill-chunk` on `serve`), `#440` (`FITQ 1.x` folded into unified `fitq2` KIR), `#441` (`Mistral-5` `PP=N`), `#442` (pre-quantized `plain8` in `hi2_v7_pack`), `#445` (zero `raw_ds_swizzle` & `KernelBundle` pilot), `#446` (`Muse-Glimmer-1.5` `PP=N`), `#448` (`DSv41` single-pass megakernel `lm_head`/P2P push & TrellisMX R5); earlier `#328` (`dsv41_megakernel` 1-hop flat AR push), `#329` (SoloSpec One-Pass Glimmer Metal/NAX), `#331` (native FITQ 2.0 runtime & Qwen4 serving), `#332` (`KirKvO1` Phase 1), `#335` (OMP `19.8.12`, FreeHand & 6-family tool/reasoning), `#337` (ROCm `10.2.0`/`7.14` alignment), `#339` (`hix2-kir` MALL/VGPR primitives), `#340` (RDNA1 `<4 MiB` blit split & `init-config`), `#341` (EXLR8 v5 runtime kernels & oracle tests), `#342` (`HI2BLOB7` + FITQ 2.0 Glimmer & LFM3 SoloSpec `conv_all`), `#343` (unified GLP v1–v5 & native ASP), `#344` (write-once RDNA1/2/3 portability), `#345` (`KirKvO1` Phase 2 Glimmer), `#347` (Wave E shared FITQ loader, Mistral-5 FITQ 2.0, `#336` win propagation).*

---

## 1B. DeepSeek-V4.1 (`HI2 v6.2 2.8bpw`, `M5 Ultra` Metal & `8× V620` RDNA2)

### `M5 Ultra` Metal Wave 5 (`PR #226`)

Measured in live `hix2 serve` (`BENCHMARKING.md` `--max-ctx 262144`, loopback `127.0.0.1`, `cached_tokens=0`, `env -u HIX2_MTP_PROF -u HIX2_DSV41_PHASE_PROF`) on **Apple M5 Ultra (`AGXMetalG17X`, `222.7 GiB` unified VRAM)** serving `DeepSeek-V4.1-Flash-1214-HI2-2.8-M5U-qad` (`HI2 v6.2` `2.8 bpw` + NVMe lossless MXFP8 Engrams layers `1` & `14` + lossless MXFP4/MXFP8 DSpark MTP `mtp.0/1/2`). Native `MXFP4`/`MXFP8` NAX serving (`PR #223`) also runs on Metal.

| Workload | `#226` (`--speculator auto`) | `#226` (`--speculator none`) | Notes / Needles |
|---|---:|---:|---|
| `math512` (`c=1`) | **`42.87 tok/s`** | `37.00 tok/s` | `+37.4%` vs `#225` (`31.20`); DSpark `58.74%` accept (`3.110 tok/step`) |
| `code512` (`c=1`) | **`36.93 tok/s`** | `36.97 tok/s` | `+29.4%` vs `#225` (`28.55`) |
| Cold `16K` PF / Dec | **`1,643.06` / `41.26 tok/s`** | `1,662.02` / `36.11 tok/s` | `+76.3%` decode vs `#225` |
| Cold `64K` PF / Dec | **`1,504.32` / `38.54 tok/s`** | `1,514.46` / `35.54 tok/s` | `cached=0` |
| Cold `128K` PF / Dec | **`1,360.54` / `45.90 tok/s`** | `1,367.93` / `34.75 tok/s` | Needle **PASS** |
| Cold `200K` PF / Dec | **`1,224.81` / `32.23 tok/s`** | `1,228.29` / `33.98 tok/s` | Needle **PASS** |
| Cold `256K` PF / Dec | **`1,144.16` / `41.87 tok/s`** | `1,145.23` / `33.45 tok/s` | Needle **PASS** (`4.8×` vs `#225` `auto`) |
| `c4_4k` agg decode | **`28.74 tok/s`** (`8.04`/req) | `29.16 tok/s` (`8.11`/req) | ITL p50 `112.96 ms` / `111.34 ms` |
| `mixed_1dec4k_1cold16k` | **`1,361.19` PF / `21.44` dec** | `1,408.48` PF / `21.03` dec | dec ITL p50 `27.73 ms` / `27.37 ms` |

### `8× Radeon PRO V620` (`gfx1030`, `TP=8`, NVMe Engrams, `PR #232`, `26bb367e`)

Measured on **`8× Radeon PRO V620`** (`gfx1030`, `4+4` PLX `cb/d9`, `--backend kfd --gpus 0,1,2,3,4,5,6,7 --host 127.0.0.1 --max-seq-len 262144 --speculator none --max-active-seqs 4` auto-clamped to `max_seqs=1` at `262K`, `env -u HIX2_MTP_PROF`, `HIX2_DSV41_MEGA=0`, `HIX2_DSV41_KV_I8=auto` FP16, `HIX2_P2P_HIER=auto` `G=4`, `zero_rocm_maps=true`) serving `BlivionIaG/DeepSeek-V4.1-Flash-1214-HI2-2.8bpw` (`40` layers + **both NVMe Engrams** `engram-layer1/14.safetensors`, `offload_vram=0MiB` = **100% VRAM resident**, `25.09 GiB/rank`, `kfd_evicted_ms_delta=0 ms` across `1,354,217` prefill tokens and `1,659` decode steps):

- **Cold Long-Context Prefill + Needles (`64K→255K`, `cached=0`):**
  - `64K` (`65,481` tok): **`1,219.3 tok/s`** (`53.704s` TTFT, dec `34.06 tok/s`, ITL `p50/p95=31.0/37.8 ms`, needle `V620-0846D9-94` **PASS**).
  - `128K` (`130,153` tok): **`1,141.1 tok/s`** (`114.059s` TTFT, dec `31.22 tok/s`, ITL `p50/p95=34.5/34.7 ms`, needle `V620-1956E4-94` **PASS**).
  - `200K` (`201,533` tok): **`1,075.0 tok/s`** (`187.468s` TTFT, dec `29.28 tok/s`, ITL `p50/p95=36.6/37.1 ms`, needle `V620-D9FDFC-94` **PASS**).
  - `255K` (`254,743` tok): **`1,038.6 tok/s`** (`245.273s` TTFT, dec `25.67 tok/s`, ITL `p50/p95=38.6/45.7 ms`, needle `V620-A67F50-94` **PASS**; `85.2%` prefill retention `64K→255K`).
- **Decode (`c=1`) & Queued Single-Slot Observations (`max_seqs=1` — serialized queue only, not multi-slot concurrent guard; Wave 2 `#239` lifts `max_seqs=2`):**
  - `code512`: **`36.94 tok/s`** (`p50/p95/p99=27.0/27.9/28.4 ms`); `dec_16k_256` *(early EOS at `13` tok)*: `38.27 tok/s` (`pf=1,260.2 tok/s`); `dec_64k_256` *(early EOS at `30` tok)*: `33.10 tok/s` (`pf=1,204.0 tok/s`); `math512` emitted early EOS at token `1` on raw completion prompt (`0.348s` TTFT; Engram coherence prompt `17 * 23 + 41` → `432`).
  - Queued `c=4` (`4K→256`, `max_seqs=1` queue behavior, not a multi-slot concurrency guard): `19.83 wall tok/s`, per-req `[36.28, 37.07, 38.51, 37.71] tok/s` (`p50/p95=27.1/28.4 ms`).
  - Queued `mixed` (`1dec_4k + 1cold_16k`, `max_seqs=1` queue behavior, not a multi-slot concurrency guard): `bg_pf=709.4 tok/s`, dec `36.65 tok/s` (`p50/p95=27.3/28.1 ms`, `0` stalls `>250ms`).
- **`TP=8` Hierarchical P2P & Roofline Microbenches (`8× V620`):**
  - `hix2 test p2p --backend kfd --gpus 0,1,2,3,4,5,6,7` (post-`352cf518` `p2p_allreduce.hip`): ALL suites (`f16`, `ti8_f16`, `f32`, `pipe_f16`, `coded_u4_{f16,bf16}`, `host_mailbox`, `ag`, `argmax`) **PASS** (`max_abs=0.000e0`, `rank_diff_bytes=0`, `aborts=0`, `ev=0`). `ar_64KB_f16`: `p50=74.00 us` (`6.20 GB/s`) vs flat `130.94 us` (`3.50 GB/s`, **`1.77×`**); `hix2_p2p_hier_4x2_allreduce_f16` `vgpr=35/96`, `spill=0v/0s`, `lds=20B`, `scratch=0B`.
  - V620 microbenches: `indexer_score_i8_bm64` `50.77 TOPS` (`64K`) / `46.61 TOPS` (`262K`), compact `16K` `topk_radix` `3.40–4.32×`, `mhc_gates` `1.97×`, `router_gemm_i8` `3.29×`, `dspark_concat_taps` `3.58×`, `cid=6 m=1` `3.35×`, `bm32_bn128` `2.69×`.
  - Scope notes: `HIX2_DSV41_MEGA` and `HIX2_DSV41_KV_I8` remain opt-in (`=1`), and `--speculator auto` (`7.39 GiB` DSpark) triggers `Ds41MoePager` (`8.1 GiB` offloaded) on `32 GiB` V620s. *(Superseded by Wave 5A `#315` and TrellisMX `#316` below.)*

### `8× Radeon PRO V620` Wave 5A (`HI2 v6.2 2.8bpw`, `262K`, `PR #315`, `f94a6adb`)

Measured on the `8× V620` host (`8× Radeon PRO V620 gfx1030`, caps untouched as observed on host: `GPU[1..7]=175 W`, pre-existing `GPU[0]=250 W` default cap; actual draw `108–121 W/GPU`, strictly `< 175 W`, `--max-seq-len 262144 --host-embed --speculator auto`, `env -u HIX2_MTP_PROF`, `engram=nvme_mxfp8`, `mtp=dspark_mxfp`, `kv=f16`, `resident=25.12GiB`, `offload_vram=0MiB`, `max_seqs=1`, `kfd_evicted_ms_delta=0.0`, `zero_rocm_maps=true`):

- **Fast `--hsaco-dir` A/B screen (`hsaco_baseline_e2240794` → `f94a6adb`):** `DEC_math512` `59.75 →` **`85.14 tok/s`** (`+42.5%`; `+6.5%` vs `#298` `79.97`), `DEC_code512` `60.23 →` **`64.29 tok/s`** (`+6.7%`), `COLD_64K eff_pf` `2,163.49 → 2,161.74 tok/s` (`-0.08%`), `COLD_64K dec` `68.15 →` **`71.10 tok/s`** (`+4.3%`, needle **PASS**), `spec_accept_rate / tok_per_step` `0.5259 / 2.805 → 0.5400 / 2.829`.
- **Partial Stage B `262K`-ctx receipt (`max_seqs=1` — `C4_4K`/`MIXED` are serialized single-slot queue observations, not a multi-slot concurrent `c=4`/mixed ITL guard; omits sustained `16K`/`64K` `c=1` decode; `COLD_256K` prompt is `238,166` tokens, below `262,144`; `spec_accept_rate=0.555286`, `2.911519 tok/step`, `2,290/4,124` over `1,198` steps, `decode_steps_total=3,778`):**

| Workload | Prompt / Gen | `eff_pf` / TTFT | `dec` tok/s | `itl_p50 / p95` | Verdict / Notes |
|---|---:|---:|---:|---:|---|
| `DEC_math512` | `181 / 512` | `186.1 ms` | **`81.15`** | `0.04 ms / 39.87 ms` | `p99=42.77 ms` |
| `DEC_code512` | `94 / 512` | `139.8 ms` | **`69.14`** | `0.04 ms / 40.45 ms` | `p99=42.37 ms` |
| `COLD_16K` | `15,069 / 462` | **`2,138.99 tok/s`** (`7.045s`) | **`63.93`** | `0.04 ms / 41.21 ms` | needle **PASS** (`ev=0.0`) |
| `COLD_64K` | `60,670 / 402` | **`2,162.98 tok/s`** (`28.049s`) | **`59.78`** | `0.05 ms / 42.69 ms` | needle **PASS** (`ev=0.0`) |
| `COLD_128K` | `121,892 / 128` | **`2,124.30 tok/s`** (`57.380s`) | **`63.82`** | `0.04 ms / 42.98 ms` | needle **PASS** (`ev=0.0`) |
| `COLD_200K` | `190,439 / 64` | **`2,108.82 tok/s`** (`90.306s`) | **`79.71`** | `0.04 ms / 45.36 ms` | needle **PASS** (`ev=0.0`) |
| `COLD_256K` (`238K` tok) | `238,166 / 128` | **`2,094.69 tok/s`** (`113.700s`) | **`62.36`** | `0.04 ms / 48.17 ms` | needle **PASS** (`ev=0.0`) |
| `C4_4K` (`max_seqs=1`) | `1,024` (`20.01s`) | `agg_e2e=51.17` | `per_req=81.10` | `0.04 ms / 40.16 ms` | `max=52.04 ms` (queued) |
| `MIXED_1D4K_1P16K` (`max_seqs=1`) | `15,402 / 512` | BG `1,103.82` (`13.953s`) | **`68.89`** | `0.04 ms / 40.39 ms` | `during_pf_max=43.21 ms`, `stalls_250/500=0/0` (queued) |

- **Gate 0/1:** All audited modules `relocs=0`, `v_movrel=0`, `flat_ops=0`, `spill=0v/0s`, `scratch=0B` (`hi2_v6` `69/72` on local ROCm 7.14 due to pre-existing `gemv_a8_{m6,grouped}` register counts identical to `e2240794`); `test p2p --gpus 0,1,2,3` and `test deepseek41 --gpus 0,1` **PASS**.

### `8× Radeon PRO V620` TrellisMX (`2.35bpw-FLARE`, `262K`, `PR #316`, `e2240794 → 34bf127c → cc85e697`)

Measured on the `8× V620` host (`8× Radeon PRO V620 gfx1030`, `backend=kfd_aql`, `p2p_bar hier=auto(G=4)`, caps untouched as observed on host: `GPU[1..7]=175 W`, pre-existing `GPU[0]=250 W` default cap; actual draw `93–108 W/GPU`, strictly `< 175 W`, `--max-seq-len 262144 --host-embed --speculator auto`, `env -u HIX2_MTP_PROF`, `engram=nvme_mxfp8`, `mtp=dspark_mxfp`, `kv=f16`, `max_seqs=4`, `chunk=2048`, `offload_vram=0MiB`, `resident=22.37GiB/rank`, `kfd_evicted_ms_delta=0.0`, `zero_rocm_maps=true`):

- **Gate 0/1 (`cc85e697`, ROCm 7.14):** `dsv41_trellismx.hsaco` (`relocs=0`, `v_movrel=0`, `flat_ops=0`, `spill=0v/0s`, `scratch=0B`, `kir verify-graph: 28/28 PASS`); `test deepseek41-trellismx --gpus 0` **29/29 PASS**; `test deepseek41 --gpus 0,1` **PASS**.
- **Progression (`--profile full --speculator none` & `HIX2_MTP_PROF=1`, `e2240794` → `34bf127c` → `cc85e697`):**

| Metric | `e2240794` (baseline) | `34bf127c` (R1) | `cc85e697` (R2) | R2 vs Baseline |
|---|---:|---:|---:|---:|
| PF chunk (`m=2024 / 1926 / 2004`, `pos=0`) `moe` | `1,882.49 ms` | `690.06 ms` | **`677.48 ms`** | **`2.78×`** (`2.75×/tok`) |
| PF chunk `ar2` | `2,853.70 ms` | `530.72 ms` | **`520.55 ms`** | **`5.48×`** |
| PF chunk `qkv + ffn_sh` | `349.02 ms` | `333.03 ms` | `350.10 ms` | `1.00×` |
| PF chunk `sum` (`tok/s` compute) | `5,434.29 ms` (`372.5`) | `1,890.69 ms` (`1,018.7`) | **`1,909.48 ms`** (`1,049.5`) | **`2.82×/tok`** |
| `m=16, pos=0` (`sum / moe / ar2`) | `366.49 / 166.22 / 150.70 ms` | `134.32 / 59.39 / 27.95 ms` | **`132.43 / 58.58 / 27.11 ms`** | **`2.77×`** |
| `m=1` decode (`--speculator none`) | `16.3 tok/s` (`61.28 ms`) | `27.7 tok/s` (`36.16 ms`) | **`28.2 tok/s`** (`35.45 ms`) | **`1.73×`** |
| `HIX2_MTP_PROF=1` (`--speculator auto`, `pt=16 ct=24`) | `26.1 tok/s` (`96.2–117.2 ms`) | `46.3 tok/s` (`53.1–56.9 ms`) | `45.7 tok/s` (`51.9–57.1 ms`) | **`1.75×`** |

- **Partial Stage B `262K`-ctx receipt (`--speculator auto`, `env -u HIX2_MTP_PROF`, `spec_accept_rate=0.575839`, `2.991989 tok/step`, `1,492/2,591` over `749` steps, `5/5` needles PASS; omits sustained `16K`/`64K` `c=1` decode, and `COLD_256K` TTFT/rate implies `~238K` prompt tokens, below `262,144`):**

| Cell | `e2240794` | `cc85e697` | Speedup |
|---|---:|---:|---:|
| `DEC_math512` (`tok/s`, `e2e`) | `25.31` (`24.23`) | **`46.63`** (`45.24`) | **`1.84×`** |
| `DEC_code512` (`tok/s`, `e2e`) | `19.85` (`19.33`) | **`46.48`** (`45.44`) | **`2.34×`** |
| `COLD_16K` (`eff_pf` / `dec` / needle) | `386.33 / 22.53` / PASS | **`1,030.08` (`14.629s`) / `46.93`** / PASS | **`2.67×` pf / `2.08×` dec** |
| `COLD_64K` (`eff_pf` / `dec` / needle) | `418.46 / 25.34` / PASS | **`1,059.90` (`57.241s`) / `46.08`** / PASS | **`2.53×` pf / `1.82×` dec** |
| `COLD_128K` (`eff_pf` / `dec` / needle) | `435.80 / 24.52` / PASS | **`1,048.25` (`116.282s`) / `41.24`** / PASS | **`2.41×` pf / `1.68×` dec** |
| `COLD_200K` (`eff_pf` / `dec` / needle) | `444.80 / 25.42` / PASS | **`1,047.47` (`181.808s`) / `40.91`** / PASS | **`2.35×` pf / `1.61×` dec** |
| `COLD_256K` (`~238K` tok implied) | `447.59 / 16.07` / PASS | **`1,047.24` (`227.422s`) / `36.82`** / PASS | **`2.34×` pf / `2.29×` dec** |
| `C4_4K` (`agg_e2e / per_req_dec / p95 / max`) | `9.71 / 3.70 / 252.28 ms / 16,076.33 ms` | **`19.50 / 6.46 / 151.09 ms / 5,774.44 ms`** | **`2.01×`** |
| `MIXED_1D4K_1P16K` (`eff_pf / dec / during_pf_max / stalls`) | `315.92 / 8.70 / 5,770.16 ms / 7,7` | **`916.89 / 18.27 / 2,091.31 ms / 8,8`** | **`2.90×` pf / `2.10×` dec** |

*(R1 `34bf127c` quick `--speculator auto`: `DEC_math512=45.59`, `DEC_code512=40.51`, `COLD_64K=1,029.62 / 36.69` PASS.)*

---

## 1C. Mistral-5-Nano (`95B-A7B`, `HI2 v6.2 3.9bpw` + QAD + Vision + MTP)

Measured in quiet-window `BENCHMARKING.md` suites on an **`8× V620` host** (`hix2 --gpus` enumerates `/dev/kfd` `8× Radeon PRO V620` [`0x73a1` / `gfx1030`, zero W7800s present in KFD topology]; Lane B `--gpus 4,5,6,7` for `PR #190` ABBA and Lane A `--gpus 0,1,2,3` for `PRs #184/#185/#189`, loopback `127.0.0.1`, `env -u HIX2_PROF -u HIX2_MTP_PROF`, `--max-seq-len 262144`, `kfd_evicted_ms_delta = 0.0`, `during_pf_stalls = 0`, `zero_rocm_maps = true`).

### `TP=4` `262K` ABBA Qualification (`PR #190`, `c086b6c`, `mistral5_hi2_v62_vision.hix2pack`)

Quiet-window `2×2` ABBA (`A1, B1, B2, A2`) comparing `origin/main` baseline `A` (`b7da747`) vs `PR #190` head `B` (`1742f67`, merged as `c086b6c`):

#### `TP=4 fp16` (`kv_pool_tokens = 880,880`, MTP on)

| Workload | Metric | Baseline `A` Mean | Head `B` Mean | Delta |
|---|---|---:|---:|---:|
| `math512` (`c=1`, MTP) | Decode tok/s (`itl_p50`) | `88.29` (`19.08 ms`) | **`103.56`** (`15.95 ms`) | **+17.3%** (`-16.4%` ITL) |
| `code512` (`c=1`, MTP) | Decode tok/s (`itl_p50`) | `82.28` (`19.12 ms`) | **`102.61`** (`15.96 ms`) | **+24.7%** (`-16.5%` ITL) |
| `c=1` MTP | `spec_accept_rate` | `0.6959` | **`0.7229`** | **+2.7 pp** |
| `c4_4k` (`c=4`, MTP) | Agg / Per-req decode (`tok/s`) | `90.71` / `28.72` | **`126.47`** / **`45.39`** | **+39.4%** agg / **+58.0%** per-req |
| `mixed_1dec4k_1cold16k` | Decode / Cold PF (`tok/s`) | `37.03` / `2,906.0` | **`53.47`** / **`3,094.4`** | **+44.4%** dec / **+6.5%** pf |
| `mixed_1dec4k_1cold16k` | `during_pf` ITL p50 (`stalls`) | `147.42 ms` (`0`) | **`134.38 ms`** (`0`) | **-8.8%** ITL (`0` stalls) |
| Cold `64K` (`cached=0`) | Prefill / Decode (`itl_p50`) | `4,037.21` / `80.84` (`22.14 ms`) | **`4,218.98`** / **`94.97`** (`18.62 ms`) | **+4.5%** pf / **+17.5%** dec |
| Cold `128K` (`cached=0`) | Prefill / Decode (`itl_p50`, needle) | `3,401.93` / `76.68` (`23.90 ms`) | **`3,546.82`** / **`84.07`** (`20.42 ms`, **PASS**) | **+4.3%** pf / **+9.6%** dec |
| Cold `200K` (`cached=0`) | Prefill / Decode (`itl_p50`, needle) | `2,885.50` / `69.36` (`25.46 ms`) | **`2,984.91`** / **`79.36`** (`21.94 ms`, **PASS**) | **+3.4%** pf / **+14.4%** dec |
| Cold `256K` (`cached=0`) | Prefill / Decode (`itl_p50`, needle) | `2,571.07` / `65.40` (`26.94 ms`) | **`2,650.58`** / **`75.94`** (`23.20 ms`, **PASS**) | **+3.1%** pf / **+16.1%** dec |

#### `TP=4 fp16 --speculator none` (MTP-off 1-token/step)

| Workload | Baseline `A` | Head `B` | Delta |
|---|---|---|---|
| `math512` (`c=1`) | `57.92 tok/s` (`17.00 ms`) | **`72.63 tok/s`** (`13.46 ms`) | **+25.4%** (`-20.8%` ITL) |
| `code512` (`c=1`) | `57.80 tok/s` (`17.00 ms`) | **`72.51 tok/s`** (`13.47 ms`) | **+25.4%** (`-20.8%` ITL) |
| `c4_4k` (`c=4`) | `92.04` agg / `28.61` per-req (`29.00 ms`) | **`121.65` agg / `40.02` per-req** (`19.37 ms`) | **+32.2%** agg / **+39.9%** per-req |
| `mixed_1dec4k_1cold16k` | `37.35` dec / `3,212.29` pf (`0` stalls) | **`45.24` dec / `3,512.81` pf** (`0` stalls) | **+21.1%** dec / **+9.4%** pf |

#### `TP=4 int8_per32` (`kv_pool_tokens = 1,658,128`, MTP on)

| Workload | Baseline `A` Mean | Head `B` Mean | Delta |
|---|---|---|---|
| `math512` (`c=1`) | `87.41 tok/s` (`19.07 ms`) | **`105.47 tok/s`** (`15.89 ms`) | **+20.7%** (`-16.7%` ITL) |
| `code512` (`c=1`) | `82.13 tok/s` (`19.10 ms`) | **`98.42 tok/s`** (`16.01 ms`) | **+19.8%** (`-16.2%` ITL) |
| `c4_4k` (`c=4`) | `91.33` agg / `28.95` per-req | **`128.68` agg / `44.97` per-req** | **+40.9%** agg / **+55.3%** per-req |
| `mixed_1dec4k_1cold16k` | `36.72` dec / `2,846.7` pf (`0` stalls) | **`53.61` dec / `3,037.0` pf** (`0` stalls) | **+46.0%** dec / **+6.7%** pf |
| `64K` / `128K` / `200K` / `256K` dec | `78.36` / `73.25` / `69.42` / `64.99 tok/s` | **`96.53` / `88.03` / `80.08` / `76.75 tok/s`** | `+23.2% / +20.2% / +15.4% / +18.1%` (all needles **PASS**) |

### Radix Prefix Cache, `dsa_kvstream`, `TP=2`, & Pixtral Vision (`PRs #186, #187, #189`)

- **Radix Prefix Cache (`PR #189`, `b7da747`, `TP=4 int8_per32`, `262K`):**
  - `All-VRAM` cached TTFT: `64K` `16,586 -> 637.8 ms` (**`26.01×`**, needle PASS); `128K` `37,746 -> 624.2 ms` (**`60.47×`**, needle PASS).
  - `dsa_kvstream` (`--kv-resident 65536`) cached TTFT: `64K` **`704.9 ms` (`25.21×`)**; `128K` **`736.1 ms` (`53.63×`)**.
- **`dsa_kvstream` + `GDP_BANKS=2` (`PR #187`, `5b931c0`, `262K`, pre-`#190` decode opts, text-only `47.59 GiB` pack for `TP=2`):**
  - `TP=4 int8 --kv-resident 65536`: **`16,506 MiB/rank`** (`-8,561 MiB/rank` vs All-VRAM), `math512 = 85.85 tok/s`, `256K = 2,495.8 pf / 66.52 dec` (`99.48%` ring hit).
  - `TP=2 int8 --kv-resident 65536`: **`1,279,856`-token KV pool** (`3.60×` vs `#185`'s `355,232`), `256K = 1,548.0 tok/s pf / 53.37 tok/s dec` (`99.82%` ring hit, needle PASS).
  - `TP=2 int8` All-VRAM (`GDP_BANKS=2`): **`466,640`-token KV pool** (`+31.4%` vs `#185`), `math512 = 65.96 tok/s`, `c4_4k = 70.04 tok/s`.
  - `TP=2 fp16` auto `dsa_kvstream`: **`332,928`-token KV pool** (previously infeasible at `262K`), `math512 = 64.13 tok/s`, `256K = 1,541.6 pf / 49.41 dec` (`99.57%` hit, needle PASS).
- **Pixtral Vision + VCN 3.0 DMA-BUF (`PR #186`, `7e155a6`):** `mistral5_vit_oracle_hd128` (`cos=1.000000`), `mistral5_vision_vcn_dmabuf` (`cos=1.000000`, `vcn_dec=0.890 ms`), live `TP=4` images up to `1540×1540` (`3,025` merged tokens). *(Note: adding the `3.11 GiB` Rank-0 Vision weights + scratch exceeds `TP=2` `30 GiB` V620 VRAM on the `3.90 bpw` pack, so `3.90 bpw + Vision` requires `TP=4`.)*

### `TP=4` Prefill on a non-switched PCIe host (**screening-only** for 128-token decode/concurrency rows): all-reduce autotune + DSA indexer (`BlivionIaG/Mistral-5-Nano-95B-A7B-HI2-v6.2-3.9bpw` `model.hix2pack`, `3.9 bpw`, vision enabled)

**Host:** `4× Radeon PRO V620` (`gfx1030`) on `4` separate EPYC 7532 root complexes (Gen4 x16, `32 GiB` BARs, no PCIe switch, no KFD GPU↔GPU links, IOMMU in translated `DMA_LAZY` mode). This is a different topology from the reference host behind the `PR #190` tables above, so absolute numbers are **not** comparable across the two. Same host/GPUs for `base` and `head`; fresh server per run; `env -u HIX2_MTP_PROF`; loopback; `--max-seq-len 262144 --max-active-seqs 4`, `kv_cache=fp16`, MTP `k=3`, chunk `2048`; `kfd_evicted_ms_delta = 0` and `zero_rocm_maps = true` in every run.

ABBA (`base, head, head, base`), `base = 6d7f87f` (upstream `main`), `head = e65f83f`, cold prompts (`cached_tokens = 0`), `128`-token greedy generation (**screening-only** — this run omits sustained long-context `c=1` decode and uses `128`-token decode after cold prefill; see the partial switched-host `8× V620` verification table below):

| Workload | Metric | `base` runs | `head` runs | Verdict |
|---|---|---:|---:|---|
| Cold `1K` | Prefill tok/s | `378.4` / `378.9` | `1,861.7` / `1,861.3` | IMPROVED (screening-only) |
| Cold `16K` | Prefill tok/s | `527.5` / `528.9` | `3,254.0` / `3,253.4` | IMPROVED (screening-only) |
| Cold `32K` | Prefill tok/s | `522.6` / `523.8` | `3,197.9` / `3,183.7` | IMPROVED (screening-only) |
| Cold `128K` (needle PASS) | Prefill tok/s | `507.1` / `507.0` | `2,802.1` / `2,799.9` | IMPROVED (screening-only) |
| Cold `256K` (needle PASS) | Prefill tok/s | `483.8` / `485.8` | `2,329.3` / `2,330.1` | IMPROVED (screening-only) |
| `math512` / `code512` (`c=1`, MTP) | Decode tok/s | `103.8, 103.8` / `89.7, 89.7` | `108.3, 108.2` / `93.4, 93.1` | IMPROVED (screening-only) |
| `c4_4k` | Agg decode tok/s / worst ITL | `26.9, 26.9` / `1,508, 1,509 ms` | `99.6, 100.3` / `270, 227 ms` | IMPROVED (screening-only) |
| `mixed_1dec4k_1cold16k` | Cold PF tok/s / `during_pf` ITL p95 | `302, 302` / `1,492, 1,494 ms` | `2,185, 2,188` / `219, 219 ms` | IMPROVED (screening-only) |

- **Cause:** On `base` (`6d7f87f`), `selectAllReduceStrategy()` enables `legacy_ti8` for symmetric BAR FP16 reductions with `>= 32K` elements when `getP2pUseTi8()` is true (default) and `piecewise_mode != .on`, and otherwise selects `coded_u4` for `>= 16K`-element FP16 reductions at `W>2` (e.g., when shards are asymmetric, `piecewise_mode == .on`, `HIX2_P2P_NO_TI8=1`, or `16K <= chunk_elems < 32K`). On this non-switched host (asymmetric shards; `#220` profile recorded `32,294` `hix2_p2p_allreduce_coded_u4_f16` calls), a `12 MiB` `coded_u4` reduce takes `43 ms` vs `8.2 ms` (BAR exact, `pipe_exact`) vs `4.0 ms` (host-mailbox exact); that `43 ms` attribution applies to the `coded_u4` path, not symmetric default-TI8 BAR reductions. `TpGroup` now optionally autotunes `(transport, coded)` at init (Mistral 5 opts in; `HIX2_TP_AUTOTUNE=0` disables; skipped when any of `HIX2_P2P`, `HIX2_P2P_CODED`, `HIX2_TP_PRIO_QUEUE` is set, or when `HIX2_P2P_HIER=1`).
- **Indexer:** `DSA_IDX_BATCH 32 → 128`, `dsa_idx_scores` b128-vectorized LDS tiles with `4 rows × 2 keys` per lane. Bit-exact (`10/10` `[HASH]` fingerprints identical to the original kernel). `idx_scores` bm=32 ctx `131K`: `~614 → ~393 µs`; `idx_topk` per `32` rows: `~274 → ~77 µs` (3 runs each).
- **Determinism caveat:** for prompts `>= 16K` greedy text is not run-to-run reproducible even on `base` (near-tie flips in the sparse indexer path); `1K`, `math512`, `code512` text hashes are identical across all four runs. See the PR for the noise-relative comparison.
- VRAM: KV pool `1,048,576 → 1,040,960` tokens (`-0.7%`, larger indexer scratch).

### Partial Switched-Host Verification (`8× V620` host, single-run, non-ABBA; `Mistral-5-Nano-95B-A7B-HI2-v6.2-3.9bpw/model.hix2pack`)

Quiet-window single-run **partial** serving check on the `8× V620` host (`kfd_evicted_ms_delta = 0.0`, `zero_rocm_maps = true`). **Not a full Stage B `BENCHMARKING.md` qualification:** sustained `16K`/`64K` `c=1` decode, mixed prefill/decode ITL guard, and an ABBA repeat pair were not run in this check, and post-prefill decode after needle verification uses short completions (`ct = 152–192`).

| Config | `[P2P-AUTOTUNE]` Selection | Sustained Decode (`c=1` / `c=4`) | Cold Long-Context Prefill / Decode (needle, `ct = 152–192`) |
|---|---|---|---|
| `TP=2 --kv-cache int8` (`131K`) | `p2p_bar/coded_auto` (`1.97 ms` / `23.6 µs`) | `DEC_math512 = 54.51 tok/s` (`p95 = 46.11 ms`) | `COLD_64K = 1,114.83 tok/s` (`dec = 47.47`, **PASS**) |
| `TP=4` (`262K`, `0xcf,0xd2,0xd5,0xd8`) | `p2p_bar/coded_auto` (`0.72 ms` / `28.3 µs`, `2.17×` vs `p2p_bar/exact`, `15.1×` vs `host_mailbox/exact`) | `DEC_math512 = 105.98 tok/s` (`p50 = 0.04 ms`, `p95 = 21.06 ms`, `p99 = 21.41 ms`), `DEC_code512 = 92.10 tok/s` (`p50 = 17.89 ms`, `p95 = 19.32 ms`, `p99 = 20.93 ms`), `C4_4K agg_e2e = 102.63 tok/s` (`per_req_dec = 37.87 tok/s`, `itl_p50 = 22.14 ms`, `itl_p95 = 104.12 ms`, `itl_max = 181.51 ms`) | `64K = 4,923.47` (`dec = 93.19`, **PASS**), `128K = 4,427.12` (`dec = 97.33`, **PASS**), `200K = 3,810.28` (`dec = 90.35`, **PASS**), `256K = 3,476.39` (`dec = 92.90`, **PASS**) |

### Non-Regression A/B (`PR #300`, `6e26a177` → `5902a609`, `8× V620` host, `Mistral-5-Nano-95B-A7B-HI2-v6.2-3.9bpw/model.hix2pack`)

Same host (`8× Radeon PRO V620 gfx1030`, caps untouched as observed on host: `GPU[1..7]=175 W`, pre-existing `GPU[0]=250 W` default cap), `env -u HIX2_MTP_PROF`, `zero_rocm_maps=true`, `kfd_evicted_ms_delta=0.0`, `test p2p --gpus 0,1,2,3` **PASS** (`same_pex_switch=true`, `aborts=0`, `rank_diff_bytes=0`, `ev=0 ms`), MTP active (`spec_accept_rate` rose `0.4889 → 0.5037` on `TP=4` and `0.4748 → 0.4806` on `TP=2`):

| Config / Workload | `6e26a177` (`origin/main`) | `5902a609` (`#300`) | Delta / Notes |
|---|---:|---:|---|
| `TP=4` (`262K`) `DEC_math512` / `DEC_code512` | `105.33` / `94.12 tok/s` | **`109.13`** / `92.68 tok/s` | `+3.61%` / `-1.53%` |
| `TP=4` (`262K`) `C4_4K` `agg_e2e` / `per_req_dec` | `99.01` / `36.69 tok/s` | **`100.83`** / `36.67 tok/s` | `+1.84%` / `-0.05%` (`itl_p50` `21.97 → 22.52 ms`, `itl_p95` `80.46 → 78.02 ms`) |
| `TP=4` (`262K`) `MIXED_1D4K_1P16K` BG PF / dec | `3,335.64` / `53.99 tok/s` | **`3,464.17`** / **`58.37 tok/s`** | `+3.85%` / `+8.11%` (`during_pf_p95` `163.63 → 151.87 ms`, `stalls=0`) |
| `TP=4` (`262K`) `COLD_64K` `eff_pf` / `dec` | `4,612.19` / `100.56 tok/s` | **`5,071.76`** / `97.02 tok/s` | `+9.96%` / `-3.52%` (short `ct=133/131`, needle **PASS**) |
| `TP=4` (`262K`) `COLD_256K` `eff_pf` / `dec` | `2,860.07` / `90.39 tok/s` | **`3,483.68`** / **`91.54 tok/s`** | `+21.80%` / `+1.27%` (needle **PASS**) |
| `TP=2` (`131K`, `int8`) `DEC_math512` / `DEC_code512` | `54.90` / `49.25 tok/s` | **`55.47`** / `48.05 tok/s` | `+1.04%` / `-2.44%` |
| `TP=2` (`131K`, `int8`) `COLD_64K` `eff_pf` / `dec` | `1,095.54` / `45.33 tok/s` | **`1,115.32`** / **`48.14 tok/s`** | `+1.81%` / `+6.20%` (needle **PASS**) |

`[P2P-AUTOTUNE]` selected `p2p_bar/coded_auto` on both `TP=4` (`0.72 ms` vs `1.55 ms`) and `TP=2` (`1.97 ms` vs `2.00 ms`).

---

## 2. Qwen4-35B-A3B (`HI2 v5 4bpw` & `HI2 v6.0`)

GPU sampling and `int8_per32` KV attention execute inside the persistent Wave32 megakernel (`hix2 serve`). `PR #75` (`e366d6c`) adds `HI2 v6.0` (`sdot4_i8` RDNA2 + `WMMA_i8` RDNA3), and `PR #76` (`27bfb0c`) adds opt-in `--profile <step|phase|full>` + `/debug/profile` telemetry and 13-probe eBPF monitoring (`0.00%` opt-out impact).

### Prefill & Mixed-Serving Wave 2 (`PR #77`, `093556f`)

#### Radeon PRO V620 (`gfx1030`, solo `GPU 0` on the `8× V620` host, `--max-seq-len 131072 --kv-cache int8 --max-active-seqs 4`, `chunk=768`, `kfd_evicted_ms_delta=0 ms`)

| Workload / Metric | Wave 1 (`f15815c` / `cd0e1eb`) | Wave 2 (`093556f`) | Delta |
|---|---:|---:|---|
| Cold `4K` (`3998 tok`) prefill / TTFT | `2387.82 tok/s` / `1.674s` | **`2909.47 tok/s`** / **`1.374s`** | **+21.8%** (`-17.9%` TTFT) |
| Cold `16K` (`15892 tok`) prefill / TTFT | `2210.49 tok/s` / `7.189s` | **`2743.87 tok/s`** / **`5.792s`** | **+24.1%** (`-19.4%` TTFT) |
| Cold `32K` (`31814 tok`) prefill / TTFT | `2143.52 tok/s` / `14.842s` | **`2711.69 tok/s`** / **`11.732s`** | **+26.5%** (`-21.0%` TTFT) |
| Warm Radix `16K` (`15872+256`) TTFT / uncached / eff | `0.175s` / `1460.85` / `92,034 tok/s` | **`0.148s`** / **`1725.17`** / **`108,685 tok/s`** | **+18.1% uncached** |
| `warm4k_c1` per-req / e2e / TTFT / p95 | `83.51` / `69.69` / `0.166s` / `12.20ms` | `83.48` / **`71.00`** / **`0.149s`** / `12.24ms` | **-10.2% TTFT**, parity |
| `warm4k_c2` agg / e2e / p50 / p95 | `108.00` / `74.08` / `18.53ms` / `51.88ms` | **`109.60`** / **`88.15`** / **`18.25ms`** / **`18.65ms`** | **+19.0% e2e**, **`-64.1%` p95** |
| `warm4k_c4` agg / e2e / p50 / p95 | `175.75` / `89.20` / `22.43ms` / `58.50ms` | **`185.56`** / **`129.30`** / **`21.45ms`** / **`36.56ms`** | **+44.9% e2e**, **`-37.5%` p95** |
| `cold4k_c2` / `cold4k_c4` e2e | `19.23` / `16.83 tok/s` | **`27.55`** / **`24.91 tok/s`** | **+43.3% / +48.0% e2e** |
| Mixed `1dec_4k+1cold_4k` `pf_rate` / stalls | `553.8 tok/s` / `stalls=128` | **`1381.9 tok/s`** / `stalls=43` | **2.50x prefill**, `-66%` stalls |
| Mixed `2dec_4k+1cold_4k` `pf_rate` / `dur_p50` / stalls | `530.3 tok/s` / `56.45ms` / `stalls=0` | **`1328.5 tok/s`** / `68.32ms` / **`stalls=0`** | **2.51x prefill**, `stalls=0` |
| Mixed `1dec_4k+1cold_16k` `pf_rate` / stalls | `536.2 tok/s` / `stalls=511` | **`1335.4 tok/s`** / `stalls=168` | **2.49x prefill**, `-67%` stalls |
| `test real-qwen4` mega (`3x`, `M=5`) / `NO_MEGA=1` | `11.31–11.37` / `14.31 ms/tok` | `11.36 / 11.38 / 11.39` (**`14.18 ms/tok`** `NO_MEGA`) | `rel_l2=0.000e0`, `4/4` exact, `"15 * 17 = 255.255"` |

#### Radeon RX 7900 XTX (`gfx1100`, solo `GPU 0` `kfd_evicted_ms_delta=0 ms`)

- **`test real-qwen4` (`3x`):** `prefill=18.73–20.16 ms`, **`decode=6.22 ms/tok` (`160.66 tok/s` median)**, `rel_l2=0.000e0`, `4/4` exact, `"15 * 17 = 255.255"`.
- **`test real-qwen4 NO_MEGA=1`:** **`prefill=19.88 ms`**, **`decode=8.47 ms/tok` (`118.12 tok/s`)**, `graph_captures=1`, `graph_hits=14`.
- **`serve --max-seq-len 131072 --kv-cache int8 --max-active-seqs 1` (`chunk=576`, `c1_only`):**
  - Cold `4K` (`3998 tok`): **`5963.01 tok/s`** (`ttft=0.670s`, `dec=151.96 tok/s`, `p50=6.68ms`, `p95=6.73ms`; **+38.8%** vs Wave 1 `4295.06`)
  - Cold `16K` (`15892 tok`): **`5526.80 tok/s`** (`ttft=2.875s`, `dec=148.62 tok/s`, `p50=6.94ms`, `p95=7.00ms`; **+40.4%** vs Wave 1 `3937.55`)
  - Cold `32K` (`31814 tok`): **`5347.46 tok/s`** (`ttft=5.949s`, `dec=141.52 tok/s`, `p95=7.37ms`; **+41.4%** vs Wave 1 `3782.13`)
  - Warm Radix `16K` (`15872+256`): **`ttft=0.085s`**, eff **`190,845 tok/s`**, uncached **`3029.29 tok/s`**, `dec=148.00 tok/s`
- **`serve --max-seq-len 16384 --kv-cache int8 --max-active-seqs 4` (`chunk=768`, `c24_mixed`):**
  - `warm4k_c1`: `dec=152.03 tok/s`, `e2e=129.04`, `ttft=0.083s`, `p50=6.68ms`, `p95=6.69ms`
  - `warm4k_c2`: `per_req=93.92`, **`agg=185.92 tok/s`**, **`e2e=160.06 tok/s`**, `p50=10.74ms`, `p95=10.87ms`
  - `warm4k_c4`: `per_req=74.02`, **`agg=309.54 tok/s`**, **`e2e=231.21 tok/s`**, `p50=12.88ms`, **`p95=15.17ms`** (**+41.2% e2e**, **`-56.9%` p95** vs Wave 1)
  - `cold4k_c2` / `cold4k_c4` e2e: **`57.19`** / **`54.27 tok/s`** (`+66%` / `+77%` vs Wave 1 `34.45` / `30.71`)
  - Mixed `1dec_4k+1cold_4k`: **`pf_rate=3072.6 tok/s`** (**3.39x** vs Wave 1 `907.2`), `during_pf p50=39.18ms`, `stalls=31` (`-76%`)
  - Mixed `2dec_4k+1cold_4k`: **`pf_rate=3006.0 tok/s`** (**3.46x** vs Wave 1 `868.6`), `pure_p50=10.71ms` (**3.2x faster** than Wave 1 `34.37ms`, tightening relative stall threshold from `85.9ms` -> `35.7ms`; `during_pf p50=39.16ms` vs `34.21ms`)
  - Mixed `1dec_4k+1cold_16k`: **`pf_rate=2891.2 tok/s`** (**3.36x** vs Wave 1 `861.0`), `stalls=125` (`-75%`)

### Prefill & Mixed-Serving Wave 1 (`PR #73`, `f15815c` / `cd0e1eb`)

#### Radeon PRO V620 (`gfx1030`, solo `GPU 0` on the `8× V620` host, `--max-seq-len 131072 --kv-cache int8 --max-active-seqs 4`, `kfd_evicted_ms_delta=0 ms`)

| Workload / Metric | `main` (`fb389cf`) | Wave 1 (`cd0e1eb`) | Delta |
|---|---:|---:|---|
| Cold `4K` (`3998 tok`) prefill / TTFT | `1365.32 tok/s` / `2.928s` | **`2387.82 tok/s`** / **`1.674s`** | **+74.9%** (`-42.8%` TTFT) |
| Cold `16K` (`15892 tok`) prefill / TTFT | `1324.45 tok/s` / `11.999s` | **`2210.49 tok/s`** / **`7.189s`** | **+66.9%** (`-40.1%` TTFT) |
| Cold `32K` (`31814 tok`) prefill / TTFT | `1297.72 tok/s` / `24.515s` | **`2143.52 tok/s`** / **`14.842s`** | **+65.2%** (`-39.5%` TTFT) |
| Warm Radix `16K` (`15872+256`) TTFT / uncached / eff | `0.206s` / `1243.37` / `78332 tok/s` | **`0.175s`** / **`1460.85`** / **`92034 tok/s`** | **+17.5% uncached** |
| `warm4k_c1` per-req / e2e / TTFT / p95 | `84.69` / `68.02` / `0.200s` / `12.01ms` | `83.51` / `69.69` / `0.166s` / `12.20ms` | parity (`+2.5%` e2e) |
| `warm4k_c2` per-req / agg / e2e / TTFT_max / p95 | `48.24` / `107.90` / `67.25` / `0.817s` / `75.92ms` | **`50.47`** / **`108.00`** / **`74.08`** / **`0.644s`** / **`51.88ms`** | **+10.2% e2e**, `-31.7%` p95 |
| `warm4k_c4` per-req / agg / e2e / TTFT_max / p95 | `34.35` / `178.82` / `77.67` / `2.083s` / `80.01ms` | **`37.35`** / `175.75` / **`89.20`** / **`1.638s`** / **`58.50ms`** | **+14.8% e2e**, `-26.9%` p95 |
| `cold4k_c2` agg / e2e / TTFT_max / p95 | `98.65` / `13.16` / `9.124s` / `76.19ms` | **`102.00`** / **`19.23`** / **`5.995s`** / **`56.53ms`** | **+46.1% e2e** |
| `cold4k_c4` agg / e2e / TTFT_max / p95 | `126.07` / `11.72` / `21.419s` / `76.45ms` | **`138.21`** / **`16.83`** / **`14.680s`** / **`57.13ms`** | **+43.6% e2e** |
| Mixed `1dec_4k+1cold_4k` `pf_rate` / `during_pf p50` | `426.58 tok/s` / `75.78ms` | **`553.75 tok/s`** / **`55.44ms`** | **+29.8%**, `-26.8%` ITL |
| Mixed `2dec_4k+1cold_4k` `pf_rate` / `during_pf p50` / stalls | `420.67 tok/s` / `76.20ms` / `stalls=0` | **`530.30 tok/s`** / **`56.45ms`** / **`stalls=0`** | **+26.1%**, `stalls=0` |
| Mixed `1dec_4k+1cold_16k` `pf_rate` / `during_pf p50` | `414.74 tok/s` / `77.38ms` | **`536.24 tok/s`** / **`57.89ms`** | **+29.3%**, `-25.2%` ITL |
| `test real-qwen4` mega (`M=5`, 3×) | `11.35 ms/tok` (`88.1 tok/s`) | `27.08–27.32 ms` pf, `11.31 / 11.36 / 11.37 ms/tok` (`88.38–87.94 tok/s`) | `rel_l2=0.000e0`, `4/4` exact, `"15 * 17 = 255.255"` |
| `test real-qwen4 NO_MEGA=1` (`M=5`) | `<= 14.37 ms/tok` | `27.50 ms` pf, **`14.31 ms/tok`** (`69.90 tok/s`) | `rel_l2=0.000e0`, `4/4` exact |

#### Radeon RX 7900 XTX (`gfx1100`, solo `GPU 0` `kfd_evicted_ms_delta=0 ms`)

- **`test real-qwen4` (w/ tokenizer):** **`prefill=19.29 ms`**, **`decode=6.20 ms/tok` (`161.23 tok/s`)**, `rel_l2=0.000e0`, `4/4` exact, `"15 * 17 = 255.255"` (vs live `main`: `6.64 ms/tok`, `150.69 tok/s`, **+7.0%**).
- **`test real-qwen4 NO_MEGA=1`:** **`prefill=20.42 ms`**, **`decode=8.62 ms/tok` (`116.02 tok/s`)**, `graph_captures=1`, `graph_hits=14` (vs live `main`: `9.08 ms/tok`, `110.15 tok/s`, **+5.3%**).
- **`serve --max-seq-len 131072 --kv-cache int8 --max-active-seqs 1` (`chunk=576`, `c1_only`):**
  - Cold `4K` (`3998 tok`): **`4295.06 tok/s`** (`ttft=0.931s`, `dec=151.92 tok/s`, `p50=6.68ms`, `p95=6.75ms`)
  - Cold `16K` (`15892 tok`): **`3937.55 tok/s`** (`ttft=4.036s`, `dec=147.56 tok/s`, `p50=6.97ms`, `p95=7.02ms`)
  - Cold `32K` (`31814 tok`): **`3782.13 tok/s`** (`ttft=8.412s`, `dec=141.21 tok/s`, `p50=7.31ms`, `p95=7.37ms`)
  - Warm Radix `16K` (`15872+256`): `ttft=0.106s`, eff **`152278.00 tok/s`**, uncached **`2417.11 tok/s`**, `dec=148.03 tok/s`
- **`serve --max-seq-len 16384 --kv-cache int8 --max-active-seqs 4` (`chunk=768`, `c24_mixed`; live `main` could not boot `max_active_seqs=4`):**
  - `warm4k_c1`: `dec=151.86 tok/s`, `ttft=0.096s`, `p50=6.68ms`, `p95=6.73ms`
  - `warm4k_c2`: `per_req=91.81`, **`agg=182.02 tok/s`**, `e2e=150.12 tok/s`, `ttft_max=0.178s`, `p50=10.95ms`, `p95=11.12ms`
  - `warm4k_c4`: `per_req=61.87`, **`agg=289.03 tok/s`**, `e2e=163.72 tok/s`, `ttft_max=0.804s`, `p50=13.84ms`, `p95=35.23ms`
  - `cold4k_c2`: `per_req=90.60`, `agg=185.85 tok/s`, `ttft_max=3.349s`, `p50=8.76ms`, `p95=34.97ms`
  - `cold4k_c4`: `per_req=57.20`, `agg=228.79 tok/s`, `ttft_max=7.979s`, `p50=33.13ms`, `p95=34.97ms`
  - `2dec_4k+1cold_4k`: `pf_rate=868.6 tok/s`, `ttft=4.603s`, `during_pf p50=34.21ms`, **`stalls=0`**

### `TP=4` `262K` Experimental RDNA1 (`4× gfx1011`) ABBA Qualification (`PR #206`)

Measured in quiet-window `2×2` `BENCHMARKING.md` ABBA (`A1, B1, B2, A2`) on **4× Navi 12 (`gfx1011`, `8 GiB` HBM2/GPU = `32 GiB` total)** serving `BlivionIaG/Qwen4-35B-A3B-HI2-4bpw` (`--max-seq-len 262144`, loopback `127.0.0.1`, `env -u HIX2_MTP_PROF`, `kfd_evicted_ms_delta = 0.0 ms`, `zero_rocm_maps = true`). Comparing `#202` baseline `A` (`a0409c8`, MoE offload `2,398`/`2,199 MiB/rank`, `megakernel=false`) vs `#206` head `B` (`--host-embed` auto-enabled, auto `qsa_kvstream`, **100% resident `256/256` experts**, `moe_offload_vram_mb=0`, `megakernel=true`, `hix2_v5_gemm_a8_bm64_bn128` at `21.0 TOP/s` vs `13.7 TOP/s`, `0v/0s` spills):

| Workload (`--no-vision`) | `int8` `A` Mean | `int8` `B` Mean | `int8` Delta | `fp16` `A` Mean | `fp16` `B` Mean | `fp16` Delta |
|---|---:|---:|---:|---:|---:|---:|
| `math512` (`c=1`, MTP) | `89.55 tok/s` | **`105.20 tok/s`** | **+17.5%** (`p95 34.67→28.32 ms`) | `89.06 tok/s` | **`105.35 tok/s`** | **+18.3%** (`p95 36.27→28.22 ms`) |
| `code512` (`c=1`, MTP) | `86.93 tok/s` | **`90.75 tok/s`** | **+4.4%** (`p95 33.79→25.28 ms`) | `83.74 tok/s` | **`95.40 tok/s`** | **+13.9%** (`p95 35.75→27.78 ms`) |
| Cold `16K` pf / dec | `1,724.5 / 67.49` | **`3,563.6 / 89.18`** | **2.07× pf / +32.1% dec** | `1,439.0 / 67.09` | **`3,125.6 / 90.42`** | **2.17× pf / +34.8% dec** |
| Cold `64K` pf / dec | `1,759.3 / 48.21` | **`3,377.2 / 69.50`** | **1.92× pf / +44.2% dec** | `1,482.5 / 50.39` | **`2,857.8 / 77.93`** | **1.93× pf / +54.7% dec** |
| Cold `128K` pf / dec (needle) | `1,724.4 / 37.00` | **`3,185.6 / 57.26`** (PASS) | **1.85× pf / +54.8% dec** | `1,470.4 / 33.76` | **`2,582.0 / 57.28`** (PASS) | **1.76× pf / +69.7% dec** |
| Cold `200K` pf / dec (needle) | `1,684.0 / 30.05` | **`2,975.4 / 46.96`** (PASS) | **1.77× pf / +56.3% dec** | `1,435.6 / 26.04` | **`2,358.2 / 47.20`** (PASS) | **1.64× pf / +81.3% dec** |
| Cold `256K` pf / dec (needle) | `1,652.8 / 25.98` | **`2,830.5 / 43.12`** (PASS) | **1.71× pf / +66.0% dec** | `1,401.1 / 23.73` | **`2,209.7 / 39.76`** (PASS) | **1.58× pf / +67.6% dec** |
| `c4_4k` agg / per-req | `34.28 / 30.13` | **`69.22 / 89.06`** | **2.02× agg / 2.96× per-req** | `43.72 / 74.55` | **`75.55 / 101.82`** | **1.73× agg / +36.6% per-req** |
| `mixed_1dec4k_1cold16k` | `542.5 pf / 24.42 dec` | **`1,499.6 pf / 89.07 dec`** (`0` stalls) | **2.76× pf / 3.65× dec** | `778.4 pf / 73.31 dec` | **`1,517.4 pf / 103.52 dec`** (`0` stalls) | **1.95× pf / +41.2% dec** |
| `moe_offload` H2D misses | `3.92M` (`2,398 MiB`) | **`0`** (`100%` resident) | **-100% H2D misses** | `4.43M` (`2,199 MiB`) | **`0`** (`100%` resident) | **-100% H2D misses** |

- **MTP-off (`--speculator none`, `64K` `B`):** `int8` `math512/code512 = 87.07 / 87.53 tok/s` (`p95 11.62/11.58 ms`), `64K pf/dec = 2,957.9 / 68.24 tok/s`; `fp16` `math512/code512 = 85.89 / 86.11 tok/s` (`p95 11.75/11.77 ms`), `64K pf/dec = 3,328.1 / 67.57 tok/s` (`0` stalls, `evicted=0 ms`).
- **Vision-kept (`--kv-cache int8`, NO `--no-vision`, `262K` `B`):** Auto-enables `host_embed=true` + `hc_sharded=true` + `qsa_kvstream` (`chunk=832`, `moe_offload=0`, `megakernel=true`) inside `4× 8 GiB`: `math512/code512 = 107.37 / 93.78 tok/s`, `64K/128K/200K/256K pf = 2,568.5 / 2,404.1 / 2,246.5 / 2,143.2 tok/s`, `256K dec = 41.64 tok/s`, all needles PASS, `evicted=0 ms`.

### `TP=2` `262K` Dual-RDNA1 MoE Offload (`2× gfx1011`) ABBA Qualification (`PR #221`)

Measured in quiet-window `2×2` `BENCHMARKING.md` ABBA (`b1_262k`, `a1_128k`, `a2_128k`, `b2_128k`) on **2× Navi 12 (`gfx1011`, `--gpus 0,1`, `8 GiB` HBM2/GPU = `16 GiB` total)** serving `BlivionIaG/Qwen4-35B-A3B-HI2-4bpw.hix2pack` (`--tokenizer .../tokenizer-compat/tokenizer.json`, loopback `127.0.0.1`, `env -u HIX2_MTP_PROF`, `kfd_evicted_ms_delta = 0.0 ms`, `zero_rocm_maps = true`). Comparing baseline `A` (`--no-vision --kv-cache int8 --no-host-embed --kv-resident 0 --max-seq-len 262144` with `HIX2_QWEN4_PREFILL_CHUNK=512 HIX2_QWEN4_AUTO_POOL_PCT=60`, `pool=1,921 MiB/rank`, `chunk=512`, `max_seqs=7`) vs zero-flag `#221` head `B` (`--no-vision --kv-cache int8`, auto `max_seq_len=262144`, `host_embed=true`, `qsa_kvstream`, `pool=3,071 MiB/rank`, `chunk=1024`, `max_seqs=2`), plus full `262K` `--kv-cache fp16` (`pool=2,712 MiB/rank`, `chunk=1024`):

| Workload (`--no-vision`) | `int8` `A` Mean (`A1/A2`) | `int8` `B` Mean (`B1/B2`) | `int8` Delta | `fp16` `262K` (`B`) |
|---|---:|---:|---:|---:|
| `math512` (`c=1`, MTP) | `51.89 tok/s` | **`70.02 tok/s`** | **+34.9%** (`p95 62.93→44.94 ms`) | **`65.19 tok/s`** (`p95 50.85 ms`) |
| `code512` (`c=1`, MTP) | `38.28 tok/s` | **`53.22 tok/s`** | **+39.0%** (`p95 72.69→48.91 ms`) | **`54.97 tok/s`** (`p95 53.97 ms`) |
| Cold `16K` pf / dec | `351.14 / 37.80` | **`746.47 / 53.16`** | **2.13× pf / +40.6% dec** | **`624.69 / 61.46`** |
| Cold `64K` pf / dec | `352.02 / 31.02` | **`737.38 / 38.77`** | **2.09× pf / +25.0% dec** | **`630.83 / 38.74`** |
| Cold `128K` pf / dec (needle) | `350.01 / 28.32` | **`735.25 / 32.37`** (PASS) | **2.10× pf / +14.3% dec** | **`634.79 / 28.71`** (PASS) |
| Cold `200K` pf / dec (needle) | `—` | **`714.40 / 26.77`** (`B1`, PASS) | — | **`620.56 / 23.39`** (PASS) |
| Cold `256K` (`255,744`/`253,902`) pf / dec (needle) | `—` | **`702.67 / 24.10`** (`B1`, PASS) | — | **`615.93 / 20.97`** (PASS) |
| `c4_4k` agg / per-req | `7.30 / 15.48` | **`13.50 / 23.69`** | **1.85× agg / +53.0% per-req** (`p95 438.59→224.55 ms`) | **`11.83 / 16.14`** |
| `mixed_1dec4k_1cold16k` | `118.97 pf / 5.98 dec` | **`258.71 pf / 13.26 dec`** (`p95 234.30 ms`) | **2.17× pf / 2.22× dec** | **`193.63 pf / 9.27 dec`** |

- **MTP-off (`--speculator none --no-vision --kv-cache int8`, `64K` `B`):** Auto `max_seq_len=262144`, `pool=3,914 MiB/rank` (`82.92%` hit rate), `chunk=1024`: `math512/code512 = 47.45 / 45.05 tok/s` (`p95 23.49/26.21 ms`), `16K pf/dec = 939.06 / 39.26 tok/s`, `64K pf/dec = 927.79 / 28.79 tok/s`, `c4_4k = 13.33 agg / 18.66 per-req`, `mixed = 222.41 pf / 8.73 dec` (`0` stalls, `evicted=0 ms`).
- **Vision-kept (`--kv-cache int8`, NO `--no-vision`, `B`):** Auto `max_seq_len=198656`, `host_embed=true`, `qsa_kvstream`, `pool=2,551 MiB/rank`, `chunk=512`: `math512/code512 = 62.98 / 47.24 tok/s`, `16K/64K/128K pf = 414.31 / 411.03 / 400.98 tok/s`, `dec = 46.22 / 34.22 / 31.91 tok/s`, `128K` needle PASS, `c4_4k = 11.48 agg / 15.82 per-req`, `mixed = 174.26 pf / 10.02 dec`, `evicted=0 ms`.

### RDNA1 `Qwen4` (`TP=2` Offload, `TP=4` `262K`) & Multi-Quant Qualification (`PR #229`, `0c923131`)

Measured in quiet-window `2×2` `BENCHMARKING.md` ABBA (`A1, B1, B2, A2`) on a `4× V520` host (`gfx1011`, `model.hix2pack`, loopback `127.0.0.1`, `env -u HIX2_MTP_PROF`, `kfd_evicted_ms_delta = 0 ms`, `zero_rocm_maps = true`) comparing `origin/main` (`77dfaaa`) vs `PR #229` (`e945b21`):

- **`TP=2` `262K` Offload ABBA (`--gpus 0,1`, `--kv-cache int8 --no-vision`):** RDNA1 HC sharding (`moe_offload_vram_mb: 3,071 -> 3,363 MiB/rank`, `+292 MiB/rank`), EP deferred unrotate+combine, and short-burst offload guard:
  - Cold prefill (`cached=0`, unique-nonce needle **PASS** on all tiers): `64K` `741.0 ->` **`792.0 tok/s (+6.9%)`**, `128K` `723.5 ->` **`778.5 tok/s (+7.6%)`**, `200K` `711.0 ->` **`761.8 tok/s (+7.1%)`**, `256K` `700.2 ->` **`757.0 tok/s (+8.1%)`**.
  - `mixed` (`1dec4k + 1cold16k`, needle PASS): cold pf `332.6 ->` **`382.4 tok/s (+15.0%)`**, `dec p95/p99 ITL` `284.41 / 307.74 ms ->` **`243.68 / 271.97 ms (-14.3% / -11.6%)`**.
  - `c4_4k`: `12.30 ->` **`12.90 tok/s (+4.8%)`** agg (`max p95 ITL 286.20 ->` **`249.26 ms`**, `-12.9%`).
  - `c=1` decode: `math512` `71.81 ->` **`72.26 tok/s`** (`p95 46.09 ms`, vs `--speculator none` `46.65 tok/s` = **`+54.9%`** MTP), `64K_dec256` `42.97 -> 42.88 tok/s` (`p95 80.21 -> 73.97 ms`, vs `--speculator none` `28.70 tok/s` = **`+49.4%`** MTP), `code512` `60.36 -> 55.03 tok/s` (`p95 42.98 ms`; `--speculator none` `44.88 tok/s`).
- **`TP=4` `262K` ABBA & Multi-Config (`--gpus 0,1,2,3`, `moe_offload_vram_mb=0`, `megakernel=true`, `verify_mega=true`):**
  - `int8` `--no-vision` (`262K`, `chunk=1792`, `max_seqs=1`): `math512 / code512 = 112.55 / 92.59 tok/s` (vs `--speculator none` `86.89 / 86.92 tok/s`), `64K/128K/200K/256K` cold prefill = **`3,371.4 / 3,139.0 / 2,926.2 / 2,818.3 tok/s`** (needles **PASS**, parity with `A`: `3,362.6 / 3,139.4 / 2,921.5 / 2,803.8 tok/s`), `c4_short = 68.18 tok/s` agg, `mixed = 2,100.4 tok/s` pf (`+3.3%`, `0` stalls, needle **PASS**).
  - `fp16` `--no-vision` (`262K`, `chunk=1088`): `math512 / code512 = 111.35 / 90.59 tok/s`, `64K/128K/200K/256K` cold prefill = **`2,825.8 / 2,517.3 / 2,290.6 / 2,167.2 tok/s`** (needles **PASS**), `c4_4k = 64.71 tok/s` agg, `mixed = 1,896.7 tok/s` pf (`0` stalls).
  - Vision-kept `int8` (`262K`, `chunk=832`): `math512 / code512 = 114.87 / 90.17 tok/s`, `64K/128K/200K/256K` cold prefill = **`2,571.7 / 2,357.5 / 2,210.6 / 2,116.2 tok/s`** (needles **PASS**), `mixed = 1,668.1 tok/s` pf (`p95 26.22 ms`, `0` stalls).
  - Concurrent `64K` `int8` (`--max-seq-len 65536 --no-vision`, `chunk=3136`, `max_seqs=2`): `math512 / code512 = 115.46 / 94.75 tok/s`, `c4_short = 78.37 tok/s` agg (`p95 44.38 ms`), `c4_4k = 55.14 tok/s` agg (`p95 59.29 ms`), `mixed = 1,624.8 tok/s` pf (`p95 61.48 ms`, `0` stalls).
- **RDNA1 Multi-Quant (`GGML`/`FITQ`) & Standalone Suites (`e945b21`, `kfd_evicted_ms_delta=0 ms`):**
  - `fitq plain8` `[2048×6144]` (`--gpus 0`): `gemv_m1=150.7 us (83.6 GB/s)`, `sk4_m1=55.9 us (225.5 GB/s)`, `gemm_m128=294.9 us (10.92 TFLOPS)`. `GGML` `IQ4_NL..Q8_0`: `6.90–7.44 TFLOPS` (`sk4_m1=123.7–247.4 GB/s`).
  - `qwen4_gguf_moe_offload` GPU E2E parity (`n_exp=8, top_k=4, H=128, vram_slots=4, ram_slots=8`): `misses=35, evict=35, exact=true` **PASS** on `--gpus 0` and `--gpus 0,1,2,3`.
  - All suites **PASS** (`e945b21`): `hi2v5`, `iq4`, `fitq`, `glimmer`, `deepseek-mxfp`, `deepseek-mxfp-moe` (`18/18`), `qwen4`, `lfm3`, `vektor1` (`177.40 tok/s`), `qwen4-vision`, `mistral5-vision` (`--gpus 0`); `qwen4-megakernel`, `qwen4-e2e`, `p2p` (`--gpus 0,1,2,3`).

### Decode Roofline & Batched Serve (`PR #64` / `perf/qwen4-aql-ring`)

| Workload | Branch / Commit | V620 (`gfx1030`) | RX 7900 XTX (`gfx1100`) | Notes |
|---|---|---:|---:|---|
| Megakernel `c=1` decode (`T=0`) | `PR #64` (`5ba8022`) | **`84.78 tok/s`** (`11.80 ms/tok`, `55.6%` peak BW) | **`150.37 tok/s`** (`6.65 ms/tok`, `52.6%` peak BW) | `diffs=0/34`, `rel_l2=0.000e0`, `evicted=0 ms` |
| Concurrent serve `c=2` | `PR #64` (`ad0a7eb`) | **`102.5 tok/s`** (`+31.7%`) | **`150.7 tok/s`** (`+38.3%`) | Batched decode |
| Concurrent serve `c=4` | `PR #64` (`ad0a7eb`) | **`158.7 tok/s`** (`+27.8%`) | **`245.2 tok/s`** (`+40.0%`) | Batched decode |
| Mixed serve `c=3+1` decode `p99` | `PR #64` (`ad0a7eb`) | `70.93 ms` | `44.58 ms` | Mixed-chunk ITL guard |
| Non-megakernel AQL graph (`HIX2_QWEN4_NO_MEGA=1`) | `perf/qwen4-aql-ring` (`7b8eb4a`) | `71.10 tok/s` (`14.06 ms/tok`) | `—` | `B=4@16K` graph `1,307.0 tok/s` (`warm_radix` TTFT `83.47 ms`, `30.79x`) |

### Live Server Decode — Historical Baseline (pre-PR #64)

| KV Mode | Context (`L`) | Temp (`T`) | V620 (`gfx1030`) | RX 7900 XTX (`gfx1100`) | Notes |
|---|---:|---:|---:|---:|---|
| `fp16` | `512` | `0.0` | `62.07 tok/s` | `83.18 tok/s` | Greedy |
| `fp16` | `512` | `0.7` | `60.35 tok/s` | `80.67 tok/s` | `+48.9%` V620 / `+53.0%` XTX via GPU sampling |
| `fp16` | `4,096` | `0.0` | `57.75 tok/s` | `77.11 tok/s` | Megakernel |
| `fp16` | `32,768` | `0.0` | `55.94 tok/s` | `74.36 tok/s` | Megakernel |
| `fp16` | `65,536` | `0.0` | `54.07 tok/s` | `—` | Megakernel |
| `fp16` | `98,304` | `0.0` | `52.38 tok/s` | `—` | Megakernel |
| `int8_per32` | `512` | `0.0` | `61.70 tok/s` | `83.13 tok/s` | `+51.4%` V620 / `+54.5%` XTX |
| `int8_per32` | `4,096` | `0.0` | `57.55 tok/s` | `76.79 tok/s` | `+49.0%` V620 / `+53.5%` XTX |
| `int8_per32` | `32,768` | `0.0` | `55.81 tok/s` | `74.05 tok/s` | `+66.5%` V620 / `+71.6%` XTX |
| `int8_per32` | `65,536` | `0.0` | `53.91 tok/s` | `71.81 tok/s` | `+87.0%` V620 / `+92.6%` XTX |
| `int8_per32` | `98,304` | `0.0` | `52.56 tok/s` | `69.49 tok/s` | `+103.5%` V620 / `+112.3%` XTX |
| `int8_per32` | `—` | `0.7` | `56.23 tok/s` | `75.01 tok/s` | `160/160` coherent sanity |

### Parity & Kernel Receipts

- **`hix2 test qwen4-megakernel`:** PASS (`prefill+16_decode x2`, `steps=32`, `diffs=0/34`, `kfd_evicted_ms_delta=0 ms`) on both V620 and XTX (`093556f`).
- **`hix2 test qwen4-e2e` (`093556f`, V620):** 100% PASS (`B=4 exact=4/4`, `ragged_mix=3/3`, `disk_async_ple exact=4/4`, `int8_per32 exact=true`, `sparse_working_set exact=14/14`, `kfd_evicted_ms_delta=0 ms`; prior `main` `int8_per32` cosine `0.999640` on V620, `0.999942` on XTX).
- **`hix2 test hi2v5` (`093556f`, V620):** 100% PASS across both `HI2 v5` and `HI2 v6.0` kernels (`v6_gemv`, `v6_gemm16`, `v6_gemm32`, `v6_moe`, `sdot4_i8` / `WMMA_i8`), `kfd_evicted_ms_delta=0 ms`.
- **`hix2 test qwen4` (Wave 2 GDN + QSA + MoE):** PASS on `093556f` V620 (`qwen4_gdn_conv2d_and_chunk` `conv2d_bit_exact=true` `M=5/20/65`, `qsa_dense=1.965e-5`, `qsa_sparse=2.002e-5`, `qsa_split=3.580e-6 / 2.662e-7`, `int8_per32 cos >= 0.999987`).
- **`hix2 test qwen4-tp --gpus 4,5` (`TP=2`, V620):** `pf_cos=0.999083`, `dc_cos=0.998042`, `4/4` greedy tokens match.
- **`hix2 bench 16k1k` (synthetic `16K`):** V620 (`e283c25`) synthetic Qwen4 `B=1` `25.67x` warm radix TTFT (`saved=15872`; `B=4@16K` eager-vs-graph `parity=exact`), synthetic Inkling2 `B=1` `25.07x` warm radix TTFT (`B=4@16K` eager-vs-graph `parity=exact`); historical `main` baseline V620 cold TTFT `15,325.82 ms` vs warm radix TTFT `521.00 ms` (`29.42x`, `15,872` saved tokens) and XTX cold TTFT `9,467.79 ms` vs warm radix TTFT `289.07 ms` (`32.75x`).

### MTP Speculative Decoding (`PR #79`, `cd24ddc`, V620 `GPU 6`)

- **`hix2 test spec qwen4 qwen4-e2e qwen4-megakernel --gpus 6`:** PASS (`qwen4_mtp_kernels`, `qwen4_mtp_e2e_parity` `24/24` exact greedy match, `qwen4_megakernel` `0/34` diff, `kfd_evicted_ms_delta=0 ms`).
- **`hix2 test real-qwen4` (`64` tokens, `kfd_evicted_ms_delta=0 ms`):**
  - `HI2 v5` (`--speculator none`): `total_vram=19164 MiB`, `11.33 ms/tok` (`88.25 tok/s`).
  - `HI2 v5` (`--speculator mtp --mtp-model <models-dir>/Qwen4-35B-A3B`): `total_vram=20801 MiB`, `exact=64/64`, `steps=32`, `acc=30/32` (`alpha=0.938`, `1.94 tok/step`), **`10.66 ms/tok` (`93.85 tok/s` vs `87.95 tok/s` megakernel)**.
  - `HI2 v6` (`--speculator none`): `total_vram=19146 MiB`, `17.76 ms/tok` (`56.30 tok/s`).
  - `HI2 v6` (`--speculator auto`, embedded `mtp.*`): `total_vram=20784 MiB`, `exact=64/64`, `steps=31`, `acc=31/31` (`alpha=1.000`, `2.00 tok/step`), **`13.35 ms/tok` (`74.92 tok/s`, `+33.1%` vs baseline)**.
- **Live `hix2 serve` (`128` tokens × 2 prompts, `kfd_evicted_ms_delta=0 ms`):**
  - `HI2 v6`: `--speculator none` `53.20 / 53.49 tok/s` → `--speculator auto` **`66.21 (+24.5%) / 68.36 tok/s (+27.8%)`** (`alpha=0.939`).
  - `HI2 v5`: `--speculator none` `82.80 / 82.87 tok/s` → `--speculator mtp` **`88.04 (+6.3%) / 87.90 tok/s (+6.1%)`** (`alpha=0.938`).
- DFlash-2 runtime implementations: [`src/model/qwen4/dflash2.zig`](../src/model/qwen4/dflash2.zig), [`src/model/glimmer/dflash2.zig`](../src/model/glimmer/dflash2.zig), and [`kernels/hip/qwen4/dflash2.hip`](../kernels/hip/qwen4/dflash2.hip).

### SoloSpec Phase 1 (`S<=32`, Sparse QSA, Tiled/WMMA LoRA, `PR #236`, `40463e45`)

Measured in quiet-window `2×2` `BENCHMARKING.md` ABBA (`A1, B1, B2, A2`) on **RX 7900 XTX (`gfx1100`)** serving `qwen4-35b-hi2-4bpw.hix2pack` (`--max-seq-len 262144 --kv-cache int8 --no-vision`, `moe_offload_vram_mb=0`, `megakernel=true`, `zero_rocm_maps=true`, `kfd_evicted_ms_delta=0 ms`) comparing `--speculator none` (`A`) vs `--speculator solospec q4_nz_b8` (`B`, untrained random-init `r=16` LoRA adapter for zero-eager graph/parity stability):

- **ISA Audit (`gfx1100`, `solospec_kir.hsaco`):** All `6` kernels pass (`<= 48` VGPRs, `0v/0s` spills, `0B` scratch, `0 flat_load_|flat_store_`, `v_wmma_f32_16x16x16_f16` emitted in `lora_down` and `lora_up_add`).
- **262K ABBA & Needles (`A` AR vs `B` untrained `q4_nz_b8`):**
  - AR (`A1/A2`): `math512 = 161.37 / 161.26 tok/s` (`6.2 ms` p50), `code512 = 161.03 / 161.14 tok/s` (`6.2 ms` p50), cold `64K/128K/200K` PF `4,514.8 / 4,196.8 / 3,936.2 tok/s` (`A1`) & `4,518.6 / 4,182.3 / 3,943.6 tok/s` (`A2`), `16K/64K` long-ctx dec `144.25 / 127.73 tok/s` (`A1`) & `144.16 / 128.25 tok/s` (`A2`), `c=4` `111.9 agg_e2e / 604.7..604.8 sum_dec tok/s`, `mixed` `4,056.0 tok/s` PF (`6.7 ms` dec p95).
  - SoloSpec untrained `q4_nz_b8` (`B1/B2`): cold `64K/128K/200K` PF `4,442.6..4,453.5` / `4,130.4..4,159.8` / `3,914.4..3,935.0 tok/s` (within `0.4%` of AR at `200K`); `3.60–3.83%` accept rate (`29.13–31.16` math / `29.38–31.29` code tok/s; `q4_zero_b8`: `33.15` math / `31.34` code; `1045/1045` chars exact `code` no-leak match vs zero LoRA). `200K` & `260K` needles **PASS** (`ar_262k`: `4,027.3 / 3,816.6 tok/s`; `b8_262k`: `3,984.2 / 3,893.4 tok/s`; `b32_262k` auto-clamped `32->16`: `4,000.8 / 3,823.2 tok/s`, `ev=0 ms`). *(Throughput speedup requires a distilled LoRA adapter.)*

---

## 3. Inkling-2-Mini (`HI2 v4.1 3.5bpw`)

### Live Server Decode (`Inkling-2-Mini-HI2-3.5bpw`, `dense=fp16`)

| KV Mode | Context (`L`) | Temp (`T`) | V620 (`gfx1030`) | RX 7900 XTX (`gfx1100`) | Notes |
|---|---:|---:|---:|---:|---|
| `fp16` | `512` | `0.7` | `56.71 tok/s` | `97.75 tok/s` | `+68.0%` V620 / `+42.4%` XTX (`prose_temp07`) |
| `fp16` | `4,096` | `0.0` | `55.50 tok/s` | `95.75 tok/s` | Greedy |
| `fp16` | `65,536` | `0.0` | `45.39 tok/s` | `75.64 tok/s` | Greedy |
| `int8_per32` | `4,096` | `0.0` | `55.58 tok/s` | `94.22 tok/s` | Greedy |
| `int8_per32` | `98,304` | `0.0` | `42.03 tok/s` | `64.04 tok/s` | Greedy |

### Real-Weight `TP=1, 2, 4` Matrix (V620, `hix2 pack`)

Packed checkpoint: `1,009` entries, `24.25 GiB` (`26,041,279,360 B`, `flags=0x7`, `sha256_ok=true`, `vocab=200058`, `experts=128`, `split_w13=true`, `hot_draft=32768`).

| Topology | GPUs | VRAM / GPU | `prefill_cos` / `dec0_cos` | Greedy Match | `itl_2k` | `itl_16k` | `ttft_16tok` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`TP=1`** | 1× V620 (`--gpus 4`) | `24,670 MiB` | reference (`prefill_tok=220`) | `—` | `22.65 ms` (`44.2 tok/s`) | `24.01 ms` (`41.6 tok/s`) | `117.38 ms` |
| **`TP=2`** | 2× V620 (`--gpus 4,5`) | `13,278 MiB` | `0.999858` / `0.999602` | `12/12` | `19.20 ms` (`52.1 tok/s`) | `20.53 ms` (`48.7 tok/s`) | `78.82 ms` |
| **`TP=4`** | 4× V620 (`--gpus 4,5,6,7`) | `7,583 MiB` | `0.999430` / `0.999354` | `12/12` | `17.29 ms` (`57.8 tok/s`) | `18.72 ms` (`53.4 tok/s`) | `77.82 ms` |

Real-weight acceptance gates (`hix2 test real-inkling2 --gpus 4`):
- `real_step0_logits`: `first_tok=19 (ref=19)`, `cos_sim=0.999357`, `rel_l2=3.942e-2`.
- `real_gen_megakernel` (`c=1`, 8 tok): `202.19 ms` (`real_c1_megakernel_vs_batched`: `cos_sim=0.999782`, `rel_l2=2.107e-2`; `mk=202.19 ms` vs `batched=418.06 ms`).
- `real_vit_23L` (`2×2` cells): `rel_l2=4.196e-4`, `max_abs=1.953e-3`; `real_vit_inject_embeds`: `logit_delta_rel_l2=2.259e-1`.
- `real_dspark_spec`: `lossless=bit_exact` (`2/12` accepted in 5 steps); `real_vram_prefix_snap` (`P=1280`): `radix_hits=1`, `saved_toks=1280`.
- `real_gpu_sample_logits` (`greedy_k1`, `topk16_u0`, `topp09_u0`): `tok=19 rank=1`.

### Synthetic `TP=1, 2, 4` P2P & `1K–128K` Megakernel Sweep

- **`hix2 test tp` (V620):**
  - `TP=1` (`--gpus 4`): `itl_2k=10.24 ms` (`97.7 tok/s`), `itl_16k=11.73 ms` (`85.3 tok/s`).
  - `TP=2` (`--gpus 4,5`): `itl_2k=8.60 ms` (`116.2 tok/s`), `itl_16k=10.02 ms` (`99.8 tok/s`), `rank_diff=0`, `aborts=0`, `12/12` match.
  - `TP=4` (`--gpus 4,5,6,7`): `itl_2k=7.97 ms` (`125.5 tok/s`), `itl_16k=9.52 ms` (`105.0 tok/s`), `rank_diff=0`, `aborts=0`, `12/12` match (`vram_per_gpu=766 MiB`).
- **`hix2 test p2p` (`same_pex_switch=true`, V620):**
  - `TP=2`: `max_abs=0.000e0`, `rank_diff_bytes=0`, `ar_4608B_f16 p50=27.84 us`, `ar_64KB_f16 p50=30.41 us`, `stress_1000x_f32 p50=27.05 us` (`aborts=0`).
  - `TP=4`: `max_abs=0.000e0`, `rank_diff_bytes=0`, `ar_4608B_f16 p50=32.52 us`, `ar_64KB_f16 p50=48.39 us` (`4.06 GB/s`), `stress_1000x_f32 p50=33.50 us` (`aborts=0`).

Single-GPU persistent 48-visit megakernel sweep (`hix2 test decode contract`, V620):

| Mode | `ctx=1,024` | `ctx=2,048` | `ctx=16,384` | `ctx=32,768` | `ctx=131,072` (`128K`) | `128K` Parity vs `fp16` |
|---|---:|---:|---:|---:|---:|---|
| **`w8a16_i8kv`** | `9.79 ms` (`102.16 tok/s`) | `9.90 ms` (`101.05 tok/s`) | `11.41 ms` (`87.63 tok/s`) | `13.09 ms` (`76.39 tok/s`) | `20.74 ms` (`48.22 tok/s`) | `cos=0.999210`, `4/4` exact |
| **`w8a16_fp16kv`** | `9.86 ms` (`101.38 tok/s`) | `9.96 ms` (`100.37 tok/s`) | `11.56 ms` (`86.49 tok/s`) | `13.23 ms` (`75.57 tok/s`) | `22.13 ms` (`45.18 tok/s`) | `cos=0.999568`, `4/4` exact |
| **`int8_per32`** | `14.39 ms` (`69.48 tok/s`) | `14.50 ms` (`68.99 tok/s`) | `15.98 ms` (`62.57 tok/s`) | `17.68 ms` (`56.55 tok/s`) | `25.17 ms` (`39.72 tok/s`) | `cos=0.999765`, `4/4` exact |
| **`fp16`** | `14.44 ms` (`69.23 tok/s`) | `14.56 ms` (`68.69 tok/s`) | `16.14 ms` (`61.95 tok/s`) | `17.66 ms` (`56.63 tok/s`) | `26.52 ms` (`37.70 tok/s`) | reference, `4/4` exact |

On RX 7900 XTX (`gfx1100`), `hix2 test decode` reaches `110.21 tok/s` (`fp16`) and `142.02 tok/s` (`w8a16_fp16kv`).
Standalone `128K` split-KV needle (`pos=131,072`): `fp16` `needle_cos=1.000000`, `int8_per32` `needle_cos=0.999995`.

### `RX 7900 XTX` `262K` Receipts (`PR #227`, `cfb10125` & `PR #233`, `51c8b8cf`)

Measured on **RX 7900 XTX (`gfx1100`, `24 GiB`)** (`--kv-cache int8 --max-seq-len 262144`, loopback `127.0.0.1`, `env -u HIX2_MTP_PROF`, `kfd_evicted_ms_delta=0 ms`, `zero_rocm_maps=true`):

- **Inkling-2-Mini-3.5bpw (`PR #227` `262K` ABBA `A1/B1/B2/A2`, `chunk=768`, `megakernel=true`):**
  - Decode (`c=1`): `math512 = 99.81 → 99.81 tok/s`, `code512 = 99.40 → 99.02 tok/s`; `c=4` agg: `72.81 → 73.32 tok/s (+0.7%)`; `mixed` during-PF p95: `262.03 → 259.97 ms (+0.8%)`.
  - Cold PF TTFT (`64K→256K`): `24.81s → 24.32s (+2.0%)`, `64.19s → 62.97s (+1.9%)`, `127.69s → 124.47s (+2.6%)`, `192.30s → 185.91s (+3.4%)` (`256K` eff `1,315.07 → 1,361.55 tok/s`); `12/12` needles **PASS**.
  - Zero-LDS `DPP` + RDNA3 `VOPD` follow-up (`PR #233`, `51c8b8cf` — single-pair `A1` vs `B1` serving observation and single-run microbenches, provisional pending full ABBA repeat; see Section 5 for full `2×2` `LFM3-Omni` ABBA): `math512 = 99.63` (`A1`) / `101.03 tok/s` (`B1`), `code512 = 98.81` (`A1`) / `100.45 tok/s` (`B1`), `c4_4k = 72.62` (`A1`) / `73.81 tok/s` (`B1`), `128K/200K/256K` needles **PASS**; single-run `DSPARK_BENCH` (`ctx=131072`): `K=2` `6.733` (`A`) vs `4.790 ms` (`B`, `backbone_p50` `6.348` vs `4.398 ms`) & `K=7` `6.894` (`A`) vs `5.001 ms` (`B`, `backbone_p50` `6.159` vs `4.265 ms`); single-run `megakernel_48v` (`ctx=2048`): `fp16` `110.55` vs `113.31 tok/s`, `w8a16_i8kv` `136.87` vs `138.59 tok/s`.
- **Muse-Glimmer-1.5 (`30B`, `FITQ` + `DFlash-2`, `PR #227` `262K` ABBA `A1/B1/B2/A2`, `chunk=512→1024`, `bq8`, `MAX_ATTN_SPLITS=48`):**
  - Cold PF TTFT: `16K` `13.16s → 12.06s (+9.2%)`, `64K` `63.88s → 59.53s (+7.3%)`, `128K` `166.82s → 144.07s (+15.8%)`, `200K` `320.77s → 278.31s (+15.3%)`, `256K` `472.76s → 397.33s (+19.0%)` (`256K` eff `534.58 → 636.06 tok/s`, **`+19.0%`**); `12/12` needles **PASS**.
  - Verify ITL p95: `64K` `43.50 → 40.89 ms`, `128K` `51.09 → 46.20 ms`, `200K` `61.70 → 54.27 ms`, `256K` `69.50 → 58.23 ms (+19.4%)`; `c=4` agg decode `60.64 → 60.82 tok/s`, `mixed` during-PF p95 `486.90 → 474.42 ms` (`math512`/`code512` step ITL p95 `31.96/31.69 ms`).
  - Microbenches (`glimmer-kernels`): `m=1 kv=262K GLB` `1,013.0 → 626.2 us` (**`1.62×`**), `m=16` `2,447.8 → 1,741.3 us` (**`1.41×`**), `m=1024_bq8` `155.4 → 118.6 ms` (**`1.31×`**).

### `128K` L3 Multi-Query Shared-Prefix Decode (`PR #83`, `637a582`, `hix2 bench decode-l3`, `hix2 test concurrency`)

`PR #83` replaces sequential LDS `ds_swizzle` stalls with DPP `row_xmask`, hoists `seq_pos` into SGPRs, removes `2^k` split cliffs, verifies physical KV block identity across slots (`verifiedCommonPrefixTokens`), and tunes architecture/batch crossovers.

- **V620 (`gfx1030`, `GPU 1`, `rel_l2 <= 1.210e-4`, `kfd_evicted_ms_delta=0 ms`):**
  - `16K dspark`: `fp16` `q=2/3/4` **`0.205 / 0.257 / 0.303 ms`** (**`2.11x / 1.75x / 2.35x`**, `q=3/4` up from `0.74x/0.87x`); `int8_per32` `q=2/3/4` **`0.211 / 0.279 / 0.338 ms`** (**`2.15x / 1.74x / 2.41x`**).
  - `16K shared_pure`: `fp16 q=4/8` **`2.00x / 1.65x`**; `int8_per32 q=4/8` **`1.86x / 1.86x`**.
  - `32K`: `dspark q=2/3/4` **`2.54x / 2.01x / 2.57x`** (`fp16`) & **`2.52x / 1.71x / 2.21x`** (`int8_per32`); `shared_pure q=4/8` **`2.16x / 1.92x`** (`fp16`) & **`1.88x / 1.98x`** (`int8_per32`).
  - `128K`: `dspark q=2/3/4` **`2.07x / 1.92x / 2.74x`** (`fp16`) & **`2.41x / 2.03x / 2.77x`** (`int8_per32`); `shared_pure q=4/8` **`2.41x / 2.53x`** (`fp16`) & **`2.46x / 2.60x`** (`int8_per32`).
  - **48v E2E (`DECODE_L3_E2E`, exact token parity):** `ctx=16K c=4/8` **`85.01 / 128.99 tok/s`** (`1.09x / 1.08x`, `fp16`) & **`82.75 / 126.98 tok/s`** (`1.08x / 1.08x`, `i8`); `ctx=131K c=4/8` **`65.23 / 87.91 tok/s`** (**`1.57x / 1.56x`**, `fp16`) & **`63.38 / 87.91 tok/s`** (**`1.57x / 1.61x`**, `i8`).
- **RX 7900 XTX (`gfx1100`, pre-`#83` `128K` L3 MQ baseline):** `shared_pure fp16 q=4/8` `2.524 ms` (`1.44x`, `212.7 GB/s`) / `4.684 ms` (`1.61x`), `shared_pure int8 q=4/8` `2.616 ms` (`1.49x`) / `4.894 ms` (`1.66x`), 48v E2E `c=8` `75.77 tok/s` (`fp16`) / `74.55 tok/s` (`i8`).
- **Batched concurrency (`hix2 test concurrency`, V620):** `w8a16_fp16kv c=4/8` `ctx=2,048` **`87.38 / 133.42 tok/s`** (`ctx=16,384`: **`75.32 / 114.66 tok/s`**); `batched_wide_c12` `0` differing tokens and `0` differing logit bytes (`kfd_evicted_ms_delta=0 ms`).

### Tiled `W3.5A16` MoE Prefill GEMM (`--moe-act a16`, `PR #82`, `08774f5`, V620 `GPU 2`)

Wave32 tiled `BM=32, BN=256, BK=128, NT=128` `hi2_prefill_a16` (`v_dot2_f32_f16` RDNA2 / `WMMA_F16` RDNA3, `vgpr=116/128` `gfx1030` & `164/256` `gfx1100`, `spill=0v/0s`, `scratch=0B`):
- **Real `Inkling-2-Mini-HI2-3.5bpw` Serve (`chunk=576`, exact parity, `kfd_evicted_ms_delta=0 ms`):**
  - `cold_4K` (`--moe-act a16`): `386.40 tok/s` (batched `dd5a578`) → **`1,206.61 tok/s`** (**`3.12x`**, `3.39s` TTFT, `71.9%` of `--moe-act a8` `1,677.06 tok/s`).
  - `cold_16K` (`--moe-act a16`): `376.84 tok/s` (batched `dd5a578`) → **`1,184.82 tok/s`** (**`3.14x`**, `13.83s` TTFT, `72.8%` of `--moe-act a8` `1,627.21 tok/s`).
- **`hix2 test prefill --gpus 2`:** `hi2_moe_w13 (M=512, P=4096)` `a16_batched=8.630 ms` → **`a16_tiled=2.998 ms` (`2.88x`, `48.3%` of `a8` `1.447 ms`)**; `prefill_48v L=64` exact token parity (`tok_a16=749 == a8`, `cos_sim=0.992041`).

### DSpark / MTP Speculative Engine (`hix2 test spec`)

- **Parity:** CPU FP64 parity (`K=7`) matches `7/7` tokens (`full V=4096` `bb_rel_l2=1.234e-3`, `logits_rel_l2=2.164e-3`; `hot V=1024` `logits_rel_l2=2.165e-3`). Closed-loop Leviathan/Chen verification (`48v target + DSpark K=4`) passes `16/16` exact tokens (`0` divergence) on both V620 and XTX.
- **Draft latency (V620, `synthetic_32768` hot vocab):**
  - `ctx=2,048`: `2.774 ms` (`K=2`), `2.946 ms` (`K=4`), `3.199 ms` (`K=7`).
  - `ctx=16,384`: `3.324 ms` (`K=2`), `3.737 ms` (`K=7`).
  - `ctx=131,072`: `8.621 ms` (`K=2`), `9.028 ms` (`K=7`).

### Experimental RDNA1 (`4× / 2× gfx1011` Navi 12 `8 GiB`, `262K`, `PR #224`)

Measured on a `4× V520` host (`4× Radeon PRO V520 / BC-160`, `8 GiB HBM2/GPU`, `36 CUs`, `max_waves_per_simd=20`, `L2=4 MiB / L3=0`, loopback `127.0.0.1`, `--max-seq-len 262144`, `--kv-cache int8`, `kfd_evicted_ms_delta=0 ms`, `zero_rocm_maps=true`):

- **RDNA1 sizing & kernel wins (`PR #224`):** Fixed `weights_per_rank_override` resident MoE accounting and `256 MiB` prefill-scratch headroom for `chunk=768`, reserved Rank-0 DSpark (`+184 MiB` TP>1) + Vision (`+64 MiB`) workspace overhead, skipped unreachable DSpark allocations under strict zero-eager `serve` (`enforce_zero_eager_decode=true`), capped tight-VRAM `VramSeqSnapshot`s to `4`, extended `hix2_moe_prefill_a8_bm16` dispatch up to `16` avg pairs/expert (`1.09–1.13x` on `M<=256` on 36-CU `gfx1011`), and added AQL split-graph capture (`seg_wave` / `seg_wave_post`) for `runPagedBatchedMoeWaves` in `c=4` MoE offload batches.
- **`TP=4` (`4× gfx1011`, `32 GiB HBM2` total, 100% resident `moe_offload_vram_mb=0`, `megakernel=true`, `chunk=768`):**
  - **Vision ON, strict zero-eager `serve` (`seqs=1`, `kv_blocks=16,400`, `host_embed=false`):**
    - Cold prefill (`cached=0`, `rx=0`, unique-nonce needle **PASS** on all tiers): `64K` (`65,637` tok) **`1,392.6 tok/s`** (`47.13s`), `128K` (`131,206` tok) **`1,222.6 tok/s`** (`107.32s`), `200K` (`204,169` tok) **`1,055.6 tok/s`** (`193.42s`), `256K` (`255,323` tok) **`960.9 tok/s`** (`265.71s`).
    - `c=1` sustained decode (`megakernel=true`): `math512` **`64.83 tok/s`** (`itl p50/p95/p99 = 15.41 / 15.65 / 15.73 ms`), `code512` **`65.04 tok/s`** (`15.36 / 15.56 / 15.63 ms`), `16K_256` **`55.25 tok/s`** (`18.11 ms`), `64K_256` **`42.39 tok/s`** (`23.56 ms`), `128K_128` **`32.80 tok/s`** (`30.49 ms`). Vision `32×32` PNG (`calls=1`, `ttft=0.108s`) coherent.
  - **Vision ON, strict zero-eager `serve` (`seqs=4`, `kv_blocks=16,796`):** `c4_4k` **`42.80 tok/s`** agg (`max_itl p95 490.13 ms`); `mixed` (`16K dec + 16K cold pf`) **`16.53 tok/s`** dec (`p95 500.94 ms`, `18.84s` pf TTFT).
- **`TP=2` (`2× gfx1011`, `16 GiB HBM2` total, `--no-vision`, `seqs=4`, auto `host_embed=true`, `chunk=1024`, `moe_offload=1,498 MiB/rank`, `kv_blocks=21,984`):**
  - Cold prefill (`cached=0`, `rx=0`, unique-nonce needle **PASS** on all tiers): `64K` (`65,648` tok) **`407.1 tok/s`** (`161.25s`), `128K` (`131,217` tok) **`385.8 tok/s`** (`340.12s`), `200K` (`204,175` tok) **`357.9 tok/s`** (`570.44s`), `256K` (`255,332` tok) **`339.4 tok/s`** (`752.28s`).
  - Decode & concurrency: `math512 / code512` **`10.75 / 8.92 tok/s`**, `16K_256` **`8.64 tok/s`**, `c4_4k` **`8.78 tok/s`** agg (`runPagedBatchedMoeWaves`), `mixed` **`3.63 tok/s`** dec (`78.66s` pf TTFT).

---

## 4. Attention & Prefill

RDNA3 uses Q-split Wave32 WMMA (`28,704 B` LDS, `2 WGs/CU`) with cached L3 splits; RDNA2 uses vectorized `v_perm_b32` INT8 dequantization and `sdot4` single-copy MoE prefill (`hix2 bench attn`, `hix2 test prefill`, `hix2 bench 16k1k`).

| Benchmark | V620 (`gfx1030`) | RX 7900 XTX (`gfx1100`) | Parity / Notes |
|---|---:|---:|---|
| `hix2 bench attn` `fp16` `M=512, L=16K` | `4.105 ms` | `4.164 ms` (`24.37 TF`, `+37.9%`) | `L=32K` parity `2.3e-4` |
| `hix2 bench attn` `fp16` `M=512, L=128K` | `38.265 ms` | `28.365 ms` (`29.02 TF`, `+39.7%`) | Cached L3 splits |
| `hix2 bench attn` `int8_per32` `M=512, L=16K` | `4.422 ms` | `—` | `L=32K` parity `5.2e-3` |
| `hix2 bench attn` `int8_per32` `M=512, L=128K` | `42.279 ms` (`84.114 ms` @ `M=1024`) | `30.839 ms` (`26.69 TF`, `+42.0%`) | `v_perm_b32` / Q-split |
| `hix2 test prefill` `48v fp16` `L=1,024` | `1,990.6 tok/s` | `3,114.5 tok/s` | Chunked prefill |
| `hix2 test prefill` `48v fp16` `L=16,384` | `1,723.7 tok/s` (`9,505.14 ms`) | `2,741.5 tok/s` | Chunked prefill |
| `hix2 test prefill` `48v fp16` `L=32,768` | `—` | `2,520.8 tok/s` (`+7.2%`) | Chunked prefill |
| `hix2 bench 16k1k` `B=1` cold -> warm radix TTFT | `10,011.01 -> 401.95 ms` (`24.91x`) | `6,333.46 -> 276.92 ms` (`22.87x`) | `15,872` tokens reused |

- **`hix2_moe_prefill_a8_v8` (`M=4, top_k=8`):** `rel_l2=0.000e0`, `max_abs=0.000e0` vs CPU-A8 reference (`cos_sim=0.999357` vs FP16 reference).

---

## 5. LFM3-Omni

Measured on Radeon PRO V620 (`gfx1030`, 512 GB/s peak GDDR6) with `hix2 bench lfm3`, `hix2 serve`, and `hix2 test lfm3`.

### Microbenchmarks & Concurrent Serving (V620)

| Workload | Latency / Speed | Bandwidth / Concurrency |
|---|---|---|
| `hix2 bench lfm3` `ctx=512` prefill | `83.6 ms` (`6,125 tok/s`; `6,062 tok/s` in PR #49) | `—` |
| `hix2 bench lfm3` `ctx=512` backbone / e2e decode | `9.59 ms` (`104.2 tok/s`) / `10.89 ms` (`91.9 tok/s`) | `305.7 GB/s` / `317.6 GB/s` (`62.0%` peak) |
| `hix2 bench lfm3` `ctx=1,024` prefill | `7,866 tok/s` (`130.4 ms`, `7,853 tok/s` in PR #14) | `—` |
| `hix2 bench lfm3` `ctx=1,024` backbone / e2e decode | `9.63 ms` (`103.8 tok/s`) / `10.93 ms` (`91.5 tok/s`; `91.2` in PR #49) | `304.5 GB/s` / `316.4 GB/s` |
| `hix2 serve` `1k/512` `c=1` / `c=8` | `89.2 tok/s/req` (`p50 11.0 ms`) / `71.0 tok/s/req` (`p50 13.7 ms`) | `c=8`: `568 tok/s` agg (`70.8 tok/s/req` in PR #48) |
| `hix2 serve` `16k/1k` `c=1` / `c=8` | `81.2 tok/s/req` (`p50 12.3 ms`) / `44.6 tok/s/req` (`p50 19.3 ms`) | `c=8`: `357 tok/s` agg (`46.9 tok/s/req` in PR #48) |

### Speech Real-Time & HF Golden Parity (V620)

- **Speech RT (`hix2 serve`):**
  - Interleaved (`11.52s` audio): `3.59s` (**`3.21x` RT**).
  - TTS (`3.36s` audio): `0.97s` (**`3.46x` RT**).
  - Streaming (`11.52s` audio): `3.69–3.70s` (**`3.11x` RT**, `first_text 0.03s`, `first_audio 0.10s`; radix-`5x256` iSTFT codec reduced latency `14.3–14.7 ms -> 3.6–3.9 ms`).
- **HF Golden Parity (`hix2 test lfm3`, V620):**
  - `lfm3_golden`: `24` layers, worst `rel_l2=1.023e-3`, logits `2.547e-4`, `argmax 597 == HF`.
  - `lfm3_vision`: worst layer `rel_l2=4.170e-3`, projector `3.318e-3`, GPU prep `1.285e-2`.
  - `lfm3_video`: tower `rel_l2=7.048e-3`, GPU pair path `7.048e-3`.
  - `lfm3_audio`: worst stage `rel_l2=1.219e-3`, projector `1.377e-3`.
  - `lfm3_speech`: depth worst `rel_l2=1.294e-3` (`12/12` codes); codec worst stage `rel_l2=1.022e-3`, waveform `2.291e-3` (`71,040` samples).
- **RDNA3 Cross-Host (`gfx1100`):** `hix2 test lfm3` passes (`lfm3_vcn_420_nv12_resize_patchify rel_l2=0.000e0`, `lfm3_mel_f16 rel_l2=2.922e-5`).

### Zero-LDS `DPP` & RDNA3 `VOPD` (`RX 7900 XTX`, `PR #233`, `51c8b8cf`)

Measured on **RX 7900 XTX (`gfx1100`)** after replacing LDS `ds_swizzle` reductions (`common_ops 1024→0`, `lfm3_block 1076→0`, `inkling2_megakernel 623→0`, `inkling2_batched_decode 376→0`, `inkling2_dspark 136→0`, `inkling2_glue 110→0`, `inkling2_attn 20→0`) with zero-LDS `DPP + v_permlanex16_b32` and checkerboard `v_dual_dot2acc_f32_f16` (`0v/0s` spills, `0B` scratch across `45` `.hsaco` modules on `gfx1011`/`gfx1030`/`gfx1100`, `kfd_evicted_ms_delta=0 ms`):

- **`LFM3-Omni-2B` (`128K`, `chunk=768`, `max_seqs=8`, `2×2` ABBA `A1/B1/B2/A2`, partial serving receipt — short decode, `16K`/`64K` PF, `mixed`; `c=1` long-context decode and `c=4` steady-state guard not run):**
  - `math512` `237.06 →` **`238.87 tok/s`** (`+0.8%`), `code512` `236.90 →` **`238.94 tok/s`** (`+0.9%`).
  - `pf16k` TTFT `1.18s →` **`1.13s`** (`+4.2%`); `pf64k` TTFT `9.07s (6,991.9 tok/s) →` **`8.40s (7,543.3 tok/s)`** (**`+7.9%` faster**).
  - `mixed` ITL p95 `37.78 →` **`35.40 ms`** (`-6.3%`).
- **`lfm3-bench` (`prefill 16384`, single-run microbench):** `1,060.0 ms` (`15,456 tok/s`, baseline) vs `1,012.3..1,017.5 ms` (`16,103..16,185 tok/s`, `PR #233`).

---

## 6. Vision, VCN 3.0/4.0, Scheduler, Container & CPU SIMD

### Qwen4 Vision (`hix2 test qwen4-vision`, 27L HF Golden, `grid=16x18`, `delta=-63`)

| Check | V620 (`gfx1030`, VCN 3.0) | RX 7900 XTX (`gfx1100`, VCN 4.0) | CPU `AVX2` (`16T`) |
|---|---|---|---|
| Synthetic oracle | `cos=1.000000`, `rel_l2=3.208e-4` | `cos=1.000000`, `rel_l2=3.214e-4` | `cos=1.000000`, `rel_l2=2.766e-4` |
| VCN `128x96` JPEG `dma-buf` (`70` tok) | `cos=1.00000` | `cos=1.00000` | `—` |
| HF `after_blocks` / `after_merger` | `0.999995` / `0.999994` (`3.465e-3`) | `0.999994` / `0.999994` (`3.593e-3`) | `0.999995` / `0.999994` |
| HF `image.ppm` / `image.jpg` (VCN vs CPU) | `0.999988` / `0.999375` | `0.999989` / `0.999310` | `0.999990` / `—` |

### Inkling-2 23-Block ViT & VCN 3.0/4.0 Media (`hix2 test vision`)

- **Gate V1 (CPU FP64 parity):** `clip_bf16 rel_l2=6.290e-4`, `exact rel_l2=7.897e-4`.
- **Gate V2 (23-block ViT, `16×16` cells = `1,025` tokens, V620):** `dev_p50=52.48 ms`, `e2e_p50=52.67 ms`, `parity=exact`.
- **Gate V3 (GPU cell packing & VCN `dma-buf`):** `vision_rgb_to_cells_gpu` `parity=bit_exact`; `vcn_jpeg_dmabuf_vit` `quadrants=exact`, `oob_pad=-1.0` on both V620 (VCN 3.0) and XTX (VCN 4.0).
- **Gate V4 (Pooled VCN vs CPU PNG/RGB ingest, V620 `--gpus 2`):**
  - `640×640` (`256` cells): `cpu_png=1.79 ms`, `vcn_unpool=0.89 ms`, `vcn_pool=0.64 ms` (`2.79x` vs PNG, `1.39x` vs unpooled VCN); E2E (`ingest + 23L ViT`) `54.33 ms` vs `53.49 ms`.
  - `1920×1080` (`1,296` cells): `cpu_png=11.27 ms`, `vcn_unpool=2.93 ms`, `vcn_pool=2.66 ms` (`4.23x` vs PNG).
  - `16× 640×640` MJPEG (`4,096` cells): `cpu_png=28.46 ms`, `vcn_unpool=14.27 ms`, `vcn_pipe=8.30 ms` (`3.43x` vs PNG, `1.72x` vs unpooled VCN).
  - `8× 1920×1080` MJPEG (`10,368` cells): `cpu_png=90.09 ms`, `vcn_unpool=23.83 ms`, `vcn_pipe=20.41 ms` (`4.41x` vs PNG, `1.17x` vs unpooled VCN).

### Scheduler Gates (S1–S4), Server, eBPF & Distroless Container

- **Scheduler (`hix2 bench sched`):**
  - `TP=1` (V620 `--gpus 2`, `4×` concurrent `P=256->272 gen=6`): `24/24` exact parity, `radix_hits=4`, `saved_tok=1024`, `wall=508.39 ms` (`509.77 ms` in `hix2:distroless`), `kv_leaks=0`, `hazards_avoided=12`. Also passes `24/24` on XTX.
  - **Gate S1 (`ragged_fusion_parity`, `D=2+P=128`):** `ragged_steps=4`, `exact_parity=6/6`, `kv_leaks=0`.
  - **Gate S2 (`partial_prefix_multiturn_lru`, `max_snaps=2`):** `saved_tok=128`, `exact_parity=4/4`, `kv_leaks=0`.
  - **Gate S3 (`kv_oom_preemption_requeue`, `bpv=32`):** `radix_evicted=82`, `preemptions=3`, `exact_parity=32/32`, `kv_leaks=0`.
  - **Gate S4 (`moe_prefill_fp16`, `--moe-act a16`):** `i8_copy_va=0`, `exact_parity=4/4`, `kv_leaks=0`.
  - `TP=2` (V620 `--gpus 2,3`, `8×` concurrent): `48/48` exact parity, `radix_hits=8`, `saved_tok=2048`, `wall=981.34 ms`, `kv_leaks=0`.
  - `TP=4` (V620 `--gpus 4,5,6,7`, `8×` concurrent): `48/48` exact parity, `radix_hits=8`, `saved_tok=2048`, `wall=4561.90 ms`, `kv_leaks=0`.
- **Server, HF Cold-Pack & eBPF:**
  - `hix2 test server`: `io_uring_server_e2e 15/15` checks pass on V620 (`TP=1`, `TP=2`), XTX, and `hix2:distroless`.
  - `hix2 test hf BlivionIaG/Inkling-2-Mini-HI2-3.5bpw`: cold auto-pack writes `1012` entries (`14.31 GiB`, `sha256_ok=true`, `draft_vocab=32768`); `--prune-safetensors` frees `14,571 MiB` (`3` shards).
  - `hix2 test ebpf`: `zig-out/ebpf/kfd_watch.bpf.o` (`em_bpf=true sections=52 maps=true probes=13`), `reclaim/compact/kfd_evict/kfd_restore/amdgpu_bo/io_uring/ttm_kfd=true`.
- **Distroless Container (`hix2:distroless`):** Built on `gcr.io/distroless/static-debian13:nonroot`, **`28.9MB`** image size (**`17MB`** static `x86_64-linux-musl` / `x86_64_v3` binary), zero ROCm libraries.

### CPU SIMD (`--backend cpu`)

| Suite / Workload | ISA / Threads | Host | Result |
|---|---|---|---|
| `hix2 test vektor1` (`Vektor-1-132M`) | `avx2` / `scalar` | EPYC 7K62 (`8× V620` host) | `209.17 tok/s` (`avx2`) / `241.57 tok/s` (`scalar`) |
| `hix2 test vektor1` (`Vektor-1-132M`) | `avx2` (`8T`) | Ryzen 7 5800X3D | `216.29 tok/s` |
| `hix2 test vektor1 --cpu-isa avx512` | `avx512` | AVX2-only hosts | `rc=1` (`error.Unsupported`, no `SIGILL`) |
| `hix2 test lfm3` (real-weight HF golden) | `avx2` (`16T`) | EPYC 7K62 (`8× V620` host) | `24` layers, worst `rel_l2=1.094e-3`, `argmax 597 == HF` |
| `hix2 test qwen4-vision` (HF golden) | `avx2` (`16T`) | EPYC 7K62 (`8× V620` host) | `after_merger cos=0.999994`, `image.ppm cos=0.999990` |
