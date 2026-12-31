# Benchmarking Standard (`hix2`)

> **Never run toy or super-small benchmarks as headline validation.**
> Every serving/inference speedup claim, engine comparison, or PR qualification MUST follow the workload matrix, leakage discipline, and measurement rules below.

---

## 1. Mandatory Workload Matrix & Context-Length Policy

### Context-Length Tiers (`--max-seq-len`)
- **`< 64K` (including `4096`)**: **DISALLOWED for headline prefill or topology-fit claims.** Never claim a model/TP configuration "fits" at `< 64K`. (Short decode-scaling / mixed-interference arms below are supplementary only.)
- **`64K` (`65,536`)**: **Bare minimum (not recommended).** Floor for hardware feasibility checks only.
- **`128K` (`131,072`)**: **Not prod-ready.** Intermediate long-context scaling point only.
- **`200K` (`204,800`)**: **Acceptable.** Minimum acceptable production serving context.
- **`262K+` (`262,144` and up)**: **OK / Target.** Full production serving context standard.

> If a topology cannot fit at least `--max-seq-len 65536` (`64K`), it does not fit. Production readiness requires `--max-seq-len >= 204800` (`200K`), with `262144+` (`262K+`) as the primary target.

### A. Cold Long-Context Prefill + Needle Verification (`64K` → `262K+`)
- **Required points:**
  - **`64K` cold prefill** (`~65,536` prompt tokens — bare minimum, not recommended alone)
  - **`128K` cold prefill** (`~131,072` prompt tokens — passkey needle verification)
  - **`200K` cold prefill** (`~204,800` prompt tokens — acceptable production tier, passkey needle verification)
  - **`262K+` cold prefill** (`~262,144+` prompt tokens — target production tier whenever `--max-seq-len 262144` fits, passkey needle verification; record exact VRAM ceiling if `< 262K`)
  - *(Optional `16K`/`32K` points may supplement scaling tables, never replace `64K–262K+`.)*
- **Prompt discipline:** Realistic, varied prose/code paragraphs with a **unique per-run salt/nonce** so `cached_tokens == 0` (`hix2_radix_hits_delta == 0`). Never use single repeated filler tokens or a warm-up seed matching the measured prompt. Decode `16–64` tokens and verify needle/coherent output.
- **Required metrics:** Compute prefill (`tok/s`), effective/wall prefill (`tok/s` = `(prompt_tokens - cached_tokens) / TTFT_s`), `TTFT (s)`, needle pass/fail, `cached_tokens` / radix hit delta, and `kfd_evicted_ms_delta`.

### B. Sustained & Long-Context Decode (`c=1`, `T=0.0` Greedy)
- **Short-context sustained decode (`>= 256–512` generated tokens, prefer `512`):** Diverse prompts (`math512`, `code512`, and optionally prose/structured reasoning) after warming up on a *different* seed prompt.
- **Long-context decode (`64K -> 256+`, plus `128K -> 128+` where supported; supplementary `16K -> 256+`):** Measures real KV/indexer/attention scaling rather than zero-KV-load decode.
- **Required metrics:** Pure decode (`tok/s` = `(completion_tokens - 1) / (t_last - t_first)`), E2E decode (`tok/s`), `TTFT (ms)`, `p50`/`p95`/`p99` ITL (ms). With speculative decoding active, also report `alpha` (acceptance rate), `tok/step`, and a `--speculator none` arm when comparing against non-speculative engines.

### C. Concurrent & Mixed Prefill+Decode Serving (`ITL` Guard)
- **Concurrent steady-state (`c=4`, plus `c=2`/`c=8` where KV/slots fit):** Realistic prompts (`max_tokens = 256–512`, `T=0.0`) launched concurrently across `c` clients. Report aggregate decode (`tok/s`), per-request decode (`tok/s`), E2E (`tok/s`), and `p50`/`p95`/`worst` ITL (ms).
- **Mixed prefill + decode interference (`1dec + 1cold_64k`; optional supplementary `1dec_4k + 1cold_16k`):** Launch long decode stream(s) concurrently against a fresh cold prefill. Report background prefill (`tok/s`), decode `during_pf` `p50`/`p95`/`worst` ITL (ms), and needle pass/fail.

### D. Warm Radix Prefix-Cache (Supplementary, Separate Column)
- Report warm TTFT (s), uncached rate (`tok/s`), and effective rate (`tok/s`) in a dedicated column — NEVER mix warm-hit rates into cold prefill numbers.

---

## 2. Measurement Validity & Zero Train/Test Leakage Rules

1. **Zero train/test leakage (mandatory):**
   - Pass **`--no-expert-profile-save`** on **ALL** benchmark and evaluation runs. This flag disables only automatic sidecar load and save — do **not** also pass **`--expert-profile-save <path>`**, because an explicit path still records and writes routing counts.
   - Any `--expert-profile` or auto-tuner input (e.g., `hix2 tune-experts`) MUST be built from a **strictly disjoint calibration corpus (`5GRAM_OVERLAP == 0`)** against all evaluation prompts. Label in-sample vs out-of-sample explicitly whenever reproducing a legacy sidecar comparison.
2. **Loopback client only (`127.0.0.1`).** Never introduce LAN/WAN hops into TTFT/ITL measurements.
3. **Clean production flags.** Ensure `env -u HIX2_MTP_PROF` (never measure headline decode with `HIX2_MTP_PROF=1`, which disables `split_verify`).
4. **Quiet box window.** No concurrent GPU jobs on the measured GPU IDs and no heavy CPU builds (`zig`/`hipcc`/`cargo`/`cmake`) during timed runs. Always tear down servers cleanly (`trap cleanup EXIT`).
5. **ABBA & repeats.** Performance delta claims require `>= 2` repeats (`A, B, B, A` on the same host state). Deltas inside single-run variance are noise, not wins or regressions.
6. **Hard telemetry gates on every run:**
   - `kfd_evicted_ms_delta == 0 ms` (measured around the benchmark window via `/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms` or `/metrics`).
   - `zero_rocm_maps == true` and zero Vulkan libs in `/proc/self/maps` / `ldd` (native Linux `/dev/kfd` path).
   - Active KV mode (`fp16`, `hi2-8b`, `fp8-e4m3`, `fp8-e5m2`, `int8_per32`, `hi2-6b`, `hi2-5b`, `hi2-4b`, `hi4-kv`), peak VRAM, and active GPU power cap recorded explicitly.
   - Coherent output verification (`0` NaNs, needle pass/fail, deterministic greedy response hashes recorded).
7. **Fixed power envelope rule:** Never raise or alter GPU power caps to chase scores (e.g., RDNA2 `gfx1030` `32 GiB` testbeds run at a fixed **`175 W`** cap by policy). Optimize strictly within the configured envelope.

---

## 3. Silicon-First Funnel: Stage A Screening vs. Stage B Qualification

Split multi-feature optimization waves into two explicit stages so iteration stays fast and every commit remains accountable:

### Stage A — Fast Screening (`< 3 min` per Feature, Never Headline)
- **Roofline triage first:** Identify the dominant bottleneck (HBM bandwidth, VALU/`sdot4`, LDS/bank conflicts, PCIe DMA, or barrier stalls) before editing code.
- **Gate 0 — Offline 3-arch ISA & relocation audit (~10–30 s):** Compile modified `.hip` modules across `gfx1011`, `gfx1030`, and `gfx1100`, running `kernels/check_isa.py` and `readelf -r` (`wave=32`, `0v/0s` spills, `0B` scratch, `flat_*=0`, `0` `.rela.dyn` relocations, VGPR/occupancy cliff checks, and `hix2_kir::kir_lds_barrier()` on verified pure-LDS barriers).
- **Gate 1+2 — `< 10 s` standalone microbench + oracle gate:** Verify against an FP64/FP32 CPU oracle (`diffs=0` or proven tolerance) and measure kernel latency in isolation before reloading full models. Hot-swap candidate `.hsaco`s via `--hsaco-dir` (`HIX2_HSACO_DIR`) into targeted parity tests (`test deepseek41`, `test p2p`, `bench *-kernels`) in ~2–3 minutes.
- **Drop non-wins honestly:** Immediately `git revert` or drop flat/regressive features, and record negative receipts in the PR/issue so nobody repeats dead ends.
- **Hard rule:** Stage A numbers are screening diagnostics only — never cite them as headline serving speeds.

### Stage B — Abort-Fast Consolidated Qualification (Mandatory Merge Gate)
- **One Wave PR, one revertible commit per feature:** Consolidate passing Stage A winners into a single PR (opened as a **Draft PR** before GPU work starts).
- **Abort-fast execution order:** Run `math512` → `64K` needle **first**; abort immediately on any regression or needle miss instead of burning time on `128K–262K`.
- **Single full qualification run:** Complete Section 1 + Section 2 with **`--no-expert-profile-save`**: cold `64K`/`128K`/`200K`/`262K+` prefill + needle checks, sustained `c=1` (`math512`/`code512` + `16K`/`64K`) decode (plus `--speculator none` when comparing across engines), `c=4` + mixed prefill/decode ITL guards, `ABBA` repeats, `kfd_evicted_ms_delta == 0`, `zero_rocm_maps == true`, and a **60s `[PROF-KERNELS]` tail** (plus **`[MTP-PROF]` when MTP is active**, otherwise `N/A` for `--speculator none`) while weights stay warm in page cache.
- **Per-feature accountability:** Post both a concise **Stage A per-feature table** (commit SHA, delta, keep/revert disposition) and the **Stage B consolidated `262K` receipt** on the PR.
