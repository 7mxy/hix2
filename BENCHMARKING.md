# Benchmarking Standard (`gfx1030_optimized` & `hix2`)

> **Never run toy or super-small benchmarks as headline validation.**
> Every serving/inference speedup claim, engine comparison, or PR qualification MUST follow the full workload matrix and measurement rules below (matching the `Qwen3.8-Flash-Next` qualification standard and `benchmarking-gpu-inference` discipline).

---

## 1. Mandatory Workload Matrix & Context-Length Policy

### Context-Length Tiers (`--max-seq-len`)
- **`< 64K` (including `4096`)**: **DISALLOWED.** Never run benchmarks or claim a model/TP configuration "fits" or is usable at `4096` (or anything below `64K`).
- **`64K` (`65,536`)**: **Bare minimum (not recommended).** Floor for hardware feasibility checks only.
- **`128K` (`131,072`)**: **Not prod-ready.** Intermediate long-context scaling point only.
- **`200K` (`204,800`)**: **Acceptable.** Minimum acceptable production serving context.
- **`262K+` (`262,144` and up)**: **OK / Target.** Full production serving context standard.

> If a topology cannot fit at least `--max-seq-len 65536` (`64K`), it does not fit. Production readiness requires `--max-seq-len >= 204800` (`200K`), with `262144+` (`262K+`) as the primary target.

### A. Cold Long-Context Prefill + Needle Verification (`64K` → `262K+`)
- **Required points:**
  - **`64K` cold prefill** (`~65,536` prompt tokens — bare minimum, not recommended alone)
  - **`128K` cold prefill** (`~131,072` prompt tokens — not prod-ready, with passkey needle verification)
  - **`200K` cold prefill** (`~204,800` prompt tokens — acceptable production context tier, with passkey needle verification)
  - **`262K+` cold prefill** (`~262,144+` prompt tokens — OK / target production tier whenever `--max-seq-len 262144` fits, with passkey needle verification; record exact VRAM ceiling if `< 262K`)
  - *(Optional short points such as `16K` / `32K` may supplement scaling tables, never replace `64K–262K+`, and never use `4096` as a headline or topology-fit claim.)*
- **Prompt discipline:**
  - Use realistic, varied prose/code paragraphs with a **unique per-run salt/nonce** so `cached_tokens == 0` (`hix2_radix_hits_delta == 0`). Do **NOT** use single repeated filler tokens or a warm-up seed matching the measured prompt.
  - Decode `16–32` tokens (needle retrieval or short continuation) and check coherent/needle output.
- **Metrics required:**
  - **Compute prefill (`tok/s`)** = `(prompt_tokens - cached_tokens) / prefill_seconds` (from engine timer when available)
  - **Effective / wall prefill (`tok/s`)** = `(prompt_tokens - cached_tokens) / TTFT_seconds`
  - **`TTFT` (s)**, **needle pass/fail**, **`cached_tokens` / radix hit delta**, **`kfd_evicted_ms_delta`**

### B. Proper Steady-State & Long-Context Decode (`c=1`, `T=0.0` Greedy)
- **Short-context sustained decode (`>= 256–512` generated tokens, prefer `512`):**
  - Diverse prompts covering **math/reasoning** (`math512`), **code generation** (`code512`), and optionally prose/structured reasoning, after warming up on a *different* seed prompt.
- **Long-context decode (`16K -> 256+`, `64K -> 256+`, and `128K -> 128+` where supported):**
  - Measures real KV/indexer/attention scaling rather than zero-KV-load decode.
- **Metrics required:**
  - **Pure decode (`tok/s`)** = `(completion_tokens - 1) / (t_last - t_first)`
  - **E2E decode (`tok/s`)** = `completion_tokens / (t_last - t_req_start)`
  - **`TTFT` (ms)**, **`p50` / `p95` / `p99` ITL (ms)**
  - When MTP / speculative decoding is active: report **`alpha` (acceptance rate)**, **`tok/step`**, and (when comparing against non-speculative engines such as `llama.cpp`) also report a **`--speculator none` (MTP-off)** arm for apples-to-apples 1-tok/step comparison.

### C. Concurrent & Mixed Prefill+Decode Serving (`ITL` Guard)
- **Concurrent steady-state (`c=4`, plus `c=2` / `c=8` where KV/slots fit):**
  - Realistic `~4K`-token prompts (`max_tokens = 256–512`, `T=0.0`) launched concurrently across `c` clients.
  - Report **aggregate decode (`tok/s`)**, **per-request decode (`tok/s`)**, **e2e (`tok/s`)**, and **`p50` / `p95` / `worst` ITL (ms)**.
- **Mixed prefill + decode interference (`1dec_4k + 1cold_16k` and/or `2dec_4k + 1cold_4k`):**
  - Run long decode stream(s) concurrently against a fresh cold `16K` (or `4K`) prefill request.
  - Report **background prefill rate (`tok/s`)**, **decode `during_pf` `p50` / `p95` ITL (ms)**, and **ITL stall count**.

### D. Warm Radix Prefix-Cache (Supplementary, Always Separate Column)
- When evaluating prefix cache behavior (e.g., `16K+256` or `64K+256`), report **warm TTFT (s)**, **uncached rate (`tok/s`)**, and **effective rate (`tok/s`)** in a dedicated column — NEVER mix warm-hit rates into cold prefill numbers.

---

## 2. Measurement & Validity Rules

1. **Loopback client only (`127.0.0.1`).** Never introduce WAN/LAN hops into TTFT/ITL measurements.
2. **Clean production flags.** Ensure `env -u HIX2_MTP_PROF` (never measure headline decode with `HIX2_MTP_PROF=1`, which disables `split_verify`).
3. **Quiet box window.** No concurrent GPU jobs on the same GPU IDs or heavy CPU builds (`cargo`/`zig`/`cmake`) during measured runs.
4. **ABBA & repeats.** Performance delta claims require `>= 2` repeats (`A, B, B, A` on the same binary/host state). Deltas inside single-run variance are noise, not regressions or wins.
5. **Hard telemetry gates on every run:**
   - `kfd_evicted_ms_delta == 0 ms` (measured around the benchmark window via `/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms` or `/metrics`)
   - `zero_rocm_maps == true` (for `hix2` native `/dev/kfd` path)
   - VRAM peak & active KV mode (`int8_per32` / `q8_0` vs `fp16`) recorded explicitly
   - Coherent output verification (`0` NaNs, needle pass, response hashes/samples recorded)
6. **Hardware isolation on `par1-cs25`:**
   - Never use `192.168.1.176`.
   - Follow [`AGENTS.md`](./AGENTS.md) GPU/port ownership strictly and cleanly tear down servers (`trap cleanup EXIT`) after every run.

---

## 3. Fast-Iteration Screening vs. Final Qualification Gate

To iterate quickly across multi-feature optimization waves without sacrificing measurement integrity or losing per-feature accountability, split validation into two explicit stages:

### Stage A — Fast Screening (Dev Loop Only, Never Headline)
- **Batched offline Gate 0 (ISA & relocation sweep):** Compile all touched `.hip` modules in one pass against ROCm `7.14` (`/opt/rocm/core-7.14/`), then run `kernels/check_isa.py` and `readelf -r` across all modified `.hsaco`s (`wave=32`, `scratch=0B`, `0v/0s` spills, VGPR caps, zero `.rela.dyn` relocations).
- **Hot-swap `--hsaco-dir` (`HIX2_HSACO_DIR`) Gate 1+2 parity & kernel microbenches:** Keep a saved baseline `.hsaco` directory and hot-swap candidate `.hsaco`s into targeted parity tests and kernel microbenches (`test deepseek41`, `test p2p`, `bench *-kernels`) in ~2–3 minutes — zero Zig rebuild and zero full-model weight reload.
- **Optional 1-chunk / `KTRACE` attribution:** When needed, run a single real-weight chunk (e.g., `pos=65536`) or `KTRACE` profile to accept, fix, or `git revert` individual commits quickly.
- **Hard rule:** Stage A numbers are screening diagnostics only. **Never** cite them as headline serving speeds, and **never** use them to skip Section 1 or Section 2 qualification.

### Stage B — Consolidated Full Qualification (Mandatory Merge Gate)
- **Wave PR bundling:** Group related multi-feature optimizations into **one consolidated Wave PR** (one clean, self-contained, revertible commit per feature). Drop (`git revert`) or fix any feature that is flat or regressive in Stage A before running Stage B.
- **Single full qualification run:** Run **one** complete Section 1 + Section 2 suite on the pruned consolidated PR: cold `64K` / `128K` / `200K` / `262K+` prefill + needle verification, sustained `c=1` (`512`-tok + `16K`/`64K` long-context) decode with both `--speculator auto` and `--speculator none` where applicable, `c=4` + mixed prefill/decode ITL guards, `ABBA` repeats, `kfd_evicted_ms_delta == 0`, and `zero_rocm_maps == true`.
- **Per-feature accountability:** Include both a concise **Stage A per-feature screening table** (commit SHA, kernel/metric delta, pass/revert disposition) and the **Stage B consolidated `262K` receipt** in the PR description.

### Fixed Power Envelope Rule
- Always record active GPU power caps in receipts. For example, **`par1-cs25` `8× Radeon PRO V620` is fixed at `175 W` by policy** — never raise or alter GPU power caps to chase scores; optimize strictly within the configured envelope.
