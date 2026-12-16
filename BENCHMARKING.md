# `hix2` Benchmarking Standard

> **Mandatory policy:** Never run toy or super-small benchmarks (such as `512`–`4K`-only prefill or tiny decode snippets) as headline performance claims. Every benchmark suite MUST match the `Qwen3.8-Flash-Next` serving methodology below and follow [`../BENCHMARKING.md`](../BENCHMARKING.md).

## Required Workload Matrix (Serve & Engine Comparisons)

1. **Cold Long-Context Prefill + Needle Verification (`64K–128K`, mandatory):**
   - **`64K` (`~65,536` prompt tokens)** cold prefill with unique per-run salt/nonce (`cached_tokens == 0`, `hix2_radix_hits_delta == 0`).
   - **`128K` (`~131,072` prompt tokens)** cold prefill + passkey needle check (`16–32` generated tokens verifying needle recall).
   - **`256K` (`~262,144` tokens)** when `--max-seq-len 262144` fits (e.g., TP=4 `Qwen3.8-Flash-Next`).
   - Quote **both** compute prefill (`(prompt - cached) / prefill_s`) and effective/wall prefill (`(prompt - cached) / TTFT`), TTFT, needle result, and `kfd_evicted_ms_delta == 0`.
2. **Steady-State & Long-Context Decode (`c=1`, `T=0.0` greedy, mandatory):**
   - Sustained generation (`max_tokens=512`; `256` minimum only for legacy table compatibility) on **math/reasoning**, **code**, and **long-context prompts (`16K->256+`, `64K->256+`)** after a separate-seed warmup.
   - Report pure decode `(completion - 1) / (t_last - t_first)`, e2e `completion / (t_last - t0)`, TTFT, `p50`/`p95`/`p99` ITL, plus MTP `alpha`/`tok/step` and a paired `--speculator none` arm when comparing against non-MTP engines (`llama.cpp`).
3. **Concurrent & Mixed Prefill+Decode (`ITL` Guard, mandatory):**
   - **`c=4`** (and `c=2`/`c=8` where VRAM allows) at `~4K` context -> `256–512` tokens: aggregate decode `tok/s`, per-request `tok/s`, e2e `tok/s`, `p50`/`p95`/`worst` ITL.
   - **Mixed `1dec_4k + 1cold_16k` (or `2dec_4k + 1cold_4k`)**: concurrent prefill `tok/s`, decode `during_pf` `p50`/`p95` ITL, stall count.
4. **Measurement Hygiene:**
   - Loopback (`127.0.0.1`), `env -u HIX2_MTP_PROF`, quiet window, `>= 2` repeats (`ABBA` for perf PRs), `kfd_evicted_ms_delta == 0`, `zero_rocm_maps == true`, VRAM + KV mode recorded, and clean server teardown.
   - Canonical PR gate tool: `tools/pr_receipt.py` / `tools/bench_serve_suite.py` and existing receipts in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).
