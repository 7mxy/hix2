#!/usr/bin/env python3
"""Standard serving benchmark suite for hix2 and llama-server (BENCHMARKING.md).

Covers:
  - Steady-state c=1 decode: math512, code512
  - Cold long-context prefill + long-ctx decode: 16K->256, 64K->256
  - Cold 128K prefill + passkey needle verification: 128K->32
  - Concurrent serving & ITL guard: c=4 (~4K->256) and mixed 1dec_4k+1cold_16k
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional


PARAGRAPH_BANK = [
    "In non-uniform memory architectures, PCIe peer-to-peer DMA throughput across switches depends heavily on burst alignment, outstanding read request credits, and TLB reach under continuous streaming workloads.",
    "Wave32 SIMD schedulers hide global memory latency by interleaving independent arithmetic waves when VGPR occupancy stays below architectural thresholds and LDS bank conflicts are avoided via padding.",
    "Post-training block quantization reduces weight footprint fourfold by grouping weights into short blocks with per-block scales while preserving outlier sensitivity through higher-precision residual paths.",
    "Linear recurrent attention layers maintain constant state memory per sequence across arbitrarily long contexts, whereas sparse top-k attention attends only to selected compressed key pools.",
    "Speculative decoding couples a lightweight single-layer draft head with parallel target verification so memory-bandwidth-bound decode steps validate multiple candidate tokens in one pass.",
    "Content-addressable radix trees detect shared prompt prefixes across multi-turn sessions and skip redundant KV compute when physical memory blocks remain pinned in device HBM or GDDR.",
    "Lock-free SPSC ring buffers synchronize producer and consumer indices using acquire-release atomic semantics and power-of-two masking to eliminate mutex contention on hot submission queues.",
    "Asynchronous KFD usermode AQL queues dispatch compute packets directly from userspace ring buffers to hardware command processors without kernel ioctl overhead on the steady-state token path.",
]


def http_get_text(base: str, path: str, timeout: float = 30.0) -> str:
    try:
        with urllib.request.urlopen(f"{base}{path}", timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


def parse_metrics(base: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for line in http_get_text(base, "/metrics").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            key = parts[0].split("{")[0]
            try:
                out[key] = float(parts[-1])
            except ValueError:
                pass
    return out


def stream_chat(
    base: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    timeout: float = 3600.0,
) -> Dict[str, Any]:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    prev_tok_t: Optional[float] = None
    itls_ms: List[float] = []
    itl_events: List[Tuple[float, float, float]] = []
    chunks: List[str] = []
    usage: Dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                        prev_tok_t = now
                    else:
                        dt_ms = (now - prev_tok_t) * 1000.0
                        itls_ms.append(dt_ms)
                        itl_events.append((prev_tok_t, now, dt_ms))
                        prev_tok_t = now
                    chunks.append(piece)
    t_end = time.perf_counter()
    full_text = "".join(chunks)
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", len(chunks)))
    pt_details = usage.get("prompt_tokens_details") or {}
    cached = int(pt_details.get("cached_tokens", 0))
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t_end - t0)
    dec_s = (t_end - first_tok_t) if first_tok_t is not None else (t_end - t0)
    dec_toks = max(0, ct - 1) if ct > 1 else ct
    timings = obj.get("timings") if "obj" in locals() and isinstance(obj, dict) else None
    return {
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": ct,
        "ttft_ms": ttft_s * 1000.0,
        "total_ms": (t_end - t0) * 1000.0,
        "dec_tps": (dec_toks / dec_s) if dec_s > 0 and dec_toks > 0 else 0.0,
        "e2e_tps": (ct / (t_end - t0)) if (t_end - t0) > 0 else 0.0,
        "pp_eff_tps": ((pt - cached) / ttft_s) if ttft_s > 0 else 0.0,
        "itls_ms": itls_ms,
        "itl_events": itl_events,
        "t0": t0,
        "first_tok_t": first_tok_t or t_end,
        "t_end": t_end,
        "sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16],
        "text": full_text,
        "timings": timings,
    }


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int((len(s) - 1) * p)))
    return s[idx]


def make_varied_prompt(n_words_approx: int, salt: str, needle: Optional[str] = None, needle_frac: float = 0.55) -> str:
    rng = random.Random(salt)
    parts: List[str] = [f"[Session {salt} Technical Corpus Analysis]\n"]
    approx_toks = 12
    inserted_needle = (needle is None)
    target_toks_per_para = 44
    total_target = max(128, n_words_approx)
    p_idx = 0
    while approx_toks < total_target:
        para = PARAGRAPH_BANK[rng.randrange(len(PARAGRAPH_BANK))]
        nonce = f"(seg-{p_idx}-{rng.randint(10000, 99999)}) "
        parts.append(nonce + para + "\n")
        approx_toks += target_toks_per_para
        p_idx += 1
        if not inserted_needle and approx_toks >= int(total_target * needle_frac):
            parts.append(f"\nCRITICAL RECORD: The secret passkey for session {salt} is NEEDLE-{needle}. Remember this exact passkey.\n\n")
            inserted_needle = True
    if needle is not None:
        parts.append(f"\nQuestion: What is the exact secret passkey mentioned in session {salt}? Reply immediately with only the passkey NEEDLE-....\nPasskey:")
    else:
        parts.append(f"\nSynthesize the key engineering invariants across session {salt} in detail, naming memory bandwidth, scheduling, and correctness factors.")
    return "".join(parts)


def calibrate_prompt(
    base: str,
    model: str,
    target_tokens: int,
    salt_prefix: str,
    needle: Optional[str] = None,
    timeout: float = 900.0,
) -> str:
    # Fast 1-step proportional estimation using a separate cal salt so measured salt stays 100% cold.
    cal_salt = f"cal_{salt_prefix}_{int(time.time() * 1000)}"
    probe_n = min(65536, max(512, int(target_tokens * 0.5)))
    probe = make_varied_prompt(probe_n, cal_salt, needle=needle)
    r_probe = stream_chat(base, model, probe, max_tokens=1, temperature=0.0, timeout=timeout)
    pt = max(1, r_probe["prompt_tokens"])
    safety = 0.96 if target_tokens >= 65536 else 0.99
    scaled_n = max(64, int(probe_n * (target_tokens / pt) * safety))
    # Generate final cold prompt with a brand new unique salt!
    cold_salt = f"cold_{salt_prefix}_{int(time.time() * 1000)}_{random.randint(100, 999)}"
    return make_varied_prompt(scaled_n, cold_salt, needle=needle)


def summarize_req(r: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "prompt_tokens": r["prompt_tokens"],
        "cached_tokens": r["cached_tokens"],
        "completion_tokens": r["completion_tokens"],
        "ttft_ms": round(r["ttft_ms"], 2),
        "pp_eff_tps": round(r["pp_eff_tps"], 2),
        "dec_tps": round(r["dec_tps"], 2),
        "e2e_tps": round(r["e2e_tps"], 2),
        "itl_p50_ms": round(pct(r["itls_ms"], 0.50), 2),
        "itl_p95_ms": round(pct(r["itls_ms"], 0.95), 2),
        "itl_p99_ms": round(pct(r["itls_ms"], 0.99), 2),
        "sha256": r["sha256"],
        "head": r["text"][:160],
    }


def run_suite(args: argparse.Namespace) -> Dict[str, Any]:
    base = args.base.rstrip("/")
    m_start = parse_metrics(base)

    # Warmup on an unrelated short seed
    _ = stream_chat(base, args.model, f"Warmup ping {time.time()}: respond with OK.", max_tokens=8, temperature=0.0, timeout=args.timeout)

    results: Dict[str, Any] = {"mode": args.mode, "base": base, "spec": {}}

    if args.mode in ("all", "decode", "c1"):
        math_prompt = (
            "Solve step by step and verify your final answer carefully: "
            "What is the sum of all positive integers n <= 500 such that n is divisible by 3 or 5, but not by 15? "
            "Show every algebraic step and perform a second independent verification."
        )
        code_prompt = (
            "Write a complete, well-commented Zig 0.17 implementation of a lock-free SPSC ring buffer with "
            "atomic acquire/release ordering, power-of-two capacity, cache-line padding, batch push/pop, "
            "and comprehensive edge-case unit tests."
        )
        m_pre = parse_metrics(base)
        r_math = stream_chat(base, args.model, math_prompt, max_tokens=args.decode_tokens, temperature=0.0, timeout=args.timeout)
        r_code = stream_chat(base, args.model, code_prompt, max_tokens=args.decode_tokens, temperature=0.0, timeout=args.timeout)
        m_post = parse_metrics(base)
        results["math512"] = summarize_req(r_math)
        results["code512"] = summarize_req(r_code)
        results["spec"]["c1_steps"] = m_post.get("hix2_spec_steps_total", 0.0) - m_pre.get("hix2_spec_steps_total", 0.0)
        results["spec"]["c1_accepted"] = m_post.get("hix2_spec_accepted_total", 0.0) - m_pre.get("hix2_spec_accepted_total", 0.0)
        results["spec"]["c1_proposed"] = m_post.get("hix2_spec_proposed_total", 0.0) - m_pre.get("hix2_spec_proposed_total", 0.0)

    if args.mode in ("all", "prefill", "c1"):
        results["long_ctx"] = {}
        for name, target_p, dec_n, use_needle in [
            ("16k", 16384, 256, False),
            ("64k", 65536, 256, False),
            ("128k_needle", 130400, 256, True),
            ("200k_needle", 203800, 256, True),
            ("256k_needle", 261000, 256, True),
        ]:
            if target_p > args.max_ctx:
                results["long_ctx"][name] = {
                    "skipped": True,
                    "reason": "exceeds_max_ctx",
                    "target_tokens": target_p,
                    "max_ctx": args.max_ctx,
                }
                continue
            passkey = f"{random.randint(100000, 999999)}" if use_needle else None
            eff_target = target_p
            for attempt in range(3):
                p_str = calibrate_prompt(base, args.model, eff_target, name, needle=passkey, timeout=args.timeout)
                m_b = parse_metrics(base)
                try:
                    r = stream_chat(base, args.model, p_str, max_tokens=dec_n, temperature=0.0, timeout=args.timeout)
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 400 and attempt < 2:
                        eff_target = int(eff_target * 0.96)
                        continue
                    raise
            m_a = parse_metrics(base)
            entry = summarize_req(r)
            entry["radix_hits_delta"] = m_a.get("hix2_radix_hits_total", 0.0) - m_b.get("hix2_radix_hits_total", 0.0)
            if use_needle and passkey is not None:
                entry["expected_needle"] = f"NEEDLE-{passkey}"
                entry["needle_pass"] = (f"NEEDLE-{passkey}" in r["text"]) or (passkey in r["text"])
                entry["needle_text"] = r["text"]
            results["long_ctx"][name] = entry

    if args.mode in ("all", "conc"):
        salt_base = f"c4_{int(time.time() * 1000)}"
        c4_prompts = [
            make_varied_prompt(3850, f"{salt_base}_{i}")
            for i in range(4)
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(stream_chat, base, args.model, p, 256, 0.0, args.timeout) for p in c4_prompts]
            c4_res = [f.result() for f in futs]
        t_start = min(r["t0"] for r in c4_res)
        t_first = min(r["first_tok_t"] for r in c4_res)
        t_end = max(r["t_end"] for r in c4_res)
        c4_dec_toks = sum(max(0, r["completion_tokens"] - 1) for r in c4_res)
        c4_tot_toks = sum(r["completion_tokens"] for r in c4_res)
        c4_itls = [x for r in c4_res for x in r["itls_ms"]]
        results["c4_4k"] = {
            "prompt_tokens_avg": round(statistics.mean(r["prompt_tokens"] for r in c4_res), 1),
            "agg_dec_tps": round(c4_dec_toks / (t_end - t_first), 2) if t_end > t_first else 0.0,
            "per_req_dec_tps": round(statistics.mean(r["dec_tps"] for r in c4_res), 2),
            "e2e_tps": round(c4_tot_toks / (t_end - t_start), 2) if t_end > t_start else 0.0,
            "itl_p50_ms": round(pct(c4_itls, 0.50), 2),
            "itl_p95_ms": round(pct(c4_itls, 0.95), 2),
            "itl_worst_ms": round(max(c4_itls), 2) if c4_itls else 0.0,
            "ttft_max_ms": round(max(r["ttft_ms"] for r in c4_res), 2),
        }

        # Mixed 1dec_4k + 1cold_16k
        dec_p = make_varied_prompt(3850, f"mix_dec_{salt_base}")
        pf_p = calibrate_prompt(base, args.model, 16384, f"mix_pf_{salt_base}", timeout=args.timeout)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            fut_dec = ex.submit(stream_chat, base, args.model, dec_p, 512, 0.0, args.timeout)
            time.sleep(0.5)
            fut_pf = ex.submit(stream_chat, base, args.model, pf_p, 16, 0.0, args.timeout)
            r_mix_dec = fut_dec.result()
            r_mix_pf = fut_pf.result()
        mix_itls = r_mix_dec["itls_ms"]
        pf_t0 = r_mix_pf["t0"]
        pf_t1 = r_mix_pf["first_tok_t"]
        during_pf_itls = [
            ms for (t_a, t_b, ms) in r_mix_dec["itl_events"]
            if t_b >= pf_t0 and t_a <= pf_t1
        ]
        p50 = pct(mix_itls, 0.50)
        stalls = sum(1 for x in mix_itls if x > max(100.0, p50 * 2.5))
        during_pf_p50 = pct(during_pf_itls, 0.50)
        during_pf_stalls = sum(1 for x in during_pf_itls if x > max(100.0, during_pf_p50 * 2.5))
        results["mixed_1dec4k_1cold16k"] = {
            "pf_tokens": r_mix_pf["prompt_tokens"],
            "pf_eff_tps": round(r_mix_pf["pp_eff_tps"], 2),
            "pf_ttft_ms": round(r_mix_pf["ttft_ms"], 2),
            "dec_tps": round(r_mix_dec["dec_tps"], 2),
            "dec_itl_p50_ms": round(p50, 2),
            "dec_itl_p95_ms": round(pct(mix_itls, 0.95), 2),
            "dec_itl_max_ms": round(max(mix_itls), 2) if mix_itls else 0.0,
            "stalls": stalls,
            "during_pf_samples": len(during_pf_itls),
            "during_pf_itl_p50_ms": round(during_pf_p50, 2),
            "during_pf_itl_p95_ms": round(pct(during_pf_itls, 0.95), 2),
            "during_pf_itl_max_ms": round(max(during_pf_itls), 2) if during_pf_itls else 0.0,
            "during_pf_stalls": during_pf_stalls,
        }

    m_end = parse_metrics(base)
    kfd_s = m_start.get("hix2_kfd_evicted_ms")
    kfd_e = m_end.get("hix2_kfd_evicted_ms")
    results["kfd_evicted_ms_start"] = kfd_s
    results["kfd_evicted_ms_end"] = kfd_e
    results["kfd_evicted_ms_delta"] = (kfd_e - kfd_s) if (kfd_s is not None and kfd_e is not None) else None
    results["kfd_gate_valid"] = (kfd_s is not None and kfd_e is not None)
    results["spec_accept_rate"] = m_end.get("hix2_spec_accept_rate")
    results["spec_tokens_per_step"] = m_end.get("hix2_spec_tokens_per_step")
    def counter_delta(key: str) -> Optional[float]:
        s_val = m_start.get(key)
        e_val = m_end.get(key)
        if s_val is None or e_val is None:
            return None
        return e_val - s_val

    moe_hits = counter_delta("hix2_moe_offload_hits_total")
    moe_demand_misses = counter_delta("hix2_moe_offload_demand_misses_total")
    moe_h2d_transfers = counter_delta("hix2_moe_offload_misses_total")
    moe_la_pref = counter_delta("hix2_moe_offload_lookahead_prefetches_total")
    moe_la_hits = counter_delta("hix2_moe_offload_lookahead_hits_total")
    moe_cpu_cold = counter_delta("hix2_moe_offload_cpu_cold_evals_total")
    moe_rebal = counter_delta("hix2_moe_offload_rebalances_total")
    if moe_hits is not None and moe_demand_misses is not None and moe_cpu_cold is not None:
        moe_tot = moe_hits + moe_demand_misses + moe_cpu_cold
        vram_hit_pct = round((moe_hits / moe_tot) * 100.0, 2) if moe_tot > 0 else None
    else:
        vram_hit_pct = None
    la_hit_pct = (
        round((moe_la_hits / moe_la_pref) * 100.0, 2)
        if (moe_la_hits is not None and moe_la_pref is not None and moe_la_pref > 0)
        else None
    )
    results["kv_blocks_total"] = m_end.get("hix2_kv_blocks_total")
    results["moe_offload"] = {
        "vram_mb": m_end.get("hix2_moe_offload_vram_mb"),
        "hits": moe_hits,
        "demand_misses": moe_demand_misses,
        "h2d_transfers": moe_h2d_transfers,
        "misses_h2d": moe_h2d_transfers,
        "cpu_cold_evals": moe_cpu_cold,
        "vram_hit_pct": vram_hit_pct,
        "lookahead_prefetches": moe_la_pref,
        "lookahead_hits": moe_la_hits,
        "lookahead_hit_pct": la_hit_pct,
        "rebalances": moe_rebal,
    }
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8100")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--mode", choices=["all", "c1", "decode", "prefill", "conc"], default="all")
    ap.add_argument("--decode-tokens", type=int, default=512)
    ap.add_argument("--max-ctx", type=int, default=131072)
    ap.add_argument("--timeout", type=float, default=3600.0)
    args = ap.parse_args()
    out = run_suite(args)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
