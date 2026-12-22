#!/usr/bin/env python3
"""Offline retrieval-head calibration for hix2 POST /v1/spotlight.

Generates multi-depth needle-in-a-haystack probes against a running hix2 server
with `per_head: true`, ranks (layer, head) pairs by MRR and needle-to-background
contrast, writes a calibrated `heads` JSON config, and optionally verifies the
calibrated heads using the canonical Stencil multi-question `/v1/spotlight` wire
contract (including optional `zstd` compression).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from typing import Any


@dataclass
class ProbeCase:
    probe_id: str
    needle_line: int  # 1-based
    lines: list[str]
    query: str
    needle_key: str
    needle_val: str


def build_probe_cases(num_lines: int, depths: list[float], seed: int) -> list[ProbeCase]:
    if num_lines < 2:
        raise ValueError(f"--lines must be >= 2 for needle/background calibration, got {num_lines}")
    tokens_a = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
    tokens_b = ["scheduler", "allocator", "kv_pager", "radix", "megakernel", "tokenizer", "attention", "dispatch"]
    cases: list[ProbeCase] = []
    for idx, depth in enumerate(depths):
        needle_idx0 = max(1, min(num_lines - 2, int(round(depth * (num_lines - 1)))))
        needle_key = f"CALIB_KEY_{seed}_{idx:02d}"
        needle_val = f"TOKEN_{seed}_{idx:02d}_{(seed * 31 + idx * 97) % 10000:04d}"
        lines: list[str] = []
        for li in range(num_lines):
            if li == needle_idx0:
                lines.append(f"const {needle_key} = \"{needle_val}\"; // anchor target config")
            else:
                ta = tokens_a[(li + idx + seed) % len(tokens_a)]
                tb = tokens_b[(li * 3 + idx + seed) % len(tokens_b)]
                lines.append(f"fn {ta}_{tb}_{li:05d}(arg_{li}: u32) u32 {{ return arg_{li} +% {li % 97}; }}")
        cases.append(
            ProbeCase(
                probe_id=f"d{int(depth * 100):02d}",
                needle_line=needle_idx0 + 1,
                lines=lines,
                query=f"What string literal value is assigned to {needle_key}?",
                needle_key=needle_key,
                needle_val=needle_val,
            )
        )
    return cases


def post_spotlight(
    url: str,
    payload: dict[str, Any],
    use_zstd: bool = False,
    timeout: float = 120.0,
) -> dict[str, Any]:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if use_zstd:
        if not shutil.which("zstd"):
            raise RuntimeError("--zstd requested but 'zstd' executable was not found in PATH")
        raw = subprocess.check_output(["zstd", "-q", "-c"], input=raw)
        headers["Content-Encoding"] = "zstd"

    req = urllib.request.Request(url.rstrip("/") + "/v1/spotlight", data=raw, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"POST /v1/spotlight failed ({exc.code}): {err_body}") from exc


def probe_access(url: str, timeout: float = 10.0) -> int:
    req = urllib.request.Request(url.rstrip("/") + "/v1/spotlight", method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status


def calibrate_heads(
    url: str,
    model: str,
    cases: list[ProbeCase],
    top_k_heads: int,
    use_zstd: bool,
) -> dict[str, Any]:
    mrr_sum: dict[tuple[int, int], float] = defaultdict(float)
    top1_hits: dict[tuple[int, int], int] = defaultdict(int)
    top5_hits: dict[tuple[int, int], int] = defaultdict(int)
    contrast_sum: dict[tuple[int, int], float] = defaultdict(float)

    for case in cases:
        resp = post_spotlight(
            url,
            {
                "model": model,
                "query": case.query,
                "lines": case.lines,
                "top_k": 0,
                "per_head": True,
                "aggregation": "sum",
            },
            use_zstd=use_zstd,
        )
        head_entries = resp.get("head_scores", [])
        if not head_entries:
            raise RuntimeError("Server response did not include 'head_scores'; verify engine supports per_head=true.")

        for he in head_entries:
            key = (int(he["layer"]), int(he["head"]))
            results = he.get("results", [])
            rank = None
            needle_score = 0.0
            bg_sum = 0.0
            bg_cnt = 0
            for r_idx, item in enumerate(results, start=1):
                ln = int(item["line"])
                sc = float(item["score"])
                if ln == case.needle_line:
                    rank = r_idx
                    needle_score = sc
                else:
                    bg_sum += sc
                    bg_cnt += 1
            if rank is not None and rank > 0:
                mrr_sum[key] += 1.0 / rank
                if rank == 1:
                    top1_hits[key] += 1
                if rank <= 5:
                    top5_hits[key] += 1
            bg_mean = (bg_sum / bg_cnt) if bg_cnt > 0 else 1e-9
            contrast = needle_score / max(bg_mean, 1e-9)
            contrast_sum[key] += contrast

    n_cases = max(len(cases), 1)
    ranked_heads: list[dict[str, Any]] = []
    for key in sorted(mrr_sum.keys()):
        mrr = mrr_sum[key] / n_cases
        mean_contrast = contrast_sum[key] / n_cases
        combined = mrr * math.log1p(max(0.0, mean_contrast))
        ranked_heads.append(
            {
                "layer": key[0],
                "head": key[1],
                "combined_score": round(combined, 6),
                "mrr": round(mrr, 6),
                "top1_rate": round(top1_hits[key] / n_cases, 4),
                "top5_rate": round(top5_hits[key] / n_cases, 4),
                "mean_contrast": round(mean_contrast, 4),
            }
        )

    ranked_heads.sort(key=lambda x: (-x["combined_score"], -x["mrr"], x["layer"], x["head"]))
    selected = ranked_heads[:top_k_heads]
    max_comb = max((h["combined_score"] for h in selected), default=1.0) or 1.0
    heads_cfg = [
        {
            "layer": h["layer"],
            "head": h["head"],
            "weight": round(max(0.05, h["combined_score"] / max_comb), 6),
        }
        for h in selected
    ]

    return {
        "model": model,
        "num_probes": len(cases),
        "num_lines": len(cases[0].lines) if cases else 0,
        "heads": heads_cfg,
        "diagnostics": ranked_heads,
    }


def verify_stencil_roundtrip(url: str, model: str, cases: list[ProbeCase], heads: list[dict[str, Any]], use_zstd: bool) -> dict[str, Any]:
    if not cases:
        return {"verified": False}
    ref = cases[0]
    questions = {ref.probe_id: {"probe": ref.query}}
    if len(cases) > 1:
        c2 = cases[-1]
        questions[c2.probe_id] = {"probe": f"Locate line mentioning {ref.needle_key}"}
    resp = post_spotlight(
        url,
        {
            "model": model,
            "state": {
                "task": "Verify calibrated retrieval heads via Stencil spotlight wire API",
                "commands": ["calibrate_spotlight_heads.py"],
                "said": "checking needle retrieval accuracy",
                "intent": "score relevant lines",
            },
            "source": "calibration_probe.zig",
            "items": ref.lines,
            "questions": questions,
            "thinking": "high",
            "heads": heads,
        },
        use_zstd=use_zstd,
    )
    scores = resp["answers"][ref.probe_id]["scores"]
    top_idx = max(range(len(scores)), key=lambda i: scores[i])
    return {
        "verified": (top_idx + 1 == ref.needle_line),
        "expected_line": ref.needle_line,
        "top_predicted_line": top_idx + 1,
        "top_score": scores[top_idx],
        "input_tokens": resp.get("usage", {}).get("input_tokens", 0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate hix2 Spotlight retrieval heads without training.")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="Base URL of running hix2 server")
    parser.add_argument("--model", default="qwen4", help="Model name reported/served by hix2")
    parser.add_argument("--lines", type=int, default=120, help="Lines per calibration haystack probe")
    parser.add_argument("--depths", default="0.1,0.3,0.5,0.7,0.9", help="Comma-separated needle depth fractions")
    parser.add_argument("--top-k-heads", type=int, default=8, help="Number of top retrieval heads to export")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic probe seed")
    parser.add_argument("--zstd", action="store_true", help="Compress requests with zstd (matches oh-my-pi wire transport)")
    parser.add_argument("--verify-stencil", action="store_true", help="Run a Stencil POST /v1/spotlight verification check")
    parser.add_argument("--out", default="spotlight_heads.json", help="Output JSON path for calibrated heads")
    args = parser.parse_args()

    depths = [float(x.strip()) for x in args.depths.split(",") if x.strip()]
    cases = build_probe_cases(args.lines, depths, args.seed)

    status = probe_access(args.url)
    if status not in (200, 204):
        print(f"Unexpected GET /v1/spotlight status: {status}", file=sys.stderr)
        return 1

    calibration = calibrate_heads(args.url, args.model, cases, args.top_k_heads, args.zstd)
    if args.verify_stencil:
        calibration["stencil_verification"] = verify_stencil_roundtrip(
            args.url, args.model, cases, calibration["heads"], args.zstd
        )

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(calibration, fh, indent=2)
        fh.write("\n")

    print(f"Calibrated {len(calibration['heads'])} retrieval heads across {len(cases)} probes -> {args.out}")
    for h in calibration["diagnostics"][: args.top_k_heads]:
        print(
            f"  L{h['layer']:02d}.H{h['head']:02d}: mrr={h['mrr']:.4f} "
            f"top1={h['top1_rate']:.2f} contrast={h['mean_contrast']:.2f}"
        )
    if args.verify_stencil and not calibration["stencil_verification"]["verified"]:
        print(
            f"Stencil verification FAILED: expected line {calibration['stencil_verification']['expected_line']}, "
            f"got {calibration['stencil_verification']['top_predicted_line']}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
