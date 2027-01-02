"""Collect serial HIX2 responses and compare matched tasks. No upload step."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import urllib.request
import uuid

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["BENCH_ROOT"]).resolve()
sys.path[:0] = [str(ROOT / "qb"), str(ROOT / "bb/qwen4-35b-a3b-quant-quality/scripts")]
from qualitybench.tasks.native import grade_mrcr
import quality_bench as bb

LABELS = ("target", "d7", "yoco")


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def tasks():
    hashes = {
        x.split()[1]: x.split()[0]
        for x in (HERE / "inputs.sha256").read_text().splitlines()
    }
    tests = []
    for group in ("lb", "ruler", "qb", "blivion"):
        file = group + ".tasks"
        data = (ROOT / "inputs" / file).read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes[file]:
            raise ValueError("input mismatch " + file)
        tests.extend(json.loads(data))
    if len(tests) != 208 or len({x["id"] for x in tests}) != 208:
        raise ValueError("unexpected task count")
    return tests


def request(it, target=False):
    req = dict(
        model="deepseek-fitq2",
        messages=it["messages"],
        temperature=0,
        seed=608,
        enable_thinking=False,
        max_tokens=it["max_tokens"],
        hix2_fitq2_sixth=target,
        hix2_fitq2_draft_stats=True,
        hix2_tp4_case="c1",
        hix2_fitq2_gate_norm=True,
        hix2_fitq2_limit_gate=False,
        hix2_fitq2_score_floor=25,
        hix2_fitq2_host_reduce=True,
        hix2_d7_min_confidence=20,
        hix2_fitq2_tail_cone=True,
        hix2_fitq2_taper=False,
        hix2_fitq2_align_tail=False,
    )
    if target:
        req["hix2_draft_depth"] = 0
    return req


def sandbox(source, tests):
    # No dependencies, host mounts, devices or network for generated solutions.
    image = "swebench/sweb.eval.x86_64.pytest-dev_1776_pytest-7236@sha256:54f89a5c1611eac42d3d7b7c03e17a43e9e70c604cd8439f45bf68102fc3ff09"
    name = "answer-" + uuid.uuid4().hex
    cmd = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--name",
        name,
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user",
        "65534:65534",
        "--cpus=1",
        "--memory=128m",
        "--pids-limit=32",
        "--log-driver=none",
        "--ulimit",
        "core=0",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,noexec,size=8m",
        "--workdir",
        "/tmp",
        "--entrypoint",
        "/usr/bin/timeout",
        image,
        "-k",
        "2s",
        "10s",
        "/opt/miniconda3/bin/python",
        "-I",
        "-",
    ]
    program = f"try:\n exec({source!r})\n exec({tests!r})\nexcept SystemExit:\n raise AssertionError()\n"
    try:
        rc = subprocess.run(
            cmd,
            input=program,
            text=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        ).returncode
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], timeout=10, check=False)
        return False
    if rc in (125, 126, 127):
        raise RuntimeError("Docker grader unavailable")
    return rc == 0


def grade(item, reply):
    kind = item["kind"]
    truth = item["truth"]
    if kind == "mrcr":
        return grade_mrcr(reply, truth["answer"], truth["prefix"])
    if kind == "needle":
        return float(truth in reply)
    if kind == "longbench":
        text = reply.replace("*", "")
        match = re.search(r"The correct answer is \(([A-D])\)", text) or re.search(
            r"The correct answer is ([A-D])", text
        )
        return float(match is not None and match[1] == truth)
    if kind.startswith("ruler-"):
        found = [term.lower() in reply.lower() for term in truth]
        return float(any(found)) if kind == "ruler-qa_1" else statistics.mean(found)
    if kind == "bb-code":
        return float(sandbox(bb._extract_python_code(reply), truth["tests"]))
    return float(bb.score_item(truth, reply)[0])


def trace_stats(lines, target, fixed):
    def fields(tag):
        return [
            line.split("[" + tag + "] ", 1)[1].split()
            for line in lines
            if "[" + tag + "] " in line
        ]

    (inp,) = fields("d7-input")
    n = int(inp[2])
    if inp[3:6] != ["0", str(not target).lower(), str(fixed).lower()]:
        raise ValueError("cache or mode")
    chunks = fields("d7-chunk")
    reduced = max(0, (n - 2688) // 4096) if fixed else 0
    expected = [
        [i, min(4096, n - i), 21 if i < reduced * 4096 else 40]
        for i in range(0, n, 4096)
    ]
    if [list(map(int, c[2:5])) for c in chunks] != expected:
        raise ValueError("unexpected prefill depths")
    solo = fields("d7-solo")
    if target and solo:
        raise ValueError("drafting on target")
    wide = []
    for t in solo:
        width = int(t[4])
        if not 2 <= width <= (8 if fixed else 16) or t[7] != str(width <= 8).lower():
            raise ValueError("verifier width/order")
        if width > 8:
            wide.append(int(t[2]))
    proofs = fields("proof")
    if not proofs:
        raise ValueError("no score traces")
    for j, p in enumerate(proofs):
        if (
            p[:3] != inp[:3]
            or int(p[3]) != j
            or not re.fullmatch("[a-f0-9]{64}", p[-1])
        ):
            raise ValueError("score trace gap")
    return dict(
        input_ids=inp[6],
        prompt_tokens=n,
        chunks=reduced,
        wide=wide,
        turns=len(solo),
        ids=[int(p[4]) for p in proofs],
        scores=[p[-1] for p in proofs],
    )


def collect(args):
    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=False)
    with Path(args.log).open("rb") as log:
        log.seek(0, 2)
        for it in tasks():
            target = args.arm == "target"
            req = request(it, target)
            req.update(stream=True, stream_options={"include_usage": True})
            http = urllib.request.Request(
                args.endpoint.rstrip("/") + "/chat/completions",
                data=json.dumps(req).encode(),
                headers={"Content-Type": "application/json"},
            )
            text = ""
            stop = None
            usage = None
            done = False
            with urllib.request.urlopen(http, timeout=540) as r:
                for line in r:
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        done = True
                        break
                    row = json.loads(payload)
                    usage = row.get("usage") or usage
                    for choice in row.get("choices", []):
                        text += choice["delta"].get("content") or ""
                        stop = choice.get("finish_reason") or stop
            trace = trace_stats(
                log.read().decode(errors="replace").splitlines(),
                target,
                args.arm == "yoco",
            )
            if (
                not done
                or stop not in ("stop", "length")
                or not usage
                or usage["prompt_tokens"] != trace["prompt_tokens"]
                or usage["completion_tokens"] != len(trace["ids"])
            ):
                raise ValueError("incomplete response " + it["id"])
            record = dict(
                trace,
                arm=args.arm,
                id=it["id"],
                prompt=it["sha256"],
                text=text,
                stop=stop,
            )
            (dest / (it["id"] + ".json")).write_text(json.dumps(record))
            print(it["id"], trace["prompt_tokens"], len(trace["ids"]), flush=True)


def diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(args):
    result = []
    for it in tasks():
        rows = []
        for arm in LABELS:
            row = json.loads(
                (Path(getattr(args, arm)) / (it["id"] + ".json")).read_text()
            )
            if (arm, it["id"], it["sha256"]) != (row["arm"], row["id"], row["prompt"]):
                raise ValueError(it["id"])
            rows.append(row)
        if len({(r["input_ids"], r["prompt_tokens"]) for r in rows}) != 1:
            raise ValueError("input mismatch")
        data = dict(
            task=it["id"],
            kind=it["kind"],
            prompt=it["sha256"],
            input_ids=rows[0]["input_ids"],
            tokens=rows[0]["prompt_tokens"],
            yoco_chunks=rows[2]["chunks"],
            d7_wide=rows[1]["wide"],
        )
        for arm, r in zip(LABELS, rows):
            data[arm] = dict(
                score=grade(it, r["text"]),
                stop=r["stop"],
                answer_hash=digest(r["text"]),
                positions=len(r["ids"]),
                turns=r["turns"],
            )
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            data[LABELS[i] + "_" + LABELS[j]] = {
                field: diff(rows[i][field], rows[j][field])
                for field in ("ids", "scores")
            }
        result.append(data)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    for kind in sorted({r["kind"] for r in result}):
        subset = [r for r in result if r["kind"] == kind]
        print(
            kind,
            len(subset),
            *[round(statistics.mean(r[k]["score"] for r in subset), 4) for k in LABELS],
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    subs = ap.add_subparsers(required=True)
    c = subs.add_parser("collect")
    c.add_argument("--endpoint", default="http://127.0.0.1:18451/v1")
    c.add_argument("--arm", choices=LABELS, required=True)
    c.add_argument("--log", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(func=collect)
    p = subs.add_parser(
        "compare",
        help="Grade all responses, including Python answers in isolated Docker containers",
    )
    for k in LABELS:
        p.add_argument("--" + k, required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=compare)
    args = ap.parse_args()
    args.func(args)
