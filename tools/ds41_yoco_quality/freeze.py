"""Freeze the external tasks. No server is used at preparation time."""

import json, sys, os, hashlib, collections, ijson, re
from pathlib import Path

q = Path(os.environ["BENCH_ROOT"]).resolve()
files = q / "inputs"
sys.path[:0] = [str(q / "qb"), str(q / "bb/qwen4-35b-a3b-quant-quality/scripts")]
from qualitybench.tasks.native import mrcr_pinned
import quality_tasks as bb
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)


def count(t):
    return len(tok.encode(t, add_special_tokens=False))


def read(f):
    return json.loads((files / f).read_text())


def sha(t):
    return hashlib.sha256(t.encode()).hexdigest()


def add(stem, k, suite, msg, cap, truth, **meta):
    if isinstance(msg, str):
        msg = [dict(role="user", content=msg)]
    assert all(x["role"] in ["user", "assistant", "system"] for x in msg)
    n = sum(count(x["content"]) + 2 for x in msg)
    assert 0 < n < 250000 and n + cap < 260000, (k, n)
    assert re.fullmatch("[a-z0-9-]+", k), k
    obj = dict(
        id=k,
        kind=suite,
        messages=msg,
        estimate=n,
        max_tokens=cap,
        truth=truth,
        sha256=sha(json.dumps(msg)),
        **meta,
    )
    stem.append(obj)


def save(name, arr):
    assert len(arr) == len(set(t["id"] for t in arr))
    (files / (name + ".tasks")).write_text(json.dumps(arr, ensure_ascii=False))
    print(
        name,
        len(arr),
        sum(x["estimate"] for x in arr),
        max(x["estimate"] for x in arr),
        collections.Counter(x["kind"] for x in arr),
        flush=True,
    )


if "qb" in sys.argv:
    out = []
    pins = mrcr_pinned(True)
    rows = {p["id"]: p for p in read("mrcr-8needle.json")["items"]}
    for i, p in enumerate(read("needle.json")["prompts"][::10]):
        add(
            out,
            "needle-" + str(i),
            "needle",
            p["prompt"],
            24,
            p["number"],
            depth=p["depth"],
            group=p["length"],
        )
    for p in pins:
        r = rows[p["id"]]
        add(
            out,
            "mrcr-" + p["id"],
            "mrcr",
            r["messages"],
            2048,
            dict(prefix=r["prefix"], answer=r["answer"]),
            group=p["length"],
        )
    assert len(out) == 22
    save("qb", out)
if "blivion" in sys.argv:
    out = []
    for t in bb.build_all_tasks():
        kind = t["category"]
        text = (
            bb.materialize_long_context_prompt(t, tok)[0]
            if kind == "long_context"
            else t["prompt"]
        )
        key = "bb-" + t["id"].lower().replace("_", "-")
        add(
            out,
            key,
            "bb-" + kind,
            text,
            t["max_tokens"],
            {k: v for k, v in t.items() if k not in ("ref_solution", "prompt")},
        )
    assert len(out) == 160
    save("blivion", out)
if "lb" in sys.argv:
    out = []
    template = (q / "lb/prompts/0shot.txt").read_text()
    seen = collections.Counter()
    with (files / "longbench.json").open("rb") as stream:
        for t in ijson.items(stream, "item"):
            group = t["domain"]
            if seen[group] >= 2 or t["length"] != "short" or len(t["context"]) > 140000:
                continue
            text = template.replace("$DOC$", t["context"].strip()).replace(
                "$Q$", t["question"].strip()
            )
            for k in "ABCD":
                text = text.replace("$C_" + k + "$", t["choice_" + k].strip())
            if not 8192 <= count(text) <= 32768:
                continue
            add(out, "lb-" + t["_id"], "longbench", text, 128, t["answer"], group=group)
            seen[group] += 1
            if len(out) == 12:
                break
    print(seen)
    assert len(seen) == 6
    save("lb", out)
if "ruler" in sys.argv:
    out = []
    for n in [8192, 32768, 65536, 131072]:
        for k in ["vt", "niah_multikey_3", "fwe", "qa_1"]:
            row = read("ruler/" + str(n) + "/" + k + "/validation.jsonl")
            add(
                out,
                "ruler-" + k.replace("_", "-") + "-" + str(n),
                "ruler-" + k,
                row["input"],
                128,
                row["outputs"],
                group=n,
            )
    assert len(out) == 16
    save("ruler", out)
