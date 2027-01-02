# Does fixed YOCO change DeepSeek V4.1 Flash answers?

This branch compares three greedy inference settings at TP4. It uses the engine in [HIX2 #908](https://github.com/BlivionIaG/hix2/pull/908), commit `03cd87ab`, with a separate diagnostic patch. The scripts here do not change the default engine build.

## Initial 34-task screen

Both D7 configurations passed 29 of 34 tasks. **No correct answer became incorrect.** One response changed wording and five had different full FP32 score hashes. In all five cases, the first different score occurred at the first nine-row verification step in the full-depth D7 run. The flag also disables wide draft extension in [engine.zig](../../src/model/deepseek41/engine.zig). This comparison alone cannot attribute the differences to prefill.

| D7 setting | Tasks passed | Code | Maths and logic | Format | Source retrieval | Dispatch lookup | Inventory arithmetic |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full-depth prefill | 29/34 | 8/8 | 8/8 | 4/4 | 4/4 | 5/5 | 0/5 |
| Fixed YOCO | 29/34 | 8/8 | 8/8 | 4/4 | 4/4 | 5/5 | 0/5 |

Both runs processed 728,702 prompt tokens across requests from 6,784 to 131,072 tokens. All 34 YOCO requests actually skipped layers, covering 143 chunks. All answers finished naturally. On the five inventory misses both configurations reported the last received amount instead of the final balance. The target-only reference is pending. See [per-task comparisons](screen.json).

This local screen uses a separate archive corpus, greedy seed 0 and one cold pass. Its results are separate from the public tasks below. The archive text is omitted. Score equality here refers to the same quantized target and the observed greedy path. A hash difference tells us that at least one score bit changed. It cannot measure the size of that change.

## Public reproduction set

The 208 tasks below use existing question banks and graders through a shared HIX2 chat client. Results are pending. These are adapted runs. Do not treat them as official leaderboard scores.

| Source | Cases | Selection and scoring |
|---|---:|---|
| [QualityBench](https://github.com/launch80/QualityBench) | 22 | Quick selection of 20 MRCR conversations and 2 needle prompts. Prefix-gated sequence similarity on MRCR, numeric string recall on needle. |
| [RULER](https://github.com/NVIDIA/RULER) | 16 | One example each of variable tracking, multi-key retrieval, frequent words and SQuAD QA at 8K, 32K, 64K and 128K. Case-insensitive reference coverage, any accepted alias for QA. Chat input, 128-token cap. |
| [LongBench v2](https://github.com/THUDM/LongBench) | 10 | First two eligible examples per domain in dataset order, short split, up to 140,000 characters and 8,192–32,768 tokenizer tokens, all six domains represented. Official zero-shot prompt and answer-letter extraction, temperature zero. |
| [Blivion's task set](https://github.com/BlivionIaG/benchmarks/tree/d6671bfd54879d352728ed5a269c3f71cdcc1026/qwen4-35b-a3b-quant-quality/scripts) | 160 | All 40 maths, 30 Python, 50 STEM, 30 JSON tool and 10 long-context items. Use the DeepSeek chat template and tokenizer. Grade generated Python in CPU-only containers. |

Only cases with a positive reduced-depth chunk count exercise fixed YOCO. Short controls still test D7. Count improvements and regressions separately. Keep truncated answers visible. For MRCR and RULER report mean paired score changes. Preserve the full-depth D7 verifier widths when interpreting disagreements.

## Reproduce

Use four 32 GB V620s with enough host memory for expert offload. The measured host used 180 W per card, native KFD, Zig 0.17.1 ReleaseFast, [Morrowmake FITQ2 2.60 bpw](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw/tree/7909f6e2e8aa5b920d9f03551bc8bcfdba15b4d1), matching DSpine2 b8, FP16 KV, 79% expert offload, 4096-token chunks, span 1 and a minimum 2688-token full-depth tail. Use a clean HIX2 environment. Set absolute paths for MODEL, DRAFT and BENCH_ROOT. Run from this branch's repository root.

```bash
export MODEL=/path/to/fitq2 DRAFT=/path/to/dspine2-b8 BENCH_ROOT=/path/to/work
export B="$PWD/tools/ds41_yoco_quality"
mkdir -p "$BENCH_ROOT"
python3.12 -m venv "$BENCH_ROOT/venv"
source "$BENCH_ROOT/venv/bin/activate"
pip install -r "$B/requirements.txt"
bash "$B/prepare.sh"
gzip -dc "$B/observer.patch.gz" | git apply -
zig build -Doptimize=ReleaseFast -Dgpu-arch=gfx1030 -Dbuild-metal=false -Dbuild-ebpf=false
python -B -m unittest discover -s "$B"
```

The patch logs the input token digest, prefill chunks, verifier rows, output IDs and SHA-256 of the full 129,280-element FP32 vector at each committed position. It also contains an owner-state diagnostic for exactly 54,174 prompt tokens. Keep the log local. Instrumentation adds overhead, so use a clean build for timing.

Use one server at a time. In a second shell with the same environment, run the collector after the server is ready. Stop the server after the collector finishes. Repeat with ARM=yoco and ARM=d7, always starting fresh. The target keeps the same weights resident and disables drafting per request. The collector verifies the observed mode. Do not send other traffic during collection.

```bash
export ARM=target
bash "$B/serve.sh" "$ARM" >"$BENCH_ROOT/$ARM.log" 2>&1
# Second shell, same environment and ARM
python "$B/quality.py" collect --arm "$ARM" --log "$BENCH_ROOT/$ARM.log" --out "$BENCH_ROOT/$ARM"
```

Review the pinned third-party tools before use. The comparison runs generated Python in a disposable Docker container with no network or host mounts, read-only root, non-root user and resource limits. Use an isolated evaluation host. Pull the pinned image first.

```bash
docker pull swebench/sweb.eval.x86_64.pytest-dev_1776_pytest-7236@sha256:54f89a5c1611eac42d3d7b7c03e17a43e9e70c604cd8439f45bf68102fc3ff09
python "$B/quality.py" compare --target "$BENCH_ROOT/target" --d7 "$BENCH_ROOT/d7" \
  --yoco "$BENCH_ROOT/yoco" --out "$BENCH_ROOT/results.json"
```

The output file contains scores, lengths, answer digests, reduced-depth counts and first differing positions indexed from zero. A null difference means the sequences matched. The scripts do not upload results. Each dataset remains subject to its own license.
