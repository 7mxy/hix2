# `hix2` Harness Adapters (`OMP`, `pi`, `OpenCode`)

Copy-paste configs and zero-dependency `/v1/spotlight` plugins for local `hix2 serve` instances.
Verified against `omp/19.8.16`, `pi` (`@earendil-works/pi-coding-agent`) `0.84.2`, and `opencode v2.4.4`.

| Directory | Files | Target Path |
|---|---|---|
| `omp/` | `qwen4.models.yml`, `hy41-flash.models.yml` | `~/.omp/agent/models.yml` |
| `omp/` | `config.yml` | `~/.omp/agent/config.yml` |
| `pi/` | `models.json` | `~/.pi/agent/models.json` |
| `pi/` | `spotlight-extension.ts` | `~/.pi/agent/extensions/hix2-spotlight.ts` |
| `opencode/` | `opencode.json` | `~/.config/opencode/opencode.json` |
| `opencode/` | `spotlight-plugin.ts` | `~/.config/opencode/plugins/hix2-spotlight.ts` |

Or scaffold directly from the binary:

```bash
hix2 init-config omp --url http://127.0.0.1:8000 --model qwen4-35b-a3b \
  --spotlight-url http://127.0.0.1:8001/v1/spotlight --write
hix2 init-config pi --url http://127.0.0.1:8000 --model qwen4-35b-a3b --write
hix2 init-config opencode --url http://127.0.0.1:8000 --model qwen4-35b-a3b --write
```

*(For `hy41-flash`, pass `--model-profile hy41` or `--model hy41-flash` to enable the mandatory `temperature: 0` / `top_p: 1` / `top_k: 0` greedy guard and `input: [text]`.)*

## Model Serving Recipes

### Qwen4 (`FITQ 2.0` / `HI2 v7` + `DFlash2` / `MTP`)

```bash
hix2 serve /path/to/Qwen4-35B-A3B-FITQ2-3bpw-mixed \
  --gpus 1,2,3,4 \
  --max-seq-len 262144 \
  --max-active-seqs 8 \
  --kv-cache int8 \
  --speculator dflash2 --dflash2-model /path/to/dflash2-dir \
  --host 127.0.0.1 --port 8000 \
  --served-model-name qwen4-35b-a3b
```

### Hy4.1-Flash (`INT4` + `DFly2.1` + disk-Engram)

```bash
hix2 serve /path/to/Hy4.1-flash-INT4 \
  --gpus 1,2,3,4 \
  --max-seq-len 262144 \
  --kv-cache auto \
  --speculator auto \
  --host 127.0.0.1 --port 8010 \
  --served-model-name hy41-flash
```

### Optional CPU Sidecars

```bash
hix2 serve darioooooo0o/ctxprune-small --host 127.0.0.1 --port 8001 --cpu-threads 8
hix2 serve LiquidAI/d1-2B --backend cpu --cpu-threads 8 --host 127.0.0.1 --port 8002
```

## Key Guardrails & Known Server Limits

- **Use `api: openai-completions`** (`POST /v1/chat/completions`). `POST /v1/responses` is not implemented on `hix2`.
- **`hy41-flash` is greedy-only** (`temperature: 0`, `top_p: 1`, `top_k: 0`) and **single-slot** (`max_active_seqs = 1`, `supports_vision = false`, `cached_tokens = 0`). Keep `task.maxConcurrency: 1` when targeting `hix2-hy41` and verify `tencent/Hy4.1-flash-INT4`'s live `chat_template.jinja` before production rollout.
- **Reasoning effort** (`reasoning_effort`) is currently ignored on `chatml` (`Qwen4`/`Hy4.1`); use `thinkingFormat: qwen` (`enable_thinking`) and `supportsReasoningEffort: false`. OpenCode keeps `capabilities.reasoning.toggle: false` until `hix2` maps OpenCode's `none` variant to `enable_thinking: false` on `chatml` (Wave E1 parity).
- **Edit format:** prefer OMP `hashline` to minimize generated tokens on buffered `tool_calls`.
- **Spotlight plugins** (`pi`, `opencode`) use the hix2 stencil wire schema (`items`, `questions`, `answers.q0.scores`) with a 3s timeout and fail-open fallback.

## Validation Checklist

1. `curl -sf http://127.0.0.1:8000/v1/models` reports `context_window: 262144`, `tools: true`, `reasoning: true`.
2. `curl -i http://127.0.0.1:8001/v1/spotlight` returns `204 No Content`.
3. `temperature: 0` succeeds on `hix2-hy41`, while `temperature: 0.2` returns `UnsupportedNonGreedySampling`.
4. `omp -p "Reply OK"` succeeds over loopback against `hix2-qwen4/qwen4-35b-a3b` with no raw `<think>` leaks.
5. Multi-turn Qwen4 edit reports `usage.prompt_tokens_details.cached_tokens > 0` on turn 2.
6. Validate checked-in configs locally:
   ```bash
   python3 -m json.tool adapters/pi/models.json > /dev/null
   python3 -m json.tool adapters/opencode/opencode.json > /dev/null
   python3 -c 'import yaml, glob; [yaml.safe_load(open(p)) for p in glob.glob("adapters/omp/*.yml")]'
   ```
