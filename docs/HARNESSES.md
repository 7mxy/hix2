# Coding & Agentic Harnesses

`hix2` exposes a unified HTTP/SSE server for coding and agentic harnesses over **OpenAI** (`/v1/chat/completions`, `/v1/completions`), **Anthropic** (`/v1/messages`), **Spotlight** (`/v1/spotlight`), and **System One Decisions** (`/v1/decisions`, `/decisions/v1/systemone`, `/v1/systemone`, `/alpha/decisions`) routes. CORS preflight (`OPTIONS`) and response headers (`Access-Control-Allow-Origin`, `Access-Control-Allow-Headers` with `content-encoding`, `authorization`, `content-type`, `Access-Control-Expose-Headers: Stencil-Cost-Usd, X-Request-Id`) are enabled out of the box.

## 1. Quick Client Configuration (`hix2 init-config`)

Any OpenAI-compatible or Anthropic-compatible harness can point directly at `http://127.0.0.1:8000/v1` (with `api_key: "none"`). For convenience, `hix2 init-config` generates ready-to-use local config files for four popular targets:

```bash
hix2 init-config omp      --url http://127.0.0.1:8000 --model qwen4-35b-a3b --spotlight-url http://127.0.0.1:8001/v1/spotlight --write
hix2 init-config pi       --url http://127.0.0.1:8000 --model qwen4-35b-a3b --write
hix2 init-config opencode --url http://127.0.0.1:8000 --model qwen4-35b-a3b --write
hix2 init-config freehand --url http://127.0.0.1:8000 --model qwen4-35b-a3b --write
```

Flags: `--url <url>`, `--model <id>`, `--model-profile <qwen4|hy41>` (on `omp`, `pi`, `opencode`; `hy41` enables the greedy-only guard `temperature: 0`, `top_p: 1`, `top_k: 0`, `input: [text]`), `--spotlight-url <url>`, `--write` (atomic write under `$HOME`; refuses to overwrite without `--force`), `--force`. Pre-built templates and zero-dependency `/v1/spotlight` plugins live under [`adapters/`](../adapters/README.md).

---

## 2. Model-Family Tool & Reasoning Compatibility

All six `hix2` chat model families support native tool calling (`tools`, `tool_choice`, assistant `tool_calls` / `tool_use`, `role: "tool"` / `tool_result`, and `reasoning_content` / `thinking` round-trips) across **both** `/v1/chat/completions` (streaming `delta.tool_calls` + `delta.reasoning_content` + `finish_reason: "tool_calls"` + `stream_options.include_usage`) and `/v1/messages` (`thinking`, `text`, `tool_use`, `input_json_delta`, `stop_reason: "tool_use"`):

| Family (`ChatTemplateKind`) | Format Verified From | Tool Call Syntax | Reasoning Syntax |
|---|---|---|---|
| `mistral5` | `src/model/mistral5/tools.zig` | `[TOOL_CALLS]name[ARGS]{...}` / `[TOOL_RESULTS]...[/TOOL_RESULTS]` | `[THINK]...[/THINK]` |
| `chatml` (Qwen4) | `vllm/parser/qwen3.py`, `tool_chat_template_qwen3coder.jinja` | `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>` | `<think>...</think>` |
| `lfm3` | `LiquidAI/d1-2B` `chat_template.jinja` | `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>` (`<|im_start|>tool`) | `<think>...</think>` |
| `deepseek41` | `vllm/parser/deepseek_v41.py` & `deepseek_v4.py` | `<｜DSML｜ calls><｜DSML｜ invoke name="..."><｜DSML｜ parameter name="..." string="true\|false">...</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>` (plus unspaced V4 aliases) | `<think>...</think>` |
| `muse_glimmer` | `tool_chat_template_muse_glimmer.jinja`, `muse_tool_parser.py` | Channel-scoped `to=<fn><|message|><atem:function_calls><atem:invoke name="..."><atem:parameter name="...">v</atem:parameter></atem:invoke></atem:function_calls>` | `to=self<|message|>...<|eom|>` |
| `inkling2` | `Inkling-2-Mini` `chat_template.jinja`, `vllm/parser/inkling.py` | `<|message_model|>{name}<|content_invoke_tool_json|>{"args":{...},"name":"..."}<|end_message|>` | `<|content_thinking|>...<|end_message|>` |

Notes:
- On `/v1/messages`, `thinking` blocks are emitted when the request sets `"thinking": {"type": "enabled"}` (or `"adaptive"`); otherwise internal reasoning markers are stripped so plain clients never see raw tags.
- `mistral5` accepts `tool_choice: "auto"` and `"none"` and rejects `"required"` / `"any"` / named object `tool_choice` with HTTP 400 (no grammar-constrained decoding). Other families accept them as a prompt instruction.
- `GET /v1/models` emits `max_model_len`, `context_window`, `max_output_tokens`, `reasoning`, `tools`, and `capabilities` (`tools`, `reasoning`, `vision`, `audio`, `spotlight`, `decisions`).

---

## 3. Serving Recipes & Generic Harness Notes

Start one or more `hix2` endpoints (chat, optional CPU Spotlight scorer, optional System One decision model):

```bash
# Qwen4 (FITQ 2.0 auto-detected from fitq_manifest.json; use .hix2pack path for HI2 v7)
# Supports DFlash2 (--speculator dflash2 --dflash2-model <dir>) or MTP (--speculator auto).
hix2 serve /path/to/Qwen4-35B-A3B-FITQ2-3bpw-mixed \
  --gpus 1,2,3,4 \
  --max-seq-len 262144 \
  --max-active-seqs 8 \
  --kv-cache int8 \
  --speculator dflash2 --dflash2-model /path/to/dflash2-dir \
  --host 127.0.0.1 --port 8000 \
  --served-model-name qwen4-35b-a3b

# Hy4.1-Flash (INT4 + DFly2.1 + disk-Engram)
# Hard limits today: greedy-only sampling, max_active_seqs = 1, supports_vision = false, no radix cache.
hix2 serve /path/to/Hy4.1-flash-INT4 \
  --gpus 1,2,3,4 \
  --max-seq-len 262144 \
  --kv-cache auto \
  --speculator auto \
  --host 127.0.0.1 --port 8010 \
  --served-model-name hy41-flash

# Optional: CPU Spotlight scorer (port 8001)
hix2 serve darioooooo0o/ctxprune-small --host 127.0.0.1 --port 8001 --cpu-threads 8

# Optional: System One decision model (port 8002)
hix2 serve LiquidAI/d1-2B --backend cpu --cpu-threads 8 --host 127.0.0.1 --port 8002
```

### Example Provider Config (`omp`)

Add the custom providers to `~/.omp/agent/models.yml` (see [`adapters/omp/qwen4.models.yml`](../adapters/omp/qwen4.models.yml) and [`adapters/omp/hy41-flash.models.yml`](../adapters/omp/hy41-flash.models.yml)):

```yaml
providers:
  hix2-qwen4:
    baseUrl: http://127.0.0.1:8000/v1
    api: openai-completions
    apiKey: none
    models:
      - id: qwen4-35b-a3b
        name: Qwen4 35B-A3B (hix2 FITQ2)
        reasoning: true
        input: [text, image]   # drop `image` if served with --no-vision
        contextWindow: 262144
        maxTokens: 16384
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }
        compat:
          supportsDeveloperRole: true
          supportsReasoningEffort: false
          thinkingFormat: qwen
          reasoningContentField: reasoning_content
          requiresReasoningContentForToolCalls: false

  hix2-hy41:
    baseUrl: http://127.0.0.1:8010/v1
    api: openai-completions
    apiKey: none
    models:
      - id: hy41-flash
        name: Hy4.1-Flash INT4 (hix2 DFly2.1)
        reasoning: true
        input: [text]          # supports_vision = false on hy41
        contextWindow: 262144
        maxTokens: 16384
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }
        samplingParams:
          temperature: 0       # REQUIRED: hy41 rejects non-greedy sampling
          top_p: 1
          top_k: 0
        compat:
          supportsDeveloperRole: true
          supportsReasoningEffort: false
          thinkingFormat: qwen # temporary until native .hy41 ChatTemplateKind is verified
          reasoningContentField: reasoning_content
          requiresReasoningContentForToolCalls: false

  hix2-d1:
    baseUrl: http://127.0.0.1:8002/v1
    api: liquid-systemone
    apiKey: none
    models:
      - id: d1-2B
        name: d1-2B (hix2)
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }
```

Select roles, compaction thresholds, and Spotlight in `~/.omp/agent/config.yml` (see [`adapters/omp/config.yml`](../adapters/omp/config.yml)):

```yaml
modelRoles:
  default: hix2-qwen4/qwen4-35b-a3b
  task: hix2-qwen4/qwen4-35b-a3b
  smol: hix2-qwen4/qwen4-35b-a3b
  plan: hix2-qwen4/qwen4-35b-a3b
  judge: hix2-d1/d1-2B

task:
  maxConcurrency: 4   # set to 1 when routing subagents to hix2-hy41

compaction:
  modelThresholds:
    hix2-qwen4/qwen4-35b-a3b: 200000
    hix2-hy41/hy41-flash: 200000

spotlight:
  url: http://127.0.0.1:8001/v1/spotlight
  model: ctxprune-small
```

Notes:
- Use OMP's **hashline** edit format to minimize generated tokens on buffered `tool_calls`.
- Keep system prompts and tool definitions static (no per-turn timestamps at index 0) so Qwen4's radix cache hits across turns and sibling subagents.
- `POST /v1/responses` is not implemented on `hix2`; always configure `api: openai-completions`.
- `reasoning_effort` is currently ignored on `chatml` (`Qwen4`/`Hy4.1`); use `thinkingFormat: qwen` (`enable_thinking`).
- On `hy41`, verify `tencent/Hy4.1-flash-INT4`'s live `chat_template.jinja` before production rollout and note `hix2 test server` is unimplemented for `hy41`.

Verify the Spotlight probe and System One route directly:

```bash
curl -i http://127.0.0.1:8001/v1/spotlight          # 204 No Content, Stencil-Cost-Usd: 0, Access-Control-Allow-Origin: *
curl -i -X OPTIONS http://127.0.0.1:8001/v1/spotlight  # 204 No Content, allows content-encoding/authorization/content-type
curl -i http://127.0.0.1:8002/v1/systemone          # 204 No Content (also /alpha/decisions, /v1/decisions, /decisions/v1/systemone)
```

### Generic Loopback Validation Checklist

1. `curl -sf http://127.0.0.1:8000/v1/models` returns `context_window: 262144`, `tools: true`, `reasoning: true` (`vision: true` on Qwen4 unless `--no-vision`; `vision: false` on Hy4.1).
2. Single-turn chat (`"Reply OK"`) returns `OK` with no raw `<think>` / reasoning tag leaks.
3. Multi-turn tool-call loop completes cleanly with `finish_reason: "tool_calls"` and reports `usage.prompt_tokens_details.cached_tokens > 0` on turn 2 (Qwen4; `0` expected on Hy4.1): for clients exposing `read`, `edit`, and `bash`, run `read` → `edit` → `bash`; for `bash`-only harnesses like FreeHand, run a multi-turn `bash` sequence.
4. `c=4` concurrent Qwen4 requests complete without FIFO serialization; abort mid-stream increments `hix2_requests_cancelled_total`.
5. For `hix2-hy41`: `temperature: 0` succeeds and `temperature: 0.2` returns `UnsupportedNonGreedySampling`; 2 concurrent requests serialize FIFO (`max_active_seqs = 1`).
6. Context compaction triggers near `200000` tokens and `GET http://127.0.0.1:8001/v1/spotlight` returns `204`.

---

## 4. Additional Client Examples (`pi`, OpenCode, FreeHand)

### `pi` & OpenCode

```bash
# pi (~/.pi/agent/models.json) + zero-dep /v1/spotlight extension
hix2 init-config pi --url http://127.0.0.1:8000 --model qwen4-35b-a3b --write
cp adapters/pi/spotlight-extension.ts ~/.pi/agent/extensions/hix2-spotlight.ts

# OpenCode v2 (~/.config/opencode/opencode.json) + zero-dep /v1/spotlight plugin
hix2 init-config opencode --url http://127.0.0.1:8000 --model qwen4-35b-a3b --write
cp adapters/opencode/spotlight-plugin.ts ~/.config/opencode/plugins/hix2-spotlight.ts
```

Multi-provider templates covering both `hix2-qwen4` and `hix2-hy41` live at [`adapters/pi/models.json`](../adapters/pi/models.json) and [`adapters/opencode/opencode.json`](../adapters/opencode/opencode.json). Both `/v1/spotlight` plugins speak the hix2 stencil schema with a 3s timeout and fail-open fallback.

### FreeHand (`openai-chat`)

You can generate `~/.freehand/config.json` automatically via:

```bash
hix2 init-config freehand --url http://127.0.0.1:8000 --model qwen4-35b-a3b --write
```

FreeHand talks to OpenAI-compatible servers via `--provider openai-chat`, using `stream: true`, `stream_options: {"include_usage": true}`, `delta.reasoning_content`, `delta.tool_calls` (for its single `bash` tool), `role: "tool"`, and `GET /v1/models` (`context_window` / `max_model_len`).

Add a named local `auth: "none"` connection in `~/.freehand/config.json`:

```json
{
  "active_connection": "hix2-local",
  "provider": "openai-chat",
  "api_base": "http://127.0.0.1:8000/v1",
  "model": "qwen4-35b-a3b",
  "auth": "none",
  "connections": {
    "hix2-local": {
      "name": "hix2 local",
      "config": {
        "provider": "openai-chat",
        "api_base": "http://127.0.0.1:8000/v1",
        "model": "qwen4-35b-a3b",
        "auth": "none"
      }
    }
  }
}
```

Or invoke directly from the CLI and run FreeHand's probe:

```bash
freehand --provider openai-chat --api-base http://127.0.0.1:8000/v1 --model qwen4-35b-a3b
freehand check
```
