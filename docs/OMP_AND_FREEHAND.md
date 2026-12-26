# Integrating `hix2` with OMP (`19.8.12`) & Microsoft FreeHand (`freehand-ai`)

`hix2` exposes a unified HTTP server with OpenAI (`/v1/chat/completions`, `/v1/completions`), Anthropic (`/v1/messages`), Spotlight (`/v1/spotlight`), and System One Decision (`/v1/decisions`, `/decisions/v1/systemone`, `/v1/systemone`, `/alpha/decisions`) routes, including CORS preflight (`OPTIONS`) and response headers (`Access-Control-Allow-Origin`, `Access-Control-Allow-Headers` with `content-encoding`, `authorization`, `content-type`, `Access-Control-Expose-Headers: Stencil-Cost-Usd, X-Request-Id`).

## 1. Model-Family Tool & Reasoning Compatibility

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

## 2. OMP (`19.8.12`) Setup

Start your `hix2` chat, Spotlight, and/or Decision server(s) on loopback (or your LAN host):

```bash
# Chat + tools server (default port 8000)
hix2 serve <model-path-or-id> --host 127.0.0.1 --port 8000

# Optional: CPU Spotlight scorer (port 8001)
hix2 serve darioooooo0o/ctxprune-small --host 127.0.0.1 --port 8001 --cpu-threads 8

# Optional: System One decision model (port 8002)
hix2 serve LiquidAI/d1-2B --backend cpu --cpu-threads 8 --host 127.0.0.1 --port 8002
```

Add the custom providers to `~/.omp/agent/models.yml`:

```yaml
providers:
  hix2-local:
    baseUrl: http://127.0.0.1:8000/v1
    api: openai-completions
    apiKey: none
    models:
      - id: qwen4-35b-a3b
        name: Qwen4 35B-A3B (hix2)
        reasoning: true
        input: [text]
        contextWindow: 262144
        maxTokens: 16384
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }

  hix2-d1:
    baseUrl: http://127.0.0.1:8002/v1
    api: liquid-systemone
    apiKey: none
    models:
      - id: d1-2B
        name: d1-2B (hix2)
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }
```

Select roles and Spotlight in `~/.omp/agent/config.yml`:

```yaml
modelRoles:
  default: hix2-local/qwen4-35b-a3b
  judge: hix2-d1/d1-2B

spotlight:
  url: http://127.0.0.1:8001/v1/spotlight
  model: ctxprune-small
```

Verify the Spotlight probe and System One route directly:

```bash
curl -i http://127.0.0.1:8001/v1/spotlight          # 204 No Content, Stencil-Cost-Usd: 0, Access-Control-Allow-Origin: *
curl -i -X OPTIONS http://127.0.0.1:8001/v1/spotlight  # 204 No Content, allows content-encoding/authorization/content-type
curl -i http://127.0.0.1:8002/v1/systemone          # 204 No Content (also /alpha/decisions, /v1/decisions, /decisions/v1/systemone)
```

---

## 3. Microsoft FreeHand (`freehand-ai`) Setup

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
