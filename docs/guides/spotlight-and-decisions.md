# Spotlight (`/v1/spotlight`) & Decision (`/v1/decisions`) API Reference

`hix2` exposes a unified HTTP server ([`src/server/io_uring_http.zig`](../../src/server/io_uring_http.zig), [`src/server/openai_anthropic.zig`](../../src/server/openai_anthropic.zig)) covering token generation, zero-decode Spotlight relevance scoring, and single-forward-pass System One Decisions in one process.

## 1. Unified HTTP API Surface

| Method & Path | Category | Notes |
|---|---|---|
| `GET /health` | Ops | Runtime JSON (`status`, `engine`, `backend`, `zero_rocm`) |
| `GET /v1/models` | Ops | Active served model ID and context/MoE metadata |
| `GET /metrics` | Ops | Prometheus gauges & counters (`text/plain; version=0.0.4`) |
| `GET /debug/profile` | Ops | Opt-in AQL/KFD telemetry (`404` unless `--profile <step\|phase\|full>`) |
| `POST /v1/chat/completions` | Generation | OpenAI chat completions (SSE, text/image/video/audio, `steer_alpha`) |
| `POST /v1/completions` | Generation | OpenAI text completions (SSE, `steer_alpha`) |
| `POST /v1/messages` | Generation | Anthropic Messages API (`system`, text, base64 image, SSE, `steer_alpha`) |
| `GET /v1/spotlight` | Spotlight | Capability probe: `204 No Content` if supported, `501 Not Implemented` otherwise |
| `POST /v1/spotlight` | Spotlight | Zero-decode Stencil-compatible item/line scorer (`0` generated tokens) |
| `GET /v1/decisions`, `GET /decisions/v1/systemone`, `GET /v1/systemone`, `GET /alpha/decisions` | Decision | Capability probe: `204 No Content` on `d1` models, `501 Not Implemented` otherwise |
| `POST /v1/decisions`, `POST /decisions/v1/systemone`, `POST /v1/systemone`, `POST /alpha/decisions` | Decision | Single-forward-pass System One evaluation (`output_tokens: 0`) |

---

## 2. Spotlight (`/v1/spotlight`)

Spotlight scores candidate lines or items in `[0.0, 1.0]` with **zero decode tokens** using the Stencil wire protocol ([`src/server/spotlight.zig`](../../src/server/spotlight.zig)).

### Models, Modes & Hardware

| Mode | Models | Backends & Hardware | Key Flags |
|---|---|---|---|
| **Bidirectional Token Classifier** | `darioooooo0o/ctxprune-small` (`ModernBertForTokenClassification`) | **CPU SIMD** on Linux & macOS (`--backend cpu` auto-selected; no GPU required) | `--cpu-threads <n>` (`8,192`-tok sliding window w/ `1,024` overlap) |
| **Attention Scoring + Calibrated Sidecar Head** | `LFM3` / `LFM3-Omni-2B` | **Apple Silicon Metal** (`hix2-kir-metal`, `M4 Pro` / `M5 Ultra`) & **AMD RDNA** (`gfx1011`, `gfx1030`, `gfx1100`) | `--spotlight` (skip vision/audio/speech towers), `--spotlight-head <path>` (auto-detects sibling `spotlight_head.safetensors`) |
| **Training-Free Retrieval-Head Attention** | `DeepSeek-V4.1` (Wave32 MLA `#406`), `Mistral-5` & `Muse-Glimmer-1.5` (split-KV planar-sym shared GQA KIR `#385`), `Qwen4` (QSA), `Inkling-2-Mini` (token-major GQA KIR) | **AMD RDNA** (`/dev/kfd`: `gfx1011`, `gfx1030`, `gfx1100`; optional `--spotlight-head` auto-detect on `Qwen4` & `DeepSeek-V4.1`) | Served directly on loaded `PP=1` instances |

```bash
# ModernBERT ctxprune-small (CPU SIMD on Linux/macOS, no GPU needed)
hix2 serve darioooooo0o/ctxprune-small --host 127.0.0.1 --port 8000 --cpu-threads 8

# LFM3-Omni-2B on RDNA or Apple Silicon Metal (text backbone only + sidecar head)
hix2 serve LiquidAI/LFM3-Omni-2B --gpus 0 --spotlight --spotlight-head spotlight_head.safetensors --host 127.0.0.1 --port 8000
```

### Wire Protocol & Request Schema

- **Headers & limits:** `Content-Type: application/json`, `Content-Encoding: identity | zstd | gzip`, `32 MiB` max payload (`MAX_SPOTLIGHT_BODY_BYTES`, enforced on both wire body and decompressed stream).
- **Canonical Stencil mode** (triggered when `items` or `questions` is present):
  - `items` *(required)*: non-empty array of strings (`1..min(262144, max_seq_len)`).
  - `questions` *(required)*: object with `1..32` entries mapping `"<qid>"` to `{"probe": "<non-empty string>"}`.
  - `state` *(optional)*: object with optional `task` (string), `commands` (string array), `said` (string), `intent` (string).
  - `source` *(optional)*: source path or label string.
  - `model` *(optional)*: model label string (defaults to served model ID).
  - `thinking` *(optional)*: `"low" | "med" | "medium" | "high" | "max"` (default `"high"`). Modulates layer breadth when explicit `heads` are omitted.
  - `heads` *(optional)*: explicit attention head weights as `[{"layer": u32, "head": u32, "weight"?: f32}]` or `[[layer, head, weight?]]`.
  - `chat_template` *(optional)*: boolean (default `true`; forced `false` for `ModernBertEngine`).
- **Legacy single-query mode** (when `items`/`questions` are omitted): accepts `query` + either `text` or `lines`, plus optional `top_k` (default `20`), `threshold` (default `0.0`), `return_lines` (`false`), `aggregation` (`"sum" | "mean" | "max"`, default `"sum"`), `per_head` (`false`), `heads`, `thinking`, and `chat_template`.

### Response Schema & Status Codes

Canonical Stencil responses return `200 OK` with headers `Stencil-Cost-Usd: 0` and `X-Request-Id: sp-<hex>`:

```bash
curl -sf -o /dev/null http://127.0.0.1:8000/v1/spotlight && echo "ready (204)"

curl -s http://127.0.0.1:8000/v1/spotlight \
  -H 'Content-Type: application/json' \
  -d '{
    "state": {"task": "Fix retry failure", "commands": ["zig build test"]},
    "source": "tests/test_retry.py",
    "items": ["def add(a, b): return a + b", "AssertionError: expected OPEN got HALF_OPEN"],
    "questions": {"q0": {"probe": "Why did the test fail?"}},
    "thinking": "high"
  }'
```

```json
{
  "answers": { "q0": { "scores": [0.154000, 0.927500] } },
  "usage": { "input_tokens": 34 }
}
```

Legacy responses return `{"object":"spotlight.score","model":...,"prompt_tokens":...,"context_tokens":...,"query_tokens":...,"scored_lines":...,"results":[{"line":1,"score":...,"text"?:...}],"head_scores"?:[...]}`.

Non-200 errors use `{"error":"<code>","message":"<msg>"}`: `400` (`invalid_request`, `invalid_compression`), `413` (`payload_too_large`), `415` (`unsupported_media_type`, `unsupported_encoding`), `501` (`spotlight_not_supported`), `503` (`engine_busy`), `500` (`internal_error`).

See [docs/architecture/spotlight.md](../architecture/spotlight.md) for kernel details and sidecar head training (`BlivionIaG/hi2/tools/spotlight/train_adapter.py`, `BlivionIaG/hi2/tools/spotlight/calibrate_heads.py`).

---

## 3. Decision (`/v1/decisions`)

Serves Liquid AI System One decision models ([`src/server/systemone_api.zig`](../../src/server/systemone_api.zig), [`src/model/d1/`](../../src/model/d1/)) on top of the shared `LFM3` backbone in a single shared-prefix forward pass (`output_tokens: 0`). `/v1/decisions`, `/decisions/v1/systemone`, `/v1/systemone`, and `/alpha/decisions` all route to the same handler.

### Models, Modalities & Hardware

| Model | Modalities | Hardware Backends | Notes |
|---|---|---|---|
| **`LiquidAI/d1-Omni-2B`** (`lfm3_omni` + `D1Model`) | Text, Image, Video (`VCN` zero-copy on Linux RDNA + host fallback), Audio (state media + spoken `instructions`) | **CPU** (`--backend cpu`: `AVX-512` / `AVX2` / ARM64 `NEON`), **Metal** (`hix2-kir-metal`), **RDNA1/2/3** (`gfx1011`, `gfx1030`, `gfx1100`) | Auto-loads sibling `calibration.json` |
| **`LiquidAI/d1-2B`** (`lfm3_vl` + `D1Model`) | Text, Image, Video (`VCN` zero-copy on Linux RDNA + host fallback) | **CPU** (`--backend cpu`: `AVX-512` / `AVX2` / ARM64 `NEON`), **Metal** (`hix2-kir-metal`), **RDNA1/2/3** (`gfx1011`, `gfx1030`, `gfx1100`) | Auto-loads sibling `calibration.json` |

```bash
# Serve on AMD RDNA (default --backend kfd) or Apple Silicon Metal (default --backend metal)
hix2 serve LiquidAI/d1-Omni-2B --gpus 0 --host 127.0.0.1 --port 8000

# Serve on CPU (x86_64 AVX-512/AVX2 or ARM64 NEON, no GPU needed)
hix2 serve LiquidAI/d1-2B --backend cpu --cpu-threads 8 --host 127.0.0.1 --port 8000
```

### Request Schema

- `questions` *(required)*: non-empty object mapping `<name>` -> question spec:
  - `type` *(required)*: `noul` | `choice` | `score` | `text` | `number` | `date` | `box` | `boxes`.
  - `instructions` *(required)*: non-empty string, OR (on `d1-Omni-2B`) spoken audio object `{"type": "audio", ...}` (float PCM array `audio` + `sampling_rate`, base64/data-URI WAV, or local `path`).
  - Type-specific options:
    - `noul`: optional `criteria: {"true"?: "...", "false"?: "..."}`.
    - `choice`: required `criteria: {"<key>": "<desc>" | null, ...}`; optional `multiple: true | false` (default `false`).
    - `score`: required `criteria: ["<level 0>", ...]` (`2..10` strings).
    - `number`: omit `range` for JSON/text pointer `Read`; pass `range: [low, high]` (`low < high`) for 128-point (or `step`-sized) `Estimate`. Optional `step > 0` (must evenly divide `high - low`, requires `range`) and `unit` string.
    - `boxes`: optional `max` (`1..mostBlocks`).
- Optional top-level fields:
  - `state`: arbitrary JSON value (object, array, string, etc.).
  - `media` (or alias `images`): array of images, video frames/containers, or audio clips — accepts `data:` URIs, local file paths, or typed objects (`image`/`image_url`, `video`/`video_url` with `frames`/`fps`, `audio`/`input_audio`/`audio_url`). Baseline JPEG/MJPEG uses zero-copy VCN decode on Linux RDNA.
  - `score_readout`: `"median"` (default) | `"mean"` | `"argmax"`.
  - `abstain_below`: float in `(0.0, 1.0]`.
  - `set_size`: integer `>= 1`.
  - `state_style`: `"json_only"` (default) | `"json"` | `"sections"`.
  - `system`: `"none"` (default) | `"d1"`.
  - `option_style`: `"desc"` (default) | `"name_desc"`.

### Response Schema

All responses return `{"answers": { "<name>": <answer>, ... }, "usage": {"input_tokens": N, "output_tokens": 0}}`:

| Question Type | Answer Fields |
|---|---|
| `noul` | `{"type":"noul","noul":<p>}` |
| `choice` (`multiple: false`) | `{"type":"choice","choice":"<k>","confidence":<f>,"probabilities":{"<k>":<p>,...}}` |
| `choice` (`multiple: true`) | `{"type":"choice","choices":["<k>",...],"probabilities":{"<k>":<p>,...}}` |
| `score` | `{"type":"score","score":<f>,"confidence":<f>,"probabilities":{"0":<p>,...},"legend":{"0":"...",...}}` |
| `number` with `range` (`Estimate`) | `{"type":"number","number":<f>,"interval":[<p10>,<p90>],"unit":<str\|null>}` |
| `text` / `number` (no `range`) / `date` (`Read`) | `{"type":"<t>","<t>":<val\|null>,"span":[start,end]\|null,"found":<f>,"text"?:<str\|null>,"path"?:<str>,"unit"?:<str\|null>}` |
| `box` | `{"type":"box","box":{"top":<f>,"bottom":<f>,"left":<f>,"right":<f>}\|null,"found":<f>,"confidence":<f>}` |
| `boxes` | `{"type":"boxes","boxes":[{"box":{...},"found":<f>,"confidence":<f>},...],"count":<n>,"at_least":<bool>,"presence":[<p>,...]}` |

> **Pointer spans:** JSON/text span extraction is returned via `"span": [start, end]` (and `"path"` for JSON state) on `text`, `number` (without `range`), and `date` questions — there is no separate `"spans"` question type.

```bash
curl -sf -o /dev/null http://127.0.0.1:8000/v1/decisions && echo "d1 ready (204)"

curl -s http://127.0.0.1:8000/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "state": {"vendor": "Acme", "total": "$42.50"},
    "questions": {
      "under_100": {"type": "noul", "instructions": "Is total under $100?"},
      "category": {"type": "choice", "instructions": "Pick category", "criteria": {"hw": "Hardware", "sw": "Software"}},
      "vendor_name": {"type": "text", "instructions": "Extract vendor name"}
    }
  }'
```

```json
{
  "answers": {
    "under_100": { "type": "noul", "noul": 0.94 },
    "category": { "type": "choice", "choice": "hw", "confidence": 0.88, "probabilities": { "hw": 0.88, "sw": 0.12 } },
    "vendor_name": { "type": "text", "text": "Acme", "span": [13, 17], "found": 0.99, "path": "vendor" }
  },
  "usage": { "input_tokens": 58, "output_tokens": 0 }
}
```
