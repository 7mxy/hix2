/**
 * Zero-dependency OpenCode v2.4.4 plugin for scoring context items against a
 * local `hix2` `/v1/spotlight` sidecar.
 *
 * Install: copy to ~/.config/opencode/plugins/hix2-spotlight.ts
 * Sidecar: hix2 serve darioooooo0o/ctxprune-small --host 127.0.0.1 --port 8001 --cpu-threads 8
 *
 * Uses the exact hix2 stencil JSON schema (`items`, `questions`, `answers.<id>.scores`)
 * with timeout and fail-open fallback so sessions keep working if the sidecar is offline.
 */

import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const PLUGIN_ID = "hix2-spotlight";
const DEFAULT_SPOTLIGHT_URL = "http://127.0.0.1:8001/v1/spotlight";
const DEFAULT_SPOTLIGHT_MODEL = "ctxprune-small";
const DEFAULT_TIMEOUT_MS = 3000;
const MAX_ITEMS = 32_768;
const CONFIG_FILENAME = "hix2-spotlight.config.json";

function loadSiblingConfig(): SpotlightPluginOptions {
  try {
    const cfgPath = join(dirname(fileURLToPath(import.meta.url)), CONFIG_FILENAME);
    const parsed = JSON.parse(readFileSync(cfgPath, "utf8")) as Record<string, unknown>;
    return {
      url: typeof parsed.url === "string" && parsed.url.trim() ? parsed.url : undefined,
      model: typeof parsed.model === "string" && parsed.model.trim() ? parsed.model : undefined,
      timeoutMs: typeof parsed.timeoutMs === "number" ? parsed.timeoutMs : undefined,
      topK: typeof parsed.topK === "number" ? parsed.topK : undefined,
    };
  } catch {
    return {};
  }
}

export interface SpotlightPluginOptions {
  url?: string;
  model?: string;
  timeoutMs?: number;
  topK?: number;
}

export interface SpotlightScoreRequest {
  probe: string;
  items: string[];
  source?: string;
  state?: {
    task?: string;
    commands?: string[];
    said?: string;
    intent?: string;
  };
  thinking?: "low" | "medium" | "high";
}

export interface SpotlightRankedItem {
  index: number;
  score: number;
  item: string;
}

export interface SpotlightScoreResult {
  scores: number[];
  top: SpotlightRankedItem[];
  inputTokens: number;
}

export function normalizeSpotlightUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, "");
  if (trimmed.endsWith("/v1/spotlight")) return trimmed;
  if (trimmed.endsWith("/v1")) return `${trimmed}/spotlight`;
  return `${trimmed}/v1/spotlight`;
}

function combinedSignal(timeoutMs: number, callerSignal?: AbortSignal): AbortSignal {
  const timeout = AbortSignal.timeout(timeoutMs);
  if (!callerSignal) return timeout;
  if (typeof AbortSignal.any === "function") {
    return AbortSignal.any([callerSignal, timeout]);
  }
  const ctrl = new AbortController();
  const abort = () => ctrl.abort();
  callerSignal.addEventListener("abort", abort, { once: true });
  timeout.addEventListener("abort", abort, { once: true });
  return ctrl.signal;
}

/**
 * Calls `POST /v1/spotlight` using the hix2 stencil wire format.
 * Returns `null` on timeout, non-2xx, or unreachable sidecar (fail-open).
 */
export async function scoreWithSpotlight(
  req: SpotlightScoreRequest,
  opts: SpotlightPluginOptions = {},
  callerSignal?: AbortSignal,
): Promise<SpotlightScoreResult | null> {
  if (req.items.length === 0 || req.items.length > MAX_ITEMS) return null;
  const probe = req.probe.trim();
  if (!probe) return null;

  const url = normalizeSpotlightUrl(opts.url ?? DEFAULT_SPOTLIGHT_URL);
  const model = opts.model ?? DEFAULT_SPOTLIGHT_MODEL;
  const timeoutMs = opts.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const topK = Math.max(1, Math.min(opts.topK ?? 8, req.items.length));

  const body: Record<string, unknown> = {
    model,
    items: req.items,
    questions: { q0: { probe } },
    thinking: req.thinking ?? "low",
  };
  if (req.source) body.source = req.source;
  if (req.state) body.state = req.state;

  try {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(body),
      signal: combinedSignal(timeoutMs, callerSignal),
    });
    if (!resp.ok) return null;
    const data = (await resp.json()) as {
      answers?: { q0?: { scores?: unknown } };
      usage?: { input_tokens?: unknown };
    };
    const rawScores = data?.answers?.q0?.scores;
    if (!Array.isArray(rawScores) || rawScores.length !== req.items.length) return null;
    const scores = rawScores.map((v) => (typeof v === "number" && Number.isFinite(v) ? v : 0));
    const inputTokens =
      typeof data?.usage?.input_tokens === "number" && Number.isFinite(data.usage.input_tokens)
        ? data.usage.input_tokens
        : 0;
    const top = scores
      .map((score, index) => ({ index, score, item: req.items[index] }))
      .sort((a, b) => b.score - a.score)
      .slice(0, topK);
    return { scores, top, inputTokens };
  } catch {
    return null;
  }
}

export async function probeSpotlight(
  opts: SpotlightPluginOptions = {},
  callerSignal?: AbortSignal,
): Promise<boolean> {
  const url = normalizeSpotlightUrl(opts.url ?? DEFAULT_SPOTLIGHT_URL);
  const timeoutMs = opts.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  try {
    const resp = await fetch(url, {
      method: "GET",
      signal: combinedSignal(timeoutMs, callerSignal),
    });
    return resp.status === 204 || resp.ok;
  } catch {
    return false;
  }
}

function extractMessageText(msg: unknown): string {
  if (!msg || typeof msg !== "object") return "";
  const m = msg as { role?: unknown; content?: unknown; parts?: unknown };
  const role = typeof m.role === "string" ? m.role : "";
  let text = "";
  if (typeof m.content === "string") {
    text = m.content;
  } else if (Array.isArray(m.content)) {
    text = m.content
      .map((part) => {
        if (typeof part === "string") return part;
        if (part && typeof part === "object" && typeof (part as { text?: unknown }).text === "string") {
          return (part as { text: string }).text;
        }
        return "";
      })
      .filter((s) => s.length > 0)
      .join(" ");
  } else if (Array.isArray(m.parts)) {
    text = m.parts
      .map((part) => {
        if (part && typeof part === "object" && typeof (part as { text?: unknown }).text === "string") {
          return (part as { text: string }).text;
        }
        return "";
      })
      .filter((s) => s.length > 0)
      .join(" ");
  }
  const normalized = text.replace(/\s+/g, " ").trim();
  if (!normalized) return "";
  const labeled = role ? `${role}: ${normalized}` : normalized;
  return labeled.length > 512 ? labeled.slice(0, 512) : labeled;
}

const DEFAULT_COMPACTION_PROBE =
  "Keep architecture decisions, edits, errors, and verification commands.";

export default {
  id: PLUGIN_ID,
  async setup(ctx: any) {
    const fileCfg = loadSiblingConfig();
    const rawOpts = ctx?.options && typeof ctx.options === "object" ? ctx.options : {};
    const cfg: SpotlightPluginOptions = {
      url:
        typeof rawOpts.url === "string" && rawOpts.url.trim()
          ? rawOpts.url
          : fileCfg.url ?? DEFAULT_SPOTLIGHT_URL,
      model:
        typeof rawOpts.model === "string" && rawOpts.model.trim()
          ? rawOpts.model
          : fileCfg.model ?? DEFAULT_SPOTLIGHT_MODEL,
      timeoutMs:
        typeof rawOpts.timeoutMs === "number"
          ? rawOpts.timeoutMs
          : fileCfg.timeoutMs ?? DEFAULT_TIMEOUT_MS,
      topK: typeof rawOpts.topK === "number" ? rawOpts.topK : fileCfg.topK ?? 8,
    };

    if (typeof ctx?.session?.hook !== "function") return;

    // OpenCode v2 plugin API: register compaction hook on `ctx.session.hook("compaction", ...)`.
    const registration = await ctx.session.hook("compaction", async (event: any) => {
      const messages: unknown[] = Array.isArray(event?.messages) ? event.messages : [];
      const items = messages.map(extractMessageText).filter((s) => s.length > 0);
      if (items.length === 0) return;

      const probe =
        typeof event?.probe === "string" && event.probe.trim().length > 0
          ? event.probe.trim()
          : DEFAULT_COMPACTION_PROBE;

      const scored = await scoreWithSpotlight(
        { probe, items, state: { intent: "compact session history" }, thinking: "low" },
        cfg,
        event?.signal,
      );
      if (!scored || !Array.isArray(event?.system)) return;

      const summary = scored.top.map((t) => `[#${t.index} ${t.score.toFixed(2)}] ${t.item}`).join("\n");
      if (summary.length > 0) {
        event.system.push({
          type: "text",
          text: `Spotlight top context items:\n${summary}`,
        });
      }
    });

    return async () => {
      await registration?.dispose?.();
    };
  },
};
