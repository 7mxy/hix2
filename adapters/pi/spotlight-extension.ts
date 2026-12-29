/**
 * Zero-dependency `pi` (`@earendil-works/pi-coding-agent` 0.84.2) extension
 * for scoring context items against a local `hix2` `/v1/spotlight` sidecar.
 *
 * Install: copy to ~/.pi/agent/extensions/hix2-spotlight.ts
 * Sidecar: hix2 serve darioooooo0o/ctxprune-small --host 127.0.0.1 --port 8001 --cpu-threads 8
 *
 * Fails open with a warning/no-op whenever the Spotlight sidecar is unreachable
 * or exceeds the timeout, so compaction and normal turns are never blocked.
 */

import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const DEFAULT_SPOTLIGHT_URL = "http://127.0.0.1:8001/v1/spotlight";
const DEFAULT_SPOTLIGHT_MODEL = "ctxprune-small";
const DEFAULT_TIMEOUT_MS = 3000;
const MAX_ITEMS = 32_768;
const CONFIG_FILENAME = "hix2-spotlight.config.json";

function loadSiblingConfig(): SpotlightOptions {
  try {
    const cfgPath = join(dirname(fileURLToPath(import.meta.url)), CONFIG_FILENAME);
    const parsed = JSON.parse(readFileSync(cfgPath, "utf8")) as Record<string, unknown>;
    return {
      url: typeof parsed.url === "string" && parsed.url.trim() ? parsed.url : undefined,
      model: typeof parsed.model === "string" && parsed.model.trim() ? parsed.model : undefined,
      timeoutMs: typeof parsed.timeoutMs === "number" ? parsed.timeoutMs : undefined,
    };
  } catch {
    return {};
  }
}

export interface SpotlightOptions {
  url?: string;
  model?: string;
  timeoutMs?: number;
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

export interface SpotlightScoreResult {
  scores: number[];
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
 * Calls `POST /v1/spotlight` using the hix2 stencil schema.
 * Returns `null` on timeout, non-2xx, or unreachable sidecar (fail-open).
 */
export async function scoreWithSpotlight(
  req: SpotlightScoreRequest,
  opts: SpotlightOptions = {},
  callerSignal?: AbortSignal,
): Promise<SpotlightScoreResult | null> {
  if (req.items.length === 0 || req.items.length > MAX_ITEMS) return null;
  const probe = req.probe.trim();
  if (!probe) return null;

  const url = normalizeSpotlightUrl(opts.url ?? DEFAULT_SPOTLIGHT_URL);
  const model = opts.model ?? DEFAULT_SPOTLIGHT_MODEL;
  const timeoutMs = opts.timeoutMs ?? DEFAULT_TIMEOUT_MS;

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
    return { scores, inputTokens };
  } catch {
    return null;
  }
}

export async function probeSpotlight(
  opts: SpotlightOptions = {},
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

function summarizeEntry(entry: unknown): string {
  if (!entry || typeof entry !== "object") return "";
  const raw = JSON.stringify(entry);
  return raw.length > 512 ? raw.slice(0, 512) : raw;
}

/**
 * `pi` ExtensionFactory entrypoint.
 * Ranks candidate branch entries via `/v1/spotlight` before compaction and fails open
 * (returning `undefined`) so built-in compaction proceeds untouched if Spotlight is down.
 */
export default function hix2SpotlightExtension(pi: any, options: SpotlightOptions = {}): void {
  const fileCfg = loadSiblingConfig();
  const cfg: SpotlightOptions = {
    url: options.url ?? fileCfg.url ?? DEFAULT_SPOTLIGHT_URL,
    model: options.model ?? fileCfg.model ?? DEFAULT_SPOTLIGHT_MODEL,
    timeoutMs: options.timeoutMs ?? fileCfg.timeoutMs ?? DEFAULT_TIMEOUT_MS,
  };

  pi.on("session_before_compact", async (event: any, ctx: any) => {
    const entries: unknown[] = Array.isArray(event?.branchEntries) ? event.branchEntries : [];
    const probe: string =
      typeof event?.customInstructions === "string" && event.customInstructions.trim().length > 0
        ? event.customInstructions.trim()
        : "Keep architecture decisions, edits, errors, and verification commands.";

    const items = entries.map(summarizeEntry).filter((s) => s.length > 0);
    if (items.length === 0) return;

    const scored = await scoreWithSpotlight(
      { probe, items, state: { intent: "compact session history" }, thinking: "low" },
      cfg,
      event?.signal,
    );
    if (!scored) return;

    const ranked = scored.scores
      .map((score, idx) => ({ idx, score }))
      .sort((a, b) => b.score - a.score)
      .slice(0, Math.min(8, scored.scores.length));

    const topPreview = ranked.map((r) => `#${r.idx}(${r.score.toFixed(2)})`).join(", ");
    ctx?.ui?.setStatus?.("hix2-spotlight", `spotlight top: ${topPreview}`);
    // Leave compaction execution to pi's built-in summarizer (fail-open advisory).
    return undefined;
  });
}
