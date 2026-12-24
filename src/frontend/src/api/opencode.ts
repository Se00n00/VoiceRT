/**
 * Standalone OpenCode API client and local device config for the mobile
 * webview. Uses the native Tauri command on Android/desktop and falls back to
 * direct fetch in a browser preview; the API key and model live in this
 * device's localStorage (optionally seeded by a gitignored Vite env var).
 * Used by app.tsx and components/OpenCodePanel.tsx.
 */
import { invoke } from "@tauri-apps/api/core";

export type OpenCodeRole = "system" | "user" | "assistant";
export type OpenCodeMessage = { role: OpenCodeRole; content: string };

export type OpenCodeConfig = {
  apiKey: string;
  model: string;
  baseUrl: string;
};

export type OpenCodeReply = {
  ok: boolean;
  status: number;
  text: string;
  error: string;
};

const KEY_STORAGE = "voicert.opencode.key";
const MODEL_STORAGE = "voicert.opencode.model";
const BASE_STORAGE = "voicert.opencode.baseUrl";
const SUPPRESS_ENV_STORAGE = "voicert.opencode.noenv";

export const DEFAULT_OPENCODE_BASE_URL = "https://opencode.ai/inference/go/openai/v1";
export const DEFAULT_OPENCODE_MODEL = "subq-savant-1.5";
export const OPENCODE_MODELS = [
  "subq-savant-1.5",
  "deepseek-v4.1-flash",
  "glm-5.3",
  "glm-5.3-flash",
  "mimo-v2.6-flash",
  "gpt-5.6-luna",
  "kimi-k3",
  "minimax-m3",
] as const;

const LEGACY_BASE_URLS = new Set(["https://opencode.ai/inference/openai/v1"]);
const LEGACY_MODELS = new Set([
  "deepseek-v4.1-flash-free",
  "big-pickle",
  "mimo-v2.6-flash-free",
  "nemotron-3.5-lightning-free",
  "iceman-free",
  "hy4-flash-free",
  "subq-savant-1.4-free",
]);

/** Generate one session id per app run; OpenCode Go requires the header. */
function newSessionId(): string {
  try {
    if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
      return crypto.randomUUID();
    }
  } catch {
    /* fall through to timestamp id */
  }
  return `voicert-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

const OPENCODE_SESSION_ID = newSessionId();

const MAX_REPLY_ERROR_CHARS = 400;
const REQUEST_TIMEOUT_MS = 120000;

const ENV_KEY = String((import.meta.env.VITE_OPENCODE_API_KEY as string | undefined) ?? "").trim();
const ENV_MODEL = String((import.meta.env.VITE_OPENCODE_MODEL as string | undefined) ?? "").trim();
const ENV_BASE = String((import.meta.env.VITE_OPENCODE_BASE_URL as string | undefined) ?? "").trim();

/** Safe localStorage reads that never throw in restricted webviews. */
function readLocal(key: string): string {
  try {
    return localStorage.getItem(key) ?? "";
  } catch {
    return "";
  }
}

/** Safe localStorage writes/removals that never throw in restricted webviews. */
function writeLocal(key: string, value: string): void {
  try {
    if (value) localStorage.setItem(key, value);
    else localStorage.removeItem(key);
  } catch {
    /* storage unavailable — keep in-memory defaults */
  }
}

/** Device-local OpenCode key/model persistence. */
export class OpenCodeStore {
  /** Current effective config: saved values first, then build-time env, then defaults. */
  static config(): OpenCodeConfig {
    const suppressEnv = readLocal(SUPPRESS_ENV_STORAGE) === "1";
    const savedKey = readLocal(KEY_STORAGE).trim();
    const apiKey = savedKey || (suppressEnv ? "" : ENV_KEY);
    const model = readLocal(MODEL_STORAGE).trim();
    const effectiveModel =
      (model && !LEGACY_MODELS.has(model) ? model : "") || ENV_MODEL || DEFAULT_OPENCODE_MODEL;
    const savedBase = readLocal(BASE_STORAGE).trim().replace(/\/+$/, "");
    const baseUrl =
      (savedBase && !LEGACY_BASE_URLS.has(savedBase) ? savedBase : "") || ENV_BASE || DEFAULT_OPENCODE_BASE_URL;
    return { apiKey, model: effectiveModel, baseUrl };
  }

  /** Whether a key is available without asking the user to configure one. */
  static hasKey(): boolean {
    return OpenCodeStore.config().apiKey.trim().length > 0;
  }

  /** Save the build-time key once so it is stored on this device. */
  static seedBuiltin(): OpenCodeConfig {
    const savedKey = readLocal(KEY_STORAGE).trim();
    const suppressEnv = readLocal(SUPPRESS_ENV_STORAGE) === "1";
    if (ENV_KEY && !savedKey && !suppressEnv) writeLocal(KEY_STORAGE, ENV_KEY);
    return OpenCodeStore.config();
  }

  /** Masked preview of the active key for the Settings panel. */
  static maskedKey(): string {
    const key = OpenCodeStore.config().apiKey.trim();
    if (!key) return "";
    if (key.length <= 12) return "••••";
    return `${key.slice(0, 8)}…${key.slice(-4)}`;
  }

  /** Persist any provided fields; omitted/empty fields leave saved values untouched. */
  static save(partial: { apiKey?: string; model?: string; baseUrl?: string }): OpenCodeConfig {
    const apiKey = String(partial.apiKey ?? "").trim();
    const model = String(partial.model ?? "").trim();
    const baseUrl = String(partial.baseUrl ?? "").trim();
    if (apiKey) {
      writeLocal(KEY_STORAGE, apiKey);
      writeLocal(SUPPRESS_ENV_STORAGE, "");
    }
    if (model) writeLocal(MODEL_STORAGE, model);
    if (baseUrl) writeLocal(BASE_STORAGE, baseUrl);
    return OpenCodeStore.config();
  }

  /** Remove the saved device key and suppress any build-time fallback key. */
  static clearKey(): OpenCodeConfig {
    writeLocal(KEY_STORAGE, "");
    writeLocal(SUPPRESS_ENV_STORAGE, "1");
    return OpenCodeStore.config();
  }
}

/** Turn raw HTTP/API error bodies into concise user-facing text. */
function friendlyError(status: number, raw: string): string {
  let message = String(raw ?? "").trim();
  if (message.startsWith("{")) {
    try {
      const parsed = JSON.parse(message) as {
        error?: { message?: string } | string;
        message?: string;
      };
      const inner = typeof parsed.error === "string" ? parsed.error : parsed.error?.message;
      if (inner && inner.trim()) message = inner.trim();
      else if (parsed.message && parsed.message.trim()) message = parsed.message.trim();
    } catch {
      /* keep raw text */
    }
  }
  if (/FreeUsageLimit|Free usage limit/i.test(message)) {
    return "OpenCode free usage limit reached. Try again later, or switch to a paid / OpenCode Go model in Settings.";
  }
  if (status === 401) {
    return "OpenCode API key rejected — check it in Settings → OpenCode.";
  }
  if (status === 403) {
    const detail = message ? `: ${message}` : "";
    return `OpenCode refused the request (403)${detail}. Free models may require OpenCode Go or a paid model.`;
  }
  if (!message) {
    return status > 0 ? `OpenCode returned HTTP ${status}` : "OpenCode request failed";
  }
  return message.length > MAX_REPLY_ERROR_CHARS ? `${message.slice(0, MAX_REPLY_ERROR_CHARS)}…` : message;
}

/** Extract assistant text from an OpenAI-compatible chat completion payload. */
function extractReplyText(payload: unknown): string {
  const choices = (payload as { choices?: Array<{ message?: { content?: unknown } }> })?.choices;
  const content = choices?.[0]?.message?.content;
  if (typeof content === "string") return content.trim();
  if (Array.isArray(content)) {
    return content
      .map((part) => (typeof (part as { text?: unknown })?.text === "string" ? (part as { text: string }).text : ""))
      .join("")
      .trim();
  }
  return "";
}

/** OpenCode chat completions client used by standalone mobile chat. */
export class OpenCodeClient {
  /** Send one chat turn and return a structured result (never throws). */
  static async chat(messages: OpenCodeMessage[]): Promise<OpenCodeReply> {
    const config = OpenCodeStore.config();
    if (!config.apiKey) {
      return {
        ok: false,
        status: 0,
        text: "",
        error: "No OpenCode API key configured. Open Settings → OpenCode and add your key.",
      };
    }
    if (!messages.some((m) => m.role === "user" && m.content.trim())) {
      return { ok: false, status: 0, text: "", error: "Nothing to send." };
    }
    if (typeof window !== "undefined" && "__TAURI_INTERNALS__" in window) {
      try {
        const reply = await invoke<OpenCodeReply>("opencode_chat", {
          request: {
            apiKey: config.apiKey,
            model: config.model,
            baseUrl: config.baseUrl,
            sessionId: OPENCODE_SESSION_ID,
            messages,
            maxTokens: 2048,
          },
        });
        if (!reply || typeof reply.ok !== "boolean") {
          return { ok: false, status: 0, text: "", error: "OpenCode returned an invalid response." };
        }
        if (reply.ok) return { ...reply, error: "" };
        return { ...reply, error: friendlyError(reply.status, reply.error) };
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err ?? "OpenCode request failed");
        return { ok: false, status: 0, text: "", error: friendlyError(0, message) };
      }
    }
    const ctl = new AbortController();
    const timer = window.setTimeout(() => ctl.abort(), REQUEST_TIMEOUT_MS);
    try {
      const res = await fetch(`${config.baseUrl.replace(/\/+$/, "")}/chat/completions`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${config.apiKey}`,
          "x-opencode-session": OPENCODE_SESSION_ID,
        },
        body: JSON.stringify({
          model: config.model,
          messages,
          stream: false,
          max_tokens: 2048,
        }),
        signal: ctl.signal,
      });
      const raw = await res.text();
      if (!res.ok) {
        return {
          ok: false,
          status: res.status,
          text: "",
          error: friendlyError(res.status, raw || `OpenCode returned HTTP ${res.status}`),
        };
      }
      let parsed: unknown = null;
      try {
        parsed = JSON.parse(raw);
      } catch {
        return { ok: false, status: res.status, text: "", error: "OpenCode returned an unreadable reply." };
      }
      const text = extractReplyText(parsed);
      if (!text) {
        return { ok: false, status: res.status, text: "", error: "OpenCode returned an empty reply." };
      }
      return { ok: true, status: res.status, text, error: "" };
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return { ok: false, status: 0, text: "", error: "OpenCode request timed out." };
      }
      const message = err instanceof Error ? err.message : String(err ?? "");
      return {
        ok: false,
        status: 0,
        text: "",
        error: `Can't reach OpenCode — check the internet connection.${message ? ` (${message})` : ""}`,
      };
    } finally {
      window.clearTimeout(timer);
    }
  }
}
