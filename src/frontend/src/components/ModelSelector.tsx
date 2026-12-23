/**
 * Unified model selector for the bottom settings drawer: offline weight
 * packs (download/ready state) and cloud providers (auto-detected login
 * or BYOK) in one click-to-select list, with inline key entry.
 *
 * Contract: presentation over the bridge APIs; local component state only.
 */
import { For, Show, createSignal, onCleanup, onMount } from "solid-js";
import { openUrl } from "@tauri-apps/plugin-opener";
import {
  cancelLogin,
  deleteKey,
  downloadModel,
  getKeys,
  getLogin,
  getModel,
  getModels,
  startLogin,
  storeKey,
  switchModel,
  type DownloadPack,
  type KeyStatus,
  type LoginState,
  type ModelInfo,
} from "../api/client.js";

const OFFLINE_PACK: Record<string, string> = {
  qwen: "qwen3-0.6b",
  bonsai: "bonsai-ptq1_0",
};

function fmtSize(n: number): string {
  if (!n) return "";
  return n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.round(n / 1e6)} MB`;
}

function pct(m: DownloadPack): number {
  return Math.round((m.progress || 0) * 100);
}

export function ModelSelector(props: { current: string; onActivated: (name: string) => void }) {
  const [profiles, setProfiles] = createSignal<ModelInfo[]>([]);
  const [packs, setPacks] = createSignal<DownloadPack[]>([]);
  const [keys, setKeys] = createSignal<KeyStatus | null>(null);
  const [selected, setSelected] = createSignal("");
  const [keyInput, setKeyInput] = createSignal("");
  const [note, setNote] = createSignal("");
  const [working, setWorking] = createSignal("");
  const [login, setLogin] = createSignal<LoginState | null>(null);
  let timer: number | undefined;
  let loginTimer: number | undefined;

  function stopLoginWatch(): void {
    if (loginTimer !== undefined) {
      window.clearInterval(loginTimer);
      loginTimer = undefined;
    }
  }

  async function openExternal(url: string): Promise<void> {
    if (!url) return;
    try {
      if ("__TAURI_INTERNALS__" in window) await openUrl(url);
      else window.open(url, "_blank", "noopener,noreferrer");
    } catch {
      window.open(url, "_blank", "noopener,noreferrer");
    }
  }

  async function copyText(text: string): Promise<void> {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setNote("code copied");
    } catch {
      setNote("copy failed — select the code manually");
    }
  }

  async function load(): Promise<void> {
    try {
      const [m, p, k] = await Promise.all([getModel(), getModels(), getKeys()]);
      setProfiles(m.available);
      setPacks(p.models);
      setKeys(k);
    } catch {
      setNote("models unreachable (bridge down?)");
    }
  }

  async function refreshProfiles(): Promise<void> {
    try {
      const m = await getModel();
      setProfiles(m.available);
    } catch {
      /* keep the last snapshot */
    }
  }

  async function activate(name: string): Promise<void> {
    setWorking(name);
    setNote("");
    try {
      const r = await switchModel(name);
      if (r.kind === "ok") {
        props.onActivated(r.current ?? name);
        await refreshProfiles();
      } else {
        setNote(r.message ?? "switch failed");
      }
    } catch {
      setNote("switch failed (bridge down?)");
    } finally {
      setWorking("");
    }
  }

  async function start(id: string): Promise<void> {
    setWorking(id);
    setNote("");
    try {
      const r = await downloadModel(id);
      setNote(r.kind === "ok" ? "" : (r.message ?? "download failed"));
      await load();
    } catch {
      setNote("download failed (bridge down?)");
    } finally {
      setWorking("");
    }
  }

  function packFor(name: string): DownloadPack | undefined {
    const id = OFFLINE_PACK[name];
    return id ? packs().find((p) => p.id === id) : undefined;
  }

  function offlineRows(): ModelInfo[] {
    return profiles().filter((m) => m.offline);
  }

  function extraPacks(): DownloadPack[] {
    const mapped = new Set(Object.values(OFFLINE_PACK));
    return packs().filter((p) => !mapped.has(p.id) && p.category !== "big_llm");
  }

  function cloudRows(): ModelInfo[] {
    return profiles().filter((m) => !m.offline);
  }

  function ready(m: ModelInfo): boolean {
    const pack = packFor(m.name);
    return !!(m.installed || pack?.installed);
  }

  function available(m: ModelInfo): boolean {
    const pack = packFor(m.name);
    return !!(m.available && (pack ? pack.available : true));
  }

  async function pollLogin(backend: string): Promise<void> {
    if (selected() !== backend) {
      stopLoginWatch();
      return;
    }
    try {
      const r = await getLogin(backend);
      if (r.kind !== "ok") return;
      setLogin(r);
      if (r.state === "complete") {
        stopLoginWatch();
        await load();
        const info = profiles().find((p) => p.backend === backend);
        if (info && info.key_ready) await activate(info.name);
        else setNote("connected");
      } else if (r.state && r.state !== "pending") {
        stopLoginWatch();
        setNote(r.error || `login ${r.state}`);
      }
    } catch {
      /* keep polling while the bridge reconnects */
    }
  }

  function watchLogin(backend: string): void {
    stopLoginWatch();
    loginTimer = window.setInterval(() => void pollLogin(backend), 1500);
    void pollLogin(backend);
  }

  async function beginLogin(backend: string): Promise<void> {
    setWorking(`login:${backend}`);
    setNote("");
    try {
      const r = await startLogin(backend);
      if (r.kind !== "ok") {
        setNote(r.message ?? "login failed");
        return;
      }
      setLogin(r);
      const url = r.verification_uri ?? selectedInfo()?.login_url ?? "";
      if (url) void openExternal(url);
      watchLogin(backend);
    } catch {
      setNote("login failed (bridge down?)");
    } finally {
      setWorking("");
    }
  }

  async function cancelLoginFlow(backend: string): Promise<void> {
    setWorking(`login:${backend}`);
    try {
      await cancelLogin(backend);
      stopLoginWatch();
      setLogin(null);
    } catch {
      setNote("cancel failed (bridge down?)");
    } finally {
      setWorking("");
    }
  }

  function pick(m: ModelInfo): void {
    if (m.offline) {
      const pack = packFor(m.name);
      if (pack && !pack.installed) {
        void start(pack.id);
        return;
      }
      if (!available(m)) {
        setNote(`${m.label} is not available in this build`);
        return;
      }
      if (ready(m)) void activate(m.name);
      return;
    }
    if (selected() !== m.backend) {
      stopLoginWatch();
      setLogin(null);
    }
    setSelected(m.backend);
    setKeyInput("");
    if (!m.key_ready) {
      setNote(m.login_hint || `Add a ${m.label} key below or link the provider.`);
      return;
    }
    void activate(m.name);
  }

  async function saveKey(): Promise<void> {
    const backend = selected();
    if (!backend) return;
    const key = keyInput().trim();
    if (!key) {
      setNote("paste a key first");
      return;
    }
    setWorking(`key:${backend}`);
    setNote("");
    try {
      const r = await storeKey(backend, key);
      if (r.kind === "ok") {
        setKeyInput("");
        setNote("key stored in the OS keychain");
        await load();
      } else {
        setNote(r.message ?? "store failed");
      }
    } catch {
      setNote("store failed (bridge down?)");
    } finally {
      setWorking("");
    }
  }

  async function clearKey(): Promise<void> {
    const backend = selected();
    if (!backend) return;
    setWorking(`key:${backend}`);
    try {
      await deleteKey(backend);
      setKeyInput("");
      await load();
    } catch {
      setNote("clear failed (bridge down?)");
    } finally {
      setWorking("");
    }
  }

  const selectedInfo = () => cloudRows().find((m) => m.backend === selected());

  onMount(() => {
    void load();
    timer = window.setInterval(() => void load(), 3000);
  });
  onCleanup(() => {
    if (timer !== undefined) window.clearInterval(timer);
    stopLoginWatch();
  });

  return (
    <div class="space-y-3">
      <div class="space-y-1.5">
        <div class="flex items-baseline justify-between gap-2">
          <p class="text-[10px] uppercase tracking-widest text-white/35">Offline · this PC</p>
          <p class="text-[10px] text-emerald-300/70">Downloaded weights run locally</p>
        </div>
        <For each={offlineRows()}>
          {(m) => {
            const pack = () => packFor(m.name);
            const busy = () => working() === m.name || (pack() && working() === pack()!.id);
            return (
              <button
                type="button"
                onClick={() => pick(m)}
                class={`flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-left ring-1 transition ${
                  m.current ? "bg-emerald-400/10 ring-emerald-300/30" : "bg-white/[0.03] ring-white/10 hover:bg-white/[0.07]"
                }`}
              >
                <span class={`h-2 w-2 shrink-0 rounded-full ${ready(m) ? "bg-emerald-400" : "bg-white/20"}`} />
                <span class="min-w-0 flex-1">
                  <span class="flex items-center gap-2">
                    <span class="truncate text-[12px] text-white/90">{m.label}</span>
                    <span class="bp-chip shrink-0">Offline</span>
                  </span>
                  <span class="mt-0.5 block truncate text-[10px] text-white/45">
                    {ready(m) ? (m.current ? "Active" : "Downloaded") : (available(m) ? "Not downloaded" : "Unavailable in this build")}
                    {m.model ? ` · ${m.model}` : ""}
                  </span>
                </span>
                <Show when={busy()}>
                  <span class="shrink-0 font-mono text-[10px] text-white/55">
                    {pack()?.state === "downloading" && pack()!.bytes_total > 0 ? `${pct(pack()!)}%` : "…"}
                  </span>
                </Show>
              </button>
            );
          }}
        </For>
        <For each={extraPacks()}>
          {(p) => (
            <button
              type="button"
              onClick={() => (p.installed ? undefined : void start(p.id))}
              class="flex w-full items-center gap-2.5 rounded-xl bg-white/[0.03] px-3 py-2 text-left ring-1 ring-white/10 transition hover:bg-white/[0.07]"
            >
              <span class={`h-2 w-2 shrink-0 rounded-full ${p.installed ? "bg-emerald-400" : "bg-white/20"}`} />
              <span class="min-w-0 flex-1">
                <span class="flex items-center gap-2">
                  <span class="truncate text-[12px] text-white/90">{p.label}</span>
                  <span class="bp-chip shrink-0">Offline</span>
                </span>
                <span class="mt-0.5 block truncate text-[10px] text-white/45">
                  {p.state === "downloading"
                    ? `Downloading ${pct(p)}%`
                    : p.installed
                      ? "Downloaded · always on"
                      : `Not downloaded · ${fmtSize(p.size_bytes)}`}
                </span>
              </span>
            </button>
          )}
        </For>
      </div>

      <div class="space-y-1.5">
        <div class="flex items-baseline justify-between gap-2">
          <p class="text-[10px] uppercase tracking-widest text-white/35">Cloud · login or key</p>
          <p class="text-[10px] text-sky-300/70">OAuth, local login, or BYOK</p>
        </div>
        <For each={cloudRows()}>
          {(m) => (
            <button
              type="button"
              onClick={() => pick(m)}
              class={`flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-left ring-1 transition ${
                m.current ? "bg-sky-400/10 ring-sky-300/30" : "bg-white/[0.03] ring-white/10 hover:bg-white/[0.07]"
              } ${selected() === m.backend ? "ring-sky-300/50" : ""}`}
            >
              <span class={`h-2 w-2 shrink-0 rounded-full ${m.key_ready ? "bg-sky-400" : "bg-white/20"}`} />
              <span class="min-w-0 flex-1">
                <span class="flex items-center gap-2">
                  <span class="truncate text-[12px] text-white/90">{m.label}</span>
                  <span class="bp-chip shrink-0">Cloud</span>
                </span>
                <span class="mt-0.5 block truncate text-[10px] text-white/45">
                  {m.current
                    ? "Active"
                    : m.key_ready
                      ? `Ready${m.source ? ` · ${m.source}` : ""}`
                      : "Needs key or login"}
                </span>
              </span>
              <Show
                when={
                  working() === m.name ||
                  working() === `key:${m.backend}` ||
                  working() === `login:${m.backend}`
                }
              >
                <span class="shrink-0 text-[10px] text-white/55">…</span>
              </Show>
            </button>
          )}
        </For>
      </div>

      <Show when={selectedInfo()}>
        {(info) => (
          <div class="space-y-2 rounded-xl bg-white/[0.03] p-2.5 ring-1 ring-white/10">
            <div class="flex items-center justify-between gap-2">
              <span class="truncate text-[11px] text-white/80">{info().label} key</span>
              <Show when={keys()?.providers?.[info().backend]}>
                <button
                  type="button"
                  onClick={() => void clearKey()}
                  disabled={working() === `key:${info().backend}`}
                  class="text-[10px] text-white/45 hover:text-white/80"
                >
                  clear
                </button>
              </Show>
            </div>
            <Show when={info().oauth}>
              <div class="space-y-2 rounded-lg bg-white/[0.04] p-2 ring-1 ring-white/10">
                <Show
                  when={
                    login()?.provider === info().backend &&
                    login()?.state === "pending"
                  }
                  fallback={
                    <button
                      type="button"
                      onClick={() => void beginLogin(info().backend)}
                      disabled={working() === `login:${info().backend}`}
                      class="dpanel-btn w-full rounded-lg px-2.5 py-1.5 text-xs disabled:opacity-40"
                    >
                      Login with GitHub
                    </button>
                  }
                >
                  <p class="text-[10px] text-white/55">Enter this one-time code on GitHub:</p>
                  <div class="flex items-center gap-2">
                    <code class="min-w-0 flex-1 rounded bg-black/40 px-2 py-1 text-center font-mono text-sm tracking-widest text-white/95">
                      {login()?.user_code}
                    </code>
                    <button
                      type="button"
                      onClick={() => void copyText(login()?.user_code ?? "")}
                      class="rounded-lg bg-white/10 px-2 py-1 text-[10px] text-white/75 ring-1 ring-white/15 hover:bg-white/15"
                    >
                      Copy
                    </button>
                  </div>
                  <div class="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() =>
                        void openExternal(login()?.verification_uri ?? info().login_url ?? "")
                      }
                      class="dpanel-btn flex-1 rounded-lg px-2.5 py-1.5 text-xs"
                    >
                      Open GitHub
                    </button>
                    <button
                      type="button"
                      onClick={() => void cancelLoginFlow(info().backend)}
                      disabled={working() === `login:${info().backend}`}
                      class="rounded-lg bg-white/10 px-2.5 py-1.5 text-xs text-white/70 ring-1 ring-white/15 hover:bg-white/15 disabled:opacity-40"
                    >
                      Cancel
                    </button>
                  </div>
                  <p class="text-[10px] text-white/40">Waiting for authorization…</p>
                </Show>
              </div>
            </Show>
            <Show when={!info().oauth && info().login_url}>
              <button
                type="button"
                onClick={() => void openExternal(info().login_url ?? "")}
                class="dpanel-btn w-full rounded-lg px-2.5 py-1.5 text-xs"
              >
                Open {info().label} login page
              </button>
            </Show>
            <div class="flex items-center gap-2">
              <input
                type="password"
                autocomplete="off"
                spellcheck={false}
                placeholder={keys()?.providers?.[info().backend] ? "•••••• (stored)" : "paste API key…"}
                value={keyInput()}
                onInput={(e) => setKeyInput(e.currentTarget.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void saveKey();
                }}
                class="dpanel-input min-w-0 flex-1 rounded-lg px-2.5 py-1.5 font-mono text-[11px] outline-none ring-1 ring-white/15"
              />
              <button
                type="button"
                onClick={() => void saveKey()}
                disabled={working() === `key:${info().backend}`}
                class="dpanel-btn shrink-0 rounded-lg px-2.5 py-1.5 text-xs disabled:opacity-40"
              >
                Save
              </button>
            </div>
            <Show when={info().login_hint}>
              <p class="text-[10px] leading-relaxed text-amber-200/70">{info().login_hint}</p>
            </Show>
          </div>
        )}
      </Show>

      <Show when={note()}>
        <p class="text-[11px] text-amber-200/80">{note()}</p>
      </Show>
    </div>
  );
}
