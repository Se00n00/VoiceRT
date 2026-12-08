/**
 * Settings model manager: per-category local packs with download state
 * and activation of the LLM profile a downloaded pack backs. Talks to
 * GET /models plus POST /models/download|activate and polls while open.
 */
import { For, Show, createSignal, onCleanup, onMount } from "solid-js";
import { activateModel, downloadModel, getModels, type DownloadPack, type ModelsPayload } from "../api/client.js";

function fmtSize(n: number): string {
  if (!n) return "";
  return n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.round(n / 1e6)} MB`;
}

function pct(m: DownloadPack): number {
  return Math.round((m.progress || 0) * 100);
}

export function ModelsPanel(props: { onActivated?: (name: string) => void }) {
  const [payload, setPayload] = createSignal<ModelsPayload | null>(null);
  const [note, setNote] = createSignal("");
  const [starting, setStarting] = createSignal("");
  const [activating, setActivating] = createSignal("");
  let timer: number | undefined;

  async function refresh(): Promise<void> {
    try {
      setPayload(await getModels());
      setNote("");
    } catch {
      setNote("models unreachable (bridge down?)");
    }
  }

  async function start(id: string): Promise<void> {
    setStarting(id);
    try {
      const r = await downloadModel(id);
      setNote(r.kind === "ok" ? "" : (r.message ?? "download failed"));
      await refresh();
    } catch {
      setNote("download failed (bridge down?)");
    } finally {
      setStarting("");
    }
  }

  async function activate(id: string): Promise<void> {
    setActivating(id);
    try {
      const r = await activateModel(id);
      if (r.kind === "ok") {
        setNote("");
        if (r.current) props.onActivated?.(r.current);
      } else {
        setNote(r.message ?? "activation failed");
      }
      await refresh();
    } catch {
      setNote("activation failed (bridge down?)");
    } finally {
      setActivating("");
    }
  }

  onMount(() => {
    void refresh();
    timer = window.setInterval(() => void refresh(), 2000);
  });
  onCleanup(() => {
    if (timer !== undefined) window.clearInterval(timer);
  });

  function rows(category: string): DownloadPack[] {
    return (payload()?.models ?? []).filter((m) => m.category === category);
  }

  return (
    <div class="space-y-3">
      <Show when={payload()} fallback={<p class="text-[11px] text-white/45">Loading model catalog…</p>}>
        <For each={payload()?.categories ?? []}>
          {(cat) => (
            <div class="space-y-1.5">
              <p class="text-[10px] uppercase tracking-widest text-white/35">{cat.label}</p>
              <For each={rows(cat.id)}>
                {(m) => (
                  <div class="rounded-xl bg-white/[0.03] px-3 py-2 ring-1 ring-white/10">
                    <div class="flex items-center justify-between gap-3">
                      <div class="min-w-0">
                        <p class="truncate text-[12px] text-white/85">{m.label}</p>
                        <p class="truncate text-[10px] text-white/45" title={`${m.repo} — ${m.desc}`}>
                          {m.desc} · {fmtSize(m.size_bytes)}
                        </p>
                      </div>
                      <Show
                        when={!m.active}
                        fallback={<span class="shrink-0 text-[10px] text-emerald-300/80">Active</span>}
                      >
                        <Show
                          when={!m.installed}
                          fallback={
                            <Show
                              when={!!m.activate?.profile}
                              fallback={<span class="shrink-0 text-[10px] text-emerald-300/80">Installed</span>}
                            >
                              <Show
                                when={m.available}
                                fallback={<span class="shrink-0 text-[10px] text-white/35">Unavailable</span>}
                              >
                                <button
                                  type="button"
                                  title={`Use this pack as the ${m.activate.profile} leg`}
                                  disabled={activating() === m.id}
                                  onClick={() => void activate(m.id)}
                                  class="shrink-0 rounded-lg bg-white/[0.06] px-2.5 py-1 text-[11px] text-white/80 ring-1 ring-white/10 transition hover:bg-white/[0.12] hover:text-white disabled:opacity-50"
                                >
                                  {activating() === m.id ? "Activating…" : "Activate"}
                                </button>
                              </Show>
                            </Show>
                          }
                        >
                          <Show
                            when={m.state === "downloading" || starting() === m.id}
                            fallback={
                              <button
                                type="button"
                                title={`Download ${m.repo}`}
                                onClick={() => void start(m.id)}
                                class="shrink-0 rounded-lg bg-white/[0.06] px-2.5 py-1 text-[11px] text-white/80 ring-1 ring-white/10 transition hover:bg-white/[0.12] hover:text-white"
                              >
                                Download
                              </button>
                            }
                          >
                            <span class="shrink-0 font-mono text-[10px] text-white/60">
                              {m.bytes_total > 0 ? `${pct(m)}%` : "…"}
                            </span>
                          </Show>
                        </Show>
                      </Show>
                    </div>
                    <Show when={m.state === "downloading"}>
                      <div class="mt-1.5 h-1 overflow-hidden rounded-full bg-white/10">
                        <div
                          class="h-full rounded-full bg-white/70 transition-all"
                          style={{ width: `${pct(m)}%` }}
                        />
                      </div>
                    </Show>
                    <Show when={m.state === "error"}>
                      <p class="mt-1 truncate text-[10px] text-red-300/80" title={m.error}>{m.error}</p>
                    </Show>
                  </div>
                )}
              </For>
            </div>
          )}
        </For>
        <Show when={note()}>
          <p class="text-[11px] text-amber-200/80">{note()}</p>
        </Show>
      </Show>
    </div>
  );
}
