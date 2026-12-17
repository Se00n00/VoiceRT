/**
 * Settings update panel: shows the running version, checks the latest
 * GitHub release on demand, and opens the release page in the browser.
 */
import { openUrl } from "@tauri-apps/plugin-opener";
import { Show, createSignal, onMount } from "solid-js";
import { checkUpdate, type UpdateInfo } from "../api/client.js";

const RELEASES = "https://github.com/Se00n00/VoiceRT/releases";

export function UpdatePanel() {
  const [info, setInfo] = createSignal<UpdateInfo | null>(null);
  const [note, setNote] = createSignal("");
  const [busy, setBusy] = createSignal(false);

  async function check(refresh: boolean): Promise<void> {
    setBusy(true);
    try {
      const r = await checkUpdate(refresh);
      setInfo(r);
      setNote(r.kind === "ok" ? "" : (r.message ?? "update check failed"));
    } catch {
      setNote("update check failed (bridge down?)");
    } finally {
      setBusy(false);
    }
  }

  async function getUpdate(url: string): Promise<void> {
    try {
      if ("__TAURI_INTERNALS__" in window) await openUrl(url);
      else window.open(url, "_blank", "noopener,noreferrer");
    } catch {
      window.open(url, "_blank", "noopener,noreferrer");
    }
  }

  onMount(() => void check(false));

  return (
    <div class="space-y-2">
      <div class="flex items-center justify-between gap-2 rounded-xl bg-white/[0.03] px-3 py-2 ring-1 ring-white/10">
        <span class="font-mono text-xs text-white/85">v{info()?.current ?? "…"}</span>
        <button
          type="button"
          disabled={busy()}
          onClick={() => void check(true)}
          class="rounded-lg bg-white/10 px-3 py-1.5 text-[11px] text-white/85 ring-1 ring-white/15 transition hover:bg-white/15 disabled:opacity-50"
        >
          {busy() ? "Checking…" : "Check for updates"}
        </button>
      </div>
      <Show when={info()?.update_available}>
        <button
          type="button"
          onClick={() => void getUpdate(info()?.url ?? RELEASES)}
          class="w-full rounded-xl bg-emerald-500/15 px-3 py-2.5 text-[11px] text-emerald-200 ring-1 ring-emerald-400/30 transition hover:bg-emerald-500/25"
        >
          Get new app update · v{info()?.latest}
        </button>
        <Show when={info()?.notes}>
          <p class="max-h-24 overflow-y-auto whitespace-pre-wrap rounded-xl bg-white/[0.02] px-3 py-2 text-[11px] text-white/45 ring-1 ring-white/10">
            {info()?.notes}
          </p>
        </Show>
      </Show>
      <Show when={info()?.kind === "ok" && !info()?.update_available}>
        <p class="text-[11px] text-white/45">You're on the latest release.</p>
      </Show>
      <Show when={note()}>
        <p class="text-[11px] text-amber-300/80">{note()}</p>
      </Show>
    </div>
  );
}
