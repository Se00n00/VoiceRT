/**
 * Settings user profile: name and about text stored locally in
 * voicert.json and injected into the agent's system prompt. Talks to
 * GET/POST /profile and saves only on demand.
 */
import { createSignal, onMount } from "solid-js";
import { getProfile, saveProfile } from "../api/client.js";

export function ProfilePanel() {
  const [name, setName] = createSignal("");
  const [about, setAbout] = createSignal("");
  const [note, setNote] = createSignal("");
  const [busy, setBusy] = createSignal(false);

  async function load(): Promise<void> {
    try {
      const r = await getProfile();
      setName(r.profile.name);
      setAbout(r.profile.about);
      setNote("");
    } catch {
      setNote("profile unreachable (bridge down?)");
    }
  }

  async function save(): Promise<void> {
    setBusy(true);
    try {
      const r = await saveProfile({ name: name(), about: about() });
      if (r.kind === "ok") {
        if (r.profile) {
          setName(r.profile.name);
          setAbout(r.profile.about);
        }
        setNote("Saved. Applies from the next turn.");
      } else {
        setNote(r.message ?? "save failed");
      }
    } catch {
      setNote("save failed (bridge down?)");
    } finally {
      setBusy(false);
    }
  }

  onMount(() => void load());

  return (
    <div class="space-y-2">
      <input
        type="text"
        value={name()}
        maxlength="60"
        placeholder="Your name"
        aria-label="Your name"
        onInput={(e) => setName(e.currentTarget.value)}
        class="w-full rounded-xl bg-white/[0.03] px-3 py-2 text-xs text-white/85 placeholder:text-white/30 ring-1 ring-white/10 outline-none focus:ring-white/25"
      />
      <textarea
        value={about()}
        maxlength="500"
        rows="3"
        placeholder="About you: work, interests, how you like answers"
        aria-label="About you"
        onInput={(e) => setAbout(e.currentTarget.value)}
        class="w-full resize-none rounded-xl bg-white/[0.03] px-3 py-2 text-xs text-white/85 placeholder:text-white/30 ring-1 ring-white/10 outline-none focus:ring-white/25"
      />
      <div class="flex items-center justify-between gap-2">
        <p class="text-[11px] text-white/45">Stored only on this device.</p>
        <button
          type="button"
          disabled={busy()}
          onClick={() => void save()}
          class="rounded-lg bg-white/10 px-3 py-1.5 text-[11px] text-white/85 ring-1 ring-white/15 transition hover:bg-white/15 disabled:opacity-50"
        >
          {busy() ? "Saving…" : "Save"}
        </button>
      </div>
      <p class="min-h-4 text-[11px] text-white/55">{note()}</p>
    </div>
  );
}
