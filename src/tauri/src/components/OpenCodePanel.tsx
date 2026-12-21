/**
 * Settings panel for the device-local OpenCode key and model used by
 * standalone mobile chat. Storage stays in localStorage on this device;
 * used by app.tsx inside Settings on mobile.
 */
import { Show, createSignal, onMount } from "solid-js";
import {
  DEFAULT_OPENCODE_BASE_URL,
  DEFAULT_OPENCODE_MODEL,
  OPENCODE_MODELS,
  OpenCodeStore,
  type OpenCodeConfig,
} from "../api/opencode.js";

export function OpenCodePanel(props: { onChange?: (config: OpenCodeConfig) => void }) {
  const [keyInput, setKeyInput] = createSignal("");
  const [model, setModel] = createSignal(DEFAULT_OPENCODE_MODEL);
  const [baseUrl, setBaseUrl] = createSignal(DEFAULT_OPENCODE_BASE_URL);
  const [stored, setStored] = createSignal(false);
  const [masked, setMasked] = createSignal("");
  const [note, setNote] = createSignal("");

  /** Load current local configuration into the form signals. */
  function load(): void {
    OpenCodeStore.seedBuiltin();
    const cfg = OpenCodeStore.config();
    setModel(cfg.model);
    setBaseUrl(cfg.baseUrl);
    setStored(!!cfg.apiKey.trim());
    setMasked(OpenCodeStore.maskedKey());
    props.onChange?.(cfg);
  }

  /** Save the optional new key plus the selected model and endpoint. */
  function save(): void {
    const nextModel = model().trim() || DEFAULT_OPENCODE_MODEL;
    const nextBase = baseUrl().trim() || DEFAULT_OPENCODE_BASE_URL;
    const nextKey = keyInput().trim();
    if (!nextKey && !stored()) {
      setNote("Paste an OpenCode API key first.");
      return;
    }
    const cfg = OpenCodeStore.save({
      apiKey: nextKey || undefined,
      model: nextModel,
      baseUrl: nextBase,
    });
    setKeyInput("");
    setModel(cfg.model);
    setBaseUrl(cfg.baseUrl);
    setStored(!!cfg.apiKey.trim());
    setMasked(OpenCodeStore.maskedKey());
    setNote("Saved on this device.");
    props.onChange?.(cfg);
  }

  /** Forget the saved key on this device (and ignore build-time fallback). */
  function clear(): void {
    const cfg = OpenCodeStore.clearKey();
    setKeyInput("");
    setStored(false);
    setMasked("");
    setNote("Key removed from this device.");
    props.onChange?.(cfg);
  }

  onMount(load);

  return (
    <div class="space-y-2.5">
      <div class="flex items-center justify-between rounded-xl bg-white/[0.03] px-3 py-2 ring-1 ring-white/10">
        <span class="text-[11px] text-white/55">Device key</span>
        <span class={`flex items-center gap-1.5 font-mono text-[11px] ${stored() ? "text-emerald-300/90" : "text-amber-200/85"}`}>
          <span class={`h-1.5 w-1.5 rounded-full ${stored() ? "bg-emerald-400" : "bg-amber-400"}`} />
          {stored() ? `configured · ${masked()}` : "needed"}
        </span>
      </div>

      <label class="block space-y-1">
        <span class="text-[10px] uppercase tracking-widest text-white/40">API key</span>
        <input
          type="password"
          autocomplete="off"
          spellcheck={false}
          value={keyInput()}
          onInput={(e) => setKeyInput(e.currentTarget.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") save();
          }}
          placeholder={stored() ? `Active ${masked()} — paste a new key to replace` : "oc_sk_…"}
          aria-label="OpenCode API key"
          class="w-full rounded-xl bg-white/[0.03] px-3 py-2.5 font-mono text-base text-white/85 placeholder:text-white/30 ring-1 ring-white/10 outline-none focus:ring-white/25 sm:text-xs"
        />
      </label>

      <label class="block space-y-1">
        <span class="text-[10px] uppercase tracking-widest text-white/40">Model</span>
        <input
          type="text"
          list="opencode-models"
          autocomplete="off"
          spellcheck={false}
          value={model()}
          onInput={(e) => setModel(e.currentTarget.value)}
          placeholder={DEFAULT_OPENCODE_MODEL}
          aria-label="OpenCode model"
          class="w-full rounded-xl bg-white/[0.03] px-3 py-2.5 font-mono text-base text-white/85 placeholder:text-white/30 ring-1 ring-white/10 outline-none focus:ring-white/25 sm:text-xs"
        />
        <datalist id="opencode-models">
          {OPENCODE_MODELS.map((name) => (
            <option value={name} />
          ))}
        </datalist>
      </label>

      <details class="rounded-xl bg-white/[0.02] px-3 py-2 ring-1 ring-white/10">
        <summary class="cursor-pointer list-none text-[11px] text-white/50">
          Advanced endpoint <span class="font-mono text-white/35">({baseUrl().replace(/^https?:\/\//, "")})</span>
        </summary>
        <input
          type="url"
          autocomplete="off"
          spellcheck={false}
          value={baseUrl()}
          onInput={(e) => setBaseUrl(e.currentTarget.value)}
          aria-label="OpenCode API base URL"
          class="mt-2 w-full rounded-lg bg-black/30 px-2.5 py-2 font-mono text-base text-white/80 ring-1 ring-white/10 outline-none focus:ring-white/25 sm:text-[11px]"
        />
      </details>

      <div class="flex items-center gap-2">
        <button
          type="button"
          onClick={save}
          class="flex-1 rounded-xl bg-sky-400/90 px-3 py-2.5 text-xs font-semibold text-slate-950 transition active:scale-[0.99]"
        >
          Save OpenCode settings
        </button>
        <Show when={stored()}>
          <button
            type="button"
            onClick={clear}
            class="rounded-xl bg-white/10 px-3 py-2.5 text-xs text-white/75 ring-1 ring-white/15 transition hover:bg-white/15 hover:text-white"
          >
            Clear key
          </button>
        </Show>
      </div>

      <p class="text-[11px] leading-relaxed text-white/40">
        Stored only on this device and sent directly to OpenCode Go. SubQ Savant 1.4 Free
        (`subq-savant-1.4-free`) is included; paid models need Go credits.
      </p>
      <Show when={note()}>
        <p class="text-[11px] text-emerald-200/80">{note()}</p>
      </Show>
    </div>
  );
}
