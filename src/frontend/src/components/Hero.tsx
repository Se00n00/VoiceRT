import { For, Show, createEffect, createMemo, createSignal, onCleanup, onMount } from "solid-js";
import { EqBars, fmtClock } from "./EqBars.js";
import { WarpOrb } from "./WarpOrb.js";
import { ChainOfThoughtThread, type CotRun } from "./chain-of-thought.js";
import { Markdown } from "./markdown.js";
import { AttachmentCards, CitationCards, formatBytes } from "./artifacts.js";
import type { AttachmentRef } from "../api/files.js";

export type Msg = {
  id: string;
  who: "you" | "agent" | "sys" | "err" | "cot";
  text: string;
  run?: CotRun;
  attachments?: AttachmentRef[];
};

export const COMMANDS: { name: string; hint: string }[] = [
  { name: "/new", hint: "start a fresh session" },
  { name: "/cwd", hint: "/cwd PATH — set the working directory" },
  { name: "/clear", hint: "clear the transcript" },
  { name: "/model", hint: "/model [name] — list or switch the model" },
  { name: "/brain", hint: "/brain [voice|harness] — switch brains" },
  { name: "/voice", hint: "/voice [sec] — record a voice turn" },
  { name: "/dictate", hint: "/dictate [sec] — voice dictation input" },
  { name: "/mic", hint: "/mic — record 5s" },
  { name: "/sample", hint: "/sample [name] — load a sample thread" },
  { name: "/help", hint: "show this list" },
];

/** Levenshtein distance for typo suggestions. */
export function editDistance(a: string, b: string): number {
  const prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    let last = prev[0] ?? 0;
    prev[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const tmp = prev[j] ?? 0;
      prev[j] = Math.min((prev[j] ?? 0) + 1, (prev[j - 1] ?? 0) + 1, last + (a[i - 1] === b[j - 1] ? 0 : 1));
      last = tmp;
    }
  }
  return prev[b.length] ?? 0;
}

export function suggestTypo(word: string): string | null {
  let best: string | null = null;
  let bestD = 3;
  for (const c of COMMANDS) {
    const d = editDistance(word, c.name);
    if (d < bestD) {
      bestD = d;
      best = c.name;
    }
  }
  return best;
}

/** Starters for the live headline: all read naturally before a base verb. */
const STARTERS = [
  "Let's", "Let us", "Time to", "Ready to", "I want to", "We should", "We must", "We could", "Help me",
  "Now let's", "Together let's", "It's time to", "Let me", "Now we", "Come on, let's", "We're going to",
  "Tonight let's", "Let's finally",
] as const;

/** Verbs and objects for the live headline: 50 + 50 words, combined in pairs. */
const VERBS = [
  "study", "conquer", "build", "explore", "decode", "simulate", "map", "master", "chase", "dissect",
  "measure", "discover", "question", "rethink", "visualize", "program", "unlock", "reverse", "teach", "imagine",
  "engineer", "derive", "sketch", "model", "probe", "compile", "orbit", "trace", "tame", "paint",
  "compose", "compute", "predict", "distill", "launch", "wire", "grow", "debug", "summarize", "navigate",
  "sculpt", "dream", "test", "explain", "quantify", "invent", "filter", "connect", "rebuild", "rewrite",
] as const;

const OBJECTS = [
  "blackhole", "mathematics", "solar system", "universe", "quantum realm", "human brain", "deep ocean", "internet", "distant galaxy", "periodic table",
  "climate", "ancient history", "music theory", "cryptography", "genome", "time itself", "chaos theory", "artificial mind", "space station", "philosophy",
  "swarm intelligence", "dark matter", "human language", "megacities", "biology", "chemistry", "physics", "robotics", "neuroscience", "economics",
  "geology", "weather", "fusion", "mars colony", "satellites", "ecosystems", "pandemics", "gravity", "antimatter", "genetic code",
  "relativity", "quantum computing", "solar wind", "exoplanets", "supernovae", "neural nets", "tides", "magnetism", "light itself", "wilderness",
] as const;

/** Cycles a word pool first-to-last, resting one period then staggering by `offsetMs`. */
function cycle(pool: readonly string[], offsetMs: number, periodMs: number): () => string {
  const [i, setI] = createSignal(0);
  onMount(() => {
    let interval = 0;
    const first = window.setTimeout(() => {
      setI((v) => (v + 1) % pool.length);
      interval = window.setInterval(() => setI((v) => (v + 1) % pool.length), periodMs);
    }, offsetMs + periodMs);
    onCleanup(() => {
      window.clearTimeout(first);
      window.clearInterval(interval);
    });
  });
  return () => pool[i()]!;
}

/** One rotating word: the old word slides out while the new one slides in,
    and the box width eases between both so the sentence never jumps. */
function SlideWord(props: { word: string }) {
  let box!: HTMLSpanElement;
  let inner!: HTMLSpanElement;
  let clearTimer = 0;
  const [cur, setCur] = createSignal(props.word);
  const [prev, setPrev] = createSignal<string | null>(null);
  const [width, setWidth] = createSignal<number | null>(null);

  createEffect(() => {
    const next = props.word;
    const old = cur();
    if (next === old) return;
    setPrev(old);
    setCur(next);
    window.clearTimeout(clearTimer);
    clearTimer = window.setTimeout(() => setPrev(null), 640);
  });
  onMount(() => {
    const ro = new ResizeObserver(() => setWidth(inner.getBoundingClientRect().width));
    ro.observe(inner);
    setWidth(inner.getBoundingClientRect().width);
    onCleanup(() => {
      window.clearTimeout(clearTimer);
      ro.disconnect();
    });
  });

  return (
    <span ref={box} class="word-swap" style={width() === null ? undefined : { width: `${width()}px` }}>
      <span ref={inner} class="word-swap-in">
        <Show keyed when={cur()}>
          {(w) => <span class="word-slide">{w}</span>}
        </Show>
      </span>
      <Show keyed when={prev()}>
        {(w) => <span class="word-swap-out word-slide-out">{w}</span>}
      </Show>
    </span>
  );
}

/** Headline whose slots rotate independently: only the slot that actually
    changed remounts its word, so only that word slides. */
function BeatHeading() {
  const starter = cycle(STARTERS, 0, 6000);
  const verb = cycle(VERBS, 3000, 6000);
  const thing = cycle(OBJECTS, 0, 6000);
  return (
    <h1 class="mt-3 text-[21px] font-bold leading-[1.35] tracking-tight text-white sm:mt-4 sm:text-[26px]">
      <SlideWord word={starter()} /> <SlideWord word={verb()} /> the <SlideWord word={thing()} />!
    </h1>
  );
}

export type AgentMode = "Agent" | "Assistant";
export type Perf = "High" | "Medium" | "Low";
export type BrainMode = "voice" | "harness";

export function Greeting(props: { subtitle?: string }) {
  return (
    <div class="greet text-center">
      {/* Logo from src-tauri/icons/blur-svgrepo-com.svg (SVG Repo), recolored via currentColor. */}
      <svg viewBox="0 0 24 24" class="mx-auto h-9 w-9 text-white" fill="currentColor" aria-hidden="true">
        <path
          fill-rule="evenodd"
          clip-rule="evenodd"
          d="M2 12C2 6.47715 6.47715 2 12 2C17.5228 2 22 6.47715 22 12C22 17.5228 17.5228 22 12 22C6.47715 22 2 17.5228 2 12ZM13 6C13 5.44772 13.4477 5 14 5H16C16.5523 5 17 5.44772 17 6C17 6.55228 16.5523 7 16 7H14C13.4477 7 13 6.55228 13 6ZM14 9C13.4477 9 13 9.44772 13 10C13 10.5523 13.4477 11 14 11H19C19.5523 11 20 10.5523 20 10C20 9.44772 19 9 19 9H14ZM13 14C13 13.4477 13.4477 13 14 13H19C19.5523 13 20 13.4477 20 14C20 14.5523 19.5523 15 19 15H14C13.4477 15 13 14.5523 13 14ZM14 17C13.4477 17 13 17.4477 13 18C13 18.5523 13.4477 19 14 19H16C16.5523 19 17 18.5523 17 18C17 17.4477 16.5523 17 16 17H14Z"
        />
      </svg>
      <BeatHeading />
      <p data-erase="" data-erase-pad="12" class="mt-1 text-[12px] text-white/45 sm:text-[13px]">
        {props.subtitle ?? "Speak or type — your own local agent is listening"}
      </p>
    </div>
  );
}

function I(props: { d: string; cls?: string }) {
  return (
    <svg viewBox="0 0 20 20" class={props.cls ?? "h-4 w-4"} fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
      <path d={props.d} />
    </svg>
  );
}

const P_PLUS = "M10 4v12M4 10h12";
const P_PLUG = "M7.5 3v4M12.5 3v4M5.5 7h9v3.2a4.5 4.5 0 0 1-9 0V7zM10 14.7V18";
const P_PAPERCLIP = "M16 11l-6.2 6.2a3.7 3.7 0 0 1-5.2-5.2L11 5.6a2.5 2.5 0 0 1 3.5 3.5L8.4 15.2a1.2 1.2 0 0 1-1.7-1.7L12 8.2";
const P_LINK = "M8 12l4-4M9.5 5.5l1.8-1.8a3 3 0 0 1 4.2 4.2L13.7 9.7M10.5 14.5l-1.8 1.8a3 3 0 0 1-4.2-4.2l1.8-1.8";
const P_CLIPBOARD = "M7 4h6v3H7zM6 5H5v13h10V5h-1M6 5a1 1 0 0 1 1-1h0";
const P_TEMPLATE = "M4 4h12v12H4zM4 9h12M9 9v7";
const P_CODE = "M7 7L3.5 10 7 13M13 7l3.5 3L13 13";
const P_GLOBE = "M10 3.5a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13zM3.5 10h13M10 3.5c-4 4-4 9 0 13M10 3.5c4 4 4 9 0 13";
const P_HISTORY = "M4 5v4h4M4.5 9a6 6 0 1 1-1 4M10 8v4l2.5 2.5";
const P_BULB = "M10 3a5 5 0 0 1 3 9c-.8.7-1 1.5-1 2.5H8c0-1-.2-1.8-1-2.5a5 5 0 0 1 3-9zM9 17.5h2";
const P_WAND = "M10 2.5v4M10 13.5v4M2.5 10h4M13.5 10h4M5 5l2.5 2.5M12.5 12.5L15 15M15 5l-2.5 2.5M7.5 12.5L5 15";
const P_SEND = "M10 17V3M4 9l6-6 6 6";
const P_LAPTOP = "M4 5h12v8H4zM2.5 16.5h15";
const P_USER = "M10 3.5a3 3 0 1 0 0 6 3 3 0 0 0 0-6zM4 16.5a6 6 0 0 1 12 0";
const P_ROBOT = "M5 8h10v7H5zM5 8l-1.5-2M15 8l1.5-2M8.5 11h.01M11.5 11h.01M8.5 14h3";
const P_BOLT = "M11 2.5L4.5 11H9l-1 6.5L14.5 9H10z";
const P_CHECK = "M4 10.5l4 4 8-9";
const P_X = "M4 4l8 8M12 4l-8 8";
const P_STOP = "M5 5h10v10H5z";
// Ai03 port icons (Tabler equivalents, inline stroke style like the rest).
const P_CLOUD = "M6.5 17a3.75 3.75 0 0 1-.55-7.46 5.25 5.25 0 0 1 10.2-1.35A3.6 3.6 0 0 1 15.5 17h-9z";
const P_CHEV = "M5 7.5l5 5 5-5";
const P_CIRCLE = "M10 16.5a6.5 6.5 0 1 0 0-13 6.5 6.5 0 0 0 0 13z";
const P_ARC = "M10 3.5a6.5 6.5 0 1 0 6.5 6.5";
// Ai02 port icons (Tabler equivalents, inline stroke style like the rest).
const P_ALERT = "M10 3.5L2.8 16.5h14.4L10 3.5zM10 8v4.2M10 14.8h.01";

function MicIcon() {
  return (
    <svg viewBox="0 0 20 20" class="h-4 w-4" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round">
      <rect x="7" y="2.5" width="6" height="9" rx="3" />
      <path d="M4.5 9.5a5.5 5.5 0 0 0 11 0M10 15v2.5" />
    </svg>
  );
}

function ActivityIcon() {
  return (
    <svg viewBox="0 0 20 20" class="h-3.5 w-3.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
      <path d="M2.5 10h4l2.5-6 4 12 2.5-6h2" />
    </svg>
  );
}

type MenuId = "plus" | "model" | null;

// Ai02 input ported to Solid: tall card (textarea + dictation mic / voice
// orb / square send row) with the + attachment menu. The blue orb enters
// full voice mode (voice-glow overlay); the ghost mic is inline dictation.
// The props signature is unchanged so app.tsx needs no edits.
export function AskCard(props: {
  value: string;
  onInput: (v: string) => void;
  onSubmit: () => void;
  onStop: () => void;
  busy: boolean;
  autoComplete: boolean;
  recording: boolean;
  recLevels: number[];
  recSecs: number;
  onMicToggle: () => void;
  onVoiceMode: () => void;
  onRecCancel: () => void;
  think: boolean;
  deepSearch: boolean;
  codeMode: boolean;
  showHistory: boolean;
  onToggleThink: () => void;
  onToggleDeep: () => void;
  onToggleCode: () => void;
  onToggleHistory: () => void;
  agentMode: AgentMode;
  onAgentMode: (m: AgentMode) => void;
  compact?: boolean;
  brainMode: BrainMode;
  onToggleBrain: () => void;
  perf: Perf;
  onPerf: (p: Perf) => void;
  models: { name: string; label: string }[];
  modelCurrent: string;
  modelLabel?: string;
  providerLabel?: string;
  onOpenModel?: () => void;
  onModelSelect: (name: string) => void;
  onAttach: (f: File) => void;
  onAttachUrl: (url: string) => void;
  attachments?: AttachmentRef[];
  onRemoveAttachment?: (id: string) => void;
  onInsertTemplate: (text: string) => void;
  onPasteClipboard: () => void;
  ctx: { tokens: number; ctx: number; pct: number } | null;
  sessionLabel: string;
  voiceEnabled?: boolean;
  standalone?: boolean;
  onOpenConnectors: () => void;
  connectorCount?: number;
}) {
  let fileRef!: HTMLInputElement;
  let taRef!: HTMLTextAreaElement;
  const [menu, setMenu] = createSignal<MenuId>(null);

  function autoresize(): void {
    if (!taRef) return;
    taRef.style.height = "auto";
    const cap = Math.floor(window.innerHeight * (props.compact ? 0.18 : 0.25));
    taRef.style.height = `${Math.min(taRef.scrollHeight, cap)}px`;
  }
  createEffect(() => {
    props.value;
    props.compact;
    autoresize();
  });

  function onKey(e: KeyboardEvent): void {
    if (e.key === "Escape") {
      if (menu()) {
        e.preventDefault();
        setMenu(null);
      }
      return;
    }
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      setMenu(null);
      props.onSubmit();
    }
  }

  const toggleMenu = (m: Exclude<MenuId, null>) => () => setMenu((v) => (v === m ? null : m));

  function dropItem(icon: string, label: string, onClick: () => void, dash?: boolean) {
    return (
      <button
        onClick={onClick}
        class="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-xs text-white/75 transition hover:bg-white/10 hover:text-white"
      >
        <span class="opacity-60">
          {dash ? (
            <svg viewBox="0 0 20 20" class="h-4 w-4" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-dasharray="2.5 2">
              <path d={icon} />
            </svg>
          ) : (
            <I d={icon} cls="h-4 w-4" />
          )}
        </span>
        {label}
      </button>
    );
  }

  function fmtTime(s: number): string {
    const mins = Math.floor(s / 60);
    const secs = Math.floor(s % 60);
    return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }

  const attachCount = () => props.attachments?.length ?? 0;
  const canSend = () => (props.value.trim().length > 0 || attachCount() > 0) && !props.busy;
  const hasText = () => props.value.trim().length > 0;

  function attachmentChips() {
    return (
      <Show when={attachCount() > 0}>
        <div class="attach-chips">
          <For each={props.attachments ?? []}>
            {(a) => (
              <span class="attach-chip" title={a.path || a.url || a.name}>
                <span class="attach-chip-kind">{a.kind}</span>
                <span class="attach-chip-name">{a.name}</span>
                <Show when={(a.size ?? 0) > 0}>
                  <span class="attach-chip-size">{formatBytes(a.size ?? 0)}</span>
                </Show>
                <Show when={props.onRemoveAttachment}>
                  <button
                    type="button"
                    class="attach-chip-remove"
                    onClick={(e) => {
                      e.stopPropagation();
                      props.onRemoveAttachment?.(a.id);
                    }}
                    title={`Remove ${a.name}`}
                    aria-label={`Remove ${a.name}`}
                  >
                    ×
                  </button>
                </Show>
              </span>
            )}
          </For>
        </div>
      </Show>
    );
  }

  const providerText = () => (props.providerLabel || "").trim();
  const modelText = () => (props.modelLabel || props.modelCurrent || "model").trim();

  function plusButton() {
    return (
      <button
        title="Add attachments"
        aria-label="Add attachments"
        onClick={(e) => {
          e.stopPropagation();
          toggleMenu("plus")();
        }}
        class="flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-white/10 text-white/55 transition hover:bg-white/10 hover:text-white"
      >
        <I d={P_PLUS} cls="h-4 w-4" />
      </button>
    );
  }

  function connectorsButton() {
    return (
      <button
        type="button"
        title="Connectors — pick the apps the agent can use"
        aria-label="Open connectors panel"
        onClick={(e) => {
          e.stopPropagation();
          props.onOpenConnectors();
        }}
        class="flex h-7 items-center gap-1.5 rounded-full border border-white/10 px-2.5 text-[11px] text-white/60 transition hover:bg-white/10 hover:text-white"
      >
        <I d={P_PLUG} cls="h-3.5 w-3.5" />
        <span class="max-sm:hidden">Connectors</span>
        <Show when={(props.connectorCount ?? 0) > 0}>
          <span class="rounded-full bg-sky-400/20 px-1.5 font-mono text-[10px] text-sky-200">
            {props.connectorCount}
          </span>
        </Show>
      </button>
    );
  }

  function modelPicker(compact: boolean) {
    return (
      <div class="flex h-8 min-w-0 shrink items-center rounded-full font-mono normal-case text-white/55">
        <div class="flex min-w-0 flex-col items-start justify-center leading-none sm:flex-row sm:items-center">
          <button
            type="button"
            title={`Provider ${providerText() || "default"} — open model panel`}
            aria-label={`Provider ${providerText() || "default"} — open model panel`}
            onClick={(e) => {
              e.stopPropagation();
              setMenu(null);
              props.onOpenModel?.();
            }}
            class="flex h-[15px] max-w-[110px] shrink-0 items-center rounded-full px-1.5 text-[8px] uppercase tracking-wide text-white/40 transition hover:bg-white/10 hover:text-white sm:h-8 sm:max-w-[140px] sm:px-2 sm:text-[11px] sm:normal-case sm:tracking-normal"
          >
            <span class="truncate">{providerText() || "provider"}</span>
          </button>
          <span class="hidden text-white/25 sm:inline">·</span>
          <button
            type="button"
            title={`Model ${modelText()} — select another`}
            aria-label={`Select model. Current: ${modelText()}`}
            aria-haspopup="listbox"
            aria-expanded={menu() === "model"}
            onClick={(e) => {
              e.stopPropagation();
              toggleMenu("model")();
            }}
            class="flex h-[16px] min-w-0 max-w-full items-center gap-0.5 rounded-full px-1.5 text-[10px] text-white/80 transition hover:bg-white/10 hover:text-white sm:h-8 sm:gap-1 sm:text-[11px]"
          >
            <span class="min-w-0 truncate">{modelText()}</span>
            <svg
              viewBox="0 0 20 20"
              class={`h-2.5 w-2.5 shrink-0 opacity-60 transition-transform sm:h-3.5 sm:w-3.5 ${menu() === "model" ? "rotate-180" : ""}`}
              fill="none"
              stroke="currentColor"
              stroke-width="1.7"
              stroke-linecap="round"
              stroke-linejoin="round"
              aria-hidden="true"
            >
              <path d={P_CHEV} />
            </svg>
          </button>
        </div>
      </div>
    );
  }

  function modelMenu() {
    return (
      <div
        class="model-menu thin-scroll absolute bottom-full right-0 z-40 mb-2 max-h-64 w-64 overflow-y-auto rounded-2xl p-1.5"
        role="listbox"
        aria-label="Available models"
      >
        <p class="model-menu-label">Available models</p>
        <Show
          when={props.models.length > 0}
          fallback={<p class="model-menu-empty">No models available</p>}
        >
          <For each={props.models}>
            {(m) => (
              <button
                type="button"
                role="option"
                aria-selected={m.name === props.modelCurrent}
                onClick={(e) => {
                  e.stopPropagation();
                  setMenu(null);
                  props.onModelSelect(m.name);
                }}
                class={`model-option${m.name === props.modelCurrent ? " is-active" : ""}`}
              >
                <span class="model-option-copy">
                  <span class="model-option-label">{m.label || m.name}</span>
                  <span class="model-option-name">{m.name}</span>
                </span>
                <Show when={m.name === props.modelCurrent}>
                  <span class="model-option-tag">active</span>
                </Show>
              </button>
            )}
          </For>
        </Show>
      </div>
    );
  }

  function actionButtons(compact: boolean) {
    return (
      <>
        <Show when={props.recording}>
          <span class="mr-1 font-mono text-[11px] text-white/50">{fmtTime(props.recSecs)}</span>
          <div class={`flex h-4 items-center justify-center gap-0.5 overflow-hidden ${compact ? "w-16" : "w-32 sm:w-48"}`}>
            <For each={props.recLevels}>
              {(l) => (
                <div
                  class="w-0.5 shrink-0 rounded-full bg-white/50 transition-all duration-150"
                  style={{ height: `${Math.round(Math.max(8, Math.min(1, l ?? 0)) * 100)}%` }}
                />
              )}
            </For>
          </div>
        </Show>
        <Show
          when={props.recording}
          fallback={
            <Show
              when={props.busy}
              fallback={
                <>
                  <Show when={props.voiceEnabled !== false}>
                    <button
                      title="Dictation (T)"
                      aria-label="Dictation"
                      onClick={(e) => {
                        e.stopPropagation();
                        props.onMicToggle();
                      }}
                      class={`flex shrink-0 items-center justify-center rounded-full text-white/55 transition hover:bg-white/10 hover:text-white ${
                        compact ? "h-8 w-8" : "h-7 w-7"
                      }`}
                    >
                      <MicIcon />
                    </button>
                  </Show>
                  <Show when={hasText() || attachCount() > 0 || props.voiceEnabled === false}>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        props.onSubmit();
                      }}
                      disabled={!canSend()}
                      title="Send"
                      aria-label="Send"
                      class={`sendbtn flex h-8 w-8 shrink-0 items-center justify-center bg-white text-black transition hover:bg-white/85 active:scale-[0.96] disabled:cursor-not-allowed disabled:opacity-40 ${
                        compact ? "rounded-full" : "rounded-[10px]"
                      }`}
                    >
                      <svg viewBox="0 0 20 20" class="h-4 w-4" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d={P_SEND} />
                      </svg>
                    </button>
                  </Show>
                  <Show when={!hasText() && props.voiceEnabled !== false && props.brainMode === "voice"}>
                    <button
                      title="Voice mode"
                      aria-label="Voice mode"
                      onClick={(e) => {
                        e.stopPropagation();
                        props.onVoiceMode();
                      }}
                      class="voice-blob relative flex h-8 w-8 shrink-0 items-center justify-center overflow-hidden rounded-full text-white transition active:scale-[0.96]"
                    >
                      <WarpOrb />
                      <span class="relative drop-shadow-[0_1px_2px_rgba(0,0,0,0.6)]">
                        <svg viewBox="0 0 20 20" class="h-5 w-5" fill="currentColor" aria-hidden="true">
                          <rect x="3.5" y="8" width="2.4" height="4" rx="1.2" />
                          <rect x="7.3" y="4.5" width="2.4" height="11" rx="1.2" />
                          <rect x="11.1" y="7" width="2.4" height="6" rx="1.2" />
                          <rect x="14.9" y="9.5" width="2.4" height="4" rx="1.2" />
                        </svg>
                      </span>
                    </button>
                  </Show>
                </>
              }
            >
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  props.onStop();
                }}
                title="Stop the running turn"
                aria-label="Stop the running turn"
                class={`flex h-8 shrink-0 items-center gap-2 bg-red-500/90 px-3 text-sm font-semibold text-white transition hover:bg-red-500 active:scale-[0.96] ${
                  compact ? "rounded-full" : "rounded-[10px]"
                }`}
              >
                <svg viewBox="0 0 20 20" class="h-3.5 w-3.5" fill="currentColor" aria-hidden="true">
                  <path d={P_STOP} />
                </svg>
                <span class={compact ? "max-sm:hidden" : ""}>Stop</span>
              </button>
            </Show>
          }
        >
          <Show when={props.voiceEnabled !== false}>
            <button
              title="Stop and dictate"
              aria-label="Stop and dictate"
              onClick={(e) => {
                e.stopPropagation();
                props.onMicToggle();
              }}
              class="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-red-500/90 text-white transition hover:bg-red-500"
            >
              <svg viewBox="0 0 20 20" class="h-3.5 w-3.5" fill="currentColor">
                <rect x="5" y="5" width="10" height="10" rx="2" />
              </svg>
            </button>
          </Show>
        </Show>
      </>
    );
  }

  return (
    <div class="w-full">
      <div class="relative">
        <div class={`rounded-[24px] bg-black/25 backdrop-blur-lg ${props.compact ? "p-1" : "p-1.5"}`}>
          <Show
            when={props.compact}
            fallback={
              <div
                onClick={() => taRef?.focus()}
                class="flex min-h-[120px] cursor-text flex-col rounded-2xl bg-black/70 shadow-[0_24px_60px_-12px_rgba(0,0,0,0.65)] ring-1 ring-white/10 backdrop-blur-xl"
              >
                {attachmentChips()}
                <input
                  ref={fileRef}
                  type="file"
                  multiple
                  class="hidden"
                  onChange={(e) => {
                    for (const f of Array.from(e.currentTarget.files ?? [])) props.onAttach(f);
                    e.currentTarget.value = "";
                  }}
                />
                <div class="relative max-h-[258px] flex-1 overflow-y-auto">
                  <textarea
                    ref={taRef}
                    value={props.value}
                    onInput={(e) => {
                      props.onInput(e.currentTarget.value);
                      autoresize();
                    }}
                    onKeyDown={onKey}
                    placeholder="Ask, build, research anything"
                    rows={1}
                    class="min-h-[48px] w-full resize-none whitespace-pre-wrap break-words border-0 bg-transparent p-3 text-[16px] text-white/90 shadow-none outline-none placeholder:text-white/30 focus-visible:ring-0"
                  />
                </div>
                <div class="flex min-h-[40px] items-center gap-2 p-2">
                  <div class="flex items-center gap-1">
                    {plusButton()}
                    {connectorsButton()}
                  </div>
                  <div class="ml-auto flex min-w-0 items-center gap-1.5">
                    {modelPicker(false)}
                    {actionButtons(false)}
                  </div>
                </div>
              </div>
            }
          >
            <div
              onClick={() => taRef?.focus()}
              class={`flex w-full cursor-text bg-black/70 shadow-[0_18px_44px_-16px_rgba(0,0,0,0.65)] ring-1 ring-white/10 backdrop-blur-xl ${
                attachCount() > 0 ? "flex-col rounded-2xl pb-1" : "min-h-[46px] items-center rounded-full"
              }`}
            >
              {attachmentChips()}
              <input
                ref={fileRef}
                type="file"
                multiple
                class="hidden"
                onChange={(e) => {
                  for (const f of Array.from(e.currentTarget.files ?? [])) props.onAttach(f);
                  e.currentTarget.value = "";
                }}
              />
              <div class="flex w-full min-w-0 flex-1 items-center gap-1.5 px-1.5 py-1">
                {plusButton()}
                <textarea
                  ref={taRef}
                  value={props.value}
                  onInput={(e) => {
                    props.onInput(e.currentTarget.value);
                    autoresize();
                  }}
                  onKeyDown={onKey}
                  placeholder="Ask, build, research anything"
                  rows={1}
                  class="max-h-[160px] min-h-[34px] min-w-[64px] flex-1 resize-none whitespace-pre-wrap break-words border-0 bg-transparent px-1.5 py-1.5 text-[15px] leading-[22px] text-white/90 shadow-none outline-none placeholder:text-white/30 focus-visible:ring-0"
                />
                <div class="flex min-w-0 shrink items-center gap-1">
                  {modelPicker(true)}
                  {actionButtons(true)}
                </div>
              </div>
            </div>
          </Show>
        </div>

        <Show when={menu() === "model"}>
          {modelMenu()}
        </Show>

        <Show when={menu() === "plus"}>
          <div class="absolute bottom-full left-0 z-40 mb-2 w-56 overflow-hidden rounded-2xl bg-[#22232a] p-1.5 shadow-2xl ring-1 ring-white/15">
            {dropItem(P_PAPERCLIP, "Attach Files", () => {
              setMenu(null);
              fileRef.click();
            })}
            <Show when={!props.standalone}>
              {dropItem(P_GLOBE, "Add Link", () => {
                setMenu(null);
                const raw = window.prompt("Paste a website URL");
                const url = (raw ?? "").trim();
                if (/^https?:\/\//i.test(url)) props.onAttachUrl(url);
              })}
              {dropItem(P_CODE, "Code Interpreter", () => {
                props.onToggleCode();
                setMenu(null);
              })}
              {dropItem(P_GLOBE, "Web Search", () => {
                props.onToggleDeep();
                setMenu(null);
              })}
            </Show>
            {dropItem(P_HISTORY, "Chat History", () => {
              props.onToggleHistory();
              setMenu(null);
            })}
          </div>
        </Show>
      </div>

      <Show when={menu() !== null}>
        <button aria-hidden tabIndex={-1} onClick={() => setMenu(null)} class="fixed inset-0 z-30 cursor-default bg-transparent" />
      </Show>
    </div>
  );
}

export function Transcript(props: {
  msgs: Msg[];
  cwd?: string;
  onEditPath?: (path: string) => void;
  liveCotId?: string | null;
  liveRun?: CotRun | null;
  liveCollapse?: number;
  liveSticky?: boolean;
  onCancel?: () => void;
}) {
  // When a real conversation exists, the panel flattens the dither behind
  // it exactly like the mouse hover does.
  const hasChat = () => props.msgs.some((m) => m.who === "you" || m.who === "agent" || m.who === "cot");
  return (
    <div class="transcript-root relative" classList={{ "has-live-tail": !!props.liveSticky }} data-erase={hasChat() ? "" : undefined}>
      <div
        aria-hidden="true"
        class="transcript-bg absolute -inset-4 rounded-[28px] bg-black/20 backdrop-blur-md"
        style={{
          "mask-image":
            "linear-gradient(to right, transparent, black 32px, black calc(100% - 32px), transparent), linear-gradient(to bottom, transparent, black 32px, black calc(100% - 32px), transparent)",
          "-webkit-mask-image":
            "linear-gradient(to right, transparent, black 32px, black calc(100% - 32px), transparent), linear-gradient(to bottom, transparent, black 32px, black calc(100% - 32px), transparent)",
          "mask-composite": "intersect",
          "-webkit-mask-composite": "source-in",
        }}
      />
      <div class="relative p-4 md:p-5">
      <div class="flex flex-col gap-4">
        <For each={props.msgs}>
          {(m) => (
            <Show
              when={m.who === "cot"}
              fallback={
                <Show
                  when={m.who === "you"}
                  fallback={
                    <div
                      id={`msg-${m.id}`}
                      class={`px-1 py-0.5 text-sm ${
                        m.who === "agent"
                          ? "bub-agent text-white/85"
                          : m.who === "err"
                            ? "text-red-200"
                            : "text-white/45"
                      }`}
                    >
                      <div class="mb-0.5 flex items-center justify-between text-[10px] uppercase tracking-widest opacity-60">
                        <span>{m.who === "agent" ? "Agent" : m.who === "err" ? "Error" : "System"}</span>
                      </div>
                      {m.who === "agent" ? (
                        <>
                          <Markdown text={m.text} />
                          <CitationCards text={m.text} cwd={props.cwd} onEditPath={props.onEditPath} />
                        </>
                      ) : (
                        <p class="chat-text whitespace-pre-wrap break-words">{m.text}</p>
                      )}
                    </div>
                  }
                >
                  <div id={`msg-${m.id}`} class="bub-you rounded-2xl bg-[#1b1c22]/70 px-4 py-3 text-sm text-white">
                    <div class="mb-0.5 text-[10px] uppercase tracking-widest opacity-60">
                      <span>You</span>
                    </div>
                    <Markdown text={m.text} />
                    <Show when={(m.attachments?.length ?? 0) > 0}>
                      <AttachmentCards
                        items={m.attachments ?? []}
                        cwd={props.cwd}
                        onEditPath={props.onEditPath}
                      />
                    </Show>
                  </div>
                </Show>
              }
            >
              <Show when={m.id === props.liveCotId ? props.liveRun : m.run}>
                {(run) => (
                  <div
                    id={`msg-${m.id}`}
                    classList={{ "cot-live-sticky": !!(m.id === props.liveCotId && props.liveSticky) }}
                    data-live-cot={m.id === props.liveCotId && props.liveSticky ? "true" : undefined}
                  >
                    <ChainOfThoughtThread
                      run={run()}
                      onStop={props.onCancel}
                      collapseSignal={m.id === props.liveCotId ? props.liveCollapse : undefined}
                    />
                  </div>
                )}
              </Show>
            </Show>
          )}
        </For>
        <Show when={props.liveSticky}>
          <div class="cot-live-tail" aria-hidden="true" />
        </Show>
      </div>
      </div>
    </div>
  );
}
