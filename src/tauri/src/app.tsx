import { openUrl } from "@tauri-apps/plugin-opener";
import { For, Show, createEffect, createMemo, createSignal, onCleanup, onMount } from "solid-js";
import { AskCard, Greeting, Transcript, suggestTypo, type AgentMode, type BrainMode, type Msg, type Perf } from "./components/Hero.js";
import { BottomDock, type DockNotice } from "./components/BottomDock.js";
import { SAMPLES, SAMPLE_CONVERSATION, SAMPLE_NAMES } from "./components/samples.js";
import { DitherBg } from "./components/DitherBg.js";
import { Icon } from "./components/Icon.js";
import { ReactVoiceMode } from "./components/ReactVoiceMode.js";
import { KbdCombo } from "./components/Kbd.js";
import { ConnectionPanel } from "./components/ConnectionPanel.js";
import { CustomProviderPick } from "./components/Keys.js";
import { OpenCodePanel } from "./components/OpenCodePanel.js";
import { Onboarding } from "./components/Onboarding.js";
import { ModelsPanel } from "./components/ModelsPanel.js";
import { ProfilePanel } from "./components/ProfilePanel.js";
import { ProjectBar, ProjectStore, type Project } from "./components/Projects.js";
import { ThemePanel, type ThemeName, type WallpaperName } from "./components/ThemePanel.js";
import { UpdatePanel } from "./components/UpdatePanel.js";
import { WarpOrb } from "./components/WarpOrb.js";
import { TurnSocket, fetchHistory, fetchTitle, getAPI, getBrain, getMetrics, getModel, getToken, isMobile, setAPI, stt, switchBrain, switchModel, type Legs, type Metrics, type TurnEvent } from "./api/client.js";
import { OpenCodeClient, OpenCodeStore, type OpenCodeConfig, type OpenCodeMessage } from "./api/opencode.js";
import type { CotStepData } from "./components/chain-of-thought.js";
import { createRecorder, recordSecs, type Recorder } from "./audio/webaudio.js";

const uid = () => Math.random().toString(16).slice(2, 10);
const newSessionId = () => `ses_${uid()}${uid().slice(0, 2)}`;
// Pinned offline sample session: the whole sample conversation, no backend.
const SAMPLE_SID = "sample";
const SAMPLE_NAME = "Sample conversation";
const FEEDBACK_URLS = {
  bug: "https://github.com/Se00n00/VoiceRT/issues/new?template=bug_report.yml",
  feature: "https://github.com/Se00n00/VoiceRT/issues/new?template=feature_request.yml",
} as const;

/** Saved appearance, defaulting fresh installs to the Arch Linux preset. */
function loadTheme(): ThemeName {
  try {
    const saved = localStorage.getItem("voicert.theme");
    if (saved === "light" || saved === "arch" || saved === "dark") return saved;
  } catch {
    /* storage unavailable */
  }
  return "arch";
}

/** Saved wallpaper, defaulting fresh installs to the animated Dither backdrop. */
function loadWallpaper(): WallpaperName {
  try {
    const saved = localStorage.getItem("voicert.wallpaper");
    if (saved === "none" || saved === "dither") return saved;
  } catch {
    /* storage unavailable */
  }
  return "dither";
}

/** Whether the first-run welcome tour was already finished or skipped. */
function loadOnboarded(): boolean {
  try {
    return localStorage.getItem("voicert.onboarded") === "1";
  } catch {
    return false;
  }
}

function fmtDur(s: number): string {
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${Math.floor(s % 60)}s`;
  return `${Math.floor(s)}s`;
}

type Recent = { id: string; name: string; ts: number };

function storedModel(): string {
  try {
    return localStorage.getItem("voicert.model") ?? "";
  } catch {
    return "";
  }
}

function saveModel(name: string): void {
  try {
    if (name) localStorage.setItem("voicert.model", name);
  } catch {
    /* ignore */
  }
}

type LocalHistory = { title: string; messages: { role: string; content: string }[] };

/** Load one standalone mobile conversation from localStorage. */
function loadLocalHistory(sid: string): LocalHistory | null {
  if (!sid || sid === SAMPLE_SID) return null;
  try {
    const raw = localStorage.getItem(`voicert.history.${sid}`);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<LocalHistory>;
    if (!parsed || !Array.isArray(parsed.messages)) return null;
    return {
      title: typeof parsed.title === "string" ? parsed.title : "",
      messages: parsed.messages.filter(
        (m) => typeof m?.role === "string" && typeof m?.content === "string",
      ),
    };
  } catch {
    return null;
  }
}

/** Persist one standalone mobile conversation to localStorage (skips sample). */
function saveLocalHistory(sid: string, title: string, msgs: Msg[]): void {
  if (!sid || sid === SAMPLE_SID) return;
  try {
    const messages = msgs
      .filter((m) => (m.who === "you" || m.who === "agent") && m.text.trim())
      .map((m) => ({ role: m.who === "you" ? "user" : "assistant", content: m.text }));
    if (messages.length === 0) {
      localStorage.removeItem(`voicert.history.${sid}`);
      return;
    }
    localStorage.setItem(`voicert.history.${sid}`, JSON.stringify({ title, messages }));
  } catch {
    /* storage full/blocked — keep the in-memory transcript */
  }
}

function loadRecents(): Recent[] {
  const seed: Recent = { id: SAMPLE_SID, name: SAMPLE_NAME, ts: Date.now() };
  try {
    const raw = JSON.parse(localStorage.getItem("voicert.recents") ?? "[]") as Recent[];
    const list = Array.isArray(raw) ? raw.filter((r) => typeof r?.id === "string").slice(0, 20) : [];
    return list.some((r) => r.id === SAMPLE_SID) ? list : [seed, ...list].slice(0, 20);
  } catch {
    return [seed];
  }
}

/** SVG sparkline for a 0..100 series (metrics history). */
function Spark(props: { data: number[]; stroke: string; label: string }) {
  const pts = () => {
    const d = props.data;
    if (d.length === 0) return "";
    return d
      .map((v, i) => {
        const x = d.length === 1 ? 0 : (i / (d.length - 1)) * 100;
        const y = 100 - Math.min(100, Math.max(0, v));
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  };
  return (
    <div>
      <div class="mb-1 flex items-center justify-between text-[11px]">
        <span class="lbl">{props.label}</span>
        <span class="val font-mono">{props.data.length > 0 ? Math.round(props.data[props.data.length - 1]!).toFixed(0) : "—"}</span>
      </div>
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" class="h-16 w-full">
        <polyline points={pts()} fill="none" stroke={props.stroke} stroke-width="2" vector-effect="non-scaling-stroke" stroke-linejoin="round" />
      </svg>
    </div>
  );
}

export function App() {
  const [bridgeUrl, setBridgeUrl] = createSignal(getAPI());
  const [mobile] = createSignal(isMobile());
  const [pairOpen, setPairOpen] = createSignal(false);
  const [bridgeOk, setBridgeOk] = createSignal(false);
  const [agentLoaded, setAgentLoaded] = createSignal(false);
  const [missing, setMissing] = createSignal<string[]>([]);
  const [warming, setWarming] = createSignal(false);
  const [warmError, setWarmError] = createSignal("");
  const [sessionId, setSessionId] = createSignal(newSessionId());
  const [sessionName, setSessionName] = createSignal("New session");
  const [cwd, setCwd] = createSignal("/");
  const [msgs, setMsgs] = createSignal<Msg[]>([]);
  // Composer text lives here so attachments and /dictate can insert into
  // the island's input from the outside.
  const [input, setInput] = createSignal("");
  const [busy, setBusy] = createSignal(false);
  const [phase, setPhase] = createSignal("idle");
  const [confirmAction, setConfirmAction] = createSignal<Record<string, unknown> | null>(null);
  const [modelCurrent, setModelCurrent] = createSignal("…");
  // Seed the build-time OpenCode key into device storage before reading config.
  const openCodeSeed = OpenCodeStore.seedBuiltin();
  const [localModel, setLocalModel] = createSignal(openCodeSeed.model);
  const [localHasKey, setLocalHasKey] = createSignal(openCodeSeed.apiKey.trim().length > 0);
  const [modelChoices, setModelChoices] = createSignal<{ name: string; label: string; desc: string; backend: string; model: string }[]>([]);
  const standalone = () => mobile() && !bridgeOk();
  const effectiveModel = createMemo(() => (standalone() ? localModel() : modelCurrent()));
  const [deepSearch, setDeepSearch] = createSignal(false);
  const [think, setThink] = createSignal(false);
  const [codeMode, setCodeMode] = createSignal(false);
  const [autoMode, setAutoMode] = createSignal(false);
  const [agentMode, setAgentMode] = createSignal<AgentMode>("Agent");
  const [brain, setBrain] = createSignal<BrainMode>("voice");
  const [perf, setPerf] = createSignal<Perf>("Medium");
  const [showHistory, setShowHistory] = createSignal(true);
  const [recState, setRecState] = createSignal<{ rec: Recorder; levels: number[] } | null>(null);
  const [recSecs, setRecSecs] = createSignal(0);
  // Full voice mode: voice-glow overlay, composer hidden, no dictation.
  const [voiceMode, setVoiceMode] = createSignal(false);
  // Duplex voice mode: the mic stream goes to the WebRTC island, which
  // owns the whole call (offer/answer, transcripts, playback). Exiting
  // unmounts the island (hangup) and releases the mic. Voice turns land
  // in the shared session via datachannel transcripts.
  const [voiceStream, setVoiceStream] = createSignal<MediaStream | null>(null);

  async function enterVoiceMode(): Promise<void> {
    if (voiceMode()) return;
    if (!bridgeOk()) {
      push("sys", "voice mode needs a paired PC — standalone chat is text-only");
      return;
    }
    if (brain() !== "voice") {
      push("sys", "voice mode is off while the harness brain is active (dictation still works)");
      return;
    }
    if (recState()) cancelDictate();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true },
      });
      setVoiceStream(stream);
      setVoiceMode(true);
    } catch (e) {
      push("err", `mic: ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  function stopVoiceMode(): void {
    if (!voiceMode()) return;
    setVoiceMode(false);
    const stream = voiceStream();
    setVoiceStream(null);
    try {
      stream?.getTracks().forEach((t) => t.stop());
    } catch {
      /* ignore */
    }
  }

  async function toggleBrain(): Promise<void> {
    if (standalone()) {
      push("sys", "brain switch needs a paired PC — standalone chat uses OpenCode");
      return;
    }
    const next: BrainMode = brain() === "voice" ? "harness" : "voice";
    try {
      const r = await switchBrain(next);
      if (r.kind !== "ok") {
        push("err", r.message ?? "brain switch failed");
        return;
      }
      setBrain(next);
      if (next === "harness") {
        // Harness brain has no duplex voice: drop the overlay, keep dictation.
        stopVoiceMode();
        push("sys", "brain -> harness (LLM harness only — voice mode off, dictation stays)");
      } else {
        push("sys", "brain -> voice (full voice agent)");
      }
      const m = (r as { model?: { kind?: string; current?: string; label?: string; message?: string } }).model;
      if (m) {
        if (m.kind === "ok") push("sys", `model -> ${m.current ?? m.label ?? "?"}`);
        else push("err", `model auto-switch failed: ${m.message ?? "?"}`);
      }
      await refresh();
    } catch {
      push("err", "brain switch failed (bridge down?)");
    }
  }

  function pushVoiceTranscript(who: "you" | "agent", text: string): void {
    const trimmed = text.trim().slice(0, 2000);
    if (!trimmed) return;
    push(who, trimmed);
    touchRecent(sessionId(), sessionName());
    if (activeProject()) addCurrentToProject(activeProject()!);
  }
  let recTimer = 0;
  const [metricsOpen, setMetricsOpen] = createSignal(false);
  const [metrics, setMetrics] = createSignal<Metrics | null>(null);
  const [ctxPct, setCtxPct] = createSignal<{ tokens: number; ctx: number; pct: number } | null>(null);
  const [legs, setLegs] = createSignal<Legs | null>(null);
  const [isTauri, setIsTauri] = createSignal(false);
  const [convOpen, setConvOpen] = createSignal(false);
  const [shortcutsOpen, setShortcutsOpen] = createSignal(false);
  const [settingsOpen, setSettingsOpen] = createSignal(false);
  const [recents, setRecents] = createSignal<Recent[]>(loadRecents());
  const [projects, setProjects] = createSignal<Project[]>(ProjectStore.load());
  const [activeProject, setActiveProject] = createSignal<string | null>(ProjectStore.loadActive());
  const [hist, setHist] = createSignal<{ vram: number; gpu: number; cpu: number; ctx: number }[]>([]);
  const [theme, setTheme] = createSignal<ThemeName>(loadTheme());
  const [wallpaper, setWallpaper] = createSignal<WallpaperName>(loadWallpaper());
  const [themeOpen, setThemeOpen] = createSignal(false);
  const [onboardingOpen, setOnboardingOpen] = createSignal(!loadOnboarded());

  /** Persist one appearance value without letting storage failures break the UI. */
  function persistAppearance(key: string, value: string): void {
    try {
      localStorage.setItem(key, value);
    } catch {
      /* storage unavailable — keep the in-memory choice */
    }
  }

  /** Apply a theme preset. */
  function chooseTheme(next: ThemeName): void {
    setTheme(next);
    persistAppearance("voicert.theme", next);
  }

  /** Apply a wallpaper independently of the theme. */
  function chooseWallpaper(next: WallpaperName): void {
    setWallpaper(next);
    persistAppearance("voicert.wallpaper", next);
  }

  /** Close the welcome tour and remember it so it only auto-opens once. */
  function finishOnboarding(): void {
    setOnboardingOpen(false);
    try {
      localStorage.setItem("voicert.onboarded", "1");
    } catch {
      /* storage unavailable — still closed for this session */
    }
  }

  /** Leave the tour and open the key settings it pointed at. */
  function openSettingsFromOnboarding(): void {
    finishOnboarding();
    setSettingsOpen(true);
  }

  /** Reopen the welcome tour from the Settings sheet. */
  function replayOnboarding(): void {
    setSettingsOpen(false);
    setOnboardingOpen(true);
  }

  function toggleTheme(): void {
    chooseTheme(theme() === "light" ? "dark" : "light");
  }

  function touchRecent(id: string, name: string): void {
    setRecents((rs) => {
      const next = [{ id, name, ts: Date.now() }, ...rs.filter((r) => r.id !== id)].slice(0, 20);
      try {
        localStorage.setItem("voicert.recents", JSON.stringify(next));
      } catch {
        /* ignore */
      }
      return next;
    });
    setProjects((ps) => {
      const next = ProjectStore.touch(ps, id, name);
      if (next !== ps) ProjectStore.save(next);
      return next;
    });
  }

  /** Persist the project list and update the bar. */
  function commitProjects(next: Project[]): void {
    setProjects(next);
    ProjectStore.save(next);
  }

  /** Select a project (or null) as the default home for new chats. */
  function selectProject(id: string | null): void {
    setActiveProject(id);
    ProjectStore.saveActive(id);
  }

  /** Create a project and point new chats at it. */
  function createProject(name: string): void {
    const trimmed = name.trim();
    if (!trimmed) return;
    const project: Project = { id: ProjectStore.newId(), name: trimmed, ts: Date.now(), sessions: [] };
    commitProjects([project, ...projects()]);
    selectProject(project.id);
    push("sys", `project created: ${trimmed}`);
  }

  /** Rename a project in place. */
  function renameProject(id: string, name: string): void {
    const trimmed = name.trim();
    if (!trimmed) return;
    commitProjects(projects().map((p) => (p.id === id ? { ...p, name: trimmed } : p)));
  }

  /** Delete a project; its chats stay in recents. */
  function deleteProject(id: string): void {
    const name = projects().find((p) => p.id === id)?.name ?? id;
    commitProjects(projects().filter((p) => p.id !== id));
    if (activeProject() === id) selectProject(null);
    push("sys", `project deleted: ${name} (chats stay in recents)`);
  }

  /** Put the current chat into a project (no-op when already there). */
  function addCurrentToProject(id: string): void {
    if (projects().some((p) => p.id === id && p.sessions.some((s) => s.id === sessionId()))) return;
    commitProjects(ProjectStore.assign(projects(), id, { id: sessionId(), name: sessionName(), ts: Date.now() }));
  }

  /** Drop a chat from a project without deleting its session. */
  function removeProjectSession(projectId: string, sid: string): void {
    commitProjects(ProjectStore.removeSession(projects(), projectId, sid));
  }

  async function switchRecent(id: string): Promise<void> {
    setConvOpen(false);
    if (id === sessionId() && msgs().length > 0) return;
    setSessionId(id);
    setMsgs([]);
    setStreamId(null);
    setBusy(false);
    setConfirmAction(null);
    if (id === SAMPLE_SID) {
      setSessionName(SAMPLE_NAME);
      setMsgs(SAMPLE_CONVERSATION.map((m) => ({ ...m, id: uid() })));
      touchRecent(id, SAMPLE_NAME);
      return;
    }
    // Past conversations live in sessions/<sid>.json on the PC, or in
    // localStorage for standalone mobile OpenCode chats.
    if (getAPI()) {
      try {
        const h = await fetchHistory(id);
        const loaded = historyToMsgs(h.messages);
        if (loaded.length > 0) {
          const name = h.title.trim() || "Untitled session";
          setSessionName(name);
          setMsgs(loaded);
          touchRecent(id, name);
          return;
        }
      } catch {
        /* backend down — fall through to local history / title */
      }
    }
    const local = loadLocalHistory(id);
    if (local && local.messages.length > 0) {
      const name = local.title.trim() || "Untitled session";
      setSessionName(name);
      setMsgs(historyToMsgs(local.messages));
      touchRecent(id, name);
      return;
    }
    const t = getAPI() ? await fetchTitle(id) : "";
    const name = t.trim() || "Untitled session";
    setSessionName(name);
    touchRecent(id, name);
  }

  async function winAction(a: "min" | "max" | "close"): Promise<void> {
    try {
      const { getCurrentWindow } = await import("@tauri-apps/api/window");
      const w = getCurrentWindow();
      if (a === "min") await w.minimize();
      else if (a === "close") await w.close();
      else if (await w.isFullscreen()) await w.setFullscreen(false);
      else await w.toggleMaximize();
    } catch {
      /* browser preview — no window to manage */
    }
  }

  async function openFeedback(kind: keyof typeof FEEDBACK_URLS): Promise<void> {
    const url = FEEDBACK_URLS[kind];
    try {
      if (isTauri()) await openUrl(url);
      else window.open(url, "_blank", "noopener,noreferrer");
    } catch (e) {
      push("err", `feedback: ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  function metricsMini(): string {
    const m = metrics();
    if (!m) return bridgeOk() ? "metrics…" : "bridge down";
    return `VRAM ${(m.vram.allocated_mb / 1024).toFixed(1)}/${(m.vram.total_mb / 1024).toFixed(1)}G · GPU ${Math.round(m.gpu_util)}% · ${fmtDur(m.uptime_s)}`;
  }

  // zoom is disabled app-wide (Tauri zoomHotkeysEnabled=false covers the
  // desktop shell; these cover the browser preview)
  function noZoomWheel(e: WheelEvent): void {
    if (e.ctrlKey) e.preventDefault();
  }
  function noZoomKeys(e: KeyboardEvent): void {
    if ((e.ctrlKey || e.metaKey) && ["+", "-", "=", "0"].includes(e.key)) e.preventDefault();
  }

  const SHORTCUTS: { label: string; keys: string[] }[] = [
    { label: "Voice mode", keys: ["Ctrl", "V"] },
    { label: "Sessions", keys: ["Ctrl", "S"] },
    { label: "Dictation", keys: ["T"] },
    { label: "New session", keys: ["Ctrl", "Shift", "N"] },
    { label: "Metrics drawer", keys: ["E"] },
    { label: "Shortcuts", keys: ["?"] },
    { label: "Close panels", keys: ["Esc"] },
  ];

  function isTypingTarget(): boolean {
    const el = document.activeElement as HTMLElement | null;
    return !!el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.isContentEditable);
  }

  /** Global shortcuts. Chords work everywhere; bare keys only outside text
      fields so typing (and paste) is never hijacked. */
  function onGlobalKeys(e: KeyboardEvent): void {
    if (e.key === "Escape") {
      setShortcutsOpen(false);
      setSettingsOpen(false);
      setConvOpen(false);
      return;
    }
    const mod = e.ctrlKey || e.metaKey;
    if (mod && (e.key === "v" || e.key === "V")) {
      if (isTypingTarget()) return; // let paste work
      e.preventDefault();
      if (brain() !== "voice") return; // harness brain: no voice mode
      if (voiceMode()) setVoiceMode(false);
      else enterVoiceMode();
      return;
    }
    if (mod && (e.key === "s" || e.key === "S")) {
      e.preventDefault();
      setConvOpen((v) => !v);
      return;
    }
    if (mod && e.shiftKey && (e.key === "N" || e.key === "n")) {
      e.preventDefault();
      void sendText("/new");
      return;
    }
    if (isTypingTarget()) return;
    if (e.key === "t" || e.key === "T") {
      void startDictate();
      return;
    }
    if (e.key === "e" || e.key === "E") {
      setMetricsOpen((v) => !v);
      void refresh();
      return;
    }
    if (e.key === "?") {
      setShortcutsOpen((v) => !v);
    }
  }

  const sock = new TurnSocket("/term");
  let pollTimer = 0;
  let localTurnSeq = 0;
  // Live harness stream: id of the agent bubble token pieces append to.
  const [streamId, setStreamId] = createSignal<string | null>(null);
  let scrollQueued = false;

  function push(who: Msg["who"], text: string): string {
    const id = uid();
    setMsgs((m) => [...m, { id, who, text }]);
    return id;
  }

  /** Instant scroll to the very bottom (past the end spacer). Smooth
      scrolling never settles while tokens pour in, so this is always
      instant — every call lands completely at the down. */
  function scrollToEnd(): void {
    try {
      const el = document.getElementById("hero-scroll");
      if (el) el.scrollTo({ top: el.scrollHeight });
    } catch {
      /* ignore */
    }
  }

  /** Scroll after Solid flushes the pushed message to the DOM. */
  function scrollAfterPush(): void {
    try {
      requestAnimationFrame(() => requestAnimationFrame(scrollToEnd));
    } catch {
      /* ignore */
    }
  }

  /** Throttled follow-scroll for the live token stream (one layout per frame). */
  function scrollLive(): void {
    if (scrollQueued) return;
    scrollQueued = true;
    try {
      requestAnimationFrame(() => {
        scrollQueued = false;
        scrollToEnd();
      });
    } catch {
      scrollQueued = false;
    }
  }

  /** Pin a fresh user question to the top of the viewport so the previous
      turn scrolls out of view above it. Falls back to the bottom. */
  function scrollToQuestion(id: string): void {
    try {
      requestAnimationFrame(() =>
        requestAnimationFrame(() => {
          try {
            const cont = document.getElementById("hero-scroll");
            const el = document.getElementById(`msg-${id}`);
            if (cont && el) {
              const c = cont.getBoundingClientRect();
              const r = el.getBoundingClientRect();
              cont.scrollTo({ top: Math.max(0, cont.scrollTop + (r.top - c.top)) });
            } else {
              scrollToEnd();
            }
          } catch {
            /* ignore */
          }
        }),
      );
    } catch {
      /* ignore */
    }
  }

  /** Clear a half-streamed bubble without dropping its partial text. */
  function endStream(): void {
    setStreamId(null);
  }

  /** Session-JSON roles -> transcript bubbles (unknown roles read as system lines). */
  function historyToMsgs(hist: { role: string; content: string }[]): Msg[] {
    const out: Msg[] = [];
    for (const m of hist ?? []) {
      const text = String(m?.content ?? "");
      if (!text.trim()) continue;
      const role = String(m?.role ?? "");
      if (role === "user") out.push({ id: uid(), who: "you", text });
      else if (role === "assistant") out.push({ id: uid(), who: "agent", text });
      else if (role === "cot") {
        try {
          const steps = JSON.parse(text) as CotStepData[];
          if (Array.isArray(steps) && steps.length > 0) {
            out.push({ id: uid(), who: "cot", text: "", steps });
            continue;
          }
        } catch {
          /* not steps JSON — show as a system line */
        }
        out.push({ id: uid(), who: "sys", text });
      } else out.push({ id: uid(), who: "sys", text });
    }
    return out;
  }

  function onEvent(e: TurnEvent): void {
    if (e.event === "thinking") {
      setPhase("thinking");
      if (typeof e.text === "string" && e.text.trim()) {
        push("sys", e.text.slice(0, 400));
        scrollLive();
      }
    } else if (e.event === "token") {
      setPhase("streaming");
      const piece = String((e as unknown as { piece?: unknown }).piece ?? "");
      if (!piece) return;
      const sid = streamId();
      if (sid) {
        setMsgs((ms) => ms.map((m) => (m.id === sid ? { ...m, text: m.text + piece } : m)));
      } else {
        const id = uid();
        setStreamId(id);
        setMsgs((ms) => [...ms, { id, who: "agent", text: piece }]);
      }
      scrollLive();
    } else if (e.event === "action") {
      const a = (e as { action: Record<string, unknown> }).action ?? {};
      push("sys", `tool: ${String(a.op ?? a.tool ?? "run")} ${JSON.stringify(a).slice(0, 220)}`);
      scrollLive();
    } else if (e.event === "observation") {
      push("sys", String((e as { observation: string }).observation).slice(0, 800));
      scrollLive();
    } else if (e.event === "chat") {
      const reply = String((e as { reply: string }).reply ?? "");
      const sid = streamId();
      setStreamId(null);
      if (sid && reply.trim()) {
        // The live bubble already holds the streamed draft — swap in the
        // final reply instead of pushing a second bubble.
        setMsgs((ms) => ms.map((m) => (m.id === sid ? { ...m, text: reply } : m)));
      } else if (reply.trim()) {
        push("agent", reply);
      }
      setPhase("idle");
      setBusy(false);
      scrollAfterPush();
    } else if (e.event === "summary") {
      // Summary re-sends the final chat reply for bookkeeping — never
      // render it, or every turn shows twice.
      endStream();
      setPhase("idle");
      setBusy(false);
    } else if (e.event === "title") {
      const t = String((e as { title: string }).title ?? "");
      if (t.trim()) {
        setSessionName(t.trim());
        touchRecent(sessionId(), t.trim());
      }
    } else if (e.event === "stuck") {
      push("err", `stuck: ${String((e as { reason: string }).reason ?? "")}`);
      endStream();
      setBusy(false);
      setPhase("idle");
      scrollAfterPush();
    } else if (e.event === "error") {
      push("err", String((e as { message: string }).message ?? "error"));
      endStream();
      setBusy(false);
      setPhase("idle");
      scrollAfterPush();
    } else if (e.event === "cancelled") {
      push("sys", "turn cancelled");
      endStream();
      setBusy(false);
      setPhase("idle");
      scrollAfterPush();
    }
  }

  async function ensureSocket(): Promise<boolean> {
    if (sock.connected) return true;
    try {
      sock.onEvent = onEvent;
      sock.onConfirm = (a) => {
        if (autoMode()) {
          sock.confirm(true);
          push("sys", `auto-confirmed: ${JSON.stringify(a).slice(0, 160)}`);
        } else {
          setConfirmAction(a);
        }
      };
      sock.onClose = () => {
        setPhase("idle");
        setBusy(false);
        setStreamId(null);
      };
      await sock.connect();
      return true;
    } catch {
      return false;
    }
  }

  function applyBridge(url: string): void {
    setAPI(url);
    setBridgeUrl(getAPI());
    sock.close();
    setBridgeOk(false);
    if (!getAPI()) {
      setAgentLoaded(false);
      setMetrics(null);
      setCtxPct(null);
      setLegs(null);
      return;
    }
    void refresh().then(() => {
      if (bridgeOk()) void ensureSocket();
    });
  }

  async function refresh(): Promise<void> {
    if (!getAPI()) {
      setBridgeOk(false);
      setAgentLoaded(false);
      setMetrics(null);
      setCtxPct(null);
      setLegs(null);
      return;
    }
    try {
      const met = await getMetrics(sessionId());
      setBridgeOk(true);
      setAgentLoaded(met.health.agent_loaded);
      setMissing(met.health.missing);
      setWarming(!!met.health.warming);
      setWarmError(met.health.warm_error ?? "");
      setMetrics(met);
      setCtxPct(met.context);
      setLegs({ legs: met.legs, model: met.model, policy: met.policy });
      setHist((h) =>
        [
          ...h,
          {
            vram: met.vram.total_mb > 0 ? (met.vram.allocated_mb / met.vram.total_mb) * 100 : 0,
            gpu: met.gpu_util,
            cpu: met.cpu.percent,
            ctx: met.context.pct * 100,
          },
        ].slice(-80),
      );
      try {
        const m = await getModel();
        setModelCurrent(m.current);
        setModelChoices(m.available.map((a) => ({ name: a.name, label: a.label, desc: a.desc, backend: a.backend, model: a.model })));
        if (!modelRestored()) {
          // First contact: re-apply the globally saved model choice so the
          // user never re-picks bonsai vs a custom provider after restart.
          setModelRestored(true);
          const want = storedModel();
          if (want && want !== m.current && m.available.some((a) => a.name === want)) {
            try {
              const r = await switchModel(want);
              if (r.kind === "ok") {
                setModelCurrent(want);
                saveModel(want);
                push("sys", `model restored -> ${want} (saved preference)`);
              } else {
                push("err", r.message ?? "model restore failed");
                saveModel(m.current);
              }
            } catch {
              push("err", "model restore failed (bridge down?)");
              saveModel(m.current);
            }
          } else {
            saveModel(m.current);
          }
        } else {
          saveModel(m.current);
        }
      } catch {
        /* model endpoint optional */
      }
      try {
        const b = await getBrain();
        if (b.mode === "harness" || b.mode === "voice") {
          if (b.mode === "harness" && brain() === "voice") stopVoiceMode();
          setBrain(b.mode);
        }
      } catch {
        /* brain endpoint optional */
      }
    } catch {
      setBridgeOk(false);
      setAgentLoaded(false);
      setMetrics(null);
      setCtxPct(null);
      setLegs(null);
    }
  }

  /** One standalone mobile turn through the device-local OpenCode API. */
  async function sendStandalone(text: string): Promise<void> {
    const qid = push("you", text);
    setInput("");
    setBusy(true);
    setPhase("working");
    if (sessionName() === "New session") {
      const auto = text.replace(/\s+/g, " ").trim().slice(0, 42) || "New session";
      setSessionName(auto);
      touchRecent(sessionId(), auto);
    } else {
      touchRecent(sessionId(), sessionName());
    }
    if (activeProject()) addCurrentToProject(activeProject()!);
    scrollToQuestion(qid);
    const history = msgs()
      .filter((m) => (m.who === "you" || m.who === "agent") && m.text.trim())
      .map((m): OpenCodeMessage => ({
        role: m.who === "you" ? "user" : "assistant",
        content: m.text,
      }));
    const payload: OpenCodeMessage[] = [
      {
        role: "system",
        content: "You are VoiceRT, a concise, helpful assistant. Answer clearly in plain markdown and stay focused on the user's request.",
      },
      ...history.slice(-24),
    ];
    const sid = sessionId();
    saveLocalHistory(sid, sessionName(), msgs());
    const seq = ++localTurnSeq;
    try {
      const reply = await OpenCodeClient.chat(payload);
      if (seq !== localTurnSeq) return;
      if (reply.ok && reply.text.trim()) {
        push("agent", reply.text.trim());
        setPhase("idle");
        scrollAfterPush();
      } else {
        push("err", `OpenCode: ${reply.error || "request failed"}`);
        setPhase("idle");
        scrollAfterPush();
      }
      saveLocalHistory(sid, sessionName(), msgs());
    } catch (err) {
      if (seq !== localTurnSeq) return;
      push("err", `OpenCode: ${err instanceof Error ? err.message : String(err)}`);
      setPhase("idle");
      scrollAfterPush();
    } finally {
      if (seq === localTurnSeq) {
        setPhase("idle");
        setBusy(false);
      }
    }
  }

  async function sendText(raw: string): Promise<void> {
    const text = raw.trim();
    if (!text || busy()) return;
    if (text.startsWith("/")) {
      await runCommand(text);
      return;
    }
    if (standalone()) {
      await sendStandalone(text);
      return;
    }
    if (!(await ensureSocket())) {
      push("err", "backend is down — wait for it to start, or run `python -m src.server` in dev.");
      return;
    }
    const tagged = withDirectives(text);
    const qid = push("you", text);
    setInput("");
    setBusy(true);
    setPhase("working");
    touchRecent(sessionId(), sessionName());
    if (activeProject()) addCurrentToProject(activeProject()!);
    // New question goes to the top: the previous turn scrolls out above it,
    // then the answer streams in below and follows to its final words.
    scrollToQuestion(qid);
    sock.turn(tagged, sessionId(), cwd());
  }

  function stopTurn(): void {
    if (!busy()) return;
    if (standalone()) {
      localTurnSeq++;
      setPhase("idle");
      setBusy(false);
      push("sys", "turn cancelled");
      scrollAfterPush();
      return;
    }
    setPhase("stopping");
    try {
      sock.cancel();
    } catch {
      /* dead socket — busy clears on the next event */
    }
  }

  /** Toggles + dropdowns become trailing directives on the outgoing turn. */
  function withDirectives(text: string): string {
    const parts: string[] = [];
    if (deepSearch()) parts.push("consult web search tools for current information");
    if (think()) parts.push("think step by step before acting");
    if (codeMode()) parts.push("use code execution tools to verify your work when helpful");
    if (agentMode() === "Assistant") parts.push("answer directly without using tools");
    if (perf() === "High") parts.push("be thorough and detailed");
    else if (perf() === "Low") parts.push("be concise");
    return parts.length > 0 ? `${text} — ${parts.join("; ")}` : text;
  }

  function toggleAuto(): void {
    const next = !autoMode();
    setAutoMode(next);
    // Enabling Auto with a gate pending answers it immediately.
    if (next && confirmAction()) {
      sock.confirm(true);
      setConfirmAction(null);
      push("sys", "auto-confirmed pending action (Auto on)");
    }
  }

  async function attachFile(f: File): Promise<void> {
    try {
      const text = (await f.text()).slice(0, 4000);
      setInput((v) => `${v}${v.trim() ? "\n\n" : ""}[file: ${f.name}]\n${text}`);
      push("sys", `attached ${f.name} (${Math.min(f.size, 4000)} chars into composer)`);
    } catch {
      push("err", `could not read ${f.name}`);
    }
  }

  async function runCommand(line: string): Promise<void> {
    const [cmd, ...rest] = line.split(/\s+/);
    const arg = rest.join(" ").trim();
    setInput("");
    if (cmd === "/new") {
      const sid = newSessionId();
      setSessionId(sid);
      setSessionName("New session");
      setMsgs([]);
      setStreamId(null);
      touchRecent(sid, "New session");
      if (activeProject()) addCurrentToProject(activeProject()!);
      push("sys", `fresh session ${sid}`);
    } else if (cmd === "/clear") {
      setMsgs([]);
      setStreamId(null);
      saveLocalHistory(sessionId(), sessionName(), []);
    } else if (cmd === "/cwd") {
      if (!arg) push("sys", `cwd: ${cwd()}`);
      else {
        setCwd(arg);
        push("sys", `cwd -> ${arg}`);
      }
    } else if (cmd === "/model") {
      if (standalone()) {
        const cfg = OpenCodeStore.config();
        if (!arg) {
          push("sys", `model: ${cfg.model}  (OpenCode standalone; /model <name> to change)`);
        } else {
          const nextCfg = OpenCodeStore.save({ model: arg });
          setLocalModel(nextCfg.model);
          push("sys", `OpenCode model -> ${nextCfg.model}`);
        }
      } else if (!arg) {
        const names = modelChoices().map((c) => c.name).join(", ");
        push("sys", `model: ${modelCurrent()}${names ? `  (available: ${names})` : ""}`);
      } else {
        try {
          const r = await switchModel(arg);
          push(r.kind === "ok" ? "sys" : "err", r.kind === "ok" ? `model -> ${r.current ?? arg}` : (r.message ?? "switch failed"));
          await refresh();
        } catch {
          push("err", "model switch failed (bridge down?)");
        }
      }
    } else if (cmd === "/brain") {
      if (standalone()) {
        push("sys", "brain switch needs a paired PC — standalone chat uses OpenCode");
      } else if (!arg) {
        push("sys", `brain: ${brain()}  (available: voice, harness)`);
      } else if (arg === "voice" || arg === "harness") {
        if (arg === brain()) push("sys", `brain: ${brain()} (already active)`);
        else await toggleBrain();
      } else {
        push("err", `unknown brain ${arg} (available: voice, harness)`);
      }
    } else if (cmd === "/voice") {
      if (brain() !== "voice") {
        push("sys", "voice mode is off while the harness brain is active — try /dictate");
      } else {
        await recordTurn(Math.min(30, Number(arg) || 5), false);
      }
    } else if (cmd === "/dictate" || cmd === "/mic") {
      await recordTurn(cmd === "/mic" ? 5 : Math.min(30, Number(arg) || 5), cmd === "/dictate");
    } else if (cmd === "/sample") {
      const key = (arg || "chain").toLowerCase();
      const thread = SAMPLES[key];
      if (!thread) {
        push("err", `unknown sample ${arg || ""} (available: ${SAMPLE_NAMES.join(", ")})`);
      } else {
        setMsgs((ms) => [...ms, ...thread.map((m) => ({ ...m, id: uid() }))]);
        push("sys", `sample: ${key}`);
      }
    } else if (cmd === "/help") {
      push("sys", "/new /cwd /clear /model /brain /voice /dictate /mic /sample /help — Tab completes, Enter sends what you typed.");
    } else {
      const sug = suggestTypo(cmd ?? "");
      push("err", `unknown command ${cmd ?? ""}${sug ? ` — did you mean ${sug}?` : ""}`);
    }
  }

  async function recordTurn(secs: number, dictateOnly: boolean): Promise<void> {
    if (standalone()) {
      push("sys", "voice and dictation need a paired PC — standalone chat is text-only");
      return;
    }
    try {
      setPhase("recording");
      push("sys", `recording ${secs}s…`);
      const { pcm, sr } = await recordSecs(secs);
      const r = await stt(pcm, sr);
      if ((r.kind !== "ok" && r.kind !== "text") || !r.text?.trim()) {
        push("err", `stt: ${r.message ?? "no speech"}`);
        setPhase("idle");
        return;
      }
      push("sys", `heard: ${r.text}`);
      if (dictateOnly) {
        setInput(r.text);
        setPhase("idle");
      } else {
        setPhase("idle");
        await sendText(r.text);
      }
    } catch (e) {
      push("err", `mic: ${e instanceof Error ? e.message : String(e)}`);
      setPhase("idle");
    }
  }

  /** Inline dictation result: transcribe into the composer (input). */
  async function dictateDone(pcm: Uint8Array): Promise<void> {
    try {
      setPhase("working");
      const r = await stt(pcm, 16000);
      if ((r.kind !== "ok" && r.kind !== "text") || !r.text?.trim()) {
        push("err", `stt: ${r.message ?? "no speech"}`);
      } else {
        setInput((v) => `${v}${v.trim() ? " " : ""}${r.text!.trim()}`);
      }
    } catch (e) {
      push("err", `stt: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setPhase("idle");
    }
  }

  /** Start inline recording (equalizer lives in the composer); toggle stops. */
  async function startDictate(): Promise<void> {
    if (recState()) {
      await stopDictate();
      return;
    }
    if (standalone()) {
      push("sys", "dictation needs a paired PC — standalone chat is text-only");
      return;
    }
    let rec: Recorder;
    try {
      rec = await createRecorder((rms) => {
        setRecState((s) =>
          s ? { rec: s.rec, levels: [...s.levels.slice(-47), 0.06 + Math.min(1, rms) * 0.9] } : s,
        );
      });
    } catch (e) {
      push("err", `mic: ${e instanceof Error ? e.message : String(e)}`);
      return;
    }
    setRecState({ rec, levels: new Array(48).fill(0.06) });
    setRecSecs(0);
    recTimer = window.setInterval(() => setRecSecs((s) => s + 1), 1000);
  }

  async function stopDictate(): Promise<void> {
    const s = recState();
    setRecState(null);
    window.clearInterval(recTimer);
    if (!s) return;
    try {
      const { pcm } = await s.rec.stop();
      const secs = pcm.byteLength / 2 / 16000;
      if (secs < 0.5) {
        push("err", `mic captured only ${secs.toFixed(1)}s — check the input device`);
        setPhase("idle");
        return;
      }
      await dictateDone(pcm);
    } catch (e) {
      push("err", `mic: ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  function cancelDictate(): void {
    const s = recState();
    setRecState(null);
    window.clearInterval(recTimer);
    try {
      s?.rec.cancel();
    } catch {
      /* ignore */
    }
  }

  function attachUrl(url: string): void {
    setInput((v) => `${v}${v.trim() ? "\n\n" : ""}[ref: ${url}]`);
    push("sys", `attached link ${url}`);
  }

  function insertTemplate(text: string): void {
    setInput((v) => `${v}${v.trim() ? "\n\n" : ""}${text}`);
  }

  async function pasteClipboard(): Promise<void> {
    try {
      const items = await navigator.clipboard.read();
      let pasted = 0;
      for (const item of items) {
        for (const type of item.types) {
          if (type.startsWith("image/") || type === "application/octet-stream") {
            const blob = await item.getType(type);
            await attachFile(new File([blob], `clipboard.${type.split("/")[1] ?? "bin"}`, { type }));
            pasted++;
          }
        }
      }
      if (pasted === 0) {
        const text = await navigator.clipboard.readText();
        if (text.trim()) setInput((v) => `${v}${v.trim() ? "\n" : ""}${text.slice(0, 4000)}`);
      }
    } catch {
      /* clipboard blocked — nothing pasted */
    }
  }

  onMount(() => {
    setIsTauri("__TAURI_INTERNALS__" in window);
    // Restore the session from the URL path (?sid=...) so a refresh or a
    // shared link reopens the same conversation.
    let restoredSid = "";
    try {
      const sid = new URLSearchParams(window.location.search).get("sid")?.trim();
      if (sid) {
        setSessionId(sid);
        restoredSid = sid;
      }
    } catch {
      /* ignore */
    }
    touchRecent(sessionId(), sessionName());
    if (restoredSid) void switchRecent(restoredSid);
    window.addEventListener("wheel", noZoomWheel, { passive: false });
    window.addEventListener("keydown", noZoomKeys);
    window.addEventListener("keydown", onGlobalKeys);
    if (getAPI()) {
      void refresh();
      void fetchTitle(sessionId()).then((t) => {
        if (t.trim()) setSessionName(t.trim());
      });
    }
    pollTimer = window.setInterval(() => {
      if (getAPI()) void refresh();
    }, 5000);
    if (getAPI()) void ensureSocket();
  });
  onCleanup(() => {
    window.clearInterval(pollTimer);
    window.clearInterval(recTimer);
    try {
      voiceStream()
        ?.getTracks()
        .forEach((t) => t.stop());
    } catch {
      /* ignore */
    }
    try {
      recState()?.rec.cancel();
    } catch {
      /* ignore */
    }
    window.removeEventListener("wheel", noZoomWheel);
    window.removeEventListener("keydown", noZoomKeys);
    window.removeEventListener("keydown", onGlobalKeys);
    sock.close();
  });
  createEffect(() => {
    document.title = `VoiceRT — ${sessionName()}`;
  });
  // Keep the session in the URL path (?sid=...) on every switch.
  createEffect(() => {
    const sid = sessionId();
    try {
      const url = new URL(window.location.href);
      if (url.searchParams.get("sid") !== sid) {
        url.searchParams.set("sid", sid);
        window.history.replaceState(null, "", url.toString());
      }
    } catch {
      /* ignore */
    }
  });

  // Centered until the first real turn; docked at the bottom afterwards.
  const hasReal = createMemo(() => msgs().some((m) => m.who === "you" || m.who === "agent"));
  const chatMsgs = createMemo(() => msgs().filter((m) => m.who !== "sys" && m.who !== "err"));
  const notices = createMemo(() => msgs().filter((m) => m.who === "sys" || m.who === "err"));

  /** Remove one dismissed notice from the transcript feed. */
  function dismissNotice(id: string): void {
    setMsgs((ms) => ms.filter((m) => m.id !== id));
  }

  /** Centered bottom notices: live warnings plus sys/err transcript lines. */
  const dockNotices = createMemo<DockNotice[]>(() => {
    const out: DockNotice[] = [];
    if (!bridgeOk() && mobile() && !!bridgeUrl() && sessionId() !== SAMPLE_SID && hasReal()) {
      out.push({
        id: "bridge-down",
        tone: "warning",
        text: `PC ${bridgeUrl()} unreachable — continuing with standalone OpenCode chat.`,
        actionLabel: "Reconnect",
        onAction: () => setSettingsOpen(true),
      });
    }
    if (bridgeOk() && (warming() || (!agentLoaded() && !warmError()))) {
      out.push({
        id: "warming",
        tone: "info",
        text: "Backend is warming — first run downloads the local voice models. This can take a few minutes.",
      });
    }
    if (bridgeOk() && warmError()) {
      out.push({
        id: "warm-error",
        tone: "error",
        text: `Backend warm failed: ${warmError()}`,
      });
    }
    if (standalone() && !localHasKey()) {
      out.push({
        id: "opencode-key",
        tone: "warning",
        text: "Add an OpenCode API key in Settings to start chatting.",
        actionLabel: "Open settings",
        onAction: () => setSettingsOpen(true),
      });
    }
    for (const m of notices()) {
      out.push({
        id: `msg-${m.id}`,
        tone: m.who === "err" ? "error" : "info",
        text: m.text,
        onDismiss: () => dismissNotice(m.id),
      });
    }
    return out;
  });

  const [modelRestored, setModelRestored] = createSignal(false);

  function cloudModels() {
    return modelChoices().filter((c) => c.backend !== "qwen" && c.backend !== "bonsai");
  }

  /** Empty-state subtitle that reflects standalone OpenCode vs paired PC. */
  function greetingSubtitle(): string | undefined {
    if (standalone()) {
      return localHasKey()
        ? `Standalone OpenCode · ${effectiveModel()}`
        : "Standalone chat — add your OpenCode key in Settings";
    }
    if (mobile()) return "Connected to your PC — speak or type";
    return undefined;
  }

  /** Answer the pending HITL/permission request and clear it. */
  function answerConfirm(ok: boolean): void {
    sock.confirm(ok);
    setConfirmAction(null);
  }

  function composer() {
    return (
      <div class="w-full">
        <BottomDock
          notices={dockNotices()}
          permission={confirmAction()}
          policy={bridgeOk() ? (legs()?.policy ?? null) : null}
          autoMode={autoMode()}
          onAllow={() => answerConfirm(true)}
          onDeny={() => answerConfirm(false)}
          onToggleAuto={toggleAuto}
        />
        <AskCard
          value={input()}
          onInput={setInput}
          onSubmit={() => void sendText(input())}
          onStop={stopTurn}
          busy={busy()}
          autoComplete
          recording={recState() !== null}
          recLevels={recState()?.levels ?? []}
          recSecs={recSecs()}
          onMicToggle={() => void startDictate()}
          onVoiceMode={() => void enterVoiceMode()}
          onRecCancel={cancelDictate}
          autoMode={autoMode()}
          onToggleAuto={toggleAuto}
          think={think()}
          deepSearch={deepSearch()}
          codeMode={codeMode()}
          showHistory={showHistory()}
          onToggleThink={() => setThink((v) => !v)}
          onToggleDeep={() => setDeepSearch((v) => !v)}
          onToggleCode={() => setCodeMode((v) => !v)}
          onToggleHistory={() => setShowHistory((v) => !v)}
          agentMode={agentMode()}
          onAgentMode={setAgentMode}
          brainMode={brain()}
          onToggleBrain={() => void toggleBrain()}
          perf={perf()}
          onPerf={setPerf}
          models={modelChoices().map((c) => ({ name: c.name, label: c.label }))}
          modelCurrent={effectiveModel()}
          onModelSelect={(name) => void sendText(`/model ${name}`)}
          onAttach={(f) => void attachFile(f)}
          onAttachUrl={attachUrl}
          onInsertTemplate={insertTemplate}
          onPasteClipboard={() => void pasteClipboard()}
          ctx={ctxPct()}
          sessionLabel={sessionName()}
          voiceEnabled={bridgeOk()}
          standalone={standalone()}
        />
        <ProjectBar
          projects={projects()}
          activeId={activeProject()}
          current={{ id: sessionId(), name: sessionName() }}
          onSelect={selectProject}
          onCreate={createProject}
          onRename={renameProject}
          onDelete={deleteProject}
          onAddCurrent={addCurrentToProject}
          onRemoveSession={removeProjectSession}
          onOpenSession={(sid) => void switchRecent(sid)}
        />
      </div>
    );
  }

  return (
    <div
      class={`app-shell flex h-[100dvh] w-screen flex-col overflow-hidden ${
        theme() === "light"
          ? "theme-light bg-[#dfe3ef]"
          : theme() === "arch"
            ? "theme-arch bg-[#020408]"
            : "bg-black"
      }`}
    >
      <div class="stage flex min-h-0 w-full flex-1 overflow-hidden rounded-none sm:rounded-[18px]">
        <section class="hero relative flex min-h-0 flex-1 flex-col overflow-hidden rounded-none ring-1 ring-black sm:rounded-2xl">
        <Show when={wallpaper() === "dither"}>
          <DitherBg scrollId="hero-scroll" light={theme() === "light"} />
        </Show>
        {/* Full-width top band uses the same eraser as chat: clean upper stage. */}
        <Show when={wallpaper() === "dither"}>
          <div aria-hidden="true" data-erase="" data-erase-pad="0" data-erase-strength="3" class="pointer-events-none absolute inset-x-0 top-0 h-[200px]" />
        </Show>

        <div id="hero-scroll" class="thin-scroll relative z-10 min-h-0 flex-1 overflow-y-auto">
          <Show when={!hasReal()}>
            <div class="mx-auto flex min-h-full w-full max-w-4xl flex-col justify-center px-4 py-5 sm:px-6 sm:py-8 sm:-translate-y-24">
              <Show when={!voiceMode()}>
                <Greeting subtitle={greetingSubtitle()} />
              </Show>
              <Show when={!voiceMode()}>
                <div class="mt-5 sm:mt-8">{composer()}</div>
              </Show>
            </div>
          </Show>

          <Show when={hasReal()}>

          <Show when={busy()}>
            <div class="mx-auto mt-3 flex max-w-4xl items-center justify-center gap-2.5 px-6">
              <span class="relative flex h-2 w-2">
                <span class="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
                <span class="relative inline-flex h-2 w-2 rounded-full bg-emerald-400" />
              </span>
              <p class="animate-pulse text-xs text-white/60">agent is executing · {phase()}…</p>
              <button
                onClick={stopTurn}
                title="Stop the running turn"
                aria-label="Stop the running turn"
                class="flex items-center gap-1.5 rounded-full bg-red-500/90 px-3 py-1 text-xs font-semibold text-white transition hover:bg-red-500 active:scale-95"
              >
                <svg viewBox="0 0 20 20" class="h-3 w-3" fill="currentColor" aria-hidden="true">
                  <rect x="5" y="5" width="10" height="10" rx="2" />
                </svg>
                Stop
              </button>
            </div>
          </Show>

            <Show when={showHistory()}>
              <div class="mx-auto mt-4 w-full px-6 pb-2 md:max-w-4xl md:px-0">
                <Transcript msgs={chatMsgs()} />
              </div>
            </Show>
            <div aria-hidden="true" class="mx-auto w-full max-w-4xl px-6" style={{ height: "55vh" }} />
          </Show>
        </div>

        <Show when={hasReal()}>
          <div aria-hidden="true" class="scroll-top-blur pointer-events-none absolute inset-x-0 top-0 z-20 h-16 sm:h-20" />
        </Show>

        <Show when={hasReal() && !voiceMode()}>
          <div class="relative z-10 shrink-0 px-3 pb-[max(0.5rem,env(safe-area-inset-bottom))] sm:px-6 sm:pb-3 md:mx-auto md:w-full md:max-w-4xl md:px-0">{composer()}</div>
        </Show>

        <Show when={voiceMode()}>
          <div class="pointer-events-none absolute inset-x-0 bottom-0 z-30 flex flex-col">
            <Show when={dockNotices().length > 0 || !!confirmAction()}>
              <div class="pointer-events-auto mx-auto w-full max-w-3xl px-3 pb-2">
                <BottomDock
                  notices={dockNotices()}
                  permission={confirmAction()}
                  policy={null}
                  autoMode={autoMode()}
                  onAllow={() => answerConfirm(true)}
                  onDeny={() => answerConfirm(false)}
                  onToggleAuto={toggleAuto}
                />
              </div>
            </Show>
            <div
              class="backdrop-blur-lg"
              style={{
                "mask-image": "linear-gradient(to top, black 55%, transparent 100%)",
                "-webkit-mask-image": "linear-gradient(to top, black 55%, transparent 100%)",
              }}
            >
              <ReactVoiceMode
                micStream={() => voiceStream()}
                sid={() => sessionId()}
                apiBase={bridgeUrl()}
                authToken={getToken()}
                onTranscript={(who, text) => pushVoiceTranscript(who === "user" ? "you" : "agent", text)}
                onError={(m) => push("err", `mic: ${m}`)}
              />
            </div>
          </div>
        </Show>

        </section>
      </div>
      <div class="flex shrink-0 flex-col">
        <div
          class={`order-2 overflow-hidden transition-all duration-700 ease-in-out ${
            metricsOpen() ? "max-h-72 opacity-100" : "max-h-0 opacity-0"
          }`}
        >
          <div class="min-h-0 overflow-hidden">
            <div class="thin-scroll max-h-64 overflow-y-auto px-2 pb-2">            <div class="grid gap-3 md:grid-cols-3">
              <div class="dpanel rounded-2xl bg-black/45 p-4 ring-1 ring-white/10 shadow-2xl backdrop-blur">
                <p class="mb-3 text-[11px] uppercase tracking-widest text-white/40">Graphs</p>
                <div class="grid grid-cols-2 gap-3">
                  <Spark data={hist().map((p) => p.vram)} stroke="#38bdf8" label="VRAM %" />
                  <Spark data={hist().map((p) => p.gpu)} stroke="#34d399" label="GPU %" />
                  <Spark data={hist().map((p) => p.cpu)} stroke="#fbbf24" label="CPU %" />
                  <Spark data={hist().map((p) => p.ctx)} stroke="#a78bfa" label="CTX %" />
                </div>
              </div>
              <div class="dpanel rounded-2xl bg-black/45 p-4 text-white ring-1 ring-white/10 shadow-2xl backdrop-blur">
                <p class="mb-3 text-[11px] uppercase tracking-widest text-white/40">Info</p>
                <Show
                  when={metrics()}
                  fallback={<p class="text-center text-xs text-white/40">no metrics yet — backend starting?</p>}
                >
                  {(m) => (
                    <div class="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
                      <p>
                        <span class="lbl">VRAM </span>
                        <span class="val font-mono">{Math.round(m().vram.allocated_mb)} / {Math.round(m().vram.total_mb)} MB</span>
                      </p>
                      <p>
                        <span class="lbl">RAM </span>
                        <span class="val font-mono">{Math.round(m().ram.used_mb)} / {Math.round(m().ram.total_mb)} MB</span>
                      </p>
                      <p>
                        <span class="lbl">Uptime </span>
                        <span class="val font-mono">{fmtDur(m().uptime_s)}</span>
                      </p>
                      <p>
                        <span class="lbl">Turns </span>
                        <span class="val font-mono">{m().turns.done} · last {m().turns.last_s.toFixed(1)}s</span>
                      </p>
                      <div class="col-span-2">
                        <div class="flex items-center justify-between">
                          <span class="lbl">Context</span>
                          <span class="val font-mono">
                            {ctxPct()?.tokens ?? 0} / {ctxPct()?.ctx ?? 0} ({Math.round((ctxPct()?.pct ?? 0) * 100)}%)
                          </span>
                        </div>
                        <div class="mt-1 h-1.5 overflow-hidden rounded-full bg-white/10">
                          <div class="h-full rounded-full bg-sky-400" style={{ width: `${Math.min(100, Math.round((ctxPct()?.pct ?? 0) * 100))}%` }} />
                        </div>
                      </div>
                      <Show when={legs()}>
                        <p class="val col-span-2 font-mono text-[11px] opacity-70">
                          {legs()!.legs.vad} → {legs()!.legs.stt} → {legs()!.legs.llm} → {legs()!.legs.tts} ·{" "}
                          {legs()!.model.label}
                          {metrics()!.queue.pending > 0 ? ` · queued ${metrics()!.queue.pending}` : ""}
                        </p>
                      </Show>
                    </div>
                  )}
                </Show>
              </div>
            </div>
          </div>
        </div>
        </div>
        <div class="winbar order-1 flex h-[calc(3.1rem+env(safe-area-inset-top))] shrink-0 items-center justify-between px-2.5 pt-[env(safe-area-inset-top)] text-white/60 sm:h-10 sm:px-2 sm:pt-0">
        <div class="flex min-w-0 items-center gap-1.5 sm:gap-2">
          <button
            title={metricsOpen() ? "Collapse metrics drawer" : "Expand metrics drawer"}
            aria-label={metricsOpen() ? "Collapse metrics drawer" : "Expand metrics drawer"}
            onClick={() => {
              setMetricsOpen((v) => !v);
              void refresh();
            }}
            class="winbar-btn flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-white/70 transition-colors duration-200 hover:bg-white/10 hover:text-white sm:h-8 sm:w-8"
          >
            <Icon name="activity" />
          </button>
          <button
            title={theme() === "light" ? "Switch to dark" : "Switch to light"}
            aria-label="Toggle dark / light theme"
            onClick={toggleTheme}
            class="winbar-btn flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-white/70 transition-colors duration-200 hover:bg-white/10 hover:text-white max-sm:hidden sm:h-8 sm:w-8"
          >
            <Icon name={theme() === "light" ? "moon" : "sun"} />
          </button>
          <div class="relative flex shrink-0 items-center">
            <button
              title="Theme & wallpaper"
              aria-label="Choose theme and wallpaper"
              aria-expanded={themeOpen()}
              onClick={() => setThemeOpen((v) => !v)}
              class={`winbar-btn flex h-9 w-9 shrink-0 items-center justify-center rounded-full transition-colors duration-200 hover:bg-white/10 hover:text-white sm:h-8 sm:w-8 ${
                themeOpen() ? "bg-white/10 text-white" : "text-white/70"
              }`}
            >
              <Icon name="palette" />
            </button>
            <Show when={themeOpen()}>
              <div class="fixed inset-0 z-30" onClick={() => setThemeOpen(false)} />
              <div class="fixed inset-x-2 bottom-[calc(3.6rem+env(safe-area-inset-bottom))] z-40 sm:absolute sm:inset-x-auto sm:bottom-full sm:left-0 sm:mb-2 sm:w-[22rem]">
                <ThemePanel
                  theme={theme()}
                  wallpaper={wallpaper()}
                  onTheme={chooseTheme}
                  onWallpaper={chooseWallpaper}
                  onClose={() => setThemeOpen(false)}
                />
              </div>
            </Show>
          </div>
          <Show when={brain() === "voice" && !standalone()}>
            <button
              title={voiceMode() ? "Exit voice mode" : "Enter voice mode"}
              aria-label="Toggle voice mode"
              onClick={() => void (voiceMode() ? stopVoiceMode() : enterVoiceMode())}
              class={`relative h-6 w-6 shrink-0 overflow-hidden rounded-full transition active:scale-95 ${
                voiceMode()
                  ? "opacity-100 ring-2 ring-blue-400"
                  : "opacity-70 ring-1 ring-white/20 hover:opacity-100"
              }`}
            >
              <WarpOrb />
            </button>
          </Show>
          <div class="group relative flex shrink-0 items-center">
            <div class="pointer-events-none absolute bottom-full left-0 z-30 mb-2 hidden max-w-64 whitespace-normal break-all rounded-xl bg-black/90 px-3 py-2 font-mono text-[11px] text-white/80 ring-1 ring-white/15 group-hover:block">
              {sessionId()}
            </div>
            <button
              title="Current conversation"
              onClick={() => setConvOpen((v) => !v)}
              class="winbar-btn flex h-9 max-w-32 items-center gap-1.5 rounded-full py-0 pl-2.5 pr-1.5 text-[11px] text-white/70 transition-colors duration-200 hover:bg-white/10 hover:text-white sm:h-8 sm:max-w-44"
            >
              <span class="truncate">{sessionName()}</span>
              <Icon name="chevron-down" class={`h-4 w-4 shrink-0 transition-transform ${convOpen() ? "rotate-180" : ""}`} />
            </button>
            <Show when={convOpen()}>
              <div class="absolute bottom-full left-0 z-30 mb-2 w-64 max-w-[calc(100vw-16px)] overflow-hidden rounded-2xl bg-black/90 ring-1 ring-white/15 backdrop-blur">
                <div class="flex items-center justify-between px-3 pb-1 pt-2.5">
                  <p class="text-[10px] uppercase tracking-widest text-white/40">Recent conversations</p>
                  <button onClick={() => void sendText("/new")} class="rounded-lg bg-white/10 px-2 py-0.5 text-[11px] text-white/70 hover:bg-white/20">
                    + New
                  </button>
                </div>
                <Show when={projects().length > 0}>
                  <div class="border-t border-white/10 px-1.5 pb-1 pt-1">
                    <p class="px-1.5 py-1 text-[10px] uppercase tracking-widest text-white/40">Projects</p>
                    <For each={projects()}>
                      {(p) => (
                        <details class="group/p rounded-xl" open={activeProject() === p.id}>
                          <summary class="flex cursor-pointer list-none items-center gap-1.5 rounded-xl px-2 py-1.5 text-xs text-white/80 transition hover:bg-white/10 [&::-webkit-details-marker]:hidden">
                            <svg viewBox="0 0 20 20" class="h-3.5 w-3.5 shrink-0" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                              <path d="M2.5 5.5h5l1.5 2h8.5v8h-15z" />
                            </svg>
                            <span class="truncate">{p.name}</span>
                            <Show when={activeProject() === p.id}>
                              <span class="h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-400" title="New chats land here" />
                            </Show>
                            <span class="ml-auto font-mono text-[10px] text-white/35">{p.sessions.length}</span>
                            <svg viewBox="0 0 16 16" class="h-3 w-3 shrink-0 transition-transform group-open/p:rotate-180" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
                              <path d="M4 6l4 4 4-4" />
                            </svg>
                          </summary>
                          <Show
                            when={p.sessions.length > 0}
                            fallback={<p class="py-1 pl-8 pr-2 text-[11px] text-white/30">no chats yet</p>}
                          >
                            <div class="ml-4 border-l border-white/10 pl-1.5">
                              <For each={p.sessions}>
                                {(s) => (
                                  <button
                                    onClick={() => {
                                      setConvOpen(false);
                                      void switchRecent(s.id);
                                    }}
                                    class={`flex w-full flex-col gap-0.5 rounded-lg px-2 py-1.5 text-left transition hover:bg-white/10 ${
                                      s.id === sessionId() ? "bg-white/10" : ""
                                    }`}
                                  >
                                    <span class="truncate text-[11px] text-white/75">{s.name}</span>
                                    <span class="truncate font-mono text-[9px] text-white/30">{s.id}</span>
                                  </button>
                                )}
                              </For>
                            </div>
                          </Show>
                        </details>
                      )}
                    </For>
                  </div>
                </Show>
                <div class="thin-scroll max-h-52 overflow-y-auto p-1.5">
                  <Show when={recents().length === 0} fallback={
                    <For each={recents()}>
                      {(r) => (
                        <button
                          onClick={() => void switchRecent(r.id)}
                          class={`flex w-full flex-col gap-0.5 rounded-xl px-2.5 py-2 text-left transition hover:bg-white/10 ${
                            r.id === sessionId() ? "bg-white/10" : ""
                          }`}
                        >
                          <span class="truncate text-xs text-white/85">{r.name}</span>
                          <span class="truncate font-mono text-[10px] text-white/35">
                            {r.id} · {new Date(r.ts).toLocaleDateString()} {new Date(r.ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
                          </span>
                        </button>
                      )}
                    </For>
                  }>
                    <p class="px-2.5 py-2 text-xs text-white/35">no conversations yet</p>
                  </Show>
                </div>
              </div>
            </Show>
          </div>
        </div>
        <div class="flex min-w-0 shrink-0 items-center gap-2">
          <Show when={!mobile()}>
            <button
              title="Pair phone (QR code)"
              aria-label="Pair phone with QR code"
              onClick={() => setPairOpen((v) => !v)}
              class="winbar-btn flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-white/70 transition-colors duration-200 hover:bg-white/10 hover:text-white sm:h-8 sm:w-8"
            >
              <Icon name="qr-code" />
            </button>
          </Show>
          <button
            title="Keyboard shortcuts (?)"
            aria-label="Open keyboard shortcuts"
            onClick={() => setShortcutsOpen((v) => !v)}
            class="winbar-btn flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-white/70 transition-colors duration-200 hover:bg-white/10 hover:text-white max-sm:hidden sm:h-8 sm:w-8"
          >
            <Icon name="keyboard" />
          </button>
          <button
            title={`Settings — model: ${effectiveModel()}`}
            aria-label={`Open settings (current model ${effectiveModel()})`}
            onClick={() => setSettingsOpen((v) => !v)}
            class="winbar-btn flex h-9 min-w-9 shrink-0 items-center gap-1.5 rounded-full px-2 text-white/70 transition-colors duration-200 hover:bg-white/10 hover:text-white sm:h-8 sm:min-w-8 sm:px-1.5"
          >
            <span class="max-w-28 truncate font-mono text-[11px] max-sm:hidden">{effectiveModel()}</span>
            <Icon name="settings" />
          </button>
          <span class="barmini truncate font-mono text-[11px] text-white/30 max-sm:hidden">{metricsMini()}</span>
          <Show when={isTauri() && !mobile()}>
            <div class="flex shrink-0 items-center gap-1">
            <button
              title="Minimize"
              aria-label="Minimize"
              onClick={() => void winAction("min")}
              class="winbar-btn flex h-8 w-10 items-center justify-center rounded-md text-white/55 transition-colors duration-200 hover:bg-white/10 hover:text-white"
            >
              <Icon name="minus" class="h-4 w-4" />
            </button>
            <button
              title="Maximize / restore"
              aria-label="Maximize or restore"
              onClick={() => void winAction("max")}
              class="winbar-btn flex h-8 w-10 items-center justify-center rounded-md text-white/55 transition-colors duration-200 hover:bg-white/10 hover:text-white"
            >
              <Icon name="square" class="h-3.5 w-3.5" />
            </button>
            <button
              title="Close"
              aria-label="Close"
              onClick={() => void winAction("close")}
              class="winbar-btn winclose flex h-8 w-10 items-center justify-center rounded-md text-white/55 transition-colors duration-200 hover:bg-red-600 hover:text-white"
            >
              <Icon name="x" class="h-4 w-4" />
            </button>
            </div>
          </Show>
        </div>
      </div>
      </div>
      <Show when={shortcutsOpen()}>
        <div class="fixed inset-0 z-50 grid place-items-center bg-black/60 p-4" onClick={() => setShortcutsOpen(false)}>
          <div
            class="w-full max-w-sm overflow-hidden rounded-2xl bg-black/90 ring-1 ring-white/15 backdrop-blur"
            onClick={(e) => e.stopPropagation()}
          >
            <div class="flex items-center justify-between px-4 pb-1 pt-3.5">
              <p class="text-[10px] uppercase tracking-widest text-white/40">Keyboard shortcuts</p>
              <button
                title="Close (Esc)"
                aria-label="Close shortcuts"
                onClick={() => setShortcutsOpen(false)}
                class="flex h-6 w-6 items-center justify-center rounded-full text-white/55 transition hover:bg-white/10 hover:text-white"
              >
                <svg viewBox="0 0 16 16" class="h-3.5 w-3.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round">
                  <path d="M4 4l8 8M12 4l-8 8" />
                </svg>
              </button>
            </div>
            <div class="p-2">
              <For each={SHORTCUTS}>
                {(s) => (
                  <div class="flex items-center justify-between rounded-xl px-2.5 py-2">
                    <span class="text-xs text-white/75">{s.label}</span>
                    <KbdCombo keys={s.keys} />
                  </div>
                )}
              </For>
            </div>
          </div>
        </div>
      </Show>
      <Show when={pairOpen() && !mobile()}>
        <div class="fixed inset-0 z-50 grid place-items-center bg-black/60 p-4" onClick={() => setPairOpen(false)}>
          <div
            class="w-full max-w-md rounded-2xl bg-black/90 p-4 ring-1 ring-white/15 backdrop-blur"
            onClick={(e) => e.stopPropagation()}
          >
            <div class="mb-3 flex items-center justify-between">
              <p class="text-[10px] uppercase tracking-widest text-white/40">Connect your phone</p>
              <button
                type="button"
                title="Close"
                aria-label="Close phone pairing"
                onClick={() => setPairOpen(false)}
                class="flex h-6 w-6 items-center justify-center rounded-full text-white/55 transition hover:bg-white/10 hover:text-white"
              >
                <svg viewBox="0 0 16 16" class="h-3.5 w-3.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round">
                  <path d="M4 4l8 8M12 4l-8 8" />
                </svg>
              </button>
            </div>
            <ConnectionPanel bridge={bridgeUrl()} connected={bridgeOk()} onConnected={(u) => applyBridge(u)} />
          </div>
        </div>
      </Show>
      <Show when={onboardingOpen()}>
        <Onboarding
          mobile={mobile()}
          hasKey={localHasKey()}
          theme={theme()}
          wallpaper={wallpaper()}
          onTheme={chooseTheme}
          onWallpaper={chooseWallpaper}
          onOpenSettings={openSettingsFromOnboarding}
          onDone={finishOnboarding}
        />
      </Show>
      <Show when={settingsOpen()}>
        <div class={`fixed inset-0 z-50 bg-black/60 ${mobile() ? "p-0" : "grid place-items-center p-4"}`} onClick={() => setSettingsOpen(false)}>
          <div
            class={`w-full overflow-y-auto bg-black/90 backdrop-blur ${
              mobile()
                ? "h-full max-h-none rounded-none pb-[max(1rem,env(safe-area-inset-bottom))] pt-[max(0.75rem,env(safe-area-inset-top))] ring-0"
                : "max-h-[85vh] max-w-md rounded-2xl ring-1 ring-white/15"
            }`}
            onClick={(e) => e.stopPropagation()}
          >
            <div class="flex items-center justify-between px-4 pb-1 pt-3.5">
              <p class="text-[10px] uppercase tracking-widest text-white/40">Settings</p>
              <button
                title="Close (Esc)"
                aria-label="Close settings"
                onClick={() => setSettingsOpen(false)}
                class="flex h-6 w-6 items-center justify-center rounded-full text-white/55 transition hover:bg-white/10 hover:text-white"
              >
                <svg viewBox="0 0 16 16" class="h-3.5 w-3.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round">
                  <path d="M4 4l8 8M12 4l-8 8" />
                </svg>
              </button>
            </div>
            <div class="space-y-4 p-4 pt-1">
              <div class="flex items-center justify-between gap-3 rounded-xl bg-white/[0.03] px-3 py-2 ring-1 ring-white/10">
                <div class="min-w-0">
                  <span class="text-[10px] uppercase tracking-widest text-white/40">Active model</span>
                  <p class="mt-0.5 text-[10px] text-white/35">
                    {standalone() ? "Standalone OpenCode on this device" : "Connected PC backend"}
                  </p>
                </div>
                <span class="max-w-48 truncate font-mono text-xs text-white/85">{effectiveModel()}</span>
              </div>
              <div class="flex items-center justify-between gap-3 rounded-xl bg-white/[0.03] px-3 py-2 ring-1 ring-white/10">
                <div class="min-w-0">
                  <span class="text-[10px] uppercase tracking-widest text-white/40">Welcome tour</span>
                  <p class="mt-0.5 text-[10px] text-white/35">Replay the three-step intro.</p>
                </div>
                <button
                  type="button"
                  onClick={replayOnboarding}
                  class="shrink-0 rounded-lg bg-white/10 px-3 py-1.5 text-[11px] text-white/80 transition hover:bg-white/15 hover:text-white"
                >
                  Replay
                </button>
              </div>
              <div class="space-y-2">
                <p class="text-[10px] uppercase tracking-widest text-white/40">OpenCode</p>
                <p class="-mt-1 text-[11px] text-white/45">
                  {mobile()
                    ? "Standalone chat on this phone uses the OpenCode API directly. Key and model stay on this device."
                    : "The PC backend uses the OpenCode key from its environment or keychain. Use Providers below to manage backend keys."}
                </p>
                <Show when={mobile()}>
                  <OpenCodePanel
                    onChange={(cfg: OpenCodeConfig) => {
                      setLocalModel(cfg.model);
                      setLocalHasKey(!!cfg.apiKey.trim());
                    }}
                  />
                </Show>
              </div>
              <div class="space-y-2">
                <p class="text-[10px] uppercase tracking-widest text-white/40">
                  Connection{mobile() ? " · optional" : ""}
                </p>
                <p class="-mt-1 text-[11px] text-white/45">
                  {mobile()
                    ? bridgeUrl() && bridgeOk()
                      ? "Connected to your PC for voice, tools and local models."
                      : "Pair a PC over the same Wi-Fi for voice and PC tools. Standalone chat works without one."
                    : `Talking to ${bridgeUrl() || "no backend"}.`}
                </p>
                <ConnectionPanel bridge={bridgeUrl()} connected={bridgeOk()} onConnected={(u) => applyBridge(u)} />
              </div>
              <Show when={!mobile()}>
                <div class="space-y-2">
                  <p class="text-[10px] uppercase tracking-widest text-white/40">Providers</p>
                  <p class="-mt-1 text-[11px] text-white/45">Pick a provider, paste its key to save it in the OS keychain. The dot shows a stored key.</p>
                  <CustomProviderPick
                    choices={cloudModels().map((c) => ({ name: c.name, label: c.label, model: c.model }))}
                    current={effectiveModel()}
                    onSelect={(name) => {
                      void sendText(`/model ${name}`);
                      setSettingsOpen(false);
                    }}
                  />
                </div>
              </Show>
              <Show when={!standalone()}>
                <div class="space-y-2">
                  <p class="text-[10px] uppercase tracking-widest text-white/40">Profile</p>
                  <p class="-mt-1 text-[11px] text-white/45">Tell the assistant who you are so replies fit you.</p>
                  <ProfilePanel />
                </div>
                <div class="space-y-2">
                  <p class="text-[10px] uppercase tracking-widest text-white/40">Models</p>
                  <p class="-mt-1 text-[11px] text-white/45">Download the local weights each leg needs into the app cache.</p>
                  <ModelsPanel
                    onActivated={(name) => {
                      setModelCurrent(name);
                      saveModel(name);
                    }}
                  />
                </div>
                <div class="space-y-2">
                  <p class="text-[10px] uppercase tracking-widest text-white/40">Updates</p>
                  <p class="-mt-1 text-[11px] text-white/45">Check the latest GitHub release for a newer app build.</p>
                  <UpdatePanel />
                </div>
              </Show>
              <div class="space-y-2">
                <p class="text-[10px] uppercase tracking-widest text-white/40">Feedback</p>
                <div class="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    title="Open the bug report form on GitHub"
                    onClick={() => void openFeedback("bug")}
                    class="flex flex-col items-center justify-center gap-1.5 rounded-xl bg-white/[0.03] px-3 py-3 text-[11px] text-white/75 ring-1 ring-white/10 transition hover:bg-white/[0.07] hover:text-white"
                  >
                    <svg viewBox="0 0 24 24" class="h-4 w-4" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                      <rect x="6" y="6" width="12" height="12" rx="6" />
                      <path d="M8 9h8M8 13h8M9 5l1 2M15 5l-1 2M4 10h2M18 10h2M4 14h2M18 14h2M9 18l-1 2M15 18l1 2" />
                    </svg>
                    <span>Report a bug</span>
                  </button>
                  <button
                    type="button"
                    title="Open the feature request form on GitHub"
                    onClick={() => void openFeedback("feature")}
                    class="flex flex-col items-center justify-center gap-1.5 rounded-xl bg-white/[0.03] px-3 py-3 text-[11px] text-white/75 ring-1 ring-white/10 transition hover:bg-white/[0.07] hover:text-white"
                  >
                    <svg viewBox="0 0 24 24" class="h-4 w-4" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                      <path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-3.5 10.9c.6.5.9 1.2.9 2v.1h5.2v-.1c0-.8.3-1.5.9-2A6 6 0 0 0 12 3z" />
                    </svg>
                    <span>Request a feature</span>
                  </button>
                </div>
                <p class="-mt-0.5 text-[11px] text-white/45">Opens a GitHub issue form in your browser.</p>
              </div>
            </div>
          </div>
        </div>
      </Show>
    </div>
  );
}
