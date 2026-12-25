import { openUrl } from "@tauri-apps/plugin-opener";
import { For, Show, createEffect, createMemo, createSignal, onCleanup, onMount, type JSX } from "solid-js";
import { BackPanel } from "./components/BackPanel.js";
import { BottomDock, type DockNotice } from "./components/BottomDock.js";
import { ConnectionPanel } from "./components/ConnectionPanel.js";
import { ConnectorsPanel } from "./components/Connectors.js";
import { DitherBg } from "./components/DitherBg.js";
import { AskCard, Greeting, Transcript, suggestTypo, type AgentMode, type BrainMode, type Msg, type Perf } from "./components/Hero.js";
import { Icon, type IconName } from "./components/Icon.js";
import { KbdCombo } from "./components/Kbd.js";
import { MetricsPanel } from "./components/MetricsPanel.js";
import { ModelSelector } from "./components/ModelSelector.js";
import { Onboarding } from "./components/Onboarding.js";
import { OpenCodePanel } from "./components/OpenCodePanel.js";
import { ProjectBar, ProjectStore, type Project } from "./components/Projects.js";
import { ReactVoiceMode } from "./components/ReactVoiceMode.js";
import { SAMPLES, SAMPLE_CONVERSATION, SAMPLE_NAMES } from "./components/samples.js";
import { suggestFollowUps } from "./components/suggestions.js";
import { SettingsPanel } from "./components/SettingsPanel.js";
import { ThemePanel, hydeThemeId, hydeThemeName, modeById, themeLabel, type ModeName, type ThemeId } from "./components/ThemePanel.js";
import { contrastInk, fetchHydeCatalog, hexToRgb, hydeWallpaperUrl, type HydeCatalog } from "./api/hyde.js";
import { WarpOrb } from "./components/WarpOrb.js";
import { TurnSocket, fetchHistory, fetchTitle, getAPI, getBrain, getMetrics, getModel, getToken, isMobile, saveCot, setAPI, stt, switchBrain, switchModel, type Legs, type Metrics, type TurnEvent } from "./api/client.js";
import { OpenCodeClient, OpenCodeStore, type OpenCodeMessage } from "./api/opencode.js";
import { parseCotJson, type CotRun } from "./components/chain-of-thought.js";
import { attachmentBlock, invalidateFileMeta, parseAttachmentBlock } from "./components/artifacts.js";
import { uploadAttachment, type AttachmentRef } from "./api/files.js";
import { LiveRun } from "./components/live-run.js";
import { createRecorder, recordSecs, type Recorder } from "./audio/webaudio.js";

const uid = () => Math.random().toString(16).slice(2, 10);
const newSessionId = () => `ses_${uid()}${uid().slice(0, 2)}`;
// Pinned offline sample session: the whole sample conversation, no backend.
const SAMPLE_SID = "sample";
const SAMPLE_NAME = "Sample conversation";
const FEEDBACK_URLS = {
  bug: "https://github.com/Se00n00/Lumo/issues/new?template=bug_report.yml",
  feature: "https://github.com/Se00n00/Lumo/issues/new?template=feature_request.yml",
} as const;

/** Saved visual mode (dark/light), migrating the legacy theme key. */
function loadMode(): ModeName {
  try {
    const saved = localStorage.getItem("lumo.mode");
    if (saved === "dark" || saved === "light") return saved;
    const legacy = localStorage.getItem("lumo.theme");
    if (legacy === "light") return "light";
  } catch {
    /* storage unavailable */
  }
  return "dark";
}

/** Saved theme id (Dither or hyde:<name>), migrating legacy custom themes. */
function loadTheme(): ThemeId {
  try {
    const saved = localStorage.getItem("lumo.theme");
    if (saved === "dither" || saved === "monotonic") return "dither";
    if (saved === "hyde") return "hyde:";
    if (saved && saved.startsWith("hyde:")) return saved as ThemeId;
  } catch {
    /* storage unavailable */
  }
  return "dither";
}

/** Saved HyDE wallpaper selection inside the chosen HyDE theme. */
function loadHydeWallpaper(): string {
  try {
    return localStorage.getItem("lumo.hydeWallpaper") ?? "";
  } catch {
    return "";
  }
}

/** Whether the first-run welcome tour was already finished or skipped. */
function loadOnboarded(): boolean {
  try {
    return localStorage.getItem("lumo.onboarded") === "1";
  } catch {
    return false;
  }
}

/** First user message -> compact single-line session title. */
function autoSessionTitle(text: string): string {
  const clean = String(text || "").replace(/\s+/g, " ").trim();
  if (!clean) return "New session";
  return clean.length <= 48 ? clean : `${clean.slice(0, 48).trimEnd()}…`;
}

function fmtDur(s: number): string {
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${Math.floor(s % 60)}s`;
  return `${Math.floor(s)}s`;
}

type Recent = { id: string; name: string; ts: number };
type BackPanelId = "metrics" | "theme" | "pair" | "settings" | "models" | "connectors";
type PanelConfig = {
  icon: IconName;
  title: string;
  subtitle: string;
  widthClass: string;
  bodyMaxClass: string;
  outerMaxClass: string;
};

/** Static shell copy and sizing for each inline bottom back panel. */
const PANEL_CONFIG: Record<BackPanelId, PanelConfig> = {
  metrics: {
    icon: "activity",
    title: "Metrics",
    subtitle: "Live resource usage, model route and context window",
    widthClass: "max-w-5xl",
    bodyMaxClass: "max-h-[24rem]",
    outerMaxClass: "max-h-[31rem]",
  },
  theme: {
    icon: "palette",
    title: "Appearance",
    subtitle: "",
    widthClass: "max-w-5xl",
    bodyMaxClass: "max-h-[64vh]",
    outerMaxClass: "max-h-[72vh]",
  },
  pair: {
    icon: "qr-code",
    title: "Pair phone",
    subtitle: "Scan once in Lumo on your phone · same Wi-Fi",
    widthClass: "max-w-2xl",
    bodyMaxClass: "max-h-[70vh]",
    outerMaxClass: "max-h-[78vh]",
  },
  settings: {
    icon: "settings",
    title: "Settings",
    subtitle: "Model, OpenCode, connection and device options",
    widthClass: "max-w-5xl",
    bodyMaxClass: "max-h-[66vh]",
    outerMaxClass: "max-h-[72vh]",
  },
  models: {
    icon: "layers",
    title: "Models",
    subtitle: "Provider and model for the next turn",
    widthClass: "max-w-3xl",
    bodyMaxClass: "max-h-[60vh]",
    outerMaxClass: "max-h-[68vh]",
  },
  connectors: {
    icon: "plug",
    title: "Connectors",
    subtitle: "Apps the agent can use through MCP",
    widthClass: "max-w-6xl",
    bodyMaxClass: "max-h-[58vh]",
    outerMaxClass: "max-h-[66vh]",
  },
};

function storedModel(): string {
  try {
    return localStorage.getItem("lumo.model") ?? "";
  } catch {
    return "";
  }
}

function saveModel(name: string): void {
  try {
    if (name) localStorage.setItem("lumo.model", name);
  } catch {
    /* ignore */
  }
}

type LocalHistory = { title: string; messages: { role: string; content: string }[] };

/** Load one standalone mobile conversation from localStorage. */
function loadLocalHistory(sid: string): LocalHistory | null {
  if (!sid || sid === SAMPLE_SID) return null;
  try {
    const raw = localStorage.getItem(`lumo.history.${sid}`);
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
      .filter((m) => (m.who === "you" || m.who === "agent") && (m.text.trim() || (m.attachments?.length ?? 0) > 0))
      .map((m) => ({
        role: m.who === "you" ? "user" : "assistant",
        content: m.who === "you" ? attachmentBlock(m.text, m.attachments ?? []) : m.text,
      }));
    if (messages.length === 0) {
      localStorage.removeItem(`lumo.history.${sid}`);
      return;
    }
    localStorage.setItem(`lumo.history.${sid}`, JSON.stringify({ title, messages }));
  } catch {
    /* storage full/blocked — keep the in-memory transcript */
  }
}

function loadRecents(): Recent[] {
  const seed: Recent = { id: SAMPLE_SID, name: SAMPLE_NAME, ts: Date.now() };
  try {
    const raw = JSON.parse(localStorage.getItem("lumo.recents") ?? "[]") as Recent[];
    const list = Array.isArray(raw) ? raw.filter((r) => typeof r?.id === "string").slice(0, 20) : [];
    return list.some((r) => r.id === SAMPLE_SID) ? list : [seed, ...list].slice(0, 20);
  } catch {
    return [seed];
  }
}

export function App() {
  const [bridgeUrl, setBridgeUrl] = createSignal(getAPI());
  const [mobile] = createSignal(isMobile());
  const [bridgeOk, setBridgeOk] = createSignal(false);
  const [agentLoaded, setAgentLoaded] = createSignal(false);
  const [missing, setMissing] = createSignal<string[]>([]);
  const [warming, setWarming] = createSignal(false);
  const [warmError, setWarmError] = createSignal("");
  const [sessionId, setSessionId] = createSignal(newSessionId());
  const [sessionName, setSessionName] = createSignal("New session");
  const [cwd, setCwd] = createSignal("/");
  const [msgs, setMsgs] = createSignal<Msg[]>([]);
  const [followUps, setFollowUps] = createSignal<string[]>([]);
  // Composer text lives here so attachments and /dictate can insert into
  // the island's input from the outside.
  const [input, setInput] = createSignal("");
  const [attachments, setAttachments] = createSignal<AttachmentRef[]>([]);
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
  const currentModelInfo = createMemo(() => modelChoices().find((c) => c.name === effectiveModel()));
  const providerName = () => (standalone() ? "OpenCode" : currentModelInfo()?.backend || "provider");
  const currentModelName = () => currentModelInfo()?.label || currentModelInfo()?.model || effectiveModel();
  const [deepSearch, setDeepSearch] = createSignal(false);
  const [think, setThink] = createSignal(false);
  const [codeMode, setCodeMode] = createSignal(false);
  const [autoMode] = createSignal(false);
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
  const [backPanel, setBackPanel] = createSignal<BackPanelId | null>(null);
  const [connectors, setConnectors] = createSignal<string[]>([]);
  const [metrics, setMetrics] = createSignal<Metrics | null>(null);
  const [ctxPct, setCtxPct] = createSignal<{ tokens: number; ctx: number; pct: number } | null>(null);
  const [legs, setLegs] = createSignal<Legs | null>(null);
  const [isTauri, setIsTauri] = createSignal(false);
  const [convOpen, setConvOpen] = createSignal(false);
  const [shortcutsOpen, setShortcutsOpen] = createSignal(false);
  const [recents, setRecents] = createSignal<Recent[]>(loadRecents());
  const [projects, setProjects] = createSignal<Project[]>(ProjectStore.load());
  const [activeProject, setActiveProject] = createSignal<string | null>(ProjectStore.loadActive());
  const [hist, setHist] = createSignal<{ vram: number; gpu: number; cpu: number; ctx: number }[]>([]);
  const [mode, setMode] = createSignal<ModeName>(loadMode());
  const [theme, setTheme] = createSignal<ThemeId>(loadTheme());
  const [hydeCatalog, setHydeCatalog] = createSignal<HydeCatalog | null>(null);
  const [hydeWallpaper, setHydeWallpaper] = createSignal(loadHydeWallpaper());
  const [onboardingOpen, setOnboardingOpen] = createSignal(!loadOnboarded());

  /** Open one back-panel section below the bar, or close it when active. */
  function togglePanel(name: BackPanelId): void {
    setBackPanel((cur) => (cur === name ? null : name));
    if (name === "metrics") void refresh();
    if (name === "theme") void refreshHyde();
  }

  /** Starts a fresh conversation and closes the session dropdown. */
  function newConversation(): void {
    setConvOpen(false);
    void sendText("/new");
  }

  /** Shell metadata for the currently open back panel (null when closed). */
  const openPanel = createMemo(() => {
    const id = backPanel();
    if (!id) return null;
    const meta =
      id === "metrics"
        ? metrics()
          ? "live"
          : "waiting"
        : id === "theme"
          ? `${modeById(mode()).label} · ${themeLabel(theme())}`
          : id === "connectors"
            ? `${connectors().length} enabled`
            : id === "pair"
              ? bridgeOk()
                ? "bridge online"
                : "bridge offline"
              : mobile()
                ? standalone()
                  ? "standalone"
                  : "paired"
                : bridgeOk()
                  ? "connected"
                  : "offline";
    return { id, ...PANEL_CONFIG[id], meta };
  });

  /** Toggle one local connector in the back-panel shelf. */
  function toggleConnector(id: string): void {
    setConnectors((cur) => (cur.includes(id) ? cur.filter((c) => c !== id) : [...cur, id]));
  }

  /** Persist one appearance value without letting storage failures break the UI. */
  function persistAppearance(key: string, value: string): void {
    try {
      localStorage.setItem(key, value);
    } catch {
      /* storage unavailable — keep the in-memory choice */
    }
  }

  /** Apply a visual mode (dark / light). */
  function chooseMode(next: ModeName): void {
    setMode(next);
    persistAppearance("lumo.mode", next);
  }

  /** Apply a theme: Dither or one installed HyDE theme. */
  function chooseTheme(next: ThemeId): void {
    const previous = theme();
    setTheme(next);
    persistAppearance("lumo.mode", mode());
    persistAppearance("lumo.theme", next);
    if (next.startsWith("hyde:")) {
      const catalog = hydeCatalog();
      const entry = catalog?.themes.find((item) => item.name === hydeThemeName(next));
      if (entry && previous !== next) {
        const wall = entry.activeWallpaper || entry.wallpapers[0] || "";
        setHydeWallpaper(wall);
        persistAppearance("lumo.hydeWallpaper", wall);
      }
      if (!catalog) void refreshHyde();
    }
  }

  /** Hydrate the installed HyDE catalog and clamp the active selection to it. */
  async function refreshHyde(): Promise<void> {
    const catalog = await fetchHydeCatalog();
    setHydeCatalog(catalog);
    if (!catalog || catalog.themes.length === 0) return;
    if (!theme().startsWith("hyde:")) return;
    const wanted = hydeThemeName(theme());
    const entry =
      catalog.themes.find((item) => item.name === wanted) ??
      catalog.themes.find((item) => item.name === catalog.active.theme) ??
      catalog.themes[0]!;
    if (theme() !== hydeThemeId(entry.name)) {
      setTheme(hydeThemeId(entry.name));
      persistAppearance("lumo.theme", hydeThemeId(entry.name));
    }
    const storedWall = hydeWallpaper();
    const nextWall = entry.wallpapers.includes(storedWall)
      ? storedWall
      : entry.activeWallpaper || entry.wallpapers[0] || "";
    if (nextWall !== storedWall) {
      setHydeWallpaper(nextWall);
      persistAppearance("lumo.hydeWallpaper", nextWall);
    }
  }

  /** Pick one wallpaper inside the selected HyDE theme. */
  function chooseHydeWallpaper(name: string): void {
    setHydeWallpaper(name);
    persistAppearance("lumo.hydeWallpaper", name);
  }

  /** Resolved HyDE theme + wallpaper for rendering the HyDE theme. */
  const hydeSelected = createMemo(() => {
    if (!theme().startsWith("hyde:")) return null;
    const catalog = hydeCatalog();
    if (!catalog || catalog.themes.length === 0) return null;
    const entry = catalog.themes.find((item) => item.name === hydeThemeName(theme()));
    if (!entry) return null;
    const wallpaper = entry.wallpapers.includes(hydeWallpaper())
      ? hydeWallpaper()
      : entry.activeWallpaper || entry.wallpapers[0] || "";
    return { catalog, entry, wallpaper };
  });

  /** CSS class for the active theme pack (Dither vs HyDE). */
  const themeClass = () => (theme().startsWith("hyde:") ? "theme-hyde" : "theme-dither");

  /** CSS variable overrides carrying the selected HyDE palette + font. */
  const hydeRootStyle = createMemo((): JSX.CSSProperties | undefined => {
    if (!theme().startsWith("hyde:")) return undefined;
    const selected = hydeSelected();
    if (!selected) return undefined;
    const { palette, font } = selected.entry;
    const [r, g, b] = hexToRgb(palette.accent);
    const light = mode() === "light";
    const ink = contrastInk(palette.accent);
    const fontStack = `"${font.replace(/"/g, "")}", "JetBrains Mono", ui-monospace, monospace`;
    return {
      "--ui-font": fontStack,
      "--ui-accent": palette.accent,
      "--ui-accent-ink": ink,
      "--ui-accent-soft": `rgba(${r}, ${g}, ${b}, ${light ? 0.12 : 0.18})`,
      "--ui-accent-softer": `rgba(${r}, ${g}, ${b}, ${light ? 0.06 : 0.09})`,
      "--ui-accent-ring": `rgba(${r}, ${g}, ${b}, ${light ? 0.5 : 0.62})`,
      "--ui-accent-border": `rgba(${r}, ${g}, ${b}, ${light ? 0.42 : 0.52})`,
      "--ui-accent-text": light ? palette.accent : palette.accent2,
      "--bp-accent": palette.accent,
      "--bp-accent-rgb": `${r}, ${g}, ${b}`,
      "--bp-accent-ink": ink,
      "--hyde-bg": palette.background,
      "--hyde-fg": palette.foreground,
    } as JSX.CSSProperties;
  });

  /** Close the welcome tour and remember it so it only auto-opens once. */
  function finishOnboarding(): void {
    setOnboardingOpen(false);
    try {
      localStorage.setItem("lumo.onboarded", "1");
    } catch {
      /* storage unavailable — still closed for this session */
    }
  }

  /** Leave the tour and open the key settings it pointed at. */
  function openSettingsFromOnboarding(): void {
    finishOnboarding();
    setBackPanel("settings");
  }

  /** Reopen the welcome tour from the Settings panel. */
  function replayOnboarding(): void {
    setBackPanel(null);
    setOnboardingOpen(true);
  }

  function toggleMode(): void {
    chooseMode(mode() === "light" ? "dark" : "light");
  }

  function touchRecent(id: string, name: string): void {
    setRecents((rs) => {
      const next = [{ id, name, ts: Date.now() }, ...rs.filter((r) => r.id !== id)].slice(0, 20);
      try {
        localStorage.setItem("lumo.recents", JSON.stringify(next));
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
    followStream = true;
    setFollowUps([]);
    if (id === sessionId() && msgs().length > 0) return;
    setSessionId(id);
    setMsgs([]);
    setAttachments([]);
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
      else if (await w.isFullscreen()) {
        await w.setFullscreen(false);
      } else if (await w.isMaximized()) await w.unmaximize();
      else await w.maximize();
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
      setBackPanel(null);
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
      newConversation();
      return;
    }
    if (isTypingTarget()) return;
    if (e.key === "t" || e.key === "T") {
      void startDictate();
      return;
    }
    if (e.key === "e" || e.key === "E") {
      togglePanel("metrics");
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
  // Live chain-of-thought card: placeholder message id + streamed run snapshot.
  const [liveCotId, setLiveCotId] = createSignal<string | null>(null);
  const [liveRun, setLiveRun] = createSignal<CotRun | null>(null);
  const [liveSpeak, setLiveSpeak] = createSignal(0);
  let liveTracker: LiveRun | null = null;
  let liveCotSid = "";
  let livePinnedOnce = false;
  let scrollQueued = false;
  let followStream = true;

  function push(who: Msg["who"], text: string, attachments?: AttachmentRef[]): string {
    const id = uid();
    const item: Msg = attachments && attachments.length > 0 ? { id, who, text, attachments } : { id, who, text };
    setMsgs((m) => [...m, item]);
    return id;
  }

  /** Most recent user utterance in the transcript. */
  function lastUserText(): string {
    const list = msgs();
    for (let i = list.length - 1; i >= 0; i--) {
      if (list[i]!.who === "you") return list[i]!.text;
    }
    return "";
  }

  /** Start the live chain-of-thought card right after the user's question. */
  function beginLiveRun(text: string): void {
    setFollowUps([]);
    const id = uid();
    setMsgs((ms) => [...ms, { id, who: "cot", text: "" }]);
    setLiveCotId(id);
    setLiveRun(null);
    setLiveSpeak(0);
    livePinnedOnce = false;
    liveCotSid = sessionId();
    liveTracker = new LiveRun(text);
  }

  /** True while the live run is executing and the agent has not started speaking. */
  const livePinned = () =>
    !!liveCotId() && liveRun()?.state === "running" && phase() !== "streaming";

  /** Bring the newly visible executing chain-of-thought card to its sticky top slot once. */
  function pinLiveCot(): void {
    try {
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          try {
            const cont = document.getElementById("hero-scroll");
            const live = cont?.querySelector<HTMLElement>('[data-live-cot="true"]');
            if (!cont || !live) return;
            const c = cont.getBoundingClientRect();
            const r = live.getBoundingClientRect();
            const delta = r.top - c.top - 52;
            if (Math.abs(delta) > 2) cont.scrollTop += delta;
          } catch {
            /* ignore */
          }
        });
      });
    } catch {
      /* ignore */
    }
  }

  /** Push a fresh run snapshot to the live card after a harness event. */
  function publishLiveRun(): void {
    if (!liveTracker || !liveTracker.hasContent()) return;
    setLiveRun(liveTracker.snapshot());
    if (!livePinnedOnce) {
      livePinnedOnce = true;
      pinLiveCot();
    }
  }

  /** Freeze the live card into a normal message, or drop an empty placeholder. */
  function finishLiveRun(state: "done" | "stopped"): void {
    const id = liveCotId();
    const tracker = liveTracker;
    liveTracker = null;
    if (!id) {
      setLiveRun(null);
      return;
    }
    if (tracker && tracker.hasContent()) {
      tracker.finish(state);
      const snap = tracker.snapshot();
      setMsgs((ms) => ms.map((m) => (m.id === id ? { ...m, run: snap } : m)));
      const sid = liveCotSid || sessionId();
      if (sid && sid !== SAMPLE_SID) void saveCot(sid, snap);
    } else {
      setMsgs((ms) => ms.filter((m) => m.id !== id));
    }
    setLiveRun(null);
    setLiveCotId(null);
    liveCotSid = "";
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

  /** Follow the answer only while the reader is at the bottom of the chat. */
  function syncFollowStream(): void {
    try {
      const el = document.getElementById("hero-scroll");
      if (!el) return;
      const gap = el.scrollHeight - el.scrollTop - el.clientHeight;
      followStream = gap <= 56;
    } catch {
      /* ignore */
    }
  }

  /** Scroll after Solid flushes the pushed message to the DOM while following. */
  function scrollAfterPush(): void {
    try {
      requestAnimationFrame(() =>
        requestAnimationFrame(() => {
          if (followStream) scrollToEnd();
        }),
      );
    } catch {
      /* ignore */
    }
  }

  /** Throttled follow-scroll for the live token stream (one layout per frame). */
  function scrollLive(): void {
    if (!followStream || scrollQueued) return;
    scrollQueued = true;
    try {
      requestAnimationFrame(() => {
        scrollQueued = false;
        if (followStream) scrollToEnd();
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
      if (role === "user") {
        const parsed = parseAttachmentBlock(text);
        out.push({
          id: uid(),
          who: "you",
          text: parsed.text,
          ...(parsed.attachments.length > 0 ? { attachments: parsed.attachments } : {}),
        });
      } else if (role === "assistant") out.push({ id: uid(), who: "agent", text });
      else if (role === "cot") {
        const run = parseCotJson(text);
        if (run) {
          out.push({ id: uid(), who: "cot", text: "", run });
          continue;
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
        if (liveTracker) {
          liveTracker.thinking(e.text, !!e.append);
          publishLiveRun();
        } else {
          push("sys", e.text.slice(0, 400));
          scrollLive();
        }
      }
    } else if (e.event === "token") {
      setPhase("streaming");
      const piece = String((e as unknown as { piece?: unknown }).piece ?? "");
      if (!piece) return;
      if (liveTracker && liveSpeak() === 0) setLiveSpeak(1);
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
      if (liveTracker) {
        liveTracker.action(a);
        publishLiveRun();
      } else {
        push("sys", `tool: ${String(a.action ?? a.op ?? a.tool ?? "run")} ${JSON.stringify(a).slice(0, 220)}`);
        scrollLive();
      }
    } else if (e.event === "observation") {
      const observation = String((e as { observation: string }).observation ?? "");
      if (liveTracker) {
        liveTracker.observation(observation);
        publishLiveRun();
      } else {
        push("sys", observation.slice(0, 800));
        scrollLive();
      }
    } else if (e.event === "deny") {
      const reason = String((e as { reason?: string }).reason ?? "blocked");
      if (liveTracker) {
        liveTracker.deny(reason);
        publishLiveRun();
      } else {
        push("sys", `denied: ${reason}`);
        scrollLive();
      }
    } else if (e.event === "chat") {
      invalidateFileMeta();
      const reply = String((e as { reply: string }).reply ?? "");
      const sid = streamId();
      finishLiveRun("done");
      setStreamId(null);
      if (sid && reply.trim()) {
        // The live bubble already holds the streamed draft — swap in the
        // final reply instead of pushing a second bubble.
        setMsgs((ms) => ms.map((m) => (m.id === sid ? { ...m, text: reply } : m)));
      } else if (reply.trim()) {
        push("agent", reply);
      }
      const finalText = reply.trim() || (sid ? msgs().find((m) => m.id === sid)?.text?.trim() ?? "" : "");
      setFollowUps(suggestFollowUps(lastUserText(), finalText));
      setPhase("idle");
      setBusy(false);
      scrollAfterPush();
    } else if (e.event === "summary") {
      // Summary re-sends the final chat reply for bookkeeping — never
      // render it, or every turn shows twice.
      finishLiveRun("done");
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
      setFollowUps([]);
      finishLiveRun("stopped");
      push("err", `stuck: ${String((e as { reason: string }).reason ?? "")}`);
      endStream();
      setBusy(false);
      setPhase("idle");
      scrollAfterPush();
    } else if (e.event === "error") {
      setFollowUps([]);
      finishLiveRun("stopped");
      push("err", String((e as { message: string }).message ?? "error"));
      endStream();
      setBusy(false);
      setPhase("idle");
      scrollAfterPush();
    } else if (e.event === "cancelled") {
      setFollowUps([]);
      finishLiveRun("stopped");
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
        finishLiveRun("stopped");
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
    followStream = true;
    setFollowUps([]);
    const qid = push("you", text);
    setInput("");
    setBusy(true);
    setPhase("working");
    if (sessionName() === "New session" || !sessionName().trim()) {
      setSessionName(autoSessionTitle(text));
    }
    touchRecent(sessionId(), sessionName());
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
        content: "You are Lumo, a concise, helpful assistant. Answer clearly in plain markdown and stay focused on the user's request.",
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
        const answer = reply.text.trim();
        push("agent", answer);
        setFollowUps(suggestFollowUps(text, answer));
        setPhase("idle");
        scrollAfterPush();
      } else {
        push("err", `OpenCode: ${reply.error || "request failed"}`);
        setFollowUps([]);
        setPhase("idle");
        scrollAfterPush();
      }
      saveLocalHistory(sid, sessionName(), msgs());
    } catch (err) {
      if (seq !== localTurnSeq) return;
      push("err", `OpenCode: ${err instanceof Error ? err.message : String(err)}`);
      setFollowUps([]);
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
    const attached = attachments();
    if ((!text && attached.length === 0) || busy()) return;
    followStream = true;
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
    setFollowUps([]);
    const outgoing = attachmentBlock(text, attached);
    const tagged = withDirectives(outgoing);
    const qid = push("you", text, attached);
    beginLiveRun(outgoing);
    setInput("");
    setAttachments([]);
    setBusy(true);
    setPhase("working");
    if (sessionName() === "New session" || !sessionName().trim()) {
      setSessionName(autoSessionTitle(text || attached[0]?.name || "New session"));
    }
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

  async function attachFile(f: File): Promise<void> {
    if (!standalone() && getAPI()) {
      const ref = await uploadAttachment(f, sessionId());
      if (ref) {
        setAttachments((list) => [...list, ref]);
        return;
      }
      push("err", `could not upload ${f.name}`);
      return;
    }
    try {
      const text = (await f.text()).slice(0, 4000);
      setInput((v) => `${v}${v.trim() ? "\n\n" : ""}[file: ${f.name}]\n${text}`);
      push("sys", `attached ${f.name} (${Math.min(f.size, 4000)} chars into composer)`);
    } catch {
      push("err", `could not read ${f.name}`);
    }
  }

  function removeAttachment(id: string): void {
    setAttachments((list) => list.filter((a) => a.id !== id));
  }

  function editPath(path: string): void {
    setInput(`Edit ${path}: `);
    try {
      requestAnimationFrame(() =>
        document.querySelector<HTMLTextAreaElement>('textarea[placeholder="Ask, build, research anything"]')?.focus(),
      );
    } catch {
      /* focus optional */
    }
  }

  async function runCommand(line: string): Promise<void> {
    const [cmd, ...rest] = line.split(/\s+/);
    const arg = rest.join(" ").trim();
    setInput("");
    if (cmd === "/new") {
      setFollowUps([]);
      const sid = newSessionId();
      setSessionId(sid);
      setSessionName("New session");
      setMsgs([]);
      setAttachments([]);
      setStreamId(null);
      touchRecent(sid, "New session");
      if (activeProject()) addCurrentToProject(activeProject()!);
    } else if (cmd === "/clear") {
      setFollowUps([]);
      setMsgs([]);
      setAttachments([]);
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
    let host = url;
    try {
      host = new URL(url).hostname.replace(/^www\./, "");
    } catch {
      /* keep raw URL */
    }
    const ref: AttachmentRef = { id: `url:${url}`, kind: "url", name: host, url };
    setAttachments((list) => (list.some((a) => a.id === ref.id) ? list : [...list, ref]));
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
        const clean = text.trim();
        if (!clean) return;
        if (/^https?:\/\/\S+$/i.test(clean)) attachUrl(clean);
        else setInput((v) => `${v}${v.trim() ? "\n" : ""}${text.slice(0, 4000)}`);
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
    // Defer history loading until after the first render pass, otherwise
    // the initial Show/transcript effects swallow the restored messages.
    if (restoredSid) window.setTimeout(() => void switchRecent(restoredSid), 0);
    window.addEventListener("wheel", noZoomWheel, { passive: false });
    window.addEventListener("keydown", noZoomKeys);
    window.addEventListener("keydown", onGlobalKeys);
    if (getAPI()) {
      void refresh();
      void refreshHyde();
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
    document.title = `Lumo — ${sessionName()}`;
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
        onAction: () => setBackPanel("settings"),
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
        onAction: () => setBackPanel("settings"),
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
          onAllow={() => answerConfirm(true)}
          onDeny={() => answerConfirm(false)}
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
          compact={hasReal()}
          brainMode={brain()}
          onToggleBrain={() => void toggleBrain()}
          perf={perf()}
          onPerf={setPerf}
          models={modelChoices().map((c) => ({ name: c.name, label: c.label }))}
          modelCurrent={effectiveModel()}
          providerLabel={providerName()}
          modelLabel={currentModelName()}
          onOpenModel={() => togglePanel("models")}
          onModelSelect={(name) => void sendText(`/model ${name}`)}
          onAttach={(f) => void attachFile(f)}
          onAttachUrl={attachUrl}
          attachments={attachments()}
          onRemoveAttachment={removeAttachment}
          onInsertTemplate={insertTemplate}
          onPasteClipboard={() => void pasteClipboard()}
          ctx={ctxPct()}
          sessionLabel={sessionName()}
          voiceEnabled={bridgeOk()}
          standalone={standalone()}
          onOpenConnectors={() => togglePanel("connectors")}
          connectorCount={connectors().length}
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
      class={`app-shell flex h-[100dvh] w-screen flex-col overflow-hidden ${themeClass()} ${
        mode() === "light" ? "theme-light" : "mode-dark"
      }`}
      style={hydeRootStyle()}
    >
      <div class="stage flex min-h-0 w-full flex-1 overflow-hidden rounded-none">
        <section
          class="hero relative flex min-h-0 flex-1 flex-col overflow-hidden rounded-none ring-1 ring-black"
          onClick={() => {
            if (backPanel()) setBackPanel(null);
          }}
        >
        <Show when={theme() === "dither"}>
          <DitherBg scrollId="hero-scroll" light={mode() === "light"} />
        </Show>
        <Show when={theme().startsWith("hyde:")}>
          <div
            class="theme-wallpaper theme-wallpaper-hyde"
            style={{
              "background-image": hydeSelected()
                ? `url("${hydeWallpaperUrl(hydeSelected()!.entry.name, hydeSelected()!.wallpaper)}")`
                : undefined,
            }}
            aria-hidden="true"
          />
        </Show>
        {/* Full-width top band uses the same eraser as chat: clean upper stage. */}
        <Show when={theme() === "dither"}>
          <div aria-hidden="true" data-erase="" data-erase-pad="0" data-erase-strength="3" class="pointer-events-none absolute inset-x-0 top-0 h-[200px]" />
        </Show>

        <div
          id="hero-scroll"
          class="thin-scroll relative z-10 min-h-0 flex-1 overflow-y-auto"
          onScroll={syncFollowStream}
        >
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
                <Transcript
                  msgs={chatMsgs()}
                  cwd={cwd()}
                  onEditPath={editPath}
                  liveCotId={liveCotId()}
                  liveRun={liveRun()}
                  liveCollapse={liveSpeak()}
                  liveSticky={livePinned()}
                  onCancel={stopTurn}
                />
              </div>
            </Show>
            <div aria-hidden="true" class="mx-auto w-full max-w-4xl px-6" style={{ height: "55vh" }} />
          </Show>
        </div>

        <Show when={hasReal()}>
          <div aria-hidden="true" class="scroll-top-blur pointer-events-none absolute inset-x-0 top-0 z-20 h-16 sm:h-20" />
        </Show>

        <Show when={hasReal() && !voiceMode()}>
          <div class="relative z-10 shrink-0 px-3 pb-[max(0.5rem,env(safe-area-inset-bottom))] sm:px-6 sm:pb-3 md:mx-auto md:w-full md:max-w-4xl md:px-0">
            <Show when={!busy() && recState() === null && followUps().length > 0}>
              <div class="chat-suggestions" role="group" aria-label="Suggested next messages">
                <For each={followUps()}>
                  {(s) => (
                    <button
                      type="button"
                      class="chat-suggestion"
                      onClick={(e) => {
                        e.stopPropagation();
                        void sendText(s);
                      }}
                    >
                      {s}
                    </button>
                  )}
                </For>
              </div>
            </Show>
            {composer()}
          </div>
        </Show>

        <Show when={voiceMode()}>
          <div class="pointer-events-none absolute inset-x-0 bottom-0 z-30 flex flex-col">
            <Show when={dockNotices().length > 0 || !!confirmAction()}>
              <div class="pointer-events-auto mx-auto w-full max-w-3xl px-3 pb-2">
                <BottomDock
                  notices={dockNotices()}
                  permission={confirmAction()}
                  onAllow={() => answerConfirm(true)}
                  onDeny={() => answerConfirm(false)}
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
          class={`order-2 overflow-hidden transition-all duration-500 ease-out ${
            openPanel() ? `${openPanel()!.outerMaxClass} opacity-100` : "max-h-0 opacity-0"
          }`}
        >
          <Show when={openPanel()}>
            {(p) => (
              <BackPanel
                icon={p().icon}
                title={p().title}
                meta={p().meta}
                subtitle={p().subtitle}
                widthClass={p().widthClass}
                bodyMaxClass={p().bodyMaxClass}
                bare={backPanel() === "theme"}
                onClose={() => setBackPanel(null)}
              >
                <Show when={backPanel() === "metrics"}>
                  <MetricsPanel hist={hist()} metrics={metrics()} ctx={ctxPct()} legs={legs()} />
                </Show>
                <Show when={backPanel() === "theme"}>
                  <ThemePanel
                    mode={mode()}
                    theme={theme()}
                    onTheme={chooseTheme}
                    hydeCatalog={hydeCatalog()}
                    hydeWallpaper={hydeWallpaper()}
                    onHydeWallpaper={chooseHydeWallpaper}
                  />
                </Show>
                <Show when={backPanel() === "pair" && !mobile()}>
                  <div class="bp-card p-4 sm:p-5">
                    <ConnectionPanel bridge={bridgeUrl()} connected={bridgeOk()} onConnected={(u) => applyBridge(u)} />
                  </div>
                </Show>
                <Show when={backPanel() === "settings"}>
                  <SettingsPanel
                    mobile={mobile()}
                    standalone={standalone()}
                    model={effectiveModel()}
                    bridgeUrl={bridgeUrl()}
                    bridgeConnected={bridgeOk()}
                    onReplayOnboarding={replayOnboarding}
                    onConnected={(u) => applyBridge(u)}
                    onOpenCodeChange={(cfg) => {
                      setLocalModel(cfg.model);
                      setLocalHasKey(!!cfg.apiKey.trim());
                    }}
                    onModelActivated={(name) => {
                      setModelCurrent(name);
                      saveModel(name);
                    }}
                    onFeedback={(kind) => void openFeedback(kind)}
                  />
                </Show>
                <Show when={backPanel() === "models"}>
                  <div class="bp-card p-4 sm:p-5">
                    <div class="mb-3 flex flex-wrap items-baseline justify-between gap-2">
                      <div class="min-w-0">
                        <p class="bp-label">Active provider & model</p>
                        <p class="mt-1 truncate font-mono text-sm text-white/90">
                          {providerName()} · {currentModelName()}
                        </p>
                      </div>
                      <p class="bp-caption">{standalone() ? "Standalone OpenCode" : "Click to select"}</p>
                    </div>
                    <Show
                      when={!standalone()}
                      fallback={
                        <OpenCodePanel
                          onChange={(cfg) => {
                            setLocalModel(cfg.model);
                            setLocalHasKey(!!cfg.apiKey.trim());
                          }}
                        />
                      }
                    >
                      <ModelSelector
                        current={effectiveModel()}
                        onActivated={(name) => {
                          setModelCurrent(name);
                          saveModel(name);
                        }}
                      />
                    </Show>
                  </div>
                </Show>
                <Show when={backPanel() === "connectors"}>
                  <ConnectorsPanel enabled={connectors()} onToggle={toggleConnector} />
                </Show>
              </BackPanel>
            )}
          </Show>
        </div>
        <div class="winbar order-1 flex h-[calc(3.1rem+env(safe-area-inset-top))] shrink-0 items-center justify-between px-2.5 pt-[env(safe-area-inset-top)] text-white/60 sm:h-10 sm:px-2 sm:pt-0">
        <div class="flex min-w-0 items-center gap-1.5 sm:gap-2">
          <button
            title={backPanel() === "metrics" ? "Collapse metrics panel" : "Open metrics panel"}
            aria-label={backPanel() === "metrics" ? "Collapse metrics panel" : "Open metrics panel"}
            aria-expanded={backPanel() === "metrics"}
            onClick={() => togglePanel("metrics")}
            class={`winbar-btn flex h-9 w-9 shrink-0 items-center justify-center rounded-full transition-colors duration-200 hover:bg-white/10 hover:text-white sm:h-8 sm:w-8 ${
              backPanel() === "metrics" ? "bg-white/10 text-white" : "text-white/70"
            }`}
          >
            <Icon name="activity" />
          </button>
          <button
            title={mode() === "light" ? "Switch to dark" : "Switch to light"}
            aria-label="Toggle dark / light mode"
            onClick={toggleMode}
            class="winbar-btn flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-white/70 transition-colors duration-200 hover:bg-white/10 hover:text-white max-sm:hidden sm:h-8 sm:w-8"
          >
            <Icon name={mode() === "light" ? "moon" : "sun"} />
          </button>
          <button
            title="Appearance — themes"
            aria-label="Open appearance panel"
            aria-expanded={backPanel() === "theme"}
            onClick={() => togglePanel("theme")}
            class={`winbar-btn flex h-9 w-9 shrink-0 items-center justify-center rounded-full transition-colors duration-200 hover:bg-white/10 hover:text-white sm:h-8 sm:w-8 ${
              backPanel() === "theme" ? "bg-white/10 text-white" : "text-white/70"
            }`}
          >
            <Icon name="palette" />
          </button>
          <button
            title={`Connectors${connectors().length > 0 ? ` — ${connectors().length} enabled` : ""}`}
            aria-label="Open apps and connectors panel"
            aria-expanded={backPanel() === "connectors"}
            onClick={() => togglePanel("connectors")}
            class={`winbar-btn relative flex h-9 w-9 shrink-0 items-center justify-center rounded-full transition-colors duration-200 hover:bg-white/10 hover:text-white sm:h-8 sm:w-8 ${
              backPanel() === "connectors" ? "bg-white/10 text-white" : "text-white/70"
            }`}
          >
            <Icon name="plug" />
            <Show when={connectors().length > 0}>
              <span class="absolute -right-0.5 -top-0.5 flex h-3.5 min-w-3.5 items-center justify-center rounded-full bg-sky-400 px-1 font-mono text-[8px] font-semibold leading-none text-slate-950">
                {connectors().length}
              </span>
            </Show>
          </button>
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
          <button
            title="New conversation"
            aria-label="New conversation"
            onClick={newConversation}
            class="winbar-btn flex h-9 w-9 shrink-0 items-center justify-center rounded-full transition-colors duration-200 hover:bg-white/10 hover:text-white sm:h-8 sm:w-8"
          >
            <Icon name="message-square-plus" />
          </button>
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
                  <button onClick={newConversation} class="rounded-lg bg-white/10 px-2 py-0.5 text-[11px] text-white/70 hover:bg-white/20">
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
              aria-label="Open phone pairing panel"
              aria-expanded={backPanel() === "pair"}
              onClick={() => togglePanel("pair")}
              class={`winbar-btn flex h-9 w-9 shrink-0 items-center justify-center rounded-full transition-colors duration-200 hover:bg-white/10 hover:text-white sm:h-8 sm:w-8 ${
                backPanel() === "pair" ? "bg-white/10 text-white" : "text-white/70"
              }`}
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
            aria-expanded={backPanel() === "settings"}
            onClick={() => togglePanel("settings")}
            class={`winbar-btn flex h-9 min-w-9 shrink-0 items-center gap-1.5 rounded-full px-2 transition-colors duration-200 hover:bg-white/10 hover:text-white sm:h-8 sm:min-w-8 sm:px-1.5 ${
              backPanel() === "settings" ? "bg-white/10 text-white" : "text-white/70"
            }`}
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
      <Show when={onboardingOpen()}>
        <Onboarding
          mobile={mobile()}
          hasKey={localHasKey()}
          mode={mode()}
          theme={theme()}
          onTheme={chooseTheme}
          hydeCatalog={hydeCatalog()}
          onOpenSettings={openSettingsFromOnboarding}
          onDone={finishOnboarding}
        />
      </Show>
    </div>
  );
}
