/**
 * Chain-of-thought card styled as a live multi-agent run (Solid port of the
 * affectUI "Multi-Agent Run" component: leads, subagents, status, clock).
 *
 * Contract: `CotRun` is plain JSON so a finished run can be stored in history
 * `role: "cot"`; `ChainOfThoughtThread` also adapts legacy flat `steps`.
 * Data-driven only — no storage, no backend calls. Used by Hero.tsx and
 * app.tsx through a live `LiveRun` tracker.
 */
import { For, Index, Show, createEffect, createMemo, createSignal, onCleanup, onMount } from "solid-js";
import type { JSX } from "solid-js";

export type CotStatus = "complete" | "active" | "pending";

/** Legacy flat step shape kept so older `role: "cot"` history still renders. */
export type CotStepData =
  | { kind: "search"; label: string; status: CotStatus; results: string[] }
  | { kind: "image"; label: string; status: CotStatus; src: string; alt: string; caption: string }
  | { kind: "text"; label: string; status: CotStatus };

export type CotTone = "blue" | "violet" | "amber" | "emerald" | "rose" | "cyan" | "slate";
export type RunAgentState = "queued" | "working" | "done";
export type RunState = "running" | "done" | "stopped";

export type RunAgent = {
  id: string;
  name: string;
  task?: string;
  state?: RunAgentState;
  tone?: CotTone;
  kind?: "thought" | "tool" | "handoff" | "other";
};

export type RunLead = {
  id: string;
  name: string;
  tone?: CotTone;
};

export type AgentRun = {
  id: string;
  title: string;
  lead: RunLead;
  agents: RunAgent[];
  result?: string;
};

export type RunStat = {
  label: string;
  value: string;
  icon?: "time" | "finished" | "tokens";
};

export type CotRun = {
  title: string;
  runs: AgentRun[];
  state?: RunState;
  startedAt?: number;
  endedAt?: number;
  stats?: RunStat[];
  height?: number;
};

let cotCardSeq = 0;

/** True for rows that represent reasoning rather than a tool call. */
function agentKind(agent: RunAgent, run: AgentRun): "thought" | "tool" | "handoff" | "other" {
  if (agent.kind) return agent.kind;
  const name = String(agent.name || "").toLowerCase();
  if (name === "thinking" || name === "reasoning" || name === "thought" || name === "think") return "thought";
  if (name === "policy") return "other";
  const lead = String(run.lead?.name || "").toLowerCase();
  if (lead && name === lead) return "handoff";
  return "tool";
}

/** Count label with singular/plural noun (3 tools, 1 tool). */
function plural(n: number, one: string, many: string): string {
  return `${n} ${n === 1 ? one : many}`;
}

const TONES: CotTone[] = ["blue", "violet", "amber", "emerald", "rose", "cyan"];
const TONE_BY_KEY: [string, CotTone][] = [
  ["browser", "blue"],
  ["search", "blue"],
  ["open", "blue"],
  ["web", "blue"],
  ["plan", "violet"],
  ["think", "violet"],
  ["todo", "violet"],
  ["shell", "emerald"],
  ["command", "emerald"],
  ["grep", "emerald"],
  ["python", "emerald"],
  ["computer", "amber"],
  ["screen", "amber"],
  ["click", "amber"],
  ["write", "cyan"],
  ["read", "cyan"],
  ["file", "cyan"],
];

/** Stable visual tone for an agent or lead, derived from its name. */
export function toneFor(name: string, given?: CotTone): CotTone {
  if (given) return given;
  const key = String(name || "").toLowerCase();
  for (const [needle, tone] of TONE_BY_KEY) {
    if (key.includes(needle)) return tone;
  }
  let hash = 0;
  for (let i = 0; i < key.length; i++) hash = (hash * 31 + key.charCodeAt(i)) >>> 0;
  return TONES[hash % TONES.length]!;
}

/** First glyph shown inside an agent's avatar circle. */
function glyphFor(name: string): string {
  const match = String(name || "").trim().match(/[\p{L}\p{N}]/u);
  return match ? match[0].toUpperCase() : "A";
}

/** Format a duration the way the run footer shows it (4.0s, 1m 05s). */
export function formatRunTime(ms: number): string {
  const safe = Math.max(0, ms);
  if (safe < 60_000) return `${(safe / 1000).toFixed(1)}s`;
  const mins = Math.floor(safe / 60_000);
  const secs = Math.floor((safe % 60_000) / 1000);
  return `${mins}m ${secs}s`;
}

/** Adapter: render an old flat chain-of-thought step list as one run. */
export function runFromSteps(steps: CotStepData[], title = "Chain of thought"): CotRun {
  const agents: RunAgent[] = steps.map((step, index) => ({
    id: `legacy-${index}`,
    name: step.kind === "search" ? "search" : step.kind === "image" ? "vision" : "reasoning",
    task: step.label,
    state: step.status === "complete" ? "done" : step.status === "active" ? "working" : "queued",
    kind: step.kind === "text" ? "thought" : "tool",
  }));
  return {
    title,
    state: agents.some((agent) => agent.state === "working") ? "running" : "done",
    runs: [
      {
        id: "legacy",
        title: "Reasoning",
        lead: { id: "agent", name: "agent", tone: "violet" },
        agents,
      },
    ],
  };
}

/** Parse one stored `role: "cot"` message into a run, or null when invalid. */
export function parseCotJson(text: string): CotRun | null {
  try {
    const parsed = JSON.parse(text) as CotRun | CotStepData[];
    if (Array.isArray(parsed)) return parsed.length > 0 ? runFromSteps(parsed) : null;
    if (parsed && typeof parsed === "object" && Array.isArray(parsed.runs)) {
      return parsed.runs.length > 0 || parsed.title ? parsed : null;
    }
  } catch {
    /* not a run payload — caller falls back to a system line */
  }
  return null;
}

function ChevronIcon(): JSX.Element {
  return (
    <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M4 6l4 4 4-4" />
    </svg>
  );
}

function CheckIcon(): JSX.Element {
  return (
    <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M3.5 8.5l3 3 6-7" />
    </svg>
  );
}

function ClockIcon(): JSX.Element {
  return (
    <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <circle cx="8" cy="8" r="5.6" />
      <path d="M8 4.8V8l2.2 1.4" />
    </svg>
  );
}

function FinishedIcon(): JSX.Element {
  return (
    <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <circle cx="8" cy="8" r="5.6" />
      <path d="M5.4 8.2l1.8 1.8 3.4-3.9" />
    </svg>
  );
}

function TokensIcon(): JSX.Element {
  return (
    <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <ellipse cx="8" cy="4.2" rx="4.6" ry="2" />
      <path d="M3.4 4.2v3.6c0 1.1 2.1 2 4.6 2s4.6-.9 4.6-2V4.2" />
      <path d="M3.4 7.8v3.6c0 1.1 2.1 2 4.6 2s4.6-.9 4.6-2V7.8" />
    </svg>
  );
}

function StatIcon(props: { kind: "time" | "finished" | "tokens" }): JSX.Element {
  return (
    <Show when={props.kind === "time"} fallback={<Show when={props.kind === "finished"} fallback={<TokensIcon />}><FinishedIcon /></Show>}>
      <ClockIcon />
    </Show>
  );
}

/** Small avatar circle: tinted initials stand in for model/agent logos. */
function AgentAvatar(props: { name: string; tone?: CotTone; size: "lead" | "agent" }): JSX.Element {
  const tone = () => toneFor(props.name, props.tone);
  return (
    <span class="cot-avatar" data-tone={tone()} data-size={props.size} aria-hidden="true">
      {glyphFor(props.name)}
    </span>
  );
}

/** Right-hand status mark: spinner, check, stop mark or hollow queue dot. */
function StatusMark(props: { state: RunAgentState; stopped: boolean }): JSX.Element {
  const done = () => props.state === "done";
  const working = () => props.state === "working" && !props.stopped;
  return (
    <span class="cot-status" aria-hidden="true">
      <Show when={done()}>
        <span class="cot-check">
          <CheckIcon />
        </span>
      </Show>
      <Show when={working()}>
        <span class="cot-spinner" />
      </Show>
      <Show when={props.stopped && props.state === "working"}>
        <span class="cot-stopmark">
          <svg viewBox="0 0 12 12" fill="currentColor" aria-hidden="true">
            <rect x="2.5" y="2.5" width="7" height="7" rx="1.4" />
          </svg>
        </span>
      </Show>
      <Show when={props.state === "queued"}>
        <span class="cot-queue" />
      </Show>
    </span>
  );
}

function statusWord(state: RunAgentState, stopped: boolean): string {
  if (state === "done") return "done";
  if (state === "working") return stopped ? "stopped" : "at work";
  return "queued";
}

/** One lead block: foldable header + its subagent rows on the tree rail. */
function LeadBlock(props: { run: AgentRun; index: number; state: RunState; open: boolean; onToggle: () => void }): JSX.Element {
  const run = () => props.run;
  const leadDone = () => run().agents.length > 0 && run().agents.every((agent) => (agent.state ?? "queued") === "done");
  const working = () => run().agents.filter((agent) => (agent.state ?? "queued") === "working").length;
  const showPill = () => props.state === "running" && working() > 0;
  const subtitle = () => (run().result && leadDone() ? run().result : `${run().lead.name} leads ${run().agents.length} subagent${run().agents.length === 1 ? "" : "s"}`);
  const kidsId = () => `cot-kids-${run().id}`;
  return (
    <div class="cot-lead-block" style={`--lead-index:${props.index}`}>
      <button
        type="button"
        class="cot-lead-btn"
        aria-expanded={props.open}
        aria-controls={kidsId()}
        onClick={props.onToggle}
      >
        <AgentAvatar name={run().lead.name} tone={run().lead.tone} size="lead" />
        <span class="cot-lead-text">
          <span class="cot-lead-title" title={run().title}>
            {run().title}
          </span>
          <span class="cot-lead-sub">
            <span class="cot-lead-sub-text" title={subtitle()}>
              {subtitle()}
            </span>
            <Show when={showPill()}>
              <span class="cot-lead-pill">{working()} at work</span>
            </Show>
          </span>
        </span>
        <span class={`cot-chev ${props.open ? "is-open" : ""}`}>
          <ChevronIcon />
        </span>
      </button>
      <Show when={props.open}>
        <ul class="cot-kids" id={kidsId()} role="list">
          <Index each={run().agents}>
            {(agent, i) => {
              const a = () => agent();
              const st = () => a().state ?? "queued";
              const stopped = () => props.state === "stopped";
              return (
                <li
                  class="cot-agent"
                  style={`--i:${i}`}
                  data-state={st() === "working" && stopped() ? "stopped" : st()}
                  role="listitem"
                  aria-label={`${a().name}, ${statusWord(st(), stopped())}: ${a().task ?? "task"}`}
                >
                  <span class="cot-agent-main">
                    <AgentAvatar name={a().name} tone={a().tone} size="agent" />
                    <span class="cot-agent-name" title={a().name}>
                      {a().name}
                    </span>
                    <Show when={a().task}>
                      <span class="cot-task" title={a().task}>
                        {a().task}
                      </span>
                    </Show>
                  </span>
                  <StatusMark state={st()} stopped={stopped()} />
                </li>
              );
            }}
          </Index>
        </ul>
      </Show>
    </div>
  );
}

/** The multi-agent run card: header, foldable lead list, stats and controls. */
export function MultiAgentRun(props: { data: CotRun; onStop?: () => void; onRestart?: () => void; collapseSignal?: number }): JSX.Element {
  const mountAt = Date.now();
  const [localState, setLocalState] = createSignal<RunState | null>(null);
  const [startedAt, setStartedAt] = createSignal<number | undefined>(props.data.startedAt);
  const [endedAt, setEndedAt] = createSignal<number | undefined>(props.data.endedAt);
  const [clock, setClock] = createSignal(Date.now());
  const [folded, setFolded] = createSignal<Record<string, boolean>>({});
  const [collapsed, setCollapsed] = createSignal(props.data.state === "done");
  const [follow, setFollow] = createSignal(true);
  const [overflowing, setOverflowing] = createSignal(false);
  const [atBottom, setAtBottom] = createSignal(true);
  const cardId = ++cotCardSeq;
  let listEl: HTMLDivElement | undefined;
  let followUntil = 0;
  let mounted = false;

  const data = () => props.data;
  const state = (): RunState => localState() ?? data().state ?? "running";
  const runs = () => data().runs;
  const allAgents = () => runs().flatMap((run) => run.agents);
  const totalAgents = () => allAgents().length;
  const workingAgents = () => allAgents().filter((agent) => (agent.state ?? "queued") === "working").length;
  const doneAgents = () => allAgents().filter((agent) => (agent.state ?? "queued") === "done").length;
  const kindCount = (kind: "thought" | "tool") => runs().reduce((sum, run) => sum + run.agents.filter((agent) => agentKind(agent, run) === kind).length, 0);
  const thoughtCount = () => kindCount("thought");
  const toolCount = () => kindCount("tool");
  const runStart = () => startedAt() ?? mountAt;
  const elapsedMs = () => {
    const end = state() === "running" ? Math.max(clock(), runStart()) : endedAt() ?? clock();
    return Math.max(0, end - runStart());
  };
  const subtitle = () =>
    `${plural(runs().length, "agent", "agents")} with ${plural(totalAgents(), "subagent", "subagents")} · ${plural(thoughtCount(), "thought", "thoughts")} · ${plural(toolCount(), "tool", "tools")}`;
  const pillLabel = () => {
    if (state() === "done") return "Done";
    if (state() === "stopped") return "Stopped";
    return workingAgents() > 0 ? `${workingAgents()} at work` : "Running";
  };
  const stats = () => {
    const rows: { key: string; label: string; value: string; kind: "time" | "finished" | "tokens" }[] = [
      { key: "time", label: "Time", value: formatRunTime(elapsedMs()), kind: "time" },
      { key: "finished", label: "Finished", value: `${doneAgents()}/${totalAgents()}`, kind: "finished" },
    ];
    for (const stat of data().stats ?? []) {
      const kind = stat.icon ?? (/token/i.test(stat.label) ? "tokens" : /time/i.test(stat.label) ? "time" : /finish|done/i.test(stat.label) ? "finished" : "tokens");
      rows.push({ key: `custom-${stat.label}`, label: stat.label, value: stat.value, kind });
    }
    return rows;
  };
  const listHeight = () => Math.max(120, data().height ?? 336);

  createEffect(() => {
    const next = props.data;
    if (localState() !== null) return;
    setStartedAt(next.startedAt);
    setEndedAt(next.endedAt);
  });

  createEffect(() => {
    if (state() !== "running") return;
    setClock(Date.now());
    const timer = window.setInterval(() => setClock(Date.now()), 100);
    onCleanup(() => window.clearInterval(timer));
  });

  const nearBottom = () => {
    if (!listEl) return true;
    return listEl.scrollHeight - listEl.scrollTop - listEl.clientHeight <= 16;
  };

  const measureOverflow = () => {
    if (!listEl) return;
    setOverflowing(listEl.scrollHeight > listEl.clientHeight + 2);
    setAtBottom(nearBottom());
  };

  const glideToEnd = () => {
    if (!listEl) return;
    followUntil = performance.now() + 500;
    setAtBottom(true);
    listEl.scrollTo({ top: listEl.scrollHeight, behavior: "smooth" });
  };

  createEffect(() => {
    // Track the newest work so the list keeps following while content grows.
    totalAgents();
    workingAgents();
    runs().length;
    state();
    collapsed();
    if (!mounted) return;
    requestAnimationFrame(() => {
      measureOverflow();
      if (!collapsed() && state() === "running" && follow()) glideToEnd();
    });
  });

  onMount(() => {
    mounted = true;
    measureOverflow();
    if (typeof ResizeObserver === "undefined" || !listEl) return;
    const observer = new ResizeObserver(() => measureOverflow());
    observer.observe(listEl);
    onCleanup(() => observer.disconnect());
  });

  const onListScroll = () => {
    if (!listEl || performance.now() < followUntil) return;
    const bottom = nearBottom();
    setAtBottom(bottom);
    setFollow(bottom);
  };

  const jumpToNewest = () => {
    setFollow(true);
    if (!listEl) return;
    followUntil = performance.now() + 500;
    setAtBottom(true);
    listEl.scrollTo({ top: listEl.scrollHeight, behavior: "smooth" });
  };

  const toggleRun = (id: string) => {
    setFolded((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  let lastState: RunState | null = null;
  createEffect(() => {
    const next = state();
    if (lastState !== null && lastState !== "done" && next === "done") setCollapsed(true);
    lastState = next;
  });

  // A live run folds as soon as the agent starts speaking, while tools can
  // still be marked running until the final chat event closes the turn.
  createEffect(() => {
    if (props.collapseSignal && props.collapseSignal > 0) setCollapsed(true);
  });

  const stopRun = () => {
    setEndedAt(Date.now());
    setLocalState("stopped");
    props.onStop?.();
  };

  const restartRun = () => {
    setStartedAt(Date.now());
    setEndedAt(undefined);
    setClock(Date.now());
    setFollow(true);
    setAtBottom(true);
    setCollapsed(false);
    setLocalState("running");
    props.onRestart?.();
  };

  return (
    <section class="cot-card" classList={{ "is-collapsed": collapsed() }} aria-label={data().title}>
      <header class="cot-head">
        <button
          type="button"
          class="cot-head-toggle"
          aria-expanded={!collapsed()}
          aria-controls={`cot-body-${cardId}`}
          title={collapsed() ? "Expand chain of thought" : "Collapse chain of thought"}
          onClick={() => setCollapsed((v) => !v)}
        >
          <span class="cot-head-text">
            <span class="cot-title" title={data().title}>
              {data().title}
            </span>
            <span class="cot-sub">{subtitle()}</span>
          </span>
          <span class={`cot-head-chev ${collapsed() ? "" : "is-open"}`}>
            <ChevronIcon />
          </span>
        </button>
        <span class="cot-pill" data-kind={state()}>
          <Show when={state() === "running"}>
            <span class="cot-pill-spinner" aria-hidden="true" />
          </Show>
          <span>{pillLabel()}</span>
        </span>
      </header>

      <div id={`cot-body-${cardId}`} class="cot-body" classList={{ "is-collapsed": collapsed() }}>
      <div class="cot-list-wrap">
        <div
          class="cot-list"
          ref={listEl}
          style={{ height: `${listHeight()}px` }}
          tabIndex={0}
          role="region"
          aria-label={`${data().title} agents`}
          onScroll={onListScroll}
          onFocusIn={() => setFollow(false)}
          onWheel={() => {
            followUntil = 0;
          }}
          onTouchMove={() => {
            followUntil = 0;
          }}
        >
          <Index each={runs()}>
            {(run, i) => (
              <LeadBlock
                run={run()}
                index={i}
                state={state()}
                open={!folded()[run().id]}
                onToggle={() => toggleRun(run().id)}
              />
            )}
          </Index>
        </div>
        <Show when={!follow() && !atBottom() && overflowing()}>
          <button type="button" class="cot-jump" aria-label="Jump to newest agents" title="Jump to newest agents" onClick={jumpToNewest}>
            <ChevronIcon />
          </button>
        </Show>
      </div>
      </div>

      <footer class="cot-foot">
        <div class="cot-stats">
          <For each={stats()}>
            {(stat) => (
              <div class="cot-stat">
                <span class="cot-stat-label">
                  <StatIcon kind={stat.kind} />
                  <span>{stat.label}</span>
                </span>
                <span class="cot-stat-value">{stat.value}</span>
              </div>
            )}
          </For>
        </div>
        <Show when={state() === "running"}>
          <button type="button" class="cot-btn" onClick={stopRun}>
            Stop
          </button>
        </Show>
        <Show when={state() !== "running"}>
          <button type="button" class="cot-btn" onClick={restartRun}>
            Run again
          </button>
        </Show>
      </footer>
    </section>
  );
}

/** Chain-of-thought transcript entry: accepts a run or legacy flat steps. */
export function ChainOfThoughtThread(props: {
  run?: CotRun;
  steps?: CotStepData[];
  onStop?: () => void;
  onRestart?: () => void;
  collapseSignal?: number;
}): JSX.Element {
  const data = createMemo(() => props.run ?? (props.steps && props.steps.length > 0 ? runFromSteps(props.steps) : null));
  return (
    <Show when={data()}>
      {(run) => <MultiAgentRun data={run()} onStop={props.onStop} onRestart={props.onRestart} collapseSignal={props.collapseSignal} />}
    </Show>
  );
}
