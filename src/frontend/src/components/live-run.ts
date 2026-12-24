/**
 * Live multi-agent run builder for chain-of-thought cards.
 *
 * Contract: turns harness turn events (thinking, action, observation, deny)
 * into immutable `CotRun` snapshots. Pure data, no DOM or storage. Created
 * per harness turn in app.tsx and streamed into the transcript card.
 */
import type { AgentRun, CotRun, RunAgent, RunState } from "./chain-of-thought.js";

const MAX_TASK = 72;

/** Collapse whitespace and clip one label/task line with an ellipsis. */
export function shortText(raw: string, max = MAX_TASK): string {
  const text = String(raw || "").replace(/\s+/g, " ").trim();
  if (text.length <= max) return text;
  return `${text.slice(0, max - 1).trimEnd()}…`;
}

/** Turn one tool-call argument object into a short human task line. */
function argSummary(action: Record<string, unknown>): string {
  for (const key of ["description", "command", "path", "query", "url", "prompt", "task", "text", "pattern"]) {
    const value = action[key];
    if (typeof value === "string" && value.trim()) return shortText(value);
  }
  const rest: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(action)) {
    if (key === "action" || key === "op" || key === "tool") continue;
    rest[key] = value;
  }
  const keys = Object.keys(rest);
  if (keys.length === 0) return "";
  if (keys.length === 1) {
    const only = rest[keys[0]!];
    if (typeof only === "string") return shortText(only);
  }
  try {
    return shortText(JSON.stringify(rest));
  } catch {
    return "";
  }
}

/** Title case a specialist type: "shell-use" -> "Shell". */
function roleTitle(type: string): string {
  const base = type.replace(/-use$/i, "").replace(/[-_]/g, " ").trim();
  return base ? base.charAt(0).toUpperCase() + base.slice(1) : "Specialist";
}

/** One harness turn accumulating planner steps and specialist handoffs. */
export class LiveRun {
  readonly title: string;
  private readonly startedAt: number;
  private runs: AgentRun[] = [];
  private state: RunState = "running";
  private endedAt: number | undefined;
  private planner: AgentRun | null = null;
  private thinkingId: string | null = null;
  private thinkText = "";
  private stack: string[] = [];
  private seq = 0;
  private dirty = false;

  constructor(title: string) {
    this.title = shortText(title, 64) || "Agent run";
    this.startedAt = Date.now();
  }

  /** True once at least one event has filled the run. */
  hasContent(): boolean {
    return this.dirty;
  }

  private nextId(prefix: string): string {
    this.seq += 1;
    return `${prefix}-${this.seq}`;
  }

  private ensurePlanner(): AgentRun {
    if (!this.planner) {
      this.planner = {
        id: "planner",
        title: "Planner",
        lead: { id: "planner", name: "planner", tone: "violet" },
        agents: [],
      };
      this.runs.unshift(this.planner);
    }
    return this.planner;
  }

  private completeThinking(): void {
    if (!this.planner || !this.thinkingId) return;
    const agent = this.planner.agents.find((item) => item.id === this.thinkingId);
    if (agent) agent.state = "done";
    this.thinkingId = null;
  }

  private findAgent(id: string): { run: AgentRun; agent: RunAgent } | null {
    for (const run of this.runs) {
      const agent = run.agents.find((item) => item.id === id);
      if (agent) return { run, agent };
    }
    return null;
  }

  private popWorking(): string | null {
    while (this.stack.length > 0) {
      const id = this.stack.pop()!;
      const found = this.findAgent(id);
      if (found && (found.agent.state ?? "queued") === "working") return id;
    }
    return null;
  }

  /** Record or extend the planner's current thinking line. */
  thinking(text: string, append: boolean): void {
    const piece = String(text || "");
    if (!piece.trim() && !this.thinkingId) return;
    this.dirty = true;
    const planner = this.ensurePlanner();
    this.thinkText = append ? `${this.thinkText}${piece}` : piece;
    const preview = shortText(this.thinkText, 64);
    if (this.thinkingId) {
      const agent = planner.agents.find((item) => item.id === this.thinkingId);
      if (agent) {
        agent.task = preview;
        return;
      }
    }
    const id = this.nextId("think");
    planner.agents.push({ id, name: "thinking", task: preview || "Reasoning", state: "working", kind: "thought" });
    this.thinkingId = id;
  }

  /** Record one planner tool call, or open a specialist lead for `task`. */
  action(action: Record<string, unknown>): void {
    this.dirty = true;
    const name = String(action.action ?? action.op ?? action.tool ?? "tool");
    const planner = this.ensurePlanner();
    this.completeThinking();
    if (!planner.agents.some((agent) => agent.kind === "thought")) {
      planner.agents.push({
        id: this.nextId("think"),
        name: "thinking",
        task: "Plan how to answer the request",
        state: "done",
        kind: "thought",
      });
    }
    if (name === "task") {
      const type = String(action.subagent_type ?? action.type ?? "specialist").trim() || "specialist";
      const description = String(action.description ?? action.prompt ?? "");
      const leadId = this.nextId("lead");
      const taskId = this.nextId("task");
      this.runs.push({
        id: leadId,
        title: roleTitle(type),
        lead: { id: type, name: type },
        agents: [{ id: taskId, name: type, task: shortText(description) || "Delegated task", state: "working", kind: "handoff" }],
      });
      this.stack.push(taskId);
      return;
    }
    const id = this.nextId("step");
    planner.agents.push({ id, name, task: argSummary(action) || "Running", state: "working", kind: "tool" });
    this.stack.push(id);
  }

  /** Complete the most recent working subagent with its tool result. */
  observation(text: string): void {
    this.dirty = true;
    this.completeThinking();
    const id = this.popWorking();
    if (!id) return;
    const found = this.findAgent(id);
    if (!found) return;
    found.agent.state = "done";
    if (this.planner && found.run.id !== this.planner.id) {
      const preview = shortText(text, 56);
      if (preview) found.run.result = preview;
    }
    const planner = this.ensurePlanner();
    const review = shortText(text, 60);
    const thoughtId = this.nextId("think");
    planner.agents.push({
      id: thoughtId,
      name: "thinking",
      task: review ? `Consider the result: ${review}` : "Review the result and decide the next step",
      state: "working",
      kind: "thought",
    });
    this.thinkingId = thoughtId;
  }

  /** Complete a blocked tool call (the harness sends deny instead of observation). */
  deny(reason: string): void {
    this.dirty = true;
    this.completeThinking();
    const id = this.popWorking();
    if (id) {
      const found = this.findAgent(id);
      if (!found) return;
      found.agent.state = "done";
      if (this.planner && found.run.id !== this.planner.id) {
        found.run.result = shortText(`Blocked: ${reason}`, 56);
      }
      return;
    }
    const planner = this.ensurePlanner();
    planner.agents.push({
      id: this.nextId("policy"),
      name: "policy",
      task: shortText(reason) || "Action blocked",
      state: "done",
      kind: "other",
    });
  }

  /** Freeze the run as done or stopped. */
  finish(state: "done" | "stopped"): void {
    if (this.state !== "running") return;
    this.state = state;
    this.endedAt = Date.now();
    if (state !== "done") return;
    this.completeThinking();
    for (const run of this.runs) {
      for (const agent of run.agents) {
        if ((agent.state ?? "queued") === "working") agent.state = "done";
      }
    }
    this.stack = [];
  }

  /** Current run as a fresh plain-JSON snapshot for the UI. */
  snapshot(): CotRun {
    return {
      title: this.title,
      state: this.state,
      startedAt: this.startedAt,
      endedAt: this.endedAt,
      stats: [],
      runs: this.runs.map((run) => ({
        ...run,
        lead: { ...run.lead },
        agents: run.agents.map((agent) => ({ ...agent })),
      })),
    };
  }
}
