import type { Msg } from "./Hero.js";

/**
 * Sample threads for UI work: `/sample [name]` appends one to the
 * transcript. Add a new named thread here for each UI you want to style —
 * no backend needed to preview it.
 *
 * "chain" — a live multi-agent run (leads working with their subagents).
 * "agents" — the same card after it finished, with lead results and replay.
 * "code" — fenced code block rendering.
 * "turn" — tool-call/result system lines.
 */
const CHAIN: Msg[] = [
  {
    id: "s-you-1",
    who: "you",
    text: "Who is Hayden Bleasel and what has he worked on recently?",
  },
  {
    id: "s-cot-1",
    who: "cot",
    text: "",
    run: {
      title: "Research Hayden Bleasel",
      state: "running",
      stats: [{ label: "Tokens", value: "18.9k" }],
      runs: [
        {
          id: "planner",
          title: "Planner",
          lead: { id: "planner", name: "planner", tone: "violet" },
          agents: [
            { id: "p-think", name: "thinking", kind: "thought", task: "Choose specialists for the question", state: "done" },
            { id: "p-todos", name: "write_todos", task: "Split research across web, shell and desktop", state: "done" },
          ],
        },
        {
          id: "browser",
          title: "Web research",
          lead: { id: "browser-use", name: "browser-use", tone: "blue" },
          agents: [
            { id: "b-search", name: "search_web", task: "Find Hayden's profiles", state: "done" },
            { id: "b-open", name: "open_page", task: "Read x.com profile", state: "working" },
            { id: "b-scan", name: "open_page", task: "Scan GitHub repositories", state: "queued" },
          ],
        },
        {
          id: "shell",
          title: "Notes and fetch",
          lead: { id: "shell-use", name: "shell-use", tone: "emerald" },
          agents: [
            { id: "s-grep", name: "grep", task: "Check saved research notes", state: "done" },
            { id: "s-curl", name: "run_command", task: "Snapshot dribbble.com", state: "working" },
          ],
        },
        {
          id: "computer",
          title: "Profile capture",
          lead: { id: "computer-use", name: "computer-use", tone: "amber" },
          agents: [
            { id: "c-shot", name: "screenshot", task: "Inspect profile photo", state: "working" },
            { id: "c-click", name: "click", task: "Open recent-work tab", state: "queued" },
          ],
        },
      ],
    },
  },
  {
    id: "s-agent-1",
    who: "agent",
    text: "Hayden Bleasel is an Australian product designer and engineer, now in the US at Vercel. Found profiles on x.com, instagram.com and github.com. Still scanning github.com and dribbble.com for recent work — want me to keep digging?",
  },
];

const AGENTS: Msg[] = [
  {
    id: "a-you-1",
    who: "you",
    text: "Audit the repo for leaked keys and stale config before the week ends.",
  },
  {
    id: "a-cot-1",
    who: "cot",
    text: "",
    run: {
      title: "Weekly repo audit",
      state: "done",
      startedAt: 0,
      endedAt: 13100,
      stats: [{ label: "Tokens", value: "44.5k" }],
      runs: [
        {
          id: "shell",
          title: "Shell audit",
          lead: { id: "shell-use", name: "shell-use", tone: "emerald" },
          result: "9 checks passed, no leaks",
          agents: [
            { id: "a-think-shell", name: "thinking", kind: "thought", task: "Plan the repo hygiene checks", state: "done" },
            { id: "a-grep", name: "grep", task: "Scan for leaked keys", state: "done" },
            { id: "a-test", name: "run_command", task: "Run the test suite", state: "done" },
            { id: "a-read", name: "read_file", task: "Check config files", state: "done" },
          ],
        },
        {
          id: "browser",
          title: "Release check",
          lead: { id: "browser-use", name: "browser-use", tone: "blue" },
          result: "12 sources cited",
          agents: [
            { id: "a-think-browser", name: "thinking", kind: "thought", task: "Pick the release sources to cite", state: "done" },
            { id: "a-search", name: "search_web", task: "Find the latest changelog", state: "done" },
            { id: "a-open", name: "open_page", task: "Read release notes", state: "done" },
          ],
        },
        {
          id: "computer",
          title: "Desktop check",
          lead: { id: "computer-use", name: "computer-use", tone: "amber" },
          result: "2 screenshots compared",
          agents: [
            { id: "a-think-computer", name: "thinking", kind: "thought", task: "Choose the screens to compare", state: "done" },
            { id: "a-shot", name: "screenshot", task: "Capture settings page", state: "done" },
            { id: "a-click", name: "click", task: "Open model picker", state: "done" },
          ],
        },
      ],
    },
  },
  {
    id: "a-agent-1",
    who: "agent",
    text: "Audit is clean: 9 checks passed with no leaked keys, config files match the schema, and the latest release notes cite 12 sources. The two desktop screenshots match the expected layout.",
  },
];

const CODE: Msg[] = [
  {
    id: "c-you-1",
    who: "you",
    text: "Can you write a React greeting component for me?",
  },
  {
    id: "c-agent-1",
    who: "agent",
    text: "Here's a small greeting component you can drop in:\n```jsx\nfunction MyComponent(props) {\n  return (\n    <div>\n      <h1>Hello, {props.name}!</h1>\n      <p>This is an example React component.</p>\n    </div>\n  );\n}\n```\nPass `name` as a prop to customize who it greets.",
  },
];

const TURN: Msg[] = [
  {
    id: "t-you-1",
    who: "you",
    text: "How big is everything here, and did I leave any secrets behind?",
  },
  {
    id: "t-sys-1",
    who: "sys",
    text: "Measuring disk usage first, then grepping for leaked secrets.",
  },
  {
    id: "t-sys-2",
    who: "sys",
    text: 'tool: shell {"action":"shell","command":"du -sh img docs src"}',
  },
  {
    id: "t-sys-3",
    who: "sys",
    text: "img 12M, docs 3M, src 8M",
  },
  {
    id: "t-sys-4",
    who: "sys",
    text: 'tool: shell {"action":"shell","command":"grep -ri key|token|secret ."}',
  },
  {
    id: "t-sys-5",
    who: "sys",
    text: "no matches",
  },
  {
    id: "t-agent-1",
    who: "agent",
    text: "23M total — images are the bulk of it. Clean — no secrets or keys found.",
  },
];

/** Whole sample conversation: every thread back to back. Shown as the pinned "sample" session. */
export const SAMPLE_CONVERSATION: Msg[] = [...CHAIN, ...AGENTS, ...CODE, ...TURN];

export const SAMPLES: Record<string, Msg[]> = { chain: CHAIN, agents: AGENTS, code: CODE, turn: TURN };

export const SAMPLE_NAMES = Object.keys(SAMPLES);
