/**
 * Metrics content for the bottom back panel: four live resource
 * sparklines plus a compact system, context and pipeline readout.
 *
 * Contract: pure presentation over app polling state; no fetching or
 * storage here. `Spark` and the formatting helpers are local.
 */
import { For, Show } from "solid-js";
import type { JSX } from "solid-js";
import type { Legs, Metrics } from "../api/client.js";

type HistoryPoint = { vram: number; gpu: number; cpu: number; ctx: number };

/** Format seconds as a short uptime string (e.g. 3h 12m). */
function fmtUptime(s: number): string {
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h > 0 ? `${h}h ${m}m` : `${m}m`;
}

/** Build the 0..100 polyline coordinates for one percentage series. */
function linePoints(data: number[]): string {
  if (data.length === 0) return "";
  return data
    .map((v, i) => {
      const x = data.length === 1 ? 100 : (i / (data.length - 1)) * 100;
      const y = 100 - Math.min(100, Math.max(0, v));
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

/** SVG sparkline tile for one 0..100 history series. */
function Spark(props: { data: number[]; stroke: string; label: string }): JSX.Element {
  const area = () => (props.data.length === 0 ? "" : `0,100 ${linePoints(props.data)} 100,100`);
  const last = () => (props.data.length > 0 ? Math.round(props.data[props.data.length - 1]!).toFixed(0) : "—");
  return (
    <div class="min-w-0 px-3.5 py-3">
      <div class="flex items-baseline justify-between gap-2">
        <span class="text-[9.5px] uppercase tracking-[0.18em] text-white/45">{props.label}</span>
        <span class="font-mono text-[15px] leading-none tabular-nums text-white/90">
          {last()}
          <span class="ml-0.5 text-[9px] text-white/35">%</span>
        </span>
      </div>
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" class="bp-spark mt-2" aria-hidden="true">
        <line
          x1="0"
          y1="50"
          x2="100"
          y2="50"
          stroke="currentColor"
          stroke-opacity="0.08"
          stroke-dasharray="2 3"
          vector-effect="non-scaling-stroke"
        />
        <polygon points={area()} fill={props.stroke} fill-opacity="0.09" />
        <polyline
          points={linePoints(props.data)}
          fill="none"
          stroke={props.stroke}
          stroke-width="1.7"
          vector-effect="non-scaling-stroke"
          stroke-linejoin="round"
          stroke-linecap="round"
        />
      </svg>
    </div>
  );
}

const CELL_BORDERS = [
  "",
  "border-l border-white/10",
  "border-t border-white/10 sm:border-l sm:border-t-0",
  "border-l border-t border-white/10 sm:border-t-0",
];

/** Renders sparklines, system numbers, context meter and pipeline route. */
export function MetricsPanel(props: {
  hist: HistoryPoint[];
  metrics: Metrics | null;
  ctx: { tokens: number; ctx: number; pct: number } | null;
  legs: Legs | null;
}): JSX.Element {
  const series = [
    { key: "vram" as const, label: "VRAM", stroke: "#38bdf8" },
    { key: "gpu" as const, label: "GPU", stroke: "#34d399" },
    { key: "cpu" as const, label: "CPU", stroke: "#fbbf24" },
    { key: "ctx" as const, label: "Context", stroke: "#a78bfa" },
  ];
  const pct = () => Math.min(100, Math.max(0, Math.round((props.ctx?.pct ?? 0) * 100)));
  const lit = () => Math.ceil((pct() / 100) * 28);
  const modelName = () => props.legs?.model.label ?? "";
  const extraModel = () => !!modelName() && modelName() !== props.legs?.legs.llm;

  return (
    <div class="space-y-3">
      <section class="bp-card grid grid-cols-2 overflow-hidden sm:grid-cols-4" aria-label="Live history">
        <For each={series}>
          {(s, i) => (
            <div class={`min-w-0 ${CELL_BORDERS[i()] ?? ""}`}>
              <Spark data={props.hist.map((p) => p[s.key])} stroke={s.stroke} label={s.label} />
            </div>
          )}
        </For>
      </section>

      <section class="bp-card p-4">
        <Show
          when={props.metrics}
          fallback={
            <div class="flex min-h-24 flex-col items-center justify-center gap-2 text-center">
              <span class="bp-status">
                <span class="bp-dot" />
                waiting for backend
              </span>
              <p class="text-[10.5px] text-white/40">No metrics yet — the local backend is still starting.</p>
            </div>
          }
        >
          {(m) => (
            <>
              <div class="grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-4">
                <div>
                  <p class="bp-label">VRAM</p>
                  <p class="mt-1.5 font-mono text-[12.5px] tabular-nums text-white/85">
                    {Math.round(m().vram.allocated_mb)}{" "}
                    <span class="text-[10px] text-white/35">/ {Math.round(m().vram.total_mb)} MB</span>
                  </p>
                </div>
                <div>
                  <p class="bp-label">RAM</p>
                  <p class="mt-1.5 font-mono text-[12.5px] tabular-nums text-white/85">
                    {Math.round(m().ram.used_mb)}{" "}
                    <span class="text-[10px] text-white/35">/ {Math.round(m().ram.total_mb)} MB</span>
                  </p>
                </div>
                <div>
                  <p class="bp-label">Uptime</p>
                  <p class="mt-1.5 font-mono text-[12.5px] tabular-nums text-white/85">{fmtUptime(m().uptime_s)}</p>
                </div>
                <div>
                  <p class="bp-label">Turns</p>
                  <p class="mt-1.5 font-mono text-[12.5px] tabular-nums text-white/85">
                    {m().turns.done}{" "}
                    <span class="text-[10px] text-white/35">· last {m().turns.last_s.toFixed(1)}s</span>
                  </p>
                </div>
              </div>

              <div class="mt-3.5 border-t border-white/10 pt-3">
                <div class="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
                  <span class="bp-label">Context window</span>
                  <span class="font-mono text-[11px] tabular-nums text-white/55">
                    {props.ctx?.tokens ?? 0} <span class="text-white/25">/</span> {props.ctx?.ctx ?? 0}
                    <span class="ml-2 inline-flex items-center gap-1.5 text-sky-300">
                      <span class="h-1.5 w-1.5 rounded-full bg-sky-400" />
                      {pct()}%
                    </span>
                  </span>
                </div>
                <div
                  class="bp-meter mt-2.5"
                  role="progressbar"
                  aria-label="Context window used"
                  aria-valuemin="0"
                  aria-valuemax="100"
                  aria-valuenow={pct()}
                >
                  <For each={Array.from({ length: 28 })}>
                    {(_, i) => <span class={`bp-meter-seg ${i() < lit() ? "bp-on" : ""}`} />}
                  </For>
                </div>
              </div>

              <Show when={props.legs}>
                <div class="mt-3 flex flex-col gap-2 border-t border-white/10 pt-3 sm:flex-row sm:items-center sm:gap-3">
                  <span class="bp-label shrink-0">Pipeline</span>
                  <div class="flex min-w-0 flex-wrap items-center gap-1 font-mono text-[10px] leading-none">
                    <span class="bp-leg" title="Voice activity detection">
                      {props.legs!.legs.vad}
                    </span>
                    <span class="text-white/20" aria-hidden="true">
                      →
                    </span>
                    <span class="bp-leg" title="Speech to text">
                      {props.legs!.legs.stt}
                    </span>
                    <span class="text-white/20" aria-hidden="true">
                      →
                    </span>
                    <span
                      class={`bp-leg ${extraModel() ? "" : "bp-leg-model"}`}
                      title="Language model"
                    >
                      {props.legs!.legs.llm}
                    </span>
                    <span class="text-white/20" aria-hidden="true">
                      →
                    </span>
                    <span class="bp-leg" title="Text to speech">
                      {props.legs!.legs.tts}
                    </span>
                    <Show when={extraModel()}>
                      <span class="mx-0.5 h-3 w-px bg-white/10" aria-hidden="true" />
                      <span class="bp-leg bp-leg-model" title="Active chat model">
                        {modelName()}
                      </span>
                    </Show>
                    <Show when={m().queue.pending > 0}>
                      <span class="ml-1 text-amber-200/80">· {m().queue.pending} queued</span>
                    </Show>
                  </div>
                </div>
              </Show>
            </>
          )}
        </Show>
      </section>
    </div>
  );
}
