/**
 * Bottom dock shown above the composer: centered errors/warnings, the live
 * permissions + HITL controls, and pending human-in-the-loop approvals.
 *
 * Contract: pure presentation. app.tsx owns notices, confirmAction, and the
 * policy snapshot; this component only renders and reports intent.
 */
import { For, Show, createSignal } from "solid-js";
import type { JSX } from "solid-js";
import { Icon } from "./Icon.js";

export type DockNotice = {
  id: string;
  tone: "error" | "warning" | "info";
  text: string;
  actionLabel?: string;
  onAction?: () => void;
  onDismiss?: () => void;
};

export type PermissionPolicy = { ops: string[]; deny: string[]; confirm: string[] };

/** Resolve one tool op's verdict from the live policy snapshot. */
function verdictFor(policy: PermissionPolicy, op: string): "deny" | "ask" | "allow" {
  if (policy.deny.includes(op)) return "deny";
  if (policy.confirm.includes(op)) return "ask";
  return "allow";
}

/** Bottom input dock: centered notices, permissions/HITL, approval card. */
export function BottomDock(props: {
  notices: DockNotice[];
  permission: Record<string, unknown> | null;
  policy: PermissionPolicy | null;
  autoMode: boolean;
  onAllow: () => void;
  onDeny: () => void;
  onToggleAuto: () => void;
}): JSX.Element {
  const [policyOpen, setPolicyOpen] = createSignal(false);
  const action = () => props.permission ?? {};
  const actionName = () => String(action().name ?? action().tool ?? action().op ?? "action");
  const actionArgs = () => {
    const value = action();
    const inner = value.args;
    if (inner && typeof inner === "object" && !Array.isArray(inner)) return inner;
    return value;
  };

  return (
    <div class="bottom-dock">
      <Show when={props.notices.length > 0}>
        <div class="dock-notices thin-scroll" role="status" aria-live="polite">
          <For each={props.notices}>
            {(n) => (
              <div class={`dock-notice is-${n.tone}`}>
                <Icon name={n.tone === "info" ? "message-circle" : "alert-triangle"} class="h-3.5 w-3.5 shrink-0" />
                <span class="dock-notice-text">{n.text}</span>
                <Show when={n.actionLabel && n.onAction}>
                  <button type="button" class="dock-notice-action" onClick={() => n.onAction?.()}>
                    {n.actionLabel}
                  </button>
                </Show>
                <Show when={n.onDismiss}>
                  <button
                    type="button"
                    aria-label="Dismiss notice"
                    class="dock-notice-x"
                    onClick={() => n.onDismiss?.()}
                  >
                    <Icon name="x" class="h-3 w-3" />
                  </button>
                </Show>
              </div>
            )}
          </For>
        </div>
      </Show>

      <Show when={props.policy}>
        {(policy) => (
          <div class="dock-controls">
            <button
              type="button"
              class="dock-chip"
              aria-expanded={policyOpen()}
              title="View tool permissions"
              onClick={() => setPolicyOpen((v) => !v)}
            >
              <Icon name="shield-check" class="h-3.5 w-3.5" />
              <span>Permissions</span>
              <span class="dock-chip-meta">
                {policy().ops.length} tools · {policy().confirm.length} ask
              </span>
              <Icon
                name="chevron-down"
                class={`h-3 w-3 transition-transform ${policyOpen() ? "rotate-180" : ""}`}
              />
            </button>
            <button
              type="button"
              class={`dock-chip ${props.autoMode ? "is-auto" : "is-hitl"}`}
              aria-pressed={props.autoMode}
              title={
                props.autoMode
                  ? "Auto: confirmations auto-allowed"
                  : "HITL: ask before mutating actions"
              }
              onClick={props.onToggleAuto}
            >
              <Icon name="lock" class="h-3.5 w-3.5" />
              <span>HITL</span>
              <span class="dock-chip-meta">{props.autoMode ? "Auto" : "Ask"}</span>
            </button>
          </div>
        )}
      </Show>

      <Show when={policyOpen() && props.policy}>
        <div class="dock-policy thin-scroll">
          <For each={props.policy!.ops}>
            {(op) => {
              const verdict = verdictFor(props.policy!, op);
              return (
                <span class={`dock-op is-${verdict}`} title={`${op}: ${verdict}`}>
                  {op}
                  <span class="dock-op-verdict">{verdict}</span>
                </span>
              );
            }}
          </For>
        </div>
      </Show>

      <Show when={props.permission}>
        <div class="dock-permission" role="alertdialog" aria-label="Permission request">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div class="flex items-center gap-2">
              <span class="dock-permission-badge">
                <Icon name="shield-check" class="h-3.5 w-3.5" />
                Permission
              </span>
              <span class="dock-hitl-tag">HITL</span>
            </div>
            <span class="text-[10px] uppercase tracking-widest text-amber-200/70">
              Needs approval
            </span>
          </div>
          <p class="mt-2 text-sm text-white/90">
            Allow <span class="font-semibold text-amber-200">{actionName()}</span> to run?
          </p>
          <pre class="thin-scroll mt-2 max-h-28 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-black/30 px-2.5 py-2 font-mono text-[11px] text-white/65">
            {JSON.stringify(actionArgs(), null, 2)}
          </pre>
          <div class="mt-3 flex items-center justify-end gap-2">
            <button
              type="button"
              onClick={props.onDeny}
              class="rounded-xl bg-white/10 px-4 py-2 text-xs font-medium text-white/85 transition hover:bg-white/15"
            >
              Deny
            </button>
            <button
              type="button"
              onClick={props.onAllow}
              class="rounded-xl bg-emerald-400 px-4 py-2 text-xs font-semibold text-black transition hover:bg-emerald-300"
            >
              Allow once
            </button>
          </div>
        </div>
      </Show>
    </div>
  );
}
