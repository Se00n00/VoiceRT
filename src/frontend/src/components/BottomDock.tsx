/**
 * Bottom dock shown above the composer: centered notices and the pending
 * human-in-the-loop permission card (title toggles the action details).
 *
 * Contract: pure presentation. app.tsx owns notices and confirmAction; this
 * component only renders and reports intent.
 */
import { For, Show, createEffect, createSignal } from "solid-js";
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

/** Bottom input dock: centered notices and the approval card. */
export function BottomDock(props: {
  notices: DockNotice[];
  permission: Record<string, unknown> | null;
  onAllow: () => void;
  onDeny: () => void;
}): JSX.Element {
  const [detailsOpen, setDetailsOpen] = createSignal(false);
  const action = () => props.permission ?? {};
  const actionName = () => String(action().name ?? action().tool ?? action().op ?? "action");
  const actionArgs = () => {
    const value = action();
    const inner = value.args;
    if (inner && typeof inner === "object" && !Array.isArray(inner)) return inner;
    return value;
  };

  // Every new gate starts folded: title first, details on click.
  createEffect(() => {
    props.permission;
    setDetailsOpen(false);
  });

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

      <Show when={props.permission}>
        <div class="dock-permission" role="alertdialog" aria-label="Permission request">
          <div class="dock-permission-row">
            <button
              type="button"
              class="dock-permission-head"
              aria-expanded={detailsOpen()}
              title={detailsOpen() ? "Hide action details" : "Show action details"}
              onClick={() => setDetailsOpen((v) => !v)}
            >
              <span class="dock-permission-icon" aria-hidden="true">
                <Icon name="shield-check" class="h-3.5 w-3.5" />
              </span>
              <span class="dock-permission-copy">
                <span class="dock-permission-kicker">Permission request</span>
                <span class="dock-permission-title">
                  Allow <strong>{actionName()}</strong> to run?
                </span>
              </span>
              <span class={`dock-permission-chev ${detailsOpen() ? "is-open" : ""}`} aria-hidden="true">
                <Icon name="chevron-down" class="h-3.5 w-3.5" />
              </span>
            </button>
            <div class="dock-permission-actions">
              <button type="button" class="dock-permission-btn is-deny" onClick={props.onDeny}>
                Deny
              </button>
              <button type="button" class="dock-permission-btn is-allow" onClick={props.onAllow}>
                Allow once
              </button>
            </div>
          </div>
          <Show when={detailsOpen()}>
            <div class="dock-permission-details">
              <pre class="dock-permission-detail thin-scroll">{JSON.stringify(actionArgs(), null, 2)}</pre>
            </div>
          </Show>
        </div>
      </Show>
    </div>
  );
}
