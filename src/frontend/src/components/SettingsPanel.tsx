/**
 * Settings content rendered inside the bottom back panel (same drawer as
 * metrics, appearance, pairing and connectors). Cards sit in two balanced
 * columns on desktop and collapse to one column on phones.
 *
 * Contract: pure presentation over app state; child panels own their own
 * form state and talk to the bridge. No storage or network calls here.
 */
import { Show } from "solid-js";
import type { JSX } from "solid-js";
import type { OpenCodeConfig } from "../api/opencode.js";
import { ConnectionPanel } from "./ConnectionPanel.js";
import { ModelSelector } from "./ModelSelector.js";
import { OpenCodePanel } from "./OpenCodePanel.js";
import { ProfilePanel } from "./ProfilePanel.js";
import { UpdatePanel } from "./UpdatePanel.js";

const CARD = "bp-card min-w-0 space-y-2.5 p-4";

/** Renders model, provider, connection, profile, model-pack and feedback cards. */
export function SettingsPanel(props: {
  mobile: boolean;
  standalone: boolean;
  model: string;
  bridgeUrl: string;
  bridgeConnected: boolean;
  onReplayOnboarding: () => void;
  onConnected: (url: string) => void;
  onOpenCodeChange: (config: OpenCodeConfig) => void;
  onModelActivated: (name: string) => void;
  onFeedback: (kind: "bug" | "feature") => void;
}): JSX.Element {
  const stateLabel = () =>
    props.mobile
      ? props.standalone
        ? "Standalone"
        : "Paired to PC"
      : props.bridgeConnected
        ? "Backend online"
        : "Backend offline";
  const stateDot = () =>
    props.mobile
      ? props.standalone
        ? "bg-sky-400"
        : "bg-emerald-400"
      : props.bridgeConnected
        ? "bg-emerald-400"
        : "bg-amber-400";

  return (
    <div class="space-y-3">
      <section class="bp-card flex flex-wrap items-center gap-x-4 gap-y-3 p-4">
        <div class="min-w-0 flex-1">
          <div class="flex flex-wrap items-center gap-x-2.5 gap-y-1.5">
            <p class="bp-label">Active model</p>
            <span class="bp-chip">
              <span class={`h-1.5 w-1.5 rounded-full ${stateDot()}`} />
              {stateLabel()}
            </span>
          </div>
          <p class="mt-2 truncate font-mono text-[14px] text-white/90">{props.model}</p>
          <p class="mt-1 text-[10px] text-white/40">
            {props.standalone ? "Standalone OpenCode on this device" : "Connected PC backend"}
          </p>
        </div>
        <button type="button" onClick={props.onReplayOnboarding} class="bp-btn shrink-0">
          Replay welcome tour
        </button>
      </section>

      <div class="grid items-start gap-3 md:grid-cols-2">
        <div class="min-w-0 space-y-3">
          <section class={CARD}>
            <div class="flex items-baseline justify-between gap-2">
              <p class="bp-label">OpenCode</p>
              <p class="bp-caption">{props.mobile ? "On this device" : "Backend"}</p>
            </div>
            <Show
              when={props.mobile}
              fallback={
                <>
                  <p class="bp-hint">
                    The PC backend handles OpenCode access. Paste keys or switch providers below.
                  </p>
                  <div class="bp-info-row">
                    <span>Managed by</span>
                    <code>PC backend</code>
                  </div>
                  <div class="bp-info-row">
                    <span>Key storage</span>
                    <code>OS keychain / env</code>
                  </div>
                </>
              }
            >
              <p class="bp-hint">
                Standalone chat on this phone uses the OpenCode API directly. Key and model stay on this
                device.
              </p>
              <OpenCodePanel onChange={props.onOpenCodeChange} />
            </Show>
          </section>

          <section class={CARD}>
            <div class="flex items-baseline justify-between gap-2">
              <p class="bp-label">Connection{props.mobile ? " · optional" : ""}</p>
              <p class="bp-caption">{props.mobile ? "Pair a PC" : "QR + manual"}</p>
            </div>
            <p class="bp-hint">
              {props.mobile
                ? props.bridgeUrl && props.bridgeConnected
                  ? "Connected to your PC for voice, tools and local models."
                  : "Pair a PC over the same Wi-Fi for voice and PC tools. Standalone chat works without one."
                : "Pair a phone on the same Wi-Fi, or point this client at another PC."}
            </p>
            <ConnectionPanel
              mode="settings"
              bridge={props.bridgeUrl}
              connected={props.bridgeConnected}
              onConnected={props.onConnected}
            />
          </section>

          <Show when={!props.standalone}>
            <section class={CARD}>
              <div class="flex items-baseline justify-between gap-2">
                <p class="bp-label">Updates</p>
                <p class="bp-caption">GitHub releases</p>
              </div>
              <p class="bp-hint">Check the latest GitHub release for a newer app build.</p>
              <UpdatePanel />
            </section>
          </Show>
        </div>

        <div class="min-w-0 space-y-3">
          <Show when={!props.standalone}>
            <section class={CARD}>
              <div class="flex items-baseline justify-between gap-2">
                <p class="bp-label">Profile</p>
                <p class="bp-caption">Local only</p>
              </div>
              <p class="bp-hint">Tell the assistant who you are so replies fit you.</p>
              <ProfilePanel />
            </section>

            <section class={CARD}>
              <div class="flex items-baseline justify-between gap-2">
                <p class="bp-label">Models</p>
                <p class="bp-caption">Click to select</p>
              </div>
              <p class="bp-hint">
                Offline weights download once and run locally; cloud providers use in-app GitHub OAuth, an existing local login, or a key you paste here.
              </p>
              <ModelSelector current={props.model} onActivated={props.onModelActivated} />
            </section>
          </Show>
        </div>
      </div>

      <section class={`${CARD} md:flex md:items-center md:justify-between md:gap-4 md:space-y-0`}>
        <div class="min-w-0">
          <p class="bp-label">Feedback</p>
          <p class="bp-hint mt-1">Opens a prefilled issue form on GitHub.</p>
        </div>
        <div class="grid grid-cols-2 gap-2 md:flex md:shrink-0">
          <button
            type="button"
            title="Open the bug report form on GitHub"
            onClick={() => props.onFeedback("bug")}
            class="bp-action justify-center whitespace-nowrap"
          >
            <svg viewBox="0 0 24 24" class="h-4 w-4 shrink-0" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <rect x="6" y="6" width="12" height="12" rx="6" />
              <path d="M8 9h8M8 13h8M9 5l1 2M15 5l-1 2M4 10h2M18 10h2M4 14h2M18 14h2M9 18l-1 2M15 18l1 2" />
            </svg>
            <span>Report a bug</span>
          </button>
          <button
            type="button"
            title="Open the feature request form on GitHub"
            onClick={() => props.onFeedback("feature")}
            class="bp-action justify-center whitespace-nowrap"
          >
            <svg viewBox="0 0 24 24" class="h-4 w-4 shrink-0" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-3.5 10.9c.6.5.9 1.2.9 2v.1h5.2v-.1c0-.8.3-1.5.9-2A6 6 0 0 0 12 3z" />
            </svg>
            <span>Request a feature</span>
          </button>
        </div>
      </section>
    </div>
  );
}
