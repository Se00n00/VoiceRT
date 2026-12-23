/**
 * Connector shelf shown inside the bottom back panel: the remote MCP apps
 * the backend can serve, each as a toggle tile. Icons are brand marks
 * from gilbarbara/logos (CC0).
 *
 * Contract: controlled by app.tsx (enabled ids + toggle); the composer
 * and bottom bar keep reference buttons that open this shelf. No storage.
 */
import { For, Show } from "solid-js";
import type { JSX } from "solid-js";
import asana from "../assets/connectors/asana.svg";
import box from "../assets/connectors/box.svg";
import calcom from "../assets/connectors/calcom.svg";
import dropbox from "../assets/connectors/dropbox.svg";
import github from "../assets/connectors/github.svg";
import gmail from "../assets/connectors/gmail.svg";
import googleCalendar from "../assets/connectors/google-calendar.svg";
import googleDrive from "../assets/connectors/google-drive.svg";
import jira from "../assets/connectors/jira.svg";
import linear from "../assets/connectors/linear.svg";
import microsoftTeams from "../assets/connectors/microsoft-teams.svg";
import salesforce from "../assets/connectors/salesforce.svg";
import slack from "../assets/connectors/slack.svg";
import stripe from "../assets/connectors/stripe.svg";
import { Icon } from "./Icon.js";

export type Connector = { id: string; label: string; icon: string; mcp: string };

/** Display order follows the composer reference: chat, mail, calendars, files, dev. */
export const CONNECTORS: Connector[] = [
  { id: "slack", label: "Slack", icon: slack, mcp: "mcp.slack.com" },
  { id: "gmail", label: "Gmail", icon: gmail, mcp: "gmailmcp.googleapis.com" },
  { id: "calcom", label: "Cal.com", icon: calcom, mcp: "mcp.cal.com" },
  { id: "google-calendar", label: "Google Calendar", icon: googleCalendar, mcp: "calendarmcp.googleapis.com" },
  { id: "google-drive", label: "Google Drive", icon: googleDrive, mcp: "drivemcp.googleapis.com" },
  { id: "microsoft-teams", label: "Microsoft Teams", icon: microsoftTeams, mcp: "mcp.microsoft.com" },
  { id: "dropbox", label: "Dropbox", icon: dropbox, mcp: "mcp.dropbox.com" },
  { id: "stripe", label: "Stripe", icon: stripe, mcp: "mcp.stripe.com" },
  { id: "asana", label: "Asana", icon: asana, mcp: "mcp.asana.com" },
  { id: "box", label: "Box", icon: box, mcp: "mcp.box.com" },
  { id: "github", label: "GitHub", icon: github, mcp: "api.githubcopilot.com" },
  { id: "jira", label: "Jira", icon: jira, mcp: "mcp.atlassian.com" },
  { id: "linear", label: "Linear", icon: linear, mcp: "mcp.linear.app" },
  { id: "salesforce", label: "Salesforce", icon: salesforce, mcp: "api.salesforce.com" },
];

/** Renders the toggle tile grid, its count rail and local-only note. */
export function ConnectorsPanel(props: {
  enabled: string[];
  onToggle: (id: string) => void;
}): JSX.Element {
  /** Switch every enabled connector off through the shared toggle. */
  function clearAll(): void {
    for (const c of CONNECTORS) {
      if (props.enabled.includes(c.id)) props.onToggle(c.id);
    }
  }

  return (
    <div class="space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-2 px-0.5">
        <div class="flex items-baseline gap-2.5">
          <p class="bp-label">App shelf</p>
          <p class="bp-caption hidden sm:block">Remote MCP connectors</p>
        </div>
        <Show when={props.enabled.length > 0}>
          <div class="flex items-center gap-3">
            <span class="font-mono text-[10px] text-sky-300/80">{props.enabled.length} enabled</span>
            <button type="button" onClick={clearAll} class="bp-link" title="Disable all connectors">
              Clear
            </button>
          </div>
        </Show>
      </div>

      <div class="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5" role="group" aria-label="Connectors">
        <For each={CONNECTORS}>
          {(c) => {
            const on = () => props.enabled.includes(c.id);
            return (
              <button
                type="button"
                title={`${c.label} — ${c.mcp} (MCP connector)`}
                aria-label={`${c.label} connector`}
                aria-pressed={on()}
                onClick={() => props.onToggle(c.id)}
                class={`bp-tile conn-tile group flex min-h-14 min-w-0 items-center gap-2.5 rounded-xl px-2.5 py-2 text-left ${
                  on() ? "text-white" : "text-white/75"
                }`}
              >
                <span class="conn-icon">
                  <img src={c.icon} alt="" draggable={false} />
                </span>
                <span class="min-w-0 flex-1 break-words text-[11px] leading-[1.25]">{c.label}</span>
                <span class="conn-switch" aria-hidden="true" />
              </button>
            );
          }}
        </For>
        <div class="conn-more col-span-2 sm:col-span-1">
          <span class="conn-more-glyph" aria-hidden="true">
            <Icon name="plug" class="h-3.5 w-3.5" />
          </span>
          <span class="min-w-0">
            <span class="block text-[10px] font-medium text-white/55">Remote MCP</span>
            <span class="mt-0.5 block text-[9.5px] leading-snug text-white/35">
              Each app is served through the bridge.
            </span>
          </span>
        </div>
      </div>

      <div class="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 px-0.5">
        <p class="bp-hint">Selections stay local until the bridge exposes per-connector MCP enablement.</p>
        <div class="flex items-center gap-2.5">
          <div class="conn-rail" aria-hidden="true">
            <For each={CONNECTORS}>
              {(c) => (
                <span
                  class="conn-rail-tick"
                  data-on={props.enabled.includes(c.id) ? "true" : "false"}
                />
              )}
            </For>
          </div>
          <span class="font-mono text-[10px] tabular-nums text-white/40">
            {props.enabled.length} / {CONNECTORS.length} active
          </span>
        </div>
      </div>
    </div>
  );
}
