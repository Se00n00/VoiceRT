/**
 * Theme picker content for the bottom back panel: Dither plus each installed
 * HyDE theme (with its wallpaper strip while selected).
 *
 * Contract: controlled by app.tsx (theme/hyde signals + callbacks); exports
 * ThemeId helpers and preview background for the onboarding tour. No storage.
 */
import { For, Show } from "solid-js";
import type { JSX } from "solid-js";
import { Icon } from "./Icon.js";
import { hydeThumbnailUrl, type HydeCatalog } from "../api/hyde.js";

export type ModeName = "dark" | "light";
export type ThemeId = "dither" | `hyde:${string}`;

export const MODES: { id: ModeName; label: string }[] = [
  { id: "dark", label: "Dark" },
  { id: "light", label: "Light" },
];

/** Resolve the human label for one visual mode. */
export function modeById(id: ModeName): { id: ModeName; label: string } {
  return MODES.find((mode) => mode.id === id) ?? MODES[0]!;
}

/** Build the theme id for one installed HyDE theme name. */
export function hydeThemeId(name: string): ThemeId {
  return `hyde:${name}`;
}

/** Extract the HyDE theme name from a theme id, or "" for Dither. */
export function hydeThemeName(id: ThemeId): string {
  return id.startsWith("hyde:") ? id.slice(5) : "";
}

/** Display label for one theme id (Dither or HyDE theme name). */
export function themeLabel(id: ThemeId): string {
  if (id === "dither") return "Dither";
  return hydeThemeName(id) || "HyDE";
}

/** Preview background for one theme tile in the active visual mode. */
export function themePreviewBackground(
  id: ThemeId,
  mode: ModeName,
  catalog: HydeCatalog | null = null,
  wallpaper = "",
): string {
  if (id === "dither") {
    return mode === "light"
      ? "radial-gradient(circle at 1px 1px, rgba(20,20,20,0.28) 1px, transparent 1.4px) 0 0 / 6px 6px, linear-gradient(135deg, #f4f4f4 0%, #d4d4d4 100%)"
      : "radial-gradient(circle at 1px 1px, rgba(255,255,255,0.36) 1px, transparent 1.4px) 0 0 / 6px 6px, linear-gradient(135deg, #070707 0%, #1f1f1f 100%)";
  }
  const entry = catalog?.themes.find((item) => item.name === hydeThemeName(id));
  const name = entry
    ? entry.wallpapers.includes(wallpaper)
      ? wallpaper
      : entry.activeWallpaper || entry.wallpapers[0] || ""
    : "";
  if (entry && name) return `url(${hydeThumbnailUrl(entry.name, name, 360)}) center / cover no-repeat`;
  return mode === "light"
    ? "linear-gradient(135deg, #eef2f8 0%, #d8e2f0 100%)"
    : "linear-gradient(135deg, #131723 0%, #2a3350 100%)";
}

/** Renders Dither + installed HyDE theme tiles and the selected wallpaper strip. */
export function ThemePanel(props: {
  mode: ModeName;
  theme: ThemeId;
  onTheme: (theme: ThemeId) => void;
  hydeCatalog: HydeCatalog | null;
  hydeWallpaper: string;
  onHydeWallpaper: (name: string) => void;
}): JSX.Element {
  const hydeThemes = () => props.hydeCatalog?.themes ?? [];
  const selectedHyde = () => {
    if (!props.theme.startsWith("hyde:")) return null;
    const entry = hydeThemes().find((item) => item.name === hydeThemeName(props.theme));
    if (!entry) return null;
    const wallpaper = entry.wallpapers.includes(props.hydeWallpaper)
      ? props.hydeWallpaper
      : entry.activeWallpaper || entry.wallpapers[0] || "";
    return { entry, wallpaper };
  };

  return (
    <div class="theme-picker">
      <div class="theme-grid" role="group" aria-label="Themes">
        <button
          type="button"
          class="theme-card"
          aria-pressed={props.theme === "dither"}
          title="Dither"
          onClick={() => props.onTheme("dither")}
        >
          <span class="theme-card-shot theme-card-shot-dither" data-mode={props.mode} />
          <span class="theme-card-meta">
            <span class="theme-card-name">Dither</span>
            <span class="theme-card-swatch" data-mode={props.mode}>
              <i />
            </span>
          </span>
          <Show when={props.theme === "dither"}>
            <span class="theme-card-check" aria-hidden="true">
              <Icon name="check" class="h-2.5 w-2.5" />
            </span>
          </Show>
        </button>

        <For each={hydeThemes()}>
          {(entry) => {
            const id = hydeThemeId(entry.name);
            const on = () => props.theme === id;
            const wall = () =>
              on() && entry.wallpapers.includes(props.hydeWallpaper)
                ? props.hydeWallpaper
                : entry.activeWallpaper || entry.wallpapers[0] || "";
            return (
              <button
                type="button"
                class="theme-card"
                aria-pressed={on()}
                title={`${entry.name}${props.hydeCatalog?.active.theme === entry.name ? " · active in HyDE" : ""}`}
                onClick={() => props.onTheme(id)}
              >
                <span
                  class="theme-card-shot"
                  style={{
                    "background-image": wall() ? `url(${hydeThumbnailUrl(entry.name, wall(), 360)})` : undefined,
                  }}
                >
                  <Show when={props.hydeCatalog?.active.theme === entry.name}>
                    <span class="theme-card-active-dot" title="Active in HyDE" />
                  </Show>
                </span>
                <span class="theme-card-meta">
                  <span class="theme-card-name">{entry.name}</span>
                  <span class="theme-card-swatch" style={{ background: entry.palette.background }}>
                    <i style={{ background: entry.palette.accent }} />
                  </span>
                </span>
                <Show when={on()}>
                  <span class="theme-card-check" aria-hidden="true">
                    <Icon name="check" class="h-2.5 w-2.5" />
                  </span>
                </Show>
              </button>
            );
          }}
        </For>
      </div>

      <Show when={selectedHyde()}>
        {(selected) => (
          <div
            class="hyde-wallpapers theme-wallpaper-strip"
            role="group"
            aria-label={`${selected().entry.name} wallpapers`}
          >
            <For each={selected().entry.wallpapers}>
              {(name) => (
                <button
                  type="button"
                  class={`hyde-wall ${selected().wallpaper === name ? "is-active" : ""}`}
                  aria-pressed={selected().wallpaper === name}
                  title={name}
                  onClick={() => props.onHydeWallpaper(name)}
                >
                  <img
                    src={hydeThumbnailUrl(selected().entry.name, name, 320)}
                    alt=""
                    loading="lazy"
                    decoding="async"
                  />
                  <span class="hyde-wall-name">{name}</span>
                </button>
              )}
            </For>
          </div>
        )}
      </Show>

      <Show when={props.hydeCatalog && hydeThemes().length === 0}>
        <p class="bp-hint px-1">No HyDE themes found in ~/.config/hyde/themes.</p>
      </Show>
    </div>
  );
}
