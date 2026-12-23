/**
 * Appearance content for the bottom back panel: theme presets shown as
 * miniature VoiceRT windows and the two backdrop surfaces previewed in
 * the active palette.
 *
 * Contract: controlled by app.tsx (theme/wallpaper signals + callbacks);
 * exports preset metadata for the onboarding tour. No storage here.
 */
import { For, Show } from "solid-js";
import type { JSX } from "solid-js";
import { Icon } from "./Icon.js";

export type ThemeName = "dark" | "light" | "arch";
export type WallpaperName = "dither" | "none";

type ThemeOption = {
  id: ThemeName;
  label: string;
  tagline: string;
  note: string;
  preview: string;
  ink: string;
  surface: string;
  edge: string;
  dot: string;
  accent: string;
  swatches: string[];
};

type WallpaperOption = {
  id: WallpaperName;
  label: string;
  tagline: string;
  preview: string;
  caption: string;
};

export const THEMES: ThemeOption[] = [
  {
    id: "dark",
    label: "Dark",
    tagline: "Midnight",
    note: "Near-black surfaces with a sky-blue accent.",
    preview: "linear-gradient(135deg, #05070b 0%, #101826 100%)",
    ink: "rgba(255,255,255,0.42)",
    surface: "rgba(4,8,14,0.72)",
    edge: "rgba(255,255,255,0.17)",
    dot: "rgba(255,255,255,0.34)",
    accent: "#38bdf8",
    swatches: ["#070b11", "#e2e8f0", "#38bdf8"],
  },
  {
    id: "light",
    label: "Light",
    tagline: "Paper",
    note: "Paper-white surfaces with ink-blue accents.",
    preview: "linear-gradient(135deg, #e8edf6 0%, #ffffff 100%)",
    ink: "rgba(20,30,60,0.42)",
    surface: "rgba(255,255,255,0.92)",
    edge: "rgba(20,30,60,0.15)",
    dot: "rgba(2,132,199,0.24)",
    accent: "#0284c7",
    swatches: ["#eef2f9", "#10162a", "#0284c7"],
  },
  {
    id: "arch",
    label: "Arch Linux",
    tagline: "Electric",
    note: "Deep navy with Arch's electric blue accent.",
    preview: "linear-gradient(135deg, #020814 0%, #0a4f78 100%)",
    ink: "rgba(125,211,252,0.58)",
    surface: "rgba(2,10,20,0.55)",
    edge: "rgba(125,211,252,0.26)",
    dot: "rgba(53,182,234,0.55)",
    accent: "#35b6ea",
    swatches: ["#020814", "#1793d1", "#a7e6ff"],
  },
];

export const WALLPAPERS: WallpaperOption[] = [
  {
    id: "dither",
    label: "Dither",
    tagline: "Animated dot field",
    preview:
      "radial-gradient(circle at 1px 1px, rgba(255,255,255,0.55) 1px, transparent 1px) 0 0 / 6px 6px, #05070b",
    caption: "Animated dot field behind the chat.",
  },
  {
    id: "none",
    label: "Flat",
    tagline: "Clean still surface",
    preview: "linear-gradient(135deg, #05070b 0%, #10151f 100%)",
    caption: "One clean surface, no motion.",
  },
];

/** Backdrop preview surface matched to the active theme. */
const BACKDROPS: Record<ThemeName, Record<WallpaperName, { bg: string; dot: string }>> = {
  dark: {
    dither: { bg: "radial-gradient(ellipse at 50% 38%, #132135 0%, #05070b 74%)", dot: "rgba(255,255,255,0.62)" },
    none: { bg: "linear-gradient(145deg, #070a10 0%, #0d121b 100%)", dot: "transparent" },
  },
  light: {
    dither: { bg: "radial-gradient(ellipse at 50% 38%, #ffffff 0%, #e6ecf7 78%)", dot: "rgba(2,132,199,0.45)" },
    none: { bg: "linear-gradient(145deg, #f7f9fd 0%, #e5ebf6 100%)", dot: "transparent" },
  },
  arch: {
    dither: { bg: "radial-gradient(ellipse at 50% 38%, #0b4a72 0%, #020812 76%)", dot: "rgba(53,182,234,0.68)" },
    none: { bg: "linear-gradient(145deg, #020812 0%, #052238 100%)", dot: "transparent" },
  },
};

/** Resolve preset metadata by id, falling back to the first theme. */
function themeById(id: ThemeName): ThemeOption {
  return THEMES.find((t) => t.id === id) ?? THEMES[0]!;
}

/** Selection tick layered over a preview shot. */
function Picked(props: { on: boolean }): JSX.Element {
  return (
    <Show when={props.on}>
      <span class="bp-tile-check" aria-hidden="true">
        <Icon name="check" class="h-2.5 w-2.5" />
      </span>
    </Show>
  );
}

/** Miniature app window contents painted with one theme's tokens. */
function ShotContents(props: { theme: ThemeOption }): JSX.Element {
  return (
    <>
      <span class="absolute inset-x-2.5 top-2.5 flex items-center gap-1.5">
        <span class="h-1.5 w-1.5 rounded-[2px]" style={{ background: props.theme.accent }} />
        <span class="h-1 w-7 rounded-full" style={{ background: props.theme.ink }} />
      </span>
      <span class="absolute inset-x-3 top-1/2 -translate-y-1/2 space-y-1">
        <span class="block h-1 w-3/4 rounded-full" style={{ background: props.theme.ink }} />
        <span class="block h-1 w-1/2 rounded-full" style={{ "background-color": props.theme.ink, opacity: "0.55" }} />
      </span>
      <span
        class="absolute inset-x-3 bottom-2 flex h-5 items-center rounded-md px-1.5"
        style={{ background: props.theme.surface, "box-shadow": `inset 0 0 0 1px ${props.theme.edge}` }}
      >
        <span class="h-1 w-1/2 rounded-full" style={{ "background-color": props.theme.ink, opacity: "0.45" }} />
        <span class="ml-auto h-2 w-2 rounded-full" style={{ background: props.theme.accent }} />
      </span>
    </>
  );
}

/** Renders theme palette tiles and backdrop tiles for the open panel. */
export function ThemePanel(props: {
  theme: ThemeName;
  wallpaper: WallpaperName;
  onTheme: (theme: ThemeName) => void;
  onWallpaper: (wallpaper: WallpaperName) => void;
}): JSX.Element {
  const current = () => themeById(props.theme);
  const backdrop = (id: WallpaperName) => BACKDROPS[props.theme][id] ?? BACKDROPS.dark[id];

  return (
    <div class="grid gap-3 md:grid-cols-2">
      <section class="bp-card p-3.5">
        <div class="mb-3 flex items-baseline justify-between gap-2">
          <p class="bp-label">Theme</p>
          <p class="bp-caption">Palette + accent</p>
        </div>
        <div class="grid grid-cols-3 gap-2" role="group" aria-label="Theme">
          <For each={THEMES}>
            {(option) => {
              const on = () => props.theme === option.id;
              return (
                <button
                  type="button"
                  title={`${option.label} theme`}
                  aria-pressed={on()}
                  onClick={() => props.onTheme(option.id)}
                  class="bp-tile group relative rounded-xl p-1.5 text-left"
                >
                  <span
                    class="theme-shot"
                    style={`--shot-dot:${option.dot};background:${option.preview};`}
                  >
                    <ShotContents theme={option} />
                  </span>
                  <span class="mt-2 flex items-start justify-between gap-2 px-1 pb-0.5">
                    <span class="min-w-0">
                      <span class={`block truncate text-[11px] leading-tight ${on() ? "text-white" : "text-white/75"}`}>
                        {option.label}
                      </span>
                      <span class="mt-0.5 block truncate text-[9.5px] leading-tight text-white/40">
                        {option.tagline}
                      </span>
                    </span>
                    <span class="mt-0.5 hidden shrink-0 -space-x-1 sm:flex" aria-hidden="true">
                      <For each={option.swatches}>
                        {(color) => (
                          <span
                            class="h-2.5 w-2.5 rounded-full ring-1 ring-black/30"
                            style={{ background: color }}
                          />
                        )}
                      </For>
                    </span>
                  </span>
                  <Picked on={on()} />
                </button>
              );
            }}
          </For>
        </div>
        <p class="bp-hint mt-3">{current().note} Saved on this device.</p>
      </section>

      <section class="bp-card p-3.5">
        <div class="mb-3 flex items-baseline justify-between gap-2">
          <p class="bp-label">Backdrop</p>
          <p class="bp-caption">Behind the chat</p>
        </div>
        <div class="grid grid-cols-2 gap-2" role="group" aria-label="Backdrop">
          <For each={WALLPAPERS}>
            {(option) => {
              const on = () => props.wallpaper === option.id;
              const look = () => backdrop(option.id);
              return (
                <button
                  type="button"
                  title={`${option.label} wallpaper`}
                  aria-pressed={on()}
                  onClick={() => props.onWallpaper(option.id)}
                  class="bp-tile group relative rounded-xl p-1.5 text-left"
                >
                  <span
                    class={`theme-shot ${option.id === "dither" ? "theme-shot-dither" : "theme-shot-plain"}`}
                    style={`--shot-dot:${look().dot};background:${look().bg};`}
                  >
                    <ShotContents theme={current()} />
                  </span>
                  <span class="mt-2 flex items-center justify-between gap-2 px-1 pb-0.5">
                    <span class="min-w-0">
                      <span class={`block truncate text-[11px] leading-tight ${on() ? "text-white" : "text-white/75"}`}>
                        {option.label}
                      </span>
                      <span class="mt-0.5 block truncate text-[9.5px] leading-tight text-white/40">
                        {option.tagline}
                      </span>
                    </span>
                    <span
                      class={`flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-full ring-1 ${
                        on() ? "bg-sky-400 text-slate-950 ring-sky-300/60" : "ring-white/20"
                      }`}
                      aria-hidden="true"
                    >
                      <Show when={on()}>
                        <span class="h-1.5 w-1.5 rounded-full bg-slate-950" />
                      </Show>
                    </span>
                  </span>
                  <Picked on={on()} />
                </button>
              );
            }}
          </For>
        </div>
        <p class="bp-hint mt-3">Backdrops preview in the active theme and apply live.</p>
      </section>
    </div>
  );
}
