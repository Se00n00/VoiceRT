/**
 * Bottom-bar appearance picker: theme presets and chat wallpaper.
 *
 * Contract: controlled by app.tsx (theme/wallpaper signals + callbacks);
 * offers the animated Dither backdrop or a flat backdrop. No storage here.
 */
import { For } from "solid-js";

export type ThemeName = "dark" | "light" | "arch";
export type WallpaperName = "dither" | "none";

type ThemeOption = {
  id: ThemeName;
  label: string;
  preview: string;
};

type WallpaperOption = {
  id: WallpaperName;
  label: string;
  preview: string;
};

export const THEMES: ThemeOption[] = [
  { id: "dark", label: "Dark", preview: "linear-gradient(135deg, #05070b 0%, #1a2330 100%)" },
  { id: "light", label: "Light", preview: "linear-gradient(135deg, #dfe3ef 0%, #ffffff 100%)" },
  { id: "arch", label: "Arch Linux", preview: "linear-gradient(135deg, #020408 0%, #0b5f8f 100%)" },
];

export const WALLPAPERS: WallpaperOption[] = [
  {
    id: "dither",
    label: "Dither",
    preview:
      "radial-gradient(circle at 1px 1px, rgba(255,255,255,0.55) 1px, transparent 1px) 0 0 / 6px 6px, #05070b",
  },
  { id: "none", label: "Flat", preview: "linear-gradient(135deg, #05070b 0%, #10151f 100%)" },
];

export function ThemePanel(props: {
  theme: ThemeName;
  wallpaper: WallpaperName;
  onTheme: (theme: ThemeName) => void;
  onWallpaper: (wallpaper: WallpaperName) => void;
  onClose: () => void;
}) {
  return (
    <div class="theme-panel rounded-2xl bg-[#070c14]/95 p-3 text-white shadow-2xl ring-1 ring-white/15 backdrop-blur-xl">
      <div class="mb-2.5 flex items-center justify-between">
        <p class="text-[10px] uppercase tracking-widest text-white/40">Appearance</p>
        <button
          type="button"
          title="Close appearance picker"
          aria-label="Close appearance picker"
          onClick={props.onClose}
          class="flex h-6 w-6 items-center justify-center rounded-full text-white/50 transition hover:bg-white/10 hover:text-white"
        >
          <svg viewBox="0 0 16 16" class="h-3 w-3" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round">
            <path d="M4 4l8 8M12 4l-8 8" />
          </svg>
        </button>
      </div>

      <p class="mb-1.5 text-[10px] uppercase tracking-widest text-white/30">Theme</p>
      <div class="grid grid-cols-3 gap-2">
        <For each={THEMES}>
          {(option) => (
            <button
              type="button"
              title={`${option.label} theme`}
              aria-pressed={props.theme === option.id}
              onClick={() => props.onTheme(option.id)}
              class={`group rounded-xl p-1 text-left ring-1 transition ${
                props.theme === option.id
                  ? "bg-white/10 ring-sky-400/80"
                  : "ring-white/10 hover:bg-white/[0.06] hover:ring-white/20"
              }`}
            >
              <span
                class="block h-12 overflow-hidden rounded-lg ring-1 ring-black/40"
                style={{ background: option.preview }}
              />
              <span class="mt-1.5 flex items-center gap-1.5 px-0.5 pb-0.5 text-[10px] text-white/70">
                <span class={`h-1.5 w-1.5 rounded-full ${props.theme === option.id ? "bg-sky-300" : "bg-white/25"}`} />
                <span class="truncate">{option.label}</span>
              </span>
            </button>
          )}
        </For>
      </div>

      <p class="mb-1.5 mt-3 text-[10px] uppercase tracking-widest text-white/30">Wallpaper</p>
      <div class="grid grid-cols-3 gap-2">
        <For each={WALLPAPERS}>
          {(option) => (
            <button
              type="button"
              title={`${option.label} wallpaper`}
              aria-pressed={props.wallpaper === option.id}
              onClick={() => props.onWallpaper(option.id)}
              class={`group rounded-xl p-1 text-left ring-1 transition ${
                props.wallpaper === option.id
                  ? "bg-white/10 ring-sky-400/80"
                  : "ring-white/10 hover:bg-white/[0.06] hover:ring-white/20"
              }`}
            >
              <span
                class="block h-10 overflow-hidden rounded-lg ring-1 ring-black/40"
                style={{ background: option.preview }}
              />
              <span class="mt-1.5 flex items-center gap-1.5 px-0.5 pb-0.5 text-[10px] text-white/70">
                <span class={`h-1.5 w-1.5 rounded-full ${props.wallpaper === option.id ? "bg-sky-300" : "bg-white/25"}`} />
                <span class="truncate">{option.label}</span>
              </span>
            </button>
          )}
        </For>
      </div>

      <p class="mt-2.5 text-[10px] leading-relaxed text-white/35">
        Arch Linux applies the blue accent. Choices stay on this device.
      </p>
    </div>
  );
}
