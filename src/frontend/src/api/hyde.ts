/**
 * Local HyDE theme catalog client: installed themes, wallpapers and palettes
 * exposed by the desktop backend from ~/.config/hyde.
 *
 * Contract: read-only fetch + URL builders; no storage. Used by app.tsx and
 * ThemePanel.tsx to render the HyDE theme picker and wallpaper.
 */
import { apiFetch, getAPI } from "./client.js";

export type HydePalette = {
  background: string;
  foreground: string;
  accent: string;
  accent2: string;
  dark: boolean;
};

export type HydeThemeInfo = {
  name: string;
  wallpapers: string[];
  activeWallpaper: string;
  palette: HydePalette;
  font: string;
};

export type HydeCatalog = {
  root: string;
  active: { theme: string; wallpaper: string };
  themes: HydeThemeInfo[];
};

/** Fetch the installed HyDE catalog from the local backend. */
export async function fetchHydeCatalog(): Promise<HydeCatalog | null> {
  if (!getAPI()) return null;
  try {
    const response = await apiFetch(`/hyde/themes`);
    if (!response.ok) return null;
    const data = (await response.json()) as HydeCatalog;
    if (!data || !Array.isArray(data.themes)) return null;
    return data;
  } catch {
    return null;
  }
}

/** Absolute URL for one HyDE wallpaper file. */
export function hydeWallpaperUrl(theme: string, name: string): string {
  return `${getAPI()}/hyde/wallpaper?theme=${encodeURIComponent(theme)}&name=${encodeURIComponent(name)}`;
}

/** Absolute URL for a cached HyDE wallpaper thumbnail. */
export function hydeThumbnailUrl(theme: string, name: string, width = 320): string {
  return `${getAPI()}/hyde/thumbnail?theme=${encodeURIComponent(theme)}&name=${encodeURIComponent(name)}&width=${width}`;
}

/** Parse #rrggbb into an [r, g, b] triple, defaulting to neutral gray. */
export function hexToRgb(hex: string): [number, number, number] {
  const raw = String(hex || "").replace("#", "");
  if (!/^[0-9a-fA-F]{6}$/.test(raw)) return [128, 128, 128];
  return [
    parseInt(raw.slice(0, 2), 16),
    parseInt(raw.slice(2, 4), 16),
    parseInt(raw.slice(4, 6), 16),
  ];
}

/** Pick dark or light ink for text drawn on top of a background color. */
export function contrastInk(hex: string): string {
  const [r, g, b] = hexToRgb(hex);
  const brightness = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
  return brightness > 0.58 ? "#0b0b0f" : "#ffffff";
}
