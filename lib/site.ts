/*
Shared constants for the Lumo product page: storage keys, theme colors,
real release links and the source command block. Used by the client
components and the browser boundary helpers.
*/

export const STORE_THEME = "lumo.site.theme";

export type Theme = "paper" | "midnight";

export const THEME_COLORS: Record<Theme, string> = {
  paper: "#FAFAEE",
  midnight: "#070B12"
};

const RELEASE_V001 =
  "https://github.com/Se00n00/Lumo/releases/download/v0.0.1";

export const DOWNLOAD_LINKS = {
  linuxAppImage: `${RELEASE_V001}/Lumo_0.0.1_amd64.AppImage`,
  linuxDeb: `${RELEASE_V001}/Lumo_0.0.1_amd64.deb`,
  linuxRpm: `${RELEASE_V001}/Lumo-0.0.1-1.x86_64.rpm`,
  macosArm64: `${RELEASE_V001}/Lumo_0.0.1_aarch64.dmg`,
  windows: `${RELEASE_V001}/Lumo_0.0.1_x64-setup.exe`,
  iosIpa: `${RELEASE_V001}/Lumo_0.0.1_unsigned.ipa`,
  iosGuide: "https://github.com/Se00n00/Lumo/blob/main/docs/mobile.md#ios",
  androidGuide: "https://github.com/Se00n00/Lumo/blob/main/docs/mobile.md",
  sourceGuide: "https://github.com/Se00n00/Lumo/blob/main/docs/guide.md",
  repo: "https://github.com/Se00n00/Lumo",
  releases: "https://github.com/Se00n00/Lumo/releases/latest",
  docs: "https://github.com/Se00n00/Lumo/blob/main/docs/README.md",
  issues: "https://github.com/Se00n00/Lumo/issues",
  x: "https://x.com/Se00n001"
} as const;

export const SOURCE_COMMANDS = [
  "uv sync",
  "PYTHONPATH=. uv run python -m src.setup",
  "PYTHONPATH=. uv run python -m src.models.download",
  "PYTHONPATH=. uv run python -m src.server",
  "cd src/frontend && npm install && npm run tauri:dev"
].join("\n");
