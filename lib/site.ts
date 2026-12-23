/*
Shared constants for the VoiceRT product page: storage keys, theme colors,
real release links and the source command block. Used by the client
components and the browser boundary helpers.
*/

export const STORE_THEME = "voicert.site.theme";

export type Theme = "paper" | "midnight";

export const THEME_COLORS: Record<Theme, string> = {
  paper: "#FAFAEE",
  midnight: "#070B12"
};

const RELEASE_V001 =
  "https://github.com/Se00n00/VoiceRT/releases/download/v0.0.1";

export const DOWNLOAD_LINKS = {
  linuxAppImage: `${RELEASE_V001}/VoiceRT_0.0.1_amd64.AppImage`,
  linuxDeb: `${RELEASE_V001}/VoiceRT_0.0.1_amd64.deb`,
  linuxRpm: `${RELEASE_V001}/VoiceRT-0.0.1-1.x86_64.rpm`,
  macosArm64: `${RELEASE_V001}/VoiceRT_0.0.1_aarch64.dmg`,
  windows: `${RELEASE_V001}/VoiceRT_0.0.1_x64-setup.exe`,
  iosIpa: `${RELEASE_V001}/VoiceRT_0.0.1_unsigned.ipa`,
  iosGuide: "https://github.com/Se00n00/VoiceRT/blob/main/docs/mobile.md#ios",
  androidGuide: "https://github.com/Se00n00/VoiceRT/blob/main/docs/mobile.md",
  sourceGuide: "https://github.com/Se00n00/VoiceRT/blob/main/docs/guide.md",
  repo: "https://github.com/Se00n00/VoiceRT",
  releases: "https://github.com/Se00n00/VoiceRT/releases/latest",
  docs: "https://github.com/Se00n00/VoiceRT/blob/main/docs/README.md",
  issues: "https://github.com/Se00n00/VoiceRT/issues",
  x: "https://x.com/Se00n001"
} as const;

export const SOURCE_COMMANDS = [
  "uv sync",
  "PYTHONPATH=. uv run python -m src.setup",
  "PYTHONPATH=. uv run python -m src.models.download",
  "PYTHONPATH=. uv run python -m src.server",
  "cd src/frontend && npm install && npm run tauri:dev"
].join("\n");
