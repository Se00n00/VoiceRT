# Changelog

Notable changes to VoiceRT, one section per release. Versions follow SemVer;
the README carries only the current version. Add the new section in the same
commit as the version bump, then tag `vX.Y.Z` to publish. The tag build uses
the matching section as the GitHub release body.

## [0.1.0] - 2026-12-02

First public release: a real-time voice agent for the desktop.

### Highlights

- **Real-time voice loop** — Silero VAD → Whisper-base STT → LLM → Kokoro TTS,
  with token, thinking, action, and observation events streamed to the client.
- **Kokoro TTS** — 54 voices across 9 languages, voice listing and switching,
  and per-call voice overrides.
- **Agentic planner** — one planner acts directly or hands steps to
  tag-narrowed specialists, with `write_todos` for multi-step work.
- **28 MCP tools** — shell, files, web, GUI, meta, and planner tools behind
  deny/confirm gates: fork bombs and `rm -rf /` are denied, while sudo, rm,
  docker, and ssh need confirmation.
- **Persistent memory** — L1 working window, L2 episodic vector memory
  (bge-small), and L3 facts, plus sessions that persist and resume in SQLite.
- **Desktop shell** — Tauri 2 app with a single FastAPI backend on `:8004`;
  one instance at a time, backend spawned and stopped with the app.
- **Bundled runtime** — relocatable CPython 3.12 with CPU torch and the pinned
  `en_core_web_sm` model; no system Python or `pip install` required.
- **Cloud LLM profiles** — Groq by default, plus Gemini, Anthropic, OpenAI,
  OpenRouter, DeepSeek, and OpenAI-compatible endpoints; keys live in the OS
  keyring.
- **Interfaces** — WebSocket `/chat`, WebRTC `/talk/offer`, `/term`, `/deep`,
  plus `/health`, `/metrics`, sessions, keys, and voice routes.
- **Installers** — Linux `.deb` and Windows `.exe`, built natively by CI.

### Install

- **Linux:** `sudo apt install ./VoiceRT_0.1.0_amd64.deb`
- **Windows:** run `VoiceRT_0.1.0_x64-setup.exe`

### Notes

- First warm downloads about 600 MB of models (Kokoro and Whisper-base) into
  app data; internet is needed once for that, and cloud LLM turns need it too.
- The default Groq profile needs `GROQ_API_KEY`; other providers need their
  own key.
- Torch is CPU-only in the packaged build; local Qwen/Bonsai profiles are
  source-only.
- Installers are unsigned (SmartScreen or unknown-publisher warnings) and
  there is no auto-update yet.

### Fixed

- Packaged-only warm failure caused by `src.models` importing the Kokoro
  pipeline while the backend was still warming.
- Linux backend now receives `SIGTERM` when the Tauri shell dies, so `kill -9`
  of the app leaves no orphaned backend process.
