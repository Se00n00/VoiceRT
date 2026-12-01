# Packaging VoiceRT

VoiceRT ships as a Tauri app with a relocatable CPython backend inside the
installer. There is no system Python or `pip install` step on the user's box.

## One command

```bash
python packaging/build_release.py --target linux --clean
# Windows: python packaging/build_release.py --target windows --clean
```

This builds `backend-dist`, installs the frontend lockfile, builds the Tauri
installer, and prints the artifact path. Use `--skip-backend`,
`--skip-npm-install`, `--skip-installer`, or `--no-verify` for partial runs.
The default bundle is `deb` on Linux and `nsis` on Windows; override it with
`--bundles deb`, `--bundles nsis`, or a comma-separated list.

## Backend bundle

`packaging/build_backend.py` produces `src/tauri/src-tauri/backend-dist`:

- `python/` — python-build-standalone CPython 3.12
- `site-packages/` — runtime wheels (CPU torch, torchaudio, FastAPI, Kokoro)
  plus the pinned `en_core_web_sm` model misaki needs during TTS warm
- `src/`, `engine/` — backend source
- `VERSION` — `git describe` stamp

```bash
python packaging/build_backend.py --target linux --clean
# Windows: python packaging/build_backend.py --target windows --clean
```

The script refuses a cross-host build: build Linux on Linux and Windows on
Windows. Runtime dependencies come from `packaging/requirements-runtime.txt`;
training, benchmarking, Bonsai and Qwen/Triton packages are excluded.

## Installer

```bash
cd src/tauri
npm ci
npm run tauri:build -- --bundles deb       # Linux v1
npm run tauri:build -- --bundles nsis      # Windows v1
```

Tauri bundles `backend-dist` as a resource. On launch the Rust shell spawns
`python -m src.server`, sets `VOICERT_PACKAGED=1`, `VOICERT_LOCAL_LLM=0`,
`VOICERT_ENABLE_BONSAI=0`, points `HF_HOME` at app data, and stops the child
when the app exits. Logs go to `<app data>/logs/backend.log`.

## CI

`.github/workflows/release.yml` builds the Linux `.deb` and Windows `.exe` on
native runners for tags and manual runs. Windows installers cannot be built on
the Linux host; use the workflow or a Windows machine.

## First run

The app starts before the agent is warm. `/health` reports `warming`; model
downloads go to the app data `models/` directory. Cloud LLM profiles need
`GROQ_API_KEY` (default), `ANTHROPIC_API_KEY`, or `OPENAI_API_KEY`; local Qwen
and Bonsai are hidden in the packaged build.
