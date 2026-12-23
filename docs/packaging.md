# Packaging VoiceRT

VoiceRT ships as a Tauri app with a relocatable CPython backend inside the
installer. There is no system Python or `pip install` step on the user's box.

## One command

```bash
python packaging/build_release.py --target linux --clean
# Windows: python packaging/build_release.py --target windows --clean
# Apple silicon: python packaging/build_release.py --target macos-arm64 --clean
```

This builds `backend-dist`, installs the frontend lockfile, builds the Tauri
installer, and prints the artifact path. Use `--skip-backend`,
`--skip-npm-install`, `--skip-installer`, or `--no-verify` for partial runs.
The default bundle is `deb` on Linux, `nsis` on Windows and `dmg` on macOS;
override it with `--bundles appimage,deb,rpm`, `--bundles nsis`, `--bundles
dmg`, or another comma-separated list. Targets are `linux`, `windows`,
`macos-arm64` and `macos-x64`; each must be built on its own native host.

## Backend bundle

`packaging/build_backend.py` produces `src/frontend/src-tauri/backend-dist`:

- `python/` — python-build-standalone CPython 3.12
- `site-packages/` — runtime wheels (FastAPI, Kokoro, Silero VAD + CPU torch)
  plus the pinned `en_core_web_sm` model misaki needs during TTS warm
- `src/`, `engine/` — backend source
- `src/models/inference/bin/voicert-infer` — pure-Rust offline inference
  binary built from `src/models/inference/` (`cargo build --release`)
- `VERSION` — `git describe` stamp

```bash
python packaging/build_backend.py --target linux --clean
# Windows: python packaging/build_backend.py --target windows --clean
# Apple silicon: python packaging/build_backend.py --target macos-arm64 --clean
```

The script refuses a cross-host build: build Linux on Linux, Windows on
Windows and each macOS target on its matching Mac. Runtime dependencies come
from `packaging/requirements-runtime.txt`; training and benchmarking packages
are excluded (offline inference has no torch/Triton runtime dependency; CPU
torch remains only for Silero VAD/audio). Silero VAD is installed without the
`[audio]` extra because the backend only uses its ONNX model through
`soundfile`; pulling `torchaudio`/`torchcodec` adds FFmpeg libraries that break
AppImage bundling. Linux and Windows resolve CPU torch from the PyTorch CPU
index; macOS resolves the arm64 PyPI wheel.

macOS ships Apple silicon only on macOS 14+ (Sonoma): `torch==2.6.0` and
`onnxruntime==1.30.0` no longer publish macOS x86_64 wheels, and the
`onnxruntime` arm64 wheel is tagged `macosx_14_0_arm64`. An Intel `.dmg` with
the bundled Python backend cannot be built from the pinned runtime, so
`tauri.conf.json` sets `bundle.macOS.minimumSystemVersion` to `14.0`.

## Installer

```bash
cd src/frontend
npm ci
npm run tauri:build -- --bundles appimage,deb,rpm   # Linux: AppImage, .deb, .rpm
npm run tauri:build -- --bundles nsis               # Windows: .exe
npm run tauri:build -- --bundles dmg                # macOS arm64: .dmg
```

Artifacts land under `src/frontend/src-tauri/target/release/bundle/<kind>/`:
`VoiceRT_0.0.1_amd64.AppImage`, `VoiceRT_0.0.1_amd64.deb`,
`VoiceRT-0.0.1-1.x86_64.rpm`, `VoiceRT_0.0.1_aarch64.dmg` and
`VoiceRT_0.0.1_x64-setup.exe`. The Linux AppImage bundler (`linuxdeploy`)
scans the bundled backend; `build_release.py` adds the bundled library
directories to `LD_LIBRARY_PATH` so its dependency pass resolves them. The
macOS DMG is unsigned; on first launch clear the quarantine flag or allow it
in System Settings.

Tauri bundles `backend-dist` as a resource. On launch the Rust shell spawns
`python -m src.server`, sets `VOICERT_PACKAGED=1`, `VOICERT_LOCAL_LLM=1`,
`VOICERT_ENABLE_BONSAI=1`, points `HF_HOME` at app data, and stops the child
when the app exits. Logs go to `<app data>/logs/backend.log`.

## Version bump

The version is duplicated in five places; change them together:

| File | Field |
|---|---|
| `src/frontend/src-tauri/tauri.conf.json` | `version` — drives installer filenames |
| `src/frontend/package.json` | `version` — `npm version X --no-git-tag-version` in `src/frontend` also updates `package-lock.json` |
| `src/frontend/src-tauri/Cargo.toml` | `[package] version` — `Cargo.lock` follows on the next `cargo check` |
| `pyproject.toml` | `[project] version` |
| `uv.lock` | `[[package]] voice-pipeline` version — refresh with `uv lock` |

Then add the release to `docs/CHANGELOG.md` as `### vX.Y.Z — Mon D, YYYY`,
commit, tag `vX.Y.Z` (the tag must match `tauri.conf.json`), and push the tag.
Tags are immutable: never move one, bump the version instead. Build after
tagging; the bundled `VERSION` stamp is `git describe` at build time.

## Changelog and release notes

`docs/CHANGELOG.md` is the curated, versioned record; the README carries only
the current release. Put the changelog entry in the same commit as the version
bump. The tag build checks that the top section matches the tag and uses it as
the GitHub release body; `.github/workflows/release-notes.yml` re-syncs a
published release when its section changes on `main`.

## CI

`.github/workflows/release.yml` builds on native runners:

| Job | Runner | Artifacts |
|---|---|---|
| `build` (`linux`) | `ubuntu-22.04` | `.AppImage`, `.deb`, `.rpm` |
| `build` (`windows`) | `windows-latest` | `.exe` |
| `build` (`macos-arm64`) | `macos-15` | `.dmg` |
| `ios` | `macos-latest` | unsigned `.ipa` via `tauri ios build --no-sign` |

Only a tag push runs the `release` job that publishes the assets; manual runs
stop at artifacts. To publish assets for an existing immutable tag such as
`v0.0.1`, run the workflow manually from `main` with `publish_tag=v0.0.1`; it
checks the tag against the top `docs/CHANGELOG.md` version and uploads to that
release without moving the tag. Windows and macOS installers cannot be built on
Linux; use the workflow or a native machine. The unsigned iOS `.ipa` is
expected at `src/frontend/src-tauri/gen/apple/build/arm64/VoiceRT.ipa` and is
uploaded as `VoiceRT_0.0.1_unsigned.ipa`.

## First run

The app starts before the agent is warm. `/health` reports `warming`; model
downloads go to the app data `models/` directory. The bottom Settings panel
lists offline packs (Qwen3-0.6B, Whisper-base, Kokoro-82M, Bonsai 27B PTQ1_0)
with download/ready state and cloud providers with in-app GitHub OAuth,
auto-detected local logins, or BYOK entry (`GROQ_API_KEY`,
`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, etc.).

## Mobile

The Android thin client, iOS unsigned `.ipa`, and QR pairing flow are covered
in [`docs/mobile.md`](mobile.md).
