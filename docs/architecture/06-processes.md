# 06 — Processes

One backend on `:8004`, started by the Tauri client or manually in development.

## 6.1 Which process is which

| Command | Port | Purpose |
|---|---|---|
| `PYTHONPATH=. .venv/bin/python -m src.server` | 8004 | FastAPI backend (voice + text + GUI) |
| `cd src/frontend && npm run dev` | — | Tauri + SolidJS client (dev backend manual) |
| `voicert` (bundled release) | 8004 | Tauri client spawns `backend-dist` and kills it on exit |

**Run one at a time.** Two agents = two weight copies = duplicated RAM and
contention on the Rust inference sidecar (and CUDA OOM if any GPU path is
active on a 4 GB card).

## 6.2 `src/server` — the backend

Endpoints (`src/server/routes/`):

| Route | File | Purpose |
|---|---|---|
| `GET /health` | `system.py` | liveness, warm state, missing legs |
| `GET /model` | `system.py` | current model profile |
| `POST /model/switch` | `system.py` | hot-swap the LLM leg |
| `GET /metrics?sid=`, `/brain` | `system.py` | counters, health, context and active legs |
| `GET /term/title` | `sessions.py` | session title |
| `GET /term/history` | `sessions.py` | past session transcript |
| `POST /term/stt` | `voice.py` | audio → text |
| `WS /term/stt-stream` | `voice.py` | live partial transcripts |
| `POST /term/say` | `voice.py` | text → audio |
| `WS /term` | `turns.py` | the terminal turn stream |
| `WS /deep` | `turns.py` | the deep-agent turn stream |
| `WS /chat` | `chat.py` | chat turn stream |
| `GET/POST/DELETE /keys` | `keys.py` | provider key storage |
| `POST /talk/offer` | `talk.py` | WebRTC voice offer |

Supporting pieces (`src/server/state.py`): `_build_llm`, `_free_llm_gpu`,
`_maybe_title`, `_compact_sessions`, `switch_model`, `get_agent`,
`_wav_b64`; `create_app` lives in `src/server/__init__.py`.

`/term` runs one turn at a time per session and keeps a pending queue with a
`Queue` plus per-turn `Event`s (`turns.py`, timing out at 120 s).
Turn work is dispatched with `asyncio.create_task`.

`/model/switch` to an explicitly warmed leg resets the lazy-worker latch
(`state.py: switch_model`); offline profiles share the `voicert-infer`
sidecar, which keeps resident qwen/whisper/kokoro/bonsai slots and unloads
the outgoing LLM before committing the new one so the swap never leaves a
dead engine or doubled weights.

`/health` must stay liveness-safe — it answers before the agent exists, which
is what lets the GUI show `backend down` versus `warming` correctly.

## 6.3 The separate voice API is gone

`bridge.py` and `server.py` were merged into `src/server` on `:8004`; there is
no `:8003` process. The old contact/Telegram/WhatsApp routes were retired.

## 6.4 Startup warm is backgrounded

Uvicorn binds before the agent is ready. `create_app` schedules
`state.start_warm()`, which builds the agent in a worker thread and awaits
`agent.warm()`; `/health` reports `warming`, `agent_loaded`, and `warm_error`.
A slow model download therefore leaves a live listener the GUI can query
instead of a silent port. Storing a provider key retries a failed warm.

The previous blocking lifespan warm caused exactly that failure: no socket
while HuggingFace downloads hung, which looked identical to a dead backend.

## 6.5 Failure modes

Turn failures surface as an `error` event; the socket stays open.

| Input | Error | Where |
|---|---|---|
| empty audio | `empty audio` | `CascadePipeline` guard |
| audio over the cap | `audio ... exceeds ... cap` | `CascadePipeline` guard |
| weights missing | warm error | leg warm (reported in `missing`) |
| queue timeout | `server saturated ...` | `AdmissionQueue` |
| RAM/VRAM guard tripped | `GuardRefusal` | `preflight` / `check_budget` |
| Rust binary missing | warm error with build hint | `rust_engine.py` |

## 6.6 Process hygiene

Model subprocesses (`arecord`, `aplay`, docker clients) die with their parents.
When in doubt:

```bash
ps aux | grep -E 'test_toolcall|src.server'
```

## 6.7 See also

- [01-agent.md](01-agent.md) — what `create_app` wraps
