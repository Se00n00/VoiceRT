"""Terminal bridge: FastAPI service for the Lumo desktop client.

Runs the unified VoiceAgent (voice + terminal turns over one deepagents
loop) and exposes it over HTTP + WebSocket on :8004. Run ONE backend
process (same 4GB GPU).

Endpoints (see ``src/server/routes/`` for the handlers):
- ``GET /health`` — {ok, agent_loaded, missing, warming, warm_error}
- ``GET /net`` — {lan, port, addresses} for connecting phones on the LAN
- ``POST /pair/new`` — one-time QR pairing link (local desktop only)
- ``POST /pair/claim`` {token, device} — exchange code for a phone token
- LAN clients need a paired token (``/health`` and ``/pair/claim`` are public)
- ``GET /model`` — {current, available:[{name, model, backend, desc, ready}]}
- ``POST /model/switch`` {name} — hot-swap the LLM leg (VRAM-safe)
- ``GET /brain`` — {mode, available} (voice agent vs LLM-harness-only)
- ``POST /brain/switch`` {mode} — switch brains (harness rejects /talk/offer)
- ``POST /term/stt`` {pcm_b64, sr} — raw mic PCM -> {text}
- ``WS /term/stt-stream`` — live mic PCM16 mono frames in, partial/final
  transcripts out
- ``POST /term/say`` {text} — text -> {wav_b64, sr} (Kokoro)
- ``GET /term/history?sid=`` — past session messages
- ``POST /attachments`` — upload one file attachment into local data
- ``GET /files/meta?path=&cwd=`` — artifact metadata/preview for a cited file
- ``GET /files/raw?path=&cwd=`` — stream a cited file inline
- ``GET /term/title?sid=`` — persisted session name (no model call)
- ``WS /term`` — full turn + confirm gate
- ``WS /deep`` — autonomous turns over the same agent (confirms auto-pass)
- ``POST /talk/offer`` — WebRTC offer/answer handshake for a duplex call
- ``WS /chat`` — pure Qwen chat (no tools, no confirms)
- ``GET /keys`` — per-provider stored flags (never values)
- ``POST /keys`` {provider, key} — store one key in the OS keychain
- ``DELETE /keys/{provider}`` — remove one key from the OS keychain
- ``POST /keys/login/{provider}/start`` — begin in-app OAuth device login
- ``GET /keys/login/{provider}`` — poll login state (never secrets)
- ``POST /keys/login/{provider}/cancel`` — cancel a pending login
- ``GET /models`` — local pack catalog with installed/download state
- ``POST /models/download`` {id} — start one background pack download
- ``POST /models/activate`` {id} — switch the LLM profile a pack backs
- ``GET /profile`` — local user profile (name, about)
- ``POST /profile`` {name, about} — save the local user profile
- ``GET /update`` — running version vs latest GitHub release
- ``GET /metrics`` — uptime, turns, resources, health, context, legs, policy
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import state
from .auth import RemoteAuthMiddleware
from .routes import (
    chat_router,
    files_router,
    hyde_router,
    keys_router,
    models_router,
    pair_router,
    profile_router,
    sessions_router,
    system_router,
    talk_router,
    turns_router,
    update_router,
    voice_router,
)

__all__ = ["create_app", "app"]


def create_app(agent=None):
    if agent is not None:
        state._agent = agent
    app = FastAPI(title="voice-term bridge")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RemoteAuthMiddleware)
    app.include_router(system_router)
    app.include_router(sessions_router)
    app.include_router(voice_router)
    app.include_router(turns_router)
    app.include_router(chat_router)
    app.include_router(files_router)
    app.include_router(hyde_router)
    app.include_router(talk_router)
    app.include_router(keys_router)
    app.include_router(models_router)
    app.include_router(pair_router)
    app.include_router(profile_router)
    app.include_router(update_router)

    @app.on_event("startup")
    async def _warm():
        state.start_warm()

    return app


app = create_app()
