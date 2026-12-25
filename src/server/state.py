"""Shared process state for the voice-term bridge routes.

Single-process singletons (agent, model profile, session bookkeeping) live
here so every route module imports the same objects.
"""

import asyncio
import base64
import os
import threading
import time

import numpy as np

from src.agent.store import VoicertStore
from src.setup import VoicertSetup

__all__ = [
    "MODEL_PROFILES",
    "_brain",
    "_build_llm",
    "_compact_sessions",
    "_compacted_for",
    "_current_model",
    "_free_llm_gpu",
    "_lock",
    "_maybe_title",
    "_seen_sids",
    "_titled_sids",
    "_t_boot",
    "_wav_b64",
    "bonsai_available",
    "get_agent",
    "get_brain_mode",
    "note_turn_end",
    "note_turn_start",
    "profile_available",
    "qwen_available",
    "qwen_leg",
    "retry_warm",
    "start_warm",
    "switch_brain_mode",
    "visible_profiles",
    "warm_status",
]

_t_boot = time.time()
_agent = None
_agent_lock = threading.Lock()
_switch_lock = None
_warm_task = None
_warm_event = None
_warm_state = {"started": False, "warming": False, "warm_error": ""}


def warm_status() -> dict:
    """Warm task state for /health while the backend stays live.

    ..
    """
    return dict(_warm_state)


def start_warm() -> None:
    """Start the one background warm task (idempotent).

    ..
    """
    global _warm_task, _warm_event
    if _warm_event is None:
        _warm_event = asyncio.Event()
    if _warm_task is not None and not _warm_task.done():
        return
    _warm_task = asyncio.create_task(_warm_agent())


def retry_warm() -> None:
    """Rebuild the agent and warm again after a fixable failure.

    ..
    """
    global _agent
    if _warm_task is not None and not _warm_task.done():
        return
    with _agent_lock:
        agent = _agent
        if agent is not None and getattr(agent, "warmed", False):
            return
        _agent = None
    start_warm()


async def _warm_agent() -> None:
    """Build and warm the agent without blocking uvicorn bind.

    ..
    """
    _warm_state["started"] = True
    _warm_state["warming"] = True
    _warm_state["warm_error"] = ""
    try:
        agent = await asyncio.to_thread(get_agent)
        await agent.warm()
    except Exception as exc:  # noqa: BLE001 - reported on /health
        _warm_state["warm_error"] = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        _warm_state["warming"] = False
        if _warm_event is not None:
            _warm_event.set()


def _lock():
    global _switch_lock
    import asyncio as _aio

    try:
        loop = _aio.get_running_loop()
    except RuntimeError:
        loop = None
    if _switch_lock is None or (
        loop is not None and getattr(_switch_lock, "_loop", None) is not loop
    ):
        _switch_lock = _aio.Lock()
    return _switch_lock


MODEL_PROFILES = {
    "qwen": {
        "name": "qwen",
        "label": "qwen3-0.6B",
        "model": "Qwen/Qwen3-0.6B",
        "backend": "qwen",
        "desc": "0.6B pure-Rust CPU leg — default local chat/router",
        "ready": True,
    },
    "bonsai": {
        "name": "bonsai",
        "label": "bonsai-2-27b-ptq1_0",
        "model": "prism-ml/Ternary-Bonsai-2-27B",
        "backend": "bonsai",
        "desc": "27B ternary pure-Rust CPU leg (PTQ1_0 GGUF)",
        "ready": True,
    },
    "opencode": {
        "name": "opencode",
        "label": "subq-savant-1.5",
        "model": "subq-savant-1.5",
        "backend": "opencode",
        "desc": "OpenCode API via LangChain (auto-reads OpenCode login or key)",
        "ready": True,
    },
    "github_copilot": {
        "name": "github_copilot",
        "label": "github-copilot",
        "model": "gpt-4o-mini",
        "backend": "github_copilot",
        "desc": "GitHub Copilot via OAuth/API token (auto-detected login or BYOK)",
        "ready": True,
    },
    "gemini": {
        "name": "gemini",
        "label": "gemini-3.5-flash",
        "model": "gemini-3.5-flash",
        "backend": "gemini",
        "desc": "Google Gemini via LangChain (needs GEMINI_API_KEY)",
        "ready": True,
    },
    "groq": {
        "name": "groq",
        "label": "gpt-oss-120b",
        "model": "openai/gpt-oss-120b",
        "backend": "groq",
        "desc": "Groq cloud via LangChain (no GPU; needs GROQ_API_KEY)",
        "ready": True,
    },
    "anthropic": {
        "name": "anthropic",
        "label": "claude-sonnet",
        "model": "claude-sonnet-4-5",
        "backend": "anthropic",
        "desc": "Claude via LangChain (no GPU; needs ANTHROPIC_API_KEY)",
        "ready": True,
    },
    "openai": {
        "name": "openai",
        "label": "gpt-4o-mini",
        "model": "gpt-4o-mini",
        "backend": "openai",
        "desc": "OpenAI via LangChain (no GPU; needs OPENAI_API_KEY)",
        "ready": True,
    },
    "openrouter": {
        "name": "openrouter",
        "label": "openrouter",
        "model": "deepseek/deepseek-chat",
        "backend": "openrouter",
        "desc": "Any OpenRouter model via LangChain (needs OPENROUTER_API_KEY)",
        "ready": True,
    },
    "deepseek": {
        "name": "deepseek",
        "label": "deepseek-chat",
        "model": "deepseek-chat",
        "backend": "deepseek",
        "desc": "DeepSeek via LangChain (no GPU; needs DEEPSEEK_API_KEY)",
        "ready": True,
    },
    "compat": {
        "name": "compat",
        "label": "openai-compat",
        "model": "",
        "backend": "openai_compat",
        "desc": "Any OpenAI-compatible endpoint (needs OPENAI_COMPAT_BASE_URL + OPENAI_COMPAT_MODEL)",
        "ready": True,
    },
}


def _flag(name: str, default: str = "1") -> bool:
    """Read a boolean environment flag with a default.

    ..
    """
    raw = os.environ.get(name, default).strip().lower()
    return raw not in ("0", "false", "no", "off", "disable")


def qwen_available() -> bool:
    """Whether the local Rust Qwen leg can run in this build.

    ..
    """
    if not _flag("VOICERT_LOCAL_LLM"):
        return False
    from src.models.rust_engine import rust_engine_available

    return rust_engine_available()


def bonsai_available() -> bool:
    """Whether the local Rust Bonsai leg can run in this build.

    ..
    """
    if not _flag("VOICERT_ENABLE_BONSAI"):
        return False
    from src.models.rust_engine import rust_engine_available

    return rust_engine_available()


def profile_available(name: str) -> bool:
    """Whether a profile is usable in this build.

    ..
    """
    key = str(name or "").strip().lower()
    if key == "qwen":
        return qwen_available()
    if key == "bonsai":
        return bonsai_available()
    return key in MODEL_PROFILES


def visible_profiles() -> dict:
    """Profiles offered by /model for this build.

    ..
    """
    return {k: v for k, v in MODEL_PROFILES.items() if profile_available(k)}


DEFAULT_MODEL = "opencode"
"""Boot profile (OpenCode/free model); falls back to local/legacy legs."""

_current_model = {"name": DEFAULT_MODEL, "packing": ""}


# Brain mode: "voice" runs the full voice agent (voice pipeline on top of
# the main LLM harness); "harness" runs just the LLM harness (text turns
# only, no duplex voice). The LLM harness itself (cloud/local via
# MODEL_PROFILES) is shared by both brains. The harness brain defaults to
# DEFAULT_MODEL: entering it stashes the voice brain's model in
# "prev_model" and auto-switches, leaving it restores the stash.
_brain = {"mode": "voice", "prev_model": "", "prev_packing": ""}


def get_brain_mode() -> str:
    """Current brain mode, "voice" or "harness".

    ..
    """
    mode = str((_brain or {}).get("mode") or "voice").lower()
    return mode if mode in ("voice", "harness") else "voice"


async def switch_brain_mode(mode: str) -> dict:
    """Switch brains, defaulting the harness to DEFAULT_MODEL. Never raises.

    Entering "harness" auto-switches the shared harness to DEFAULT_MODEL
    (the local qwen leg is a chat/router, not an agentic brain) and stashes
    the voice brain's model; returning to "voice" restores the stash
    when it is still DEFAULT_MODEL. Model failures ride along as
    out["model"], the brain switch itself still lands.
    ..
    """
    name = str(mode or "").strip().lower()
    if name not in ("voice", "harness"):
        return {"kind": "error",
                "message": f"unknown brain {mode!r}; available: ['voice', 'harness']"}
    if name == get_brain_mode():
        return {"kind": "ok", "mode": name, "note": "already active"}
    _brain["mode"] = name
    out: dict = {"kind": "ok", "mode": name}
    try:
        if name == "harness":
            if (_current_model.get("name") or "") != DEFAULT_MODEL:
                _brain["prev_model"] = str(_current_model.get("name") or "")
                _brain["prev_packing"] = str(_current_model.get("packing") or "")
                out["model"] = await switch_model(DEFAULT_MODEL)
        else:
            prev = str(_brain.get("prev_model") or "")
            prev_pack = str(_brain.get("prev_packing") or "")
            _brain["prev_model"] = ""
            _brain["prev_packing"] = ""
            if prev and profile_available(prev) and (_current_model.get("name") or "") == DEFAULT_MODEL:
                out["model"] = await switch_model(prev, packing=prev_pack)
    except Exception as exc:
        out["model"] = {"kind": "error", "message": str(exc)[:200]}
    return out


def _build_llm(profile: dict):
    """Construct (unwarmed) LLM leg for a profile. Monkeypatched in tests."""
    from src.models.llm import LlmConfig, LlmModel

    cfg = LlmConfig(
        model=profile["model"],
        backend=profile.get("backend", "qwen"),
        **({"bonsai_packing": profile["bonsai_packing"]}
           if profile.get("bonsai_packing") else {}),
    )
    return LlmModel(cfg)


def _free_llm_gpu():
    try:
        import gc as _gc

        _gc.collect()
    except Exception:
        pass
    try:
        import torch as _t

        if _t.cuda.is_available():
            _t.cuda.empty_cache()
            try:
                _t.cuda.ipc_collect()
            except Exception:
                pass
    except Exception:
        pass


_seen_sids: set = set()

_compacted_for: dict = {}


_titled_sids: set = set()


_turns = {"done": 0, "total_s": 0.0, "last_s": 0.0, "active": 0}


def note_turn_start() -> float:
    _turns["active"] += 1
    return time.monotonic()


def note_turn_end(t0: float) -> None:
    try:
        dt = max(0.0, time.monotonic() - t0)
    except Exception:
        dt = 0.0
    _turns["active"] = max(0, _turns["active"] - 1)
    _turns["done"] += 1
    _turns["total_s"] += dt
    _turns["last_s"] = dt


async def _maybe_title(agent, sid, text, ws) -> None:
    """Name the session from its opening utterance, once, in parallel. Never raises.

    Fired as a background task while the first turn streams so the title
    updates independently of the answer. AI output is 2-3 words; if the
    model is unavailable or unparsable, a derived first-message title keeps
    the session named.

    Everything about this is best-effort — a name is decoration on an exit
    card, and the client falls back to an offline name when it never arrives.
    """
    try:
        if not sid or sid in _titled_sids:
            return
        _titled_sids.add(sid)
        sessions = getattr(agent, "sessions", None)

        if sessions is not None:
            try:
                if sessions.get_title(sid):
                    return
            except Exception:
                pass
        from src.agent.title import derive_title, generate_title

        first = str(text or "")
        if sessions is not None:
            try:
                for item in sessions.history(sid) or []:
                    if not isinstance(item, dict):
                        continue
                    if str(item.get("role") or "") == "user" and str(item.get("content") or "").strip():
                        first = str(item.get("content"))
                        break
            except Exception:
                pass
        ai_title, _reason = await generate_title(
            getattr(agent, "llm", None),
            first,
            max_words=3,
            chat_model=getattr(agent, "chat_model", None),
        )
        title = ai_title or derive_title(first)
        if not title:
            return
        if sessions is not None:
            try:
                sessions.set_title(sid, title)
            except Exception:
                pass
        await ws.send_json({"event": "title", "title": title,
                            "session_id": sid})
    except Exception:
        pass

SUMMARIZE_PROMPT = (
    "Summarize this conversation in at most 150 words: keep facts, "
    "decisions, file paths touched, and errors seen. Reply with the "
    "summary only, no preamble. Conversation:\n")


async def _compact_sessions(agent, target: str,
                            max_summary_chars: int = 2000) -> str:
    """Compact active sessions for a model switch (never raises)."""
    old_llm = getattr(agent, "llm", None)
    sessions = getattr(agent, "sessions", None)
    if sessions is None:
        return ""
    generate = getattr(old_llm, "generate", None) if old_llm is not None else None
    chat_model = getattr(agent, "chat_model", None)
    if not callable(generate) and chat_model is None:
        return ""
    history = getattr(sessions, "history", None)
    reset = getattr(sessions, "reset", None)
    append = getattr(sessions, "append", None)
    if not all(callable(f) for f in (history, reset, append)):
        return ""
    done = 0
    for sid in sorted(_seen_sids):
        if _compacted_for.get(sid) == target:
            continue
        try:
            hist = history(sid) or []
        except Exception:
            continue
        if len(hist) <= 2:
            _compacted_for[sid] = target
            continue
        chunk = "\n".join(
            "%s: %s" % (m.get("role", "?"), m.get("content", ""))
            for m in hist[:-2])[:6000]
        try:
            if callable(generate):
                res = await generate(
                    [{"role": "user",
                      "content": SUMMARIZE_PROMPT + chunk}],
                    max_tokens=256)
                summary = str(getattr(res, "text", "") or "").strip()
            else:
                from langchain_core.messages import HumanMessage

                from src.models.provider import ChatModel

                out = await chat_model.ainvoke(
                    [HumanMessage(content=SUMMARIZE_PROMPT + chunk)])
                summary = ChatModel.chat_text(getattr(out, "content", "")).strip()
        except Exception:
            continue
        if not summary:
            continue
        try:
            reset(sid)
            append(sid, "user",
                   "[Earlier summary] " + summary[:max_summary_chars])
            for m in hist[-2:]:
                append(sid, str(m.get("role", "user") or "user"),
                       str(m.get("content", "") or ""))
        except Exception:
            continue
        _compacted_for[sid] = target
        done += 1
    if done:
        return "compacted %d session%s" % (done, "" if done == 1 else "s")
    return ""


async def _switch_to_cloud(name: str, profile: dict, agent) -> dict:
    """Swap the worker to a stock cloud chat model. Returns the switch dict.

    ..
    """
    from src.models.provider import ChatModel

    backend = str(profile.get("backend", "") or "").lower()
    try:
        chat_model = ChatModel.get(backend, str(profile.get("model", "") or ""))
    except Exception as exc:
        return {"kind": "error",
                "message": f"new leg failed to warm: {exc}"[:300]}
    try:
        from langchain_core.messages import HumanMessage

        await asyncio.wait_for(chat_model.ainvoke(
            [HumanMessage(content="ok")]), timeout=30)
    except Exception as exc:
        return {"kind": "error",
                "message": f"new leg failed smoke: {exc}"[:200]}
    try:
        compact_note = await _compact_sessions(agent, name)
    except Exception:
        compact_note = ""
    old = getattr(agent, "llm", None)
    try:
        old_leg = getattr(old, "_leg", None) if old is not None else None
        if getattr(old_leg, "is_sidecar", False):
            old_leg.close()
    except Exception:
        pass
    agent.llm = None
    try:
        agent.active_model_label = str(profile.get("label", "") or name)
        agent.chat_model = chat_model
        agent.agent = agent.build_longrunning_agent()
    except Exception:
        pass
    try:
        del old
    except Exception:
        pass
    _free_llm_gpu()
    try:
        agent.missing = [m for m in (getattr(agent, "missing", []) or [])
                         if not str(m).startswith("llm leg")]
    except Exception:
        pass
    try:
        agent.worker.warmed = True
        agent.worker.unavailable = None
    except Exception:
        pass
    _current_model["name"] = name
    _current_model["packing"] = ""
    out = {"kind": "ok", "current": name, "label": profile["label"]}
    if compact_note:
        out["compacted"] = compact_note
    return out


async def switch_model(name: str, packing: str = "") -> dict:
    """Hot-swap the LLM leg. Keeps sessions/TTS/STT/VAD. Never raises."""
    name = str(name or "").strip().lower()
    profile = MODEL_PROFILES.get(name)
    if profile is None:
        return {"kind": "error",
                "message": f"unknown model {name!r}; available: {sorted(visible_profiles())}"}
    if not profile_available(name):
        return {"kind": "error",
                "message": f"{name} is not available in this build"}
    if not profile.get("ready"):
        return {"kind": "error",
                "message": f"{profile['label']} not switchable yet: {profile['desc']}"}
    profile = dict(profile)
    want_pack = ""
    if str(profile.get("backend", "") or "").lower() == "bonsai":
        want_pack = str(packing or profile.get("bonsai_packing") or "ptq1_0")
        profile["bonsai_packing"] = want_pack
    if (name == _current_model.get("name")
            and (not want_pack
                 or want_pack == (_current_model.get("packing") or "ptq1_0"))):
        return {"kind": "ok", "current": name, "note": "already active"}
    lock = _lock()
    async with lock:
        if (name == _current_model.get("name")
                and (not want_pack
                     or want_pack == (_current_model.get("packing") or "ptq1_0"))):
            return {"kind": "ok", "current": name, "note": "already active"}
        agent = get_agent()
        try:
            from src.models.provider import ChatModel

            if ChatModel.is_cloud_backend(str(profile.get("backend", "") or "")):
                return await _switch_to_cloud(name, profile, agent)
        except Exception:
            pass
        try:
            new_llm = _build_llm(profile)
            await new_llm.warm()
        except Exception as exc:
            return {"kind": "error", "message": f"new leg failed to warm: {exc}"[:300]}
        try:
            leg = new_llm._backend()
            if getattr(leg, "is_sidecar", False):


                pass
            else:
                await new_llm.encode([{"role": "user", "content": "ok"}])
        except Exception as exc:
            return {"kind": "error", "message": f"new leg failed smoke: {exc}"[:200]}
        try:
            compact_note = await _compact_sessions(agent, name)
        except Exception:
            compact_note = ""
        old = getattr(agent, "llm", None)
        try:
            old_leg = getattr(old, "_leg", None) if old is not None else None
            if getattr(old_leg, "is_sidecar", False):
                old_leg.close()
        except Exception:
            pass
        try:


            new_leg = getattr(new_llm, "_leg", None)
            if getattr(new_leg, "is_sidecar", False) and not new_leg._health():
                await new_llm.warm()
        except Exception as exc:
            return {"kind": "error",
                    "message": f"re-warm after switch failed: {exc}"[:300]}
        agent.llm = new_llm
        try:
            from src.models.chat_model import LocalChatModel

            agent.active_model_label = str(profile.get("label", "") or name)
            agent.chat_model = LocalChatModel(llm=new_llm)
            agent.agent = agent.build_longrunning_agent()
        except Exception:
            pass
        try:
            del old
        except Exception:
            pass
        _free_llm_gpu()
        try:
            agent.missing = [m for m in (getattr(agent, "missing", []) or [])
                             if not str(m).startswith("llm leg")]
        except Exception:
            pass


        try:
            agent.worker.warmed = True
            agent.worker.unavailable = None
        except Exception:
            pass
        _current_model["name"] = name
        _current_model["packing"] = want_pack
        out = {"kind": "ok", "current": name, "label": profile["label"]}
        if compact_note:
            out["compacted"] = compact_note
        return out


def _apply_default_profile(agent) -> None:
    """Swap a fresh agent to DEFAULT_MODEL without a smoke call.

    Cloud defaults pre-wire when a key resolves (first turn surfaces
    errors); without one the qwen build stands and the label follows.
    A failed graph rebuild restores the previous legs. Never raises.
    ..
    """
    try:
        name = str(_current_model.get("name", "") or "").lower()
        profile = MODEL_PROFILES.get(name) or {}
        if name == "qwen" or not profile.get("ready"):
            return
        from src.models.provider import ChatModel

        backend = str(profile.get("backend", "") or "")
        if not ChatModel.is_cloud_backend(backend):
            return
        old_llm, old_chat = (getattr(agent, "llm", None),
                             getattr(agent, "chat_model", None))
        try:
            agent.chat_model = ChatModel.get(
                backend, str(profile.get("model", "") or ""))
        except SystemExit:
            _current_model["name"] = "qwen" if qwen_available() else "groq"
            _current_model["packing"] = ""
            return
        except Exception:
            return
        agent.llm = None
        try:
            agent.agent = agent.build_longrunning_agent()
        except Exception:
            agent.llm, agent.chat_model = old_llm, old_chat
            _current_model["name"] = "qwen" if qwen_available() else "groq"
            _current_model["packing"] = ""
            return
        agent.worker.warmed = True
    except Exception:
        pass


def get_agent():
    """Process-wide VoiceAgent, built on first use.

    Every turn runs the full worker graph with tools and memory.

    VOICE_TEXT_ONLY=1 skips the TTS leg (warm + per-turn speak): text
    turns stay VRAM-clean on 4GB cards next to a 27B LLM. Voice turns
    and /term/say still fail loudly if called — this flag declares a
    text-only backend, it doesn't remove the voice paths.
    """
    global _agent
    if _agent is not None:
        return _agent
    with _agent_lock:
        if _agent is None:
            from src.agent.long_running import LongRunningConfig
            from src.agent.voice_agent.agent import VoiceAgent, VoiceAgentConfig
            from src.models.llm import LlmConfig

            try:
                VoicertSetup.ensure()
                VoicertStore().log("info", "backend start")
            except Exception:
                pass
            text_only = os.environ.get("VOICE_TEXT_ONLY", "").strip() == "1"
            llm_cfg = LlmConfig()
            if not _flag("VOICERT_LOCAL_LLM"):
                llm_cfg = LlmConfig(
                    backend=str(_current_model.get("name") or DEFAULT_MODEL))
            harness = LongRunningConfig(
                speak_text_turns=not text_only, llm=llm_cfg)
            cfg = VoiceAgentConfig(harness=harness)
            agent = VoiceAgent(cfg)
            _apply_default_profile(agent)
            try:
                agent.active_model_label = str(
                    MODEL_PROFILES.get(
                        str(_current_model.get("name", "") or ""),
                        {}).get("label", "") or "gpt-oss-120b")
            except Exception:
                pass
            _agent = agent
    return _agent


def _wav_b64(wav: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(wav, dtype=np.float32))
    return base64.b64encode(arr.tobytes()).decode()


def qwen_leg(agent):
    """Pure-Qwen chat leg: the main leg when it is qwen-backed.

    Returns None when only a sidecar leg exists."""
    for cand in (getattr(agent, "llm", None),):
        if cand is None:
            continue
        try:
            backend = str(getattr(getattr(cand, "config", None), "backend", "") or "")
        except Exception:
            continue
        if backend == "qwen":
            return cand
    return None
