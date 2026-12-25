"""Session service: persisted titles, transcripts and chain-of-thought runs.

Contract: plain dict results keyed for the session routes.
Dependencies: src.agent.memory, the agent's session directory.
Used by: src.server.routes.sessions.
"""

import json
import os

from src.agent.memory import _safe_sid
from src.agent.title import derive_title
from src.paths import VoicertPaths

from ..state import get_agent


def _first_user_title(messages: list) -> str:
    """Derived title from the first user message in a stored transcript.

    ..
    """
    if not isinstance(messages, list):
        return ""
    for item in messages:
        if isinstance(item, dict) and str(item.get("role") or "") == "user":
            title = derive_title(str(item.get("content") or ""))
            if title:
                return title
    return ""


def _sessions_base() -> str:
    """Directory holding the persisted ``<sid>.json`` session transcripts.

    ..
    """
    try:
        base = getattr(get_agent().sessions, "sessions_dir", "") or ""
    except Exception:
        base = ""
    return str(base or VoicertPaths.sessions_dir())


def _cot_path(base: str, sid: str) -> str:
    """Path of one session's chain-of-thought sidecar file.

    ..
    """
    return os.path.join(str(base), "cot", _safe_sid(sid) + ".json")


def _read_cots(base: str, sid: str) -> list:
    """Read the stored chain-of-thought entries for one session.

    ..
    """
    try:
        with open(_cot_path(base, sid), "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            return []
        return [
            entry for entry in data
            if isinstance(entry, dict) and isinstance(entry.get("run"), dict)
        ]
    except Exception:
        return []


def save_cot(sid: str, run: dict) -> dict:
    """Persist one turn's chain-of-thought run for session history.

    Runs live in a sidecar next to the transcript keyed by the user text,
    so they never enter the LLM context and survive history pruning.
    ..
    """
    sid = str(sid or "").strip()
    if not sid or not isinstance(run, dict):
        return {"kind": "error", "message": "sid and run are required"}
    base = _sessions_base()
    user_text = ""
    try:
        path = os.path.join(base, _safe_sid(sid) + ".json")
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        for message in reversed(payload.get("messages") or []):
            if isinstance(message, dict) and message.get("role") == "user":
                user_text = str(message.get("content", "") or "")
                break
    except Exception:
        pass
    entries = _read_cots(base, sid)
    entries.append({"user": user_text, "run": run})
    try:
        path = _cot_path(base, sid)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(entries, f)
        os.replace(tmp, path)
        return {"kind": "ok", "count": len(entries)}
    except Exception as exc:
        return {"kind": "error", "message": str(exc)[:200]}


def title(sid: str) -> dict:
    """Persisted name for a session, so a resume keeps it.

    ..
    """
    sid = str(sid or "").strip()
    if not sid:
        return {"title": "", "session_id": ""}
    try:
        name = get_agent().sessions.get_title(sid)
    except Exception:
        name = ""
    if not str(name or "").strip():
        try:
            base = _sessions_base()
            with open(os.path.join(base, _safe_sid(sid) + ".json"), "r", encoding="utf-8") as f:
                payload = json.load(f)
            name = _first_user_title(payload.get("messages", []))
        except Exception:
            pass
    return {"title": name or "", "session_id": sid}


def history(sid: str) -> dict:
    """Full persisted transcript for a session, with chain-of-thought runs.

    Each stored CoT run is interleaved right after its user turn so history
    reloads in the same order the live conversation rendered.
    ..
    """
    sid = str(sid or "").strip()
    if not sid:
        return {"session_id": "", "title": "", "messages": []}
    try:
        base = _sessions_base()
        path = os.path.join(base, _safe_sid(sid) + ".json")
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        try:
            os.utime(path, None)
        except Exception:
            pass
        msgs = payload.get("messages", []) or []
        msgs = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in msgs
            if isinstance(m, dict) and str(m.get("content", "") or "").strip()
        ]
        cots = _read_cots(base, sid)
        merged: list[dict] = []
        pointer = 0
        for message in msgs:
            merged.append(message)
            if message["role"] != "user":
                continue
            match = -1
            for index in range(pointer, len(cots)):
                if str(cots[index].get("user", "")) == message["content"]:
                    match = index
                    break
            if match < 0:
                continue
            pointer = match + 1
            run = cots[match].get("run")
            if isinstance(run, dict):
                merged.append({
                    "role": "cot",
                    "content": json.dumps(run, separators=(",", ":")),
                })
        title = str(payload.get("title", "") or "").strip() or _first_user_title(msgs)
        return {
            "session_id": str(payload.get("session_id", sid) or sid),
            "title": title,
            "messages": merged,
        }
    except Exception:
        return {"session_id": sid, "title": "", "messages": []}
