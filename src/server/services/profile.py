"""
Local user profile service: read and save name/about in voicert.json.

Contract: plain dict results for ``src.server.routes.profile``; delegates
persistence to ``src.app_config.AppConfig`` and never raises for a long
payload, returning an error dict instead.
"""

from src.app_config import AppConfig

__all__ = ["read", "save"]


def read() -> dict:
    """Current local profile.

    ..
    """
    return {"kind": "ok", "profile": AppConfig.load_profile()}


def save(payload: dict) -> dict:
    """Persist one profile payload after plain length checks.

    ..
    """
    name = str((payload or {}).get("name") or "")
    about = str((payload or {}).get("about") or "")
    if len(name) > AppConfig.PROFILE_NAME_MAX:
        return {"kind": "error",
                "message": f"name must be at most {AppConfig.PROFILE_NAME_MAX} characters"}
    if len(about) > AppConfig.PROFILE_ABOUT_MAX:
        return {"kind": "error",
                "message": f"about must be at most {AppConfig.PROFILE_ABOUT_MAX} characters"}
    AppConfig.save_profile(name, about)
    return {"kind": "ok", "profile": AppConfig.load_profile()}
