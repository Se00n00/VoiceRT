"""
Model download service: catalog listing, download kicks and activation.

Contract: plain dict payloads for ``src.server.routes.models``; job state
lives in ``src.models.catalog``, profile switching in ``src.server.state``,
and an unknown id or missing pack returns an error dict instead of raising.
"""

from .. import state as server_state
from src.models.catalog import catalog

__all__ = ["activate", "download", "list_models"]


def list_models() -> dict:
    """Catalog payload with installed, job, available and active state.

    ..
    """
    payload = catalog.list()
    current = str(server_state._current_model.get("name") or "")
    packing = str(server_state._current_model.get("packing") or "")
    for row in payload["models"]:
        target = row.get("activate") or {}
        want = str(target.get("profile") or "")
        want_pack = str(target.get("packing") or "")
        row["available"] = (server_state.profile_available(want)
                            if want else True)
        row["active"] = bool(
            row["installed"] and want and want == current
            and (not want_pack or want_pack == (packing or "ptq1_0")))
    return payload


def download(payload: dict) -> dict:
    """Start one background download by model id.

    ..
    """
    return catalog.start(str((payload or {}).get("id") or ""))


async def activate(payload: dict) -> dict:
    """Switch the LLM profile that a downloaded pack backs.

    ..
    """
    key = str((payload or {}).get("id") or "").strip()
    spec = catalog.get(key)
    if spec is None:
        return {"kind": "error", "message": f"unknown model {key!r}"}
    target = dict(spec.activate or {})
    profile = str(target.get("profile") or "")
    if not profile:
        return {"kind": "error",
                "message": f"{spec.label} has no switchable profile"}
    if not server_state.profile_available(profile):
        return {"kind": "error",
                "message": f"{spec.label} is not available in this build"}
    if not catalog.installed(key):
        return {"kind": "error",
                "message": f"download {spec.label} first"}
    out = await server_state.switch_model(
        profile, packing=str(target.get("packing") or ""))
    out["id"] = key
    out["active"] = out.get("kind") == "ok"
    return out
