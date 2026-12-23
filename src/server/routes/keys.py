"""OS-keychain API key endpoints (status booleans, never values)."""

from fastapi import APIRouter, Request

from .. import state
from ..services import keys as service

router = APIRouter(tags=["keys"])


@router.get("/keys")
def key_status() -> dict:
    """Per-provider stored flags + store availability. Never values."""
    return service.status()


@router.post("/keys")
async def key_store(request: Request) -> dict:
    """Store one provider key in the OS keychain. Never echoes it."""
    host = request.client.host if request.client else ""
    denied = service.loopback_denied(host)
    if denied is not None:
        return denied
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    result = service.store(payload)
    if result.get("kind") == "ok":
        state.retry_warm()
    return result


@router.delete("/keys/{provider}")
def key_delete(provider: str, request: Request) -> dict:
    """Remove one provider key from the OS keychain."""
    host = request.client.host if request.client else ""
    denied = service.loopback_denied(host)
    if denied is not None:
        return denied
    return service.delete(provider)


@router.post("/keys/login/{provider}/start")
def key_login_start(provider: str, request: Request) -> dict:
    """Begin an in-app OAuth device login for one provider."""
    host = request.client.host if request.client else ""
    denied = service.loopback_denied(host)
    if denied is not None:
        return denied
    return service.login_start(provider)


@router.get("/keys/login/{provider}")
def key_login_status(provider: str, request: Request) -> dict:
    """Poll in-app OAuth login state without returning secrets."""
    host = request.client.host if request.client else ""
    denied = service.loopback_denied(host)
    if denied is not None:
        return denied
    out = service.login_status(provider)
    if out.get("state") == "complete":
        state.retry_warm()
    return out


@router.post("/keys/login/{provider}/cancel")
def key_login_cancel(provider: str, request: Request) -> dict:
    """Cancel a pending in-app OAuth login."""
    host = request.client.host if request.client else ""
    denied = service.loopback_denied(host)
    if denied is not None:
        return denied
    return service.login_cancel(provider)
