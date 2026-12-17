"""Local user profile endpoints used by the desktop Settings panel."""

from fastapi import APIRouter

from ..services import profile as service

router = APIRouter(tags=["profile"])


@router.get("/profile")
def profile_read() -> dict:
    """Current local user profile (name and about text)."""
    return service.read()


@router.post("/profile")
def profile_save(payload: dict) -> dict:
    """Save the local user profile after length checks."""
    return service.save(payload or {})
