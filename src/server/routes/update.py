"""App update endpoint: compare the running version with GitHub releases."""

from fastapi import APIRouter

from ..services import update as service

router = APIRouter(tags=["update"])


@router.get("/update")
def app_update(refresh: bool = False) -> dict:
    """Current version plus the latest release; refresh bypasses cache."""
    return service.check(force=refresh)
