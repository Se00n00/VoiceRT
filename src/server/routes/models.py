"""Model catalog and download endpoints for the desktop Settings panel."""

from fastapi import APIRouter

from ..services import models as service

router = APIRouter(tags=["models"])


@router.get("/models")
def models_list() -> dict:
    """Catalog of local packs with installed and download state."""
    return service.list_models()


@router.post("/models/download")
def models_download(payload: dict) -> dict:
    """Start downloading one catalog pack by id."""
    return service.download(payload or {})


@router.post("/models/activate")
async def models_activate(payload: dict) -> dict:
    """Switch the LLM profile backed by one downloaded pack."""
    return await service.activate(payload or {})
