"""
Chat artifact endpoints: upload attachments, inspect cited files, stream files.

Contract: JSON metadata from safe local paths plus range-friendly FileResponse
for inline video/image previews; uploads land in the Lumo data directory.
Used by the desktop/mobile chat client for attachments and file citations.
"""

import mimetypes
from urllib.parse import unquote

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from ..services import files as service

router = APIRouter(tags=["files"])


@router.post("/attachments")
async def upload_attachment(request: Request) -> dict:
    """Store one raw upload from the composer and return its attachment ref.

    ..
    """
    raw_name = unquote(request.headers.get("x-file-name") or "file")
    sid = request.headers.get("x-session-id") or "default"
    chunks = request.stream()
    async def gen():
        async for chunk in chunks:
            yield chunk
    return await service.save_upload(gen(), sid, raw_name)


@router.get("/files/meta")
def file_meta(path: str = "", cwd: str = "") -> dict:
    """Metadata and bounded preview payload for one cited local file.

    ..
    """
    return service.meta(path, cwd)


@router.get("/files/raw")
def file_raw(path: str = "", cwd: str = "") -> FileResponse:
    """Stream one local file inline for image/video/audio cards.

    ..
    """
    full = service.resolve(path, cwd)
    if full is None:
        raise HTTPException(status_code=404, detail="file not found")
    mime = mimetypes.guess_type(full)[0] or "application/octet-stream"
    return FileResponse(
        full,
        media_type=mime,
        headers={"Accept-Ranges": "bytes", "Cache-Control": "private, no-cache"},
    )
