"""
File metadata, previews and attachment storage for chat artifacts.

Contract: plain dicts for the files routes; never writes outside the
configured Lumo data directory for uploads. Paths are resolved against
the session cwd; previews are bounded so huge media never enters JSON.
Dependencies: stdlib + LumoPaths. Used by src.server.routes.files.
"""

import csv
import mimetypes
import os
import re
import time

from src.paths import LumoPaths

__all__ = [
    "MAX_UPLOAD_BYTES",
    "artifact_kind",
    "attachment_dest",
    "meta",
    "resolve",
    "save_upload",
]

MAX_UPLOAD_BYTES = 256 * 1024 * 1024
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg"}
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".mkv", ".m4v", ".avi"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
CSV_EXTS = {".csv", ".tsv"}
TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".json", ".log", ".yaml", ".yml",
    ".toml", ".ini", ".xml", ".html", ".css", ".js", ".ts", ".tsx",
    ".jsx", ".py", ".rs", ".sh",
}
MAX_PREVIEW_BYTES = 2_000_000
MAX_ROWS = 8
MAX_COLS = 8


def artifact_kind(name: str, mime: str = "") -> str:
    """Classify one file path/mime into a chat preview kind.

    ..
    """
    ext = os.path.splitext(str(name or ""))[1].lower()
    m = str(mime or "").lower()
    if m.startswith("image/") or ext in IMAGE_EXTS:
        return "image"
    if m.startswith("video/") or ext in VIDEO_EXTS:
        return "video"
    if m.startswith("audio/") or ext in AUDIO_EXTS:
        return "audio"
    if ext in CSV_EXTS or m in ("text/csv", "text/tab-separated-values"):
        return "csv"
    if (
        m.startswith("text/")
        or m in ("application/json", "application/xml", "application/javascript")
        or ext in TEXT_EXTS
    ):
        return "text"
    return "file"


def resolve(path: str, cwd: str = "") -> str | None:
    """Resolve one absolute or cwd-relative path to an existing file.

    ..
    """
    raw = str(path or "").strip()
    if not raw or "\x00" in raw:
        return None
    expanded = os.path.expanduser(raw)
    if not os.path.isabs(expanded):
        base = str(cwd or "").strip() or os.getcwd()
        expanded = os.path.join(os.path.expanduser(base), expanded)
    full = os.path.abspath(expanded)
    if not os.path.isfile(full):
        return None
    return full


def _csv_preview(full: str) -> dict:
    """Parse the first bounded rows/columns of a CSV/TSV file.

    ..
    """
    if os.path.getsize(full) > MAX_PREVIEW_BYTES:
        return {"header": [], "rows": [], "total_rows": 0, "truncated": True, "more_columns": False}
    delimiter = "\t" if full.lower().endswith(".tsv") else ","
    rows_read: list[list[str]] = []
    total = 0
    more_cols = False
    try:
        with open(full, "r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            reader = csv.reader(fh, delimiter=delimiter)
            for row in reader:
                total += 1
                if total > 2000:
                    break
                if len(row) > MAX_COLS:
                    more_cols = True
                if len(rows_read) < MAX_ROWS:
                    rows_read.append([str(cell).strip()[:200] for cell in row[:MAX_COLS]])
    except (OSError, csv.Error):
        return {"header": [], "rows": [], "total_rows": 0, "truncated": True, "more_columns": False}
    header = rows_read[0] if rows_read else []
    body = rows_read[1:] if len(rows_read) > 1 else []
    return {
        "header": header,
        "rows": body,
        "total_rows": max(0, total - 1),
        "truncated": total > MAX_ROWS,
        "more_columns": more_cols,
    }


def _text_preview(full: str) -> dict:
    """Read a small bounded text snippet for a file card.

    ..
    """
    if os.path.getsize(full) > MAX_PREVIEW_BYTES:
        return {"text": ""}
    try:
        with open(full, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read(900).replace("\x00", "")
    except OSError:
        text = ""
    return {"text": text}


def meta(path: str, cwd: str = "") -> dict:
    """Metadata and safe preview payload for one cited file.

    ..
    """
    full = resolve(path, cwd)
    if full is None:
        return {"kind": "error", "message": "file not found"}
    try:
        size = os.path.getsize(full)
    except OSError:
        return {"kind": "error", "message": "file unreadable"}
    mime = mimetypes.guess_type(full)[0] or "application/octet-stream"
    artifact = artifact_kind(full, mime)
    preview: dict = {}
    if artifact == "csv":
        preview = _csv_preview(full)
    elif artifact == "text":
        preview = _text_preview(full)
    return {
        "kind": "ok",
        "path": full,
        "name": os.path.basename(full),
        "artifact": artifact,
        "mime": mime,
        "size": size,
        "preview": preview,
    }


def _safe_sid(sid: str) -> str:
    """Narrow a session id to a safe directory component.

    ..
    """
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(sid or "")).strip("._-")
    return clean[:80] or "default"


def _safe_name(name: str) -> str:
    """Narrow an uploaded file name to a safe basename.

    ..
    """
    base = os.path.basename(str(name or "").replace("\\", "/"))
    base = re.sub(r"[\x00-\x1f/\\]+", "_", base).strip(". ")
    if not base:
        base = "file"
    stem, ext = os.path.splitext(base)
    if len(base) > 120:
        base = stem[: max(1, 120 - len(ext))] + ext[:20]
    return base


def attachment_dest(sid: str, name: str) -> tuple[str, str]:
    """Unique destination path and display name for one upload.

    ..
    """
    display = _safe_name(name)
    folder = os.path.join(LumoPaths.data_dir(), "attachments", _safe_sid(sid))
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, display)
    if os.path.exists(dest):
        stem, ext = os.path.splitext(display)
        dest = os.path.join(folder, f"{stem}_{int(time.time())}{ext}")
    return dest, display


async def save_upload(chunks, sid: str, filename: str) -> dict:
    """Stream upload chunks into the attachment store; error dict on failure.

    ..
    """
    dest, display = attachment_dest(sid, filename)
    tmp = dest + ".part"
    size = 0
    try:
        with open(tmp, "wb") as fh:
            async for chunk in chunks:
                if not chunk:
                    continue
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise ValueError("file too large")
                fh.write(chunk)
        os.replace(tmp, dest)
    except (OSError, ValueError) as exc:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass
        return {"kind": "error", "message": str(exc)[:200]}
    mime = mimetypes.guess_type(dest)[0] or "application/octet-stream"
    artifact = artifact_kind(dest, mime)
    return {
        "kind": "ok",
        "attachment": {
            "name": display,
            "path": dest,
            "size": size,
            "mime": mime,
            "kind": artifact,
        },
    }
