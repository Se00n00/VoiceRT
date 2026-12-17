"""
App update service: running version vs the latest GitHub release.

Contract: plain dict payloads for ``src.server.routes.update`` with a
short in-process cache; reads ``VERSION`` (packaged) or ``pyproject.toml``
(source) and queries the public releases API, touching no app state.
"""

import json
import re
import time
import tomllib
import urllib.request
from pathlib import Path

__all__ = ["check", "current_version"]

REPO = "Se00n00/VoiceRT"
LATEST_URL = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASES_URL = f"https://github.com/{REPO}/releases"
CACHE_S = 300.0

_cache: dict = {"at": 0.0, "payload": None}


def _root() -> Path:
    """Repo root in source runs, backend-dist in packaged runs.

    ..
    """
    return Path(__file__).resolve().parents[3]


def _parse(version: str) -> tuple:
    """Numeric X.Y.Z tuple for comparison, () when unparseable.

    ..
    """
    match = re.match(r"v?(\d+)(?:\.(\d+))?(?:\.(\d+))?",
                     str(version or "").strip())
    if not match:
        return ()
    return tuple(int(part or 0) for part in match.groups())


def current_version() -> str:
    """Version from VERSION, then pyproject.toml, else 0.0.0.

    ..
    """
    root = _root()
    stamp = root / "VERSION"
    if stamp.is_file():
        text = stamp.read_text(encoding="utf-8").strip()
        if text:
            return text
    project = root / "pyproject.toml"
    try:
        raw = project.read_text(encoding="utf-8")
        value = str((tomllib.loads(raw).get("project") or {}).get("version")
                    or "").strip()
        if value:
            return value
    except (OSError, tomllib.TOMLDecodeError):
        pass
    return "0.0.0"


def _fetch_latest() -> dict:
    """Latest published release JSON from GitHub (one network boundary).

    ..
    """
    request = urllib.request.Request(LATEST_URL, headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": f"VoiceRT/{current_version()}",
    })
    with urllib.request.urlopen(request, timeout=6) as response:
        return json.loads(response.read().decode("utf-8"))


def check(force: bool = False) -> dict:
    """Compare the running version with the latest release. Never raises.

    ..
    """
    now = time.time()
    if (not force and _cache["payload"] is not None
            and now - _cache["at"] < CACHE_S):
        return dict(_cache["payload"])
    current = current_version()
    try:
        release = _fetch_latest()
    except Exception as exc:
        return {"kind": "error", "current": current,
                "message": (f"update check failed: {type(exc).__name__}: "
                            f"{exc}")[:200]}
    tag = str(release.get("tag_name") or "").strip()
    latest = tag.lstrip("v") or current
    old, new = _parse(current), _parse(latest)
    available = (new > old) if (old and new) else (latest != current)
    payload = {
        "kind": "ok",
        "current": current,
        "latest": latest,
        "tag": tag,
        "update_available": bool(available),
        "url": str(release.get("html_url") or RELEASES_URL),
        "name": str(release.get("name") or ""),
        "notes": str(release.get("body") or "")[:4000],
        "published_at": str(release.get("published_at") or ""),
    }
    _cache.update({"at": now, "payload": payload})
    return dict(payload)
