"""Local HyDE theme catalog: installed themes, wallpapers and palettes.

Contract: read-only scans of ``~/.config/hyde`` into plain dicts for the
HyDE routes and optional JPEG thumbnails. Dependencies: stdlib + optional
Pillow. Used by: src.server.routes.hyde.
"""

import hashlib
import io
import os
import re
from pathlib import Path

try:
    from PIL import Image
except Exception:  # pragma: no cover - optional thumbnailer
    Image = None  # type: ignore

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
_HYDE_ROOT = Path.home() / ".config" / "hyde"
_THEMES_DIR = _HYDE_ROOT / "themes"
_CONF = _HYDE_ROOT / "hyde.conf"
_THUMB_DIR = Path.home() / ".cache" / "voicert" / "hyde-thumbs"
_HEX_RE = re.compile(r"([0-9a-fA-F]{6})\b")
_HYPR_RGBA_HEX = re.compile(r"rgba\(\s*([0-9a-fA-F]{6})[0-9a-fA-F]{0,2}\s*\)")
_HYPR_RGBA_RGB = re.compile(r"rgba\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})")
_KITTY_LINE = re.compile(r"^\s*([a-z_]+)\s+(#[0-9a-fA-F]{6})\b")


def _natural_key(name: str) -> list:
    """Sort key that orders wallpaper names naturally.

    ..
    """
    parts = re.split(r"(\d+)", name.lower())
    return [int(part) if part.isdigit() else part for part in parts]


def _luminance(hex_color: str) -> float:
    """Relative brightness of one #rrggbb color (0 darkest, 1 lightest).

    ..
    """
    raw = hex_color.lstrip("#")
    if len(raw) != 6:
        return 0.0
    r = int(raw[0:2], 16) / 255.0
    g = int(raw[2:4], 16) / 255.0
    b = int(raw[4:6], 16) / 255.0
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _kitty_colors(path: Path) -> dict:
    """Read named colors and font family from one kitty.theme file.

    ..
    """
    out: dict = {}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _KITTY_LINE.match(line)
        if match:
            out[match.group(1)] = match.group(2).lower()
            continue
        font = re.match(r"^\s*font_family\s+(.+?)\s*$", line)
        if font:
            out["font_family"] = font.group(1).strip().strip('"\'')
    return out


def _hypr_colors(path: Path) -> dict:
    """Read active border colors and font from one hypr.theme file.

    ..
    """
    out: dict = {"colors": [], "font": ""}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("$FONT") and "=" in stripped:
            out["font"] = stripped.split("=", 1)[1].strip().strip('"\'')
        if "col.active_border" not in stripped:
            continue
        hexes = _HYPR_RGBA_HEX.findall(stripped)
        if hexes:
            out["colors"].extend(f"#{value.lower()}" for value in hexes)
        else:
            for r, g, b in _HYPR_RGBA_RGB.findall(stripped):
                out["colors"].append(
                    f"#{min(255, int(r)):02x}{min(255, int(g)):02x}{min(255, int(b)):02x}"
                )
    return out


def _palette(theme_dir: Path) -> dict:
    """Derive a small app palette from one HyDE theme's kitty/hypr files.

    ..
    """
    kitty = _kitty_colors(theme_dir / "kitty.theme")
    hypr = _hypr_colors(theme_dir / "hypr.theme")
    background = kitty.get("background") or "#101014"
    foreground = kitty.get("foreground") or "#f4f4f5"
    accent = (
        (hypr["colors"][0] if hypr["colors"] else "")
        or kitty.get("cursor")
        or kitty.get("active_tab_background")
        or kitty.get("color4")
        or kitty.get("selection_background")
        or "#38bdf8"
    )
    accent2 = (
        (hypr["colors"][1] if len(hypr["colors"]) > 1 else "")
        or kitty.get("color5")
        or kitty.get("selection_background")
        or accent
    )
    return {
        "background": background,
        "foreground": foreground,
        "accent": accent,
        "accent2": accent2,
        "dark": _luminance(background) < 0.5,
    }


def _font(theme_dir: Path) -> str:
    """Pick the theme's display font, falling back to JetBrains Mono.

    ..
    """
    kitty = _kitty_colors(theme_dir / "kitty.theme")
    hypr = _hypr_colors(theme_dir / "hypr.theme")
    return str(kitty.get("font_family") or hypr.get("font") or "JetBrains Mono")


def _wallpapers(theme_dir: Path) -> list:
    """List wallpaper image/gif names for one theme directory.

    ..
    """
    folder = theme_dir / "wallpapers"
    try:
        entries = [
            path.name for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS
            and not path.name.startswith(".")
        ]
    except OSError:
        return []
    return sorted(entries, key=_natural_key)


def _active_wallpaper(theme_dir: Path, wallpapers: list) -> str:
    """Resolve wall.set symlink to the theme's current wallpaper name.

    ..
    """
    link = theme_dir / "wall.set"
    try:
        if link.exists():
            resolved = link.resolve()
            if resolved.parent.name == "wallpapers" and resolved.name in wallpapers:
                return resolved.name
    except OSError:
        pass
    return wallpapers[0] if wallpapers else ""


def _theme_dirs() -> list:
    """Installed HyDE theme directories, sorted by name.

    ..
    """
    try:
        return sorted(
            (path for path in _THEMES_DIR.iterdir() if path.is_dir()),
            key=lambda path: path.name.lower(),
        )
    except OSError:
        return []


def _active_theme_name(names: list) -> str:
    """Parse the active HyDE theme name from hyde.conf.

    ..
    """
    try:
        text = _CONF.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    match = re.search(r'hydeTheme\s*=\s*"?([^"\n]+)"?', text)
    if match:
        wanted = match.group(1).strip()
        for name in names:
            if name.lower() == wanted.lower():
                return name
    return names[0] if names else ""


def _theme_entry(theme_dir: Path) -> dict | None:
    """Build one catalog entry for a HyDE theme directory.

    ..
    """
    wallpapers = _wallpapers(theme_dir)
    if not wallpapers:
        return None
    return {
        "name": theme_dir.name,
        "wallpapers": wallpapers,
        "activeWallpaper": _active_wallpaper(theme_dir, wallpapers),
        "palette": _palette(theme_dir),
        "font": _font(theme_dir),
    }


def catalog() -> dict:
    """Return installed HyDE themes, active selection and palettes.

    ..
    """
    dirs = _theme_dirs()
    themes = [entry for entry in (_theme_entry(path) for path in dirs) if entry]
    names = [entry["name"] for entry in themes]
    active_name = _active_theme_name(names)
    active = next((entry for entry in themes if entry["name"] == active_name), None)
    return {
        "root": str(_THEMES_DIR),
        "active": {
            "theme": active["name"] if active else "",
            "wallpaper": active["activeWallpaper"] if active else "",
        },
        "themes": themes,
    }


def wallpaper_path(theme: str, name: str) -> Path | None:
    """Resolve one wallpaper inside an installed HyDE theme, or None.

    ..
    """
    theme = str(theme or "").strip()
    name = str(name or "").strip()
    if not theme or not name or os.path.basename(name) != name:
        return None
    if theme not in [path.name for path in _theme_dirs()]:
        return None
    path = _THEMES_DIR / theme / "wallpapers" / name
    if path.suffix.lower() not in IMAGE_EXTS:
        return None
    try:
        return path if path.is_file() else None
    except OSError:
        return None


def thumbnail(theme: str, name: str, width: int = 320) -> tuple[bytes, str] | None:
    """Render a cached JPEG thumbnail for one HyDE wallpaper, when possible.

    ..
    """
    path = wallpaper_path(theme, name)
    if path is None or Image is None:
        return None
    try:
        width = max(120, min(640, int(width)))
        stat = path.stat()
        key = f"{theme}|{name}|{stat.st_mtime_ns}|{width}"
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]
        cache = _THUMB_DIR / f"{digest}.jpg"
        if cache.is_file():
            return cache.read_bytes(), "image/jpeg"
        with Image.open(path) as image:
            if getattr(image, "is_animated", False):
                image.seek(0)
            if image.mode not in ("RGB", "L"):
                image = image.convert("RGB")
            image.thumbnail((width, width), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=78, optimize=True)
        data = buffer.getvalue()
        _THUMB_DIR.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, cache)
        return data, "image/jpeg"
    except Exception:
        return None
