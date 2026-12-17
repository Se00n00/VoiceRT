"""
Pairing service: one-time QR codes -> persistent phone device tokens.

Contract: plain dict results for ``src.server.routes.pair`` and the remote
auth middleware; codes expire after 5 minutes and work once. Device tokens
are stored hashed under the config dir and last 30 days.
"""

import hashlib
import json
import os
import secrets
import time

from src.paths import VoicertPaths

from . import system

__all__ = ["Pairing", "pairing"]


class Pairing:
    """One-time pairing codes and hashed phone device tokens.

    ..
    """

    TTL_S = 300.0
    DEVICE_TTL_S = 30 * 24 * 3600.0
    ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    CODE_LEN = 8

    def __init__(self) -> None:
        """Start with an empty in-memory code table.

        ..
        """
        self._codes: dict[str, float] = {}

    def _devices_path(self) -> str:
        """Config-dir path for the hashed paired-device file.

        ..
        """
        return os.path.join(VoicertPaths.config_dir(), "paired.json")

    def _load(self) -> dict:
        """Load unexpired paired-device records; bad files read as empty.

        ..
        """
        try:
            with open(self._devices_path(), encoding="utf-8") as fh:
                raw = json.load(fh)
        except (OSError, ValueError):
            return {}
        devices = raw.get("devices") if isinstance(raw, dict) else None
        if not isinstance(devices, dict):
            return {}
        now = time.time()
        live: dict = {}
        for key, rec in devices.items():
            if not isinstance(rec, dict):
                continue
            expires = rec.get("expires_at")
            if not isinstance(expires, (int, float)):
                continue
            if float(expires) > now:
                live[str(key)] = rec
        return live

    def _save(self, devices: dict) -> None:
        """Persist hashed device records atomically with owner-only mode.

        ..
        """
        path = self._devices_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"devices": devices}, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)

    def _new_code(self) -> str:
        """Random one-time code from the unambiguous alphabet.

        ..
        """
        return "".join(secrets.choice(self.ALPHABET) for _ in range(self.CODE_LEN))

    @staticmethod
    def normalize_code(raw: str) -> str:
        """Upper-case pairing code with spaces and hyphens stripped.

        ..
        """
        return "".join(ch for ch in str(raw or "").upper() if ch.isalnum())[:64]

    def create(self, host: str = "127.0.0.1", port: int = 8004) -> dict:
        """Issue a fresh one-time pairing link for a phone on the LAN.

        ..
        """
        info = system.net_info(host, port)
        if not info.get("lan"):
            return {
                "kind": "error",
                "message": "backend is bound to localhost; start it with --host 0.0.0.0 to pair a phone",
            }
        addresses = list(info.get("addresses") or [])
        if not addresses:
            return {
                "kind": "error",
                "message": "no LAN IPv4 address found — put this PC and the phone on the same Wi-Fi",
            }
        now = time.time()
        self._codes = {k: exp for k, exp in self._codes.items() if exp > now}
        code = self._new_code()
        while code in self._codes:
            code = self._new_code()
        if len(self._codes) >= 32:
            oldest = min(self._codes, key=self._codes.get)
            self._codes.pop(oldest, None)
        self._codes[code] = now + self.TTL_S
        base = str(addresses[0]).rstrip("/")
        return {
            "kind": "ok",
            "token": code,
            "display": f"{code[:4]}-{code[4:]}",
            "base": base,
            "link": f"{base}/pair#token={code}",
            "addresses": addresses,
            "expires_in": int(self.TTL_S),
        }

    def claim(self, payload: dict) -> dict:
        """Exchange a valid one-time code for a persistent device token.

        ..
        """
        code = self.normalize_code(
            str((payload or {}).get("token") or (payload or {}).get("code") or "")
        )
        if not code:
            return {"kind": "error", "message": "missing pairing code"}
        now = time.time()
        expires = self._codes.pop(code, None)
        if expires is None:
            return {"kind": "error", "message": "pairing code is invalid or already used"}
        if expires <= now:
            return {"kind": "error", "message": "pairing code expired — generate a new QR on the PC"}
        token = secrets.token_urlsafe(32)
        device_id = secrets.token_hex(4)
        name = str((payload or {}).get("device") or "Phone").strip()[:60] or "Phone"
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        devices = self._load()
        devices[digest] = {
            "id": device_id,
            "name": name,
            "created_at": now,
            "last_seen": now,
            "expires_at": now + self.DEVICE_TTL_S,
        }
        try:
            self._save(devices)
        except OSError as exc:
            return {"kind": "error", "message": f"could not store pairing: {exc}"[:200]}
        return {
            "kind": "ok",
            "token": token,
            "device_id": device_id,
            "name": name,
            "expires_in": int(self.DEVICE_TTL_S),
        }

    def verify(self, token: str) -> dict | None:
        """Return the paired-device record for a token, else None.

        ..
        """
        raw = str(token or "").strip()
        if not raw:
            return None
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        rec = self._load().get(digest)
        return dict(rec) if rec is not None else None


pairing = Pairing()
