"""Auto-discovery of existing cloud provider logins on this machine.

Contract: read-only credential discovery and Copilot API token
resolution; every function returns status metadata or a secret string
and never logs, prints or returns secret values to HTTP callers.
Dependencies: stdlib only (urllib, json, os, time).
Used by: src.models.provider, src.server.services.keys.
"""

import json
import os
import time

__all__ = [
    "discover",
    "discover_all",
    "copilot_api_token",
    "login_hint",
    "resolve_key",
]

_COPILOT_API_URL = "https://api.githubcopilot.com"

_LOGIN_URLS = {
    "opencode": "https://opencode.ai/auth",
    "github_copilot": "https://github.com/login/device",
    "groq": "https://console.groq.com/keys",
    "gemini": "https://aistudio.google.com/apikey",
    "anthropic": "https://console.anthropic.com/settings/keys",
    "openai": "https://platform.openai.com/api-keys",
    "openrouter": "https://openrouter.ai/keys",
    "deepseek": "https://platform.deepseek.com/api_keys",
}

_OAUTH_PROVIDERS = {"github_copilot"}


class _AuthFile:
    """Read-only helper over one JSON credential file."""

    def __init__(self, paths: tuple) -> None:
        self.paths = paths

    def read(self) -> dict:
        """First readable JSON object among candidate paths, else empty.

        ..
        """
        for path in self.paths:
            if not path or not os.path.isfile(path):
                continue
            try:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
            except (OSError, ValueError):
                continue
            if isinstance(data, dict):
                return data
        return {}


def _home(*parts: str) -> str:
    """Join a path under the current user's home directory.

    ..
    """
    return os.path.join(os.path.expanduser("~"), *parts)


def _opencode_auth() -> dict:
    """Credential map written by `opencode auth login`.

    ..
    """
    env = os.environ.get("OPENCODE_AUTH_FILE", "").strip()
    paths = (env, _home(".local", "share", "opencode", "auth.json"),
             _home(".config", "opencode", "auth.json"))
    return _AuthFile(paths).read()


def _copilot_oauth_files() -> tuple:
    """Candidate files holding GitHub Copilot OAuth tokens.

    ..
    """
    return (
        _AuthFile((_home(".config", "github-copilot", "hosts.json"),)),
        _AuthFile((_home(".config", "github-copilot", "apps.json"),)),
    )


def _token_in_nested(data: dict, fields: tuple) -> str:
    """First non-empty token field found in a flat or one-level nested map.

    ..
    """
    for key in fields:
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    for val in data.values():
        if not isinstance(val, dict):
            continue
        for key in fields:
            inner = val.get(key)
            if isinstance(inner, str) and inner.strip():
                return inner.strip()
    return ""


def _copilot_source() -> tuple:
    """(token, source, expires) discovered from OpenCode or Copilot stores.

    ..
    """
    auth = _opencode_auth()
    entry = auth.get("github-copilot")
    if isinstance(entry, dict):
        token = str(entry.get("access") or entry.get("token") or "").strip()
        expires = int(entry.get("expires") or 0)
        if token and (not expires or expires > int(time.time()) + 30):
            return token, "OpenCode login", expires
    for store in _copilot_oauth_files():
        token = _token_in_nested(store.read(), ("oauth_token", "access_token", "token"))
        if token:
            return token, "GitHub Copilot login", 0
    env_token = (os.environ.get("GITHUB_COPILOT_TOKEN", "").strip()
                 or os.environ.get("GH_TOKEN", "").strip())
    if env_token:
        return env_token, "environment", 0
    return "", "", 0


def _opencode_key() -> tuple:
    """(key, source) discovered from the OpenCode login store.

    ..
    """
    auth = _opencode_auth()
    entry = auth.get("opencode")
    if not isinstance(entry, dict):
        return "", ""
    key = str(entry.get("key") or entry.get("access") or "").strip()
    if key:
        return key, "OpenCode login"
    return "", ""


def discover(provider: str) -> dict:
    """Credential availability metadata for one cloud provider.

    Returns available/source/login_hint plus in-app login metadata without
    ever exposing the secret.
    ..
    """
    name = str(provider or "").strip().lower()
    meta = {"oauth": name in _OAUTH_PROVIDERS,
            "login_url": _LOGIN_URLS.get(name, "")}
    if name == "opencode":
        key, source = _opencode_key()
        return {**meta, "available": bool(key), "source": source,
                "login_hint": "" if key else "Log in via browser or paste an OpenCode API key."}
    if name == "github_copilot":
        token, source, _expires = _copilot_source()
        return {**meta, "available": bool(token), "source": source,
                "login_hint": "" if token else "Use Login with GitHub or paste a Copilot token."}
    if name in ("openai_compat",):
        base = os.environ.get("OPENAI_COMPAT_BASE_URL", "").strip()
        return {**meta, "available": bool(base), "source": "environment" if base else "",
                "login_hint": "" if base else "Set OPENAI_COMPAT_BASE_URL and OPENAI_COMPAT_MODEL."}
    if name in _LOGIN_URLS:
        return {**meta, "available": False, "source": "",
                "login_hint": "Open the provider login page or paste an API key."}
    return {**meta, "available": False, "source": "", "login_hint": ""}


def discover_all(providers) -> dict:
    """Map provider id -> discovery metadata for a provider list.

    ..
    """
    return {str(p): discover(str(p)) for p in providers}


def resolve_key(provider: str) -> str:
    """Resolve an auto-discovered token for one provider, else empty.

    ..
    """
    name = str(provider or "").strip().lower()
    if name == "opencode":
        return _opencode_key()[0]
    if name == "github_copilot":
        return _copilot_source()[0]
    return ""


def login_hint(provider: str) -> str:
    """Human hint for linking a provider when no credential is found.

    ..
    """
    return str(discover(provider).get("login_hint") or "")


def copilot_api_token(raw_token: str) -> dict:
    """Copilot API credential (token and base_url) for a raw token.

    GitHub Copilot accepts OAuth access tokens directly against its
    OpenAI-compatible API, so no exchange round-trip is needed.
    ..
    """
    token = str(raw_token or "").strip()
    if not token:
        raise RuntimeError("no GitHub Copilot credential")
    return {"token": token, "base_url": _COPILOT_API_URL}
