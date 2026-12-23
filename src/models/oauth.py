"""In-app OAuth device-code login sessions for cloud providers.

Contract: start/poll/cancel one device-code flow, store the granted token
in the OS keychain, and expose only non-secret login state; token values
are never logged or returned to callers. Dependencies: stdlib (json,
threading, time, urllib) + src.agent.keystore + src.models.integrations.
Used by: src.server.services.keys.
"""

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from src.agent.keystore import set_secret

__all__ = ["ProviderLogin", "login"]

_GITHUB_CLIENT_ID = "Iv1.b507a08c87ecfe98"
_GITHUB_DEVICE_URL = "https://github.com/login/device/code"
_GITHUB_TOKEN_URL = "https://github.com/login/oauth/access_token"
_GITHUB_SCOPE = "read:user"
_COPILOT_MODELS_URL = "https://api.githubcopilot.com/models"
_COPILOT_HEADERS = {
    "Editor-Version": "vscode/1.99.3",
    "Editor-Plugin-Version": "copilot-chat/0.26.7",
    "Copilot-Integration-Id": "vscode-chat",
    "User-Agent": "GitHubCopilotChat/0.26.7",
}


class _DeviceFlow:
    """GitHub device-code OAuth primitives for the Copilot backend."""

    @staticmethod
    def _request(
        method: str,
        url: str,
        form: dict | None = None,
        headers: dict | None = None,
    ) -> dict:
        """Perform one JSON HTTP request and return a dict (errors included).

        ..
        """
        req_headers = {
            "Accept": "application/json",
            "User-Agent": "VoiceRT",
            **dict(headers or {}),
        }
        data = None
        if form is not None:
            data = urllib.parse.urlencode(form).encode("utf-8")
            req_headers["Content-Type"] = "application/x-www-form-urlencoded"
        req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read().decode("utf-8", "replace")
            parsed = json.loads(raw or "{}")
            return parsed if isinstance(parsed, dict) else {}
        except urllib.error.HTTPError as exc:
            return {"error": f"http_{exc.code}"}
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return {"error": "network", "error_description": str(exc)[:200]}

    @staticmethod
    def begin() -> dict:
        """Request a fresh GitHub device code for the Copilot flow.

        ..
        """
        return _DeviceFlow._request(
            "POST",
            _GITHUB_DEVICE_URL,
            {"client_id": _GITHUB_CLIENT_ID, "scope": _GITHUB_SCOPE},
        )

    @staticmethod
    def poll(device_code: str) -> dict:
        """Poll GitHub's token endpoint once for a pending device code.

        ..
        """
        return _DeviceFlow._request(
            "POST",
            _GITHUB_TOKEN_URL,
            {
                "client_id": _GITHUB_CLIENT_ID,
                "device_code": device_code,
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            },
        )

    @staticmethod
    def verify_copilot(token: str) -> str:
        """Check the token can read Copilot models; empty means usable.

        ..
        """
        data = _DeviceFlow._request(
            "GET",
            _COPILOT_MODELS_URL,
            headers={"Authorization": f"Bearer {token}", **_COPILOT_HEADERS},
        )
        err = str(data.get("error") or "")
        if not err:
            return ""
        if err == "http_401":
            return "GitHub did not accept this login for Copilot."
        if err == "http_403":
            return "This GitHub account has no Copilot access."
        if err == "network":
            return "Could not reach GitHub Copilot to verify the login."
        return f"GitHub Copilot verification failed ({err})."


class _Session:
    """Mutable state for one pending or finished device-code login."""

    def __init__(
        self,
        provider: str,
        device_code: str,
        user_code: str,
        verification_uri: str,
        expires_at: float,
        interval: int,
    ) -> None:
        self.provider = provider
        self.device_code = device_code
        self.user_code = user_code
        self.verification_uri = verification_uri
        self.expires_at = expires_at
        self.interval = max(1, int(interval or 5))
        self.next_poll = 0.0
        self.state = "pending"
        self.error = ""

    def public(self) -> dict:
        """Non-secret snapshot safe to return over HTTP.

        ..
        """
        return {
            "provider": self.provider,
            "state": self.state,
            "user_code": self.user_code,
            "verification_uri": self.verification_uri,
            "expires_in": max(0, int(self.expires_at - time.time())),
            "interval": self.interval,
            "error": self.error,
        }


class ProviderLogin:
    """Registry and poller for in-app device-code login sessions."""

    def __init__(self) -> None:
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()

    def start(self, provider: str) -> dict:
        """Start (or reuse) an OAuth device-code login for one provider.

        ..
        """
        name = str(provider or "").strip().lower()
        if name != "github_copilot":
            return {
                "kind": "error",
                "message": f"{name or 'provider'} does not use device login; "
                           "open its login page or paste an API key.",
            }
        try:
            with self._lock:
                existing = self._sessions.get(name)
                if existing and existing.state == "pending" and existing.expires_at > time.time():
                    return {"kind": "ok", **existing.public()}
            begin = _DeviceFlow.begin()
            if not str(begin.get("device_code") or ""):
                detail = str(begin.get("error_description") or begin.get("error") or "start failed")
                return {"kind": "error", "message": detail[:200]}
            session = _Session(
                provider=name,
                device_code=str(begin["device_code"]),
                user_code=str(begin.get("user_code") or ""),
                verification_uri=str(begin.get("verification_uri") or "https://github.com/login/device"),
                expires_at=time.time() + max(60, int(begin.get("expires_in") or 900)),
                interval=int(begin.get("interval") or 5),
            )
            with self._lock:
                self._sessions[name] = session
            threading.Thread(
                target=self._run,
                args=(session,),
                daemon=True,
                name=f"oauth-{name}",
            ).start()
            return {"kind": "ok", **session.public()}
        except Exception as exc:  # noqa: BLE001 - one boundary guard for HTTP callers
            return {"kind": "error", "message": f"login failed: {type(exc).__name__}"[:200]}

    def status(self, provider: str) -> dict:
        """Return current login state for one provider (never secrets).

        ..
        """
        name = str(provider or "").strip().lower()
        with self._lock:
            session = self._sessions.get(name)
        if session is None:
            return {"kind": "ok", "provider": name, "state": ""}
        if session.state == "pending" and time.time() >= session.expires_at:
            session.state = "expired"
            session.error = "login code expired"
        return {"kind": "ok", **session.public()}

    def cancel(self, provider: str) -> dict:
        """Cancel a pending login session for one provider.

        ..
        """
        name = str(provider or "").strip().lower()
        with self._lock:
            session = self._sessions.get(name)
        if session is None:
            return {"kind": "ok", "provider": name, "state": "cancelled"}
        if session.state == "pending":
            session.state = "cancelled"
            session.error = ""
        return {"kind": "ok", **session.public()}

    def _run(self, session: _Session) -> None:
        """Poll GitHub until the login completes, expires or is cancelled.

        ..
        """
        try:
            while session.state == "pending":
                if time.time() >= session.expires_at:
                    session.state = "expired"
                    session.error = "login code expired"
                    return
                if time.time() < session.next_poll:
                    time.sleep(0.25)
                    continue
                data = _DeviceFlow.poll(session.device_code)
                if session.state != "pending":
                    return
                token = str(data.get("access_token") or "")
                if token:
                    reason = _DeviceFlow.verify_copilot(token)
                    if reason:
                        session.state = "error"
                        session.error = reason
                        return
                    if session.state != "pending":
                        return
                    set_secret(session.provider, token)
                    session.device_code = ""
                    session.state = "complete"
                    session.error = ""
                    return
                err = str(data.get("error") or "")
                if err in ("", "authorization_pending"):
                    session.next_poll = time.time() + session.interval
                    continue
                if err == "slow_down":
                    session.interval += 5
                    session.next_poll = time.time() + session.interval
                    continue
                if err == "expired_token":
                    session.state = "expired"
                    session.error = "login code expired"
                    return
                if err == "access_denied":
                    session.state = "error"
                    session.error = "login was denied on GitHub"
                    return
                detail = str(data.get("error_description") or err or "login failed")
                session.state = "error"
                session.error = detail[:200]
                return
        except Exception as exc:  # noqa: BLE001 - background poller must record failure
            session.state = "error"
            session.error = f"login failed: {type(exc).__name__}"[:200]


login = ProviderLogin()
