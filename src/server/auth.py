"""
Remote pairing gate: LAN clients need a paired device token.

Contract: HTTP requests and WebSockets from loopback pass untouched; remote
clients send ``Authorization: Bearer <token>`` or ``?token=``. ``/health``
and ``/pair/claim`` stay public so a phone can probe and pair first, while
``/pair/new`` is refused off-loopback so only the PC mints pairing codes.
"""

from urllib.parse import parse_qs

from .services.pair import pairing

__all__ = ["RemoteAuthMiddleware", "is_loopback", "request_token"]

LOOPBACK = {"127.0.0.1", "::1", "::ffff:127.0.0.1", "testclient"}
PUBLIC_PATHS = {"/health", "/pair/claim"}
LOCAL_PATHS = {"/pair/new"}


def is_loopback(host: str) -> bool:
    """Whether a peer address is local to this machine.

    ..
    """
    return str(host or "") in LOOPBACK


def request_token(scope: dict) -> str:
    """Pairing token from the Authorization header or query string.

    ..
    """
    for key, value in scope.get("headers") or []:
        if key.lower() == b"authorization":
            text = value.decode("latin-1", "ignore").strip()
            if text.lower().startswith("bearer ") and text[7:].strip():
                return text[7:].strip()
        if key.lower() == b"x-voicert-token":
            text = value.decode("latin-1", "ignore").strip()
            if text:
                return text
    raw_qs = scope.get("query_string") or b""
    query = parse_qs(raw_qs.decode("latin-1", "ignore"), keep_blank_values=False)
    values = query.get("token") or []
    return str(values[0]) if values else ""


class RemoteAuthMiddleware:
    """ASGI middleware gating non-loopback HTTP and WebSocket traffic.

    ..
    """

    def __init__(self, app) -> None:
        """Store the wrapped ASGI app.

        ..
        """
        self.app = app

    async def __call__(self, scope: dict, receive, send) -> None:
        """Let loopback/public calls pass and reject unpaired remote ones.

        ..
        """
        kind = scope.get("type")
        if kind not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path") or "")
        method = str(scope.get("method") or "")
        if (kind == "http" and method == "OPTIONS") or path in PUBLIC_PATHS:
            await self.app(scope, receive, send)
            return
        peer = str((scope.get("client") or ("", 0))[0] or "")
        if is_loopback(peer):
            await self.app(scope, receive, send)
            return
        if path in LOCAL_PATHS:
            if kind == "websocket":
                await send({"type": "websocket.close", "code": 4403,
                            "reason": "pairing codes are issued on the PC only"})
                return
            body = b'{"kind":"error","message":"pairing codes are issued on the PC only"}'
            await send({
                "type": "http.response.start",
                "status": 403,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"access-control-allow-origin", b"*"),
                ],
            })
            await send({"type": "http.response.body", "body": body})
            return
        token = request_token(scope)
        if token and pairing.verify(token) is not None:
            await self.app(scope, receive, send)
            return
        if kind == "websocket":
            await send({"type": "websocket.close", "code": 4401,
                        "reason": "pair this device first"})
            return
        body = b'{"kind":"error","message":"pair this device first"}'
        await send({
            "type": "http.response.start",
            "status": 401,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"access-control-allow-origin", b"*"),
            ],
        })
        await send({"type": "http.response.body", "body": body})
