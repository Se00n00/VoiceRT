"""QR pairing endpoints: issue a one-time link on the PC, claim it on a phone."""

from fastapi import APIRouter, Request

from ..services.pair import pairing

router = APIRouter(tags=["pair"])


@router.post("/pair/new")
def pair_new(request: Request) -> dict:
    """Mint a one-time pairing link for the current LAN bind address.

    ..
    """
    server = request.scope.get("server") or ("127.0.0.1", 8004)
    host, port = str(server[0]), int(server[1] or 8004)
    return pairing.create(host, port)


@router.post("/pair/claim")
def pair_claim(payload: dict) -> dict:
    """Exchange a scanned pairing code for a persistent phone token.

    ..
    """
    return pairing.claim(payload or {})
