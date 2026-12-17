"""Backend entrypoint: ``PYTHONPATH=. .venv/bin/python -m src.server`` (:8004).

``--host 0.0.0.0`` (or ``VOICERT_HOST=0.0.0.0``) exposes the bridge on the
LAN so the VoiceRT Android app can connect to this PC.
"""

import argparse
import os

import uvicorn

from . import create_app

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="voice-term bridge for the VoiceRT desktop client")
    ap.add_argument("--host", default=os.environ.get("VOICERT_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=8004)
    args = ap.parse_args()
    os.environ["VOICERT_BIND_HOST"] = args.host
    uvicorn.run(create_app(), host=args.host, port=args.port)
