"""Python client and async legs for the pure-Rust VoiceRT inference engine.

Contract: one persistent JSON-lines subprocess (`voicert-infer serve`)
shared by STT/TTS/LLM/Bonsai facades; no torch or llama.cpp involved.
Dependencies: stdlib subprocess/base64/threading, numpy for audio arrays.
Used by: src.models.stt, src.models.tts, src.models.llm, src.server.state.
"""

import atexit
import base64
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "RustBonsaiLeg",
    "RustEngine",
    "RustKokoroLeg",
    "RustQwenLeg",
    "RustWhisperLeg",
    "get_engine",
    "rust_engine_available",
]


def _binary_candidates() -> list:
    """Ordered candidate locations of the `voicert-infer` binary.

    ..
    """
    exe = "voicert-infer.exe" if os.name == "nt" else "voicert-infer"
    root = Path(__file__).resolve().parents[2]
    crate = root / "src" / "models" / "inference"
    local_pkg = Path(__file__).resolve().parent / "inference" / "bin" / exe
    out = [
        local_pkg,
        crate / "target" / "release" / exe,
        crate / "target" / "debug" / exe,
        Path("/usr/lib/VoiceRT/bin") / exe,
    ]
    env = os.environ.get("VOICERT_INFER_BIN", "").strip()
    if env:
        out.insert(0, Path(env))
    return out


def _resolve_binary() -> str | None:
    """First executable `voicert-infer` path, or None when absent.

    ..
    """
    for path in _binary_candidates():
        try:
            if path.is_file() and os.access(path, os.X_OK):
                return str(path)
        except OSError:
            continue
    return shutil.which("voicert-infer")


def rust_engine_available() -> bool:
    """Whether the Rust inference binary is present in this build.

    ..
    """
    return _resolve_binary() is not None


def _encode_f32(samples: Any) -> str:
    """Little-endian f32 samples encoded as base64 for JSON transport.

    ..
    """
    arr = np.ascontiguousarray(np.asarray(samples, dtype=np.float32).ravel())
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _decode_f32(blob: str) -> np.ndarray:
    """Decode base64 little-endian f32 samples into a numpy array.

    ..
    """
    raw = base64.b64decode(str(blob or ""))
    return np.frombuffer(raw, dtype=np.float32).copy()


class RustEngine:
    """One persistent `voicert-infer serve` subprocess and RPC client."""

    def __init__(self) -> None:
        """Create an unspawned client; the process starts on first RPC.

        ..
        """
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._next_id = 0
        self._stderr_tail: deque = deque(maxlen=20)

    @staticmethod
    def binary_path() -> str | None:
        """Resolved Rust inference binary path, or None.

        ..
        """
        return _resolve_binary()

    @classmethod
    def available(cls) -> bool:
        """Whether the Rust binary exists and is executable.

        ..
        """
        return cls.binary_path() is not None

    def _drain_stderr(self, pipe) -> None:
        """Keep a bounded tail of child stderr for error messages.

        ..
        """
        for line in iter(pipe.readline, ""):
            text = line.rstrip()
            if text:
                self._stderr_tail.append(text[-300:])

    def _spawn_locked(self) -> None:
        """Start the sidecar process while the lock is held.

        ..
        """
        binary = self.binary_path()
        if not binary:
            raise RuntimeError(
                "Rust inference binary missing: build src/models/inference "
                "with `cargo build --release --offline`"
            )
        env = os.environ.copy()
        env.setdefault("RUST_BACKTRACE", "1")
        env.setdefault("VOICERT_PYTHON", sys.executable)
        script = (Path(__file__).resolve().parent / "inference" / "tools"
                  / "convert_kokoro.py")
        if script.is_file():
            env.setdefault("VOICERT_KOKORO_SCRIPT", str(script))
        proc = subprocess.Popen(
            [binary, "serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self._proc = proc
        threading.Thread(
            target=self._drain_stderr,
            args=(proc.stderr,),
            daemon=True,
            name="voicert-infer-stderr",
        ).start()

    def _stop_locked(self) -> None:
        """Terminate the sidecar process while the lock is held.

        ..
        """
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def request(self, op: str, **payload: Any) -> dict:
        """Send one RPC request and return the result object.

        Raises RuntimeError with child stderr tail when the sidecar fails.
        ..
        """
        with self._lock:
            self._next_id += 1
            req_id = self._next_id
            body = {"id": req_id, "op": str(op), **payload}
            proc = self._proc
            if proc is None or proc.poll() is not None:
                self._stop_locked()
                self._spawn_locked()
                proc = self._proc
            try:
                proc.stdin.write(json.dumps(body, separators=(",", ":")) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("sidecar closed stdout")
                resp = json.loads(line)
            except (OSError, ValueError, RuntimeError) as exc:
                tail = " | ".join(list(self._stderr_tail)[-3:])
                self._stop_locked()
                raise RuntimeError(
                    f"rust engine {op} failed: {exc}" + (f" ({tail})" if tail else "")
                ) from exc
            if not resp.get("ok"):
                raise RuntimeError(str(resp.get("error") or f"{op} failed"))
            return dict(resp.get("result") or {})

    def close(self) -> None:
        """Stop the sidecar if running.

        ..
        """
        with self._lock:
            self._stop_locked()


_ENGINE_LOCK = threading.Lock()
_ENGINE: RustEngine | None = None


def get_engine() -> RustEngine:
    """Process-wide Rust inference engine client.

    ..
    """
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = RustEngine()
            atexit.register(_ENGINE.close)
        return _ENGINE


def _first_ids(ids: Any) -> list:
    """Flatten a one-item batched id list for the single-stream engine.

    ..
    """
    if isinstance(ids, (list, tuple)) and ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return [int(i) for i in ids]


class RustQwenLeg:
    """Small Qwen3 LLM leg executing token-id decode in Rust."""

    is_rust = True

    def __init__(self, max_seq: int = 8192, **_ignored) -> None:
        """Load the Qwen3 weights into the shared Rust engine.

        ..
        """
        self.device = "rust-cpu"
        self.max_seq = int(max_seq or 8192)
        self.engine = get_engine()
        self.engine.request("qwen.load")

    def _health(self) -> bool:
        """Whether the Rust engine answers ping requests.

        ..
        """
        try:
            return bool(self.engine.request("ping").get("pong"))
        except Exception:
            return False

    def generate(self, ids: Any, max_new_tokens: int = 48,
                 stop_strings: list | None = None) -> dict:
        """Greedy/sampled decode from prompt token ids in Rust.

        ..
        """
        prompt_ids = _first_ids(ids)
        t0 = time.perf_counter()
        out = self.engine.request(
            "qwen.generate_ids",
            ids=prompt_ids,
            max_tokens=int(max_new_tokens),
            temperature=0.0,
        )
        gen = [int(i) for i in (out.get("ids") or [])]
        wall = max(time.perf_counter() - t0, 1e-6)
        return {
            "ids": gen,
            "ttft": wall,
            "decode_tps": len(gen) / wall if gen else 0.0,
        }


class RustBonsaiLeg:
    """Ternary Bonsai 27B GGUF leg backed by the Rust engine."""

    is_sidecar = True
    is_rust = True

    def __init__(self, packing: str = "ptq1_0", **_ignored) -> None:
        """Load the selected Bonsai GGUF into the shared Rust engine.

        ..
        """
        self.packing = str(packing or "ptq1_0").lower()
        self.base_url = "rust:voicert-infer"
        self.engine = get_engine()
        self.engine.request("bonsai.load", packing=self.packing)

    @staticmethod
    def gpu_estimate(_config=None) -> tuple:
        """Rust Bonsai runs on CPU/RAM, parking nothing in VRAM.

        ..
        """
        return False, 0.0

    def _health(self) -> bool:
        """Whether the Rust engine answers ping requests.

        ..
        """
        try:
            return bool(self.engine.request("ping").get("pong"))
        except Exception:
            return False

    def warm(self) -> None:
        """Ensure the Bonsai weights are loaded in the Rust engine.

        ..
        """
        self.engine.request("bonsai.load", packing=self.packing)

    def close(self) -> None:
        """Unload Bonsai weights from the shared Rust process.

        ..
        """
        try:
            self.engine.request("unload", model="bonsai")
        except Exception:
            pass

    @staticmethod
    def _flatten_messages(messages: list, tools: list | None = None) -> str:
        """Render OpenAI-style messages plus tools into one chat prompt.

        ..
        """
        parts = []
        for msg in messages or []:
            role = str(msg.get("role", "user") or "user")
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    str(x.get("text", "") if isinstance(x, dict) else x)
                    for x in content
                )
            text = str(content or "").strip()
            if text:
                parts.append(f"{role}: {text}")
        if tools:
            specs = []
            for spec in tools:
                if isinstance(spec, dict):
                    specs.append(json.dumps(spec, ensure_ascii=False))
            if specs:
                parts.append(
                    "Available tools (JSON schemas):\n" + "\n".join(specs)
                )
        parts.append("assistant:")
        return "\n".join(parts)

    def chat(self, messages: list, tools: list | None = None,
             max_tokens: int = 48, stop: list | None = None) -> dict:
        """Blocking chat call returning text plus timing metadata.

        ..
        """
        prompt = self._flatten_messages(messages, tools)
        t0 = time.perf_counter()
        out = self.engine.request(
            "bonsai.generate",
            prompt=prompt,
            max_tokens=int(max_tokens or 48),
            temperature=0.0,
        )
        wall = max(time.perf_counter() - t0, 1e-6)
        text = str(out.get("text") or "")
        return {
            "text": text,
            "tool_calls": [],
            "ttft": wall,
            "decode_tps": float(out.get("tps") or 0.0),
        }

    def chat_stream(self, acc: dict, messages: list,
                    tools: list | None = None,
                    max_tokens: int = 48, stop: list | None = None):
        """Yield the finished reply as one text piece for the stream API.

        ..
        """
        out = self.chat(messages, tools, max_tokens, stop)
        text = str(out.get("text") or "")
        acc["raw"] = text
        if text:
            yield ("text", text)


class RustWhisperLeg:
    """Whisper-base STT leg executing mel/encoder/decoder in Rust."""

    is_rust = True

    def __init__(self, model: str = "openai/whisper-base", **_) -> None:
        """Load Whisper weights into the shared Rust engine.

        ..
        """
        self.model_id = str(model or "openai/whisper-base")
        self.device = "rust-cpu"
        self.engine = get_engine()
        self.engine.request("whisper.load")

    def transcribe(self, wav: Any, sr: int = 16000,
                   max_tokens: int = 64) -> str:
        """Transcribe one mono float waveform to text.

        ..
        """
        arr = np.asarray(wav, dtype=np.float32).ravel()
        out = self.engine.request(
            "whisper.transcribe",
            wav_b64=_encode_f32(arr),
            sample_rate=int(sr),
            max_tokens=int(max_tokens),
        )
        return str(out.get("text") or "")


class RustKokoroLeg:
    """Kokoro-82M TTS leg executing StyleTTS2/iSTFTNet in Rust."""

    is_rust = True

    def __init__(self, lang_code: str = "a", voice: str = "af_heart",
                 sample_rate: int = 24000, speed: float = 1.0,
                 enhance: bool = False, **_) -> None:
        """Load Kokoro plus one voice style into the shared engine.

        ..
        """
        self.lang_code = str(lang_code or "a")
        self.voice = str(voice or "af_heart")
        self.sample_rate = int(sample_rate or 24000)
        self.speed = float(speed or 1.0)
        self.enhance = bool(enhance)
        self.device = "rust-cpu"
        self.engine = get_engine()
        self.engine.request("kokoro.load", voice=self.voice)

    def speak(self, text: str, voice: str | None = None,
              sr: int | None = None) -> tuple:
        """Synthesize one utterance and return (float32 waveform, rate).

        ..
        """
        use_voice = str(voice or self.voice)
        out_sr = int(sr or self.sample_rate)
        out = self.engine.request(
            "kokoro.speak",
            text=str(text or ""),
            voice=use_voice,
            speed=float(self.speed),
            sample_rate=out_sr,
        )
        wav = _decode_f32(str(out.get("wav_b64") or ""))
        return wav, int(out.get("sr") or out_sr)
