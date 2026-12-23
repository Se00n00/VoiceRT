"""STT leg: Whisper transcription behind a clean async class."""
import asyncio

import numpy as np
from pydantic import BaseModel, ConfigDict


class SttConfig(BaseModel):
    """No YAML: construct (or override fields) in code."""

    model_config = ConfigDict(frozen=True)

    model: str = "openai/whisper-base"
    language: str = "en"
    sample_rate: int = 16000
    max_tokens: int = 64
    device: str = "cuda"


class SttResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str = ""
    rtf: float = 0.0
    ttfs: float = 0.0
    dur_s: float = 0.0


class SttModel:
    """Async facade over the pure-Rust Whisper leg."""

    def __init__(self, config: SttConfig | None = None):
        self.config = config or SttConfig()
        self._leg = None
        self._proc = None

    def _backend(self):
        if self._leg is None:
            from src.models.rust_engine import RustWhisperLeg

            self._leg = RustWhisperLeg(model=self.config.model)
        return self._leg

    def _processor(self):
        return None

    async def warm(self) -> "SttModel":
        from src.models.runtime.guard import STT_RAM_MB, preflight

        preflight("stt warm", needs_gpu=False, ram_mb=STT_RAM_MB)
        await asyncio.to_thread(self._backend)
        return self

    async def transcribe(self, audio, sr: int = 16000) -> SttResult:
        """Waveform -> text. Raises on empty audio or missing weights."""
        import time as _time

        leg = self._backend()
        wav = np.asarray(audio, dtype=np.float32).ravel()
        if wav.size == 0:
            raise ValueError("empty audio")
        dur_s = len(wav) / float(sr)
        t0 = _time.perf_counter()
        text = await asyncio.to_thread(
            leg.transcribe, wav, int(sr), int(self.config.max_tokens))
        wall = max(_time.perf_counter() - t0, 1e-9)
        return SttResult(
            text=str(text),
            rtf=wall / max(dur_s, 1e-9),
            ttfs=wall,
            dur_s=float(dur_s),
        )
