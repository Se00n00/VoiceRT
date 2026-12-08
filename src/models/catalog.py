"""
Downloadable local model catalog plus background download jobs.

Contract: ``CATEGORY_ORDER``/``CATALOG`` plus ``ModelCatalog`` (list,
start, per-model job state) served by ``src.server.services.models`` and
reused by ``src.models.download``; depends on ``huggingface_hub`` for
cache-aware snapshots and its bundled ``tqdm`` for byte progress.
"""

import threading

from huggingface_hub import snapshot_download
from huggingface_hub.utils import tqdm as _tqdm

__all__ = [
    "CATALOG",
    "CATEGORY_LABELS",
    "CATEGORY_ORDER",
    "ModelCatalog",
    "ModelSpec",
    "catalog",
]

CATEGORY_ORDER = ("small_llm", "tts", "stt", "big_llm")

CATEGORY_LABELS = {
    "small_llm": "Small LLM",
    "tts": "TTS",
    "stt": "STT",
    "big_llm": "Big LLM",
}

_SAFETENSORS = ("*.safetensors", "*.json", "*.txt")


class ModelSpec:
    """One downloadable pack: repo, filters, label and rough size."""

    __slots__ = ("id", "category", "label", "repo", "desc", "size_bytes",
                 "patterns", "activate")

    def __init__(self, id: str, category: str, label: str, repo: str,
                 desc: str, size_bytes: int, patterns: tuple = (),
                 activate: dict | None = None) -> None:
        self.id = id
        self.category = category
        self.label = label
        self.repo = repo
        self.desc = desc
        self.size_bytes = int(size_bytes)
        self.patterns = tuple(patterns)
        self.activate = dict(activate or {})


CATALOG = (
    ModelSpec(
        "qwen3-0.6b", "small_llm", "Qwen3 0.6B", "Qwen/Qwen3-0.6B",
        "Default fused chat/router leg; ~1.2 GB VRAM when warmed.",
        1_190_000_000, _SAFETENSORS, {"profile": "qwen"},
    ),
    ModelSpec(
        "kokoro-82m", "tts", "Kokoro 82M", "hexgrad/Kokoro-82M",
        "Speech synthesis weights plus the packaged voice styles.",
        330_000_000, ("*.json", "*.pth", "voices/*.pt"),
    ),
    ModelSpec(
        "whisper-base", "stt", "Whisper base", "openai/whisper-base",
        "English speech recognition leg used by the cascade.",
        150_000_000, _SAFETENSORS,
    ),
    ModelSpec(
        "bonsai-ptq1_0", "big_llm", "Bonsai 27B PTQ1_0",
        "prism-ml/Ternary-Bonsai-2-27B-gguf",
        "Small ternary pack for 4 GB boxes; the worker brain.",
        5_930_000_000, ("*PTQ1_0*",),
        {"profile": "bonsai", "packing": "ptq1_0"},
    ),
    ModelSpec(
        "bonsai-pq2_0", "big_llm", "Bonsai 27B PQ2_0",
        "prism-ml/Ternary-Bonsai-2-27B-gguf",
        "Faster-prefill ternary pack for T4-class cards.",
        7_250_000_000, ("*PQ2_0*",),
        {"profile": "bonsai", "packing": "pq2_0"},
    ),
    ModelSpec(
        "bonsai-mmproj", "big_llm", "Bonsai vision tower",
        "prism-ml/Ternary-Bonsai-2-27B-gguf",
        "Optional HQQ 4-bit mmproj tower for image input.",
        700_000_000, ("*mmproj*",),
    ),
)


class _Job:
    """Mutable state for one model download (bars, state, last error)."""

    __slots__ = ("state", "error", "bars", "lock")

    def __init__(self) -> None:
        self.state = "idle"
        self.error = ""
        self.bars: list = []
        self.lock = threading.Lock()

    def totals(self) -> tuple:
        """Aggregate (bytes_done, bytes_total) across the live bars.

        ..
        """
        with self.lock:
            bars = list(self.bars)
        done = sum(int(getattr(b, "n", 0) or 0) for b in bars)
        total = sum(int(getattr(b, "total", 0) or 0) for b in bars)
        return done, total


def _bar_class(job: _Job) -> type:
    """tqdm subclass bound to one job; bars register on creation.

    ..
    """
    class _JobBar(_tqdm):
        """Byte bar that feeds the owning job's aggregate counters."""

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            with job.lock:
                job.bars.append(self)

    return _JobBar


class ModelCatalog:
    """Catalog listing and one background download job per model id."""

    def __init__(self, specs: tuple = CATALOG) -> None:
        self._specs = {spec.id: spec for spec in specs}
        self._jobs: dict = {}
        self._lock = threading.Lock()

    def _installed(self, spec: ModelSpec) -> bool:
        """Whether every filtered file is already in the HF cache.

        ..
        """
        try:
            snapshot_download(
                spec.repo,
                allow_patterns=list(spec.patterns) or None,
                local_files_only=True,
            )
            return True
        except Exception:
            return False

    def _job(self, model_id: str) -> _Job:
        """The job for one id, created idle on first access.

        ..
        """
        with self._lock:
            if model_id not in self._jobs:
                self._jobs[model_id] = _Job()
            return self._jobs[model_id]

    def get(self, model_id: str) -> ModelSpec | None:
        """Spec for one model id, or None when unknown.

        ..
        """
        return self._specs.get(str(model_id or "").strip())

    def installed(self, model_id: str) -> bool:
        """Whether one known model's filtered files are all cached.

        ..
        """
        spec = self.get(model_id)
        return bool(spec is not None and self._installed(spec))

    def _progress(self, job: _Job, done: int, total: int) -> float:
        """Fraction complete from aggregate bytes (1.0 once done).

        ..
        """
        if job.state == "done":
            return 1.0
        if total <= 0:
            return 0.0
        return round(min(done / total, 1.0), 3)

    def list(self) -> dict:
        """Catalog payload: categories plus one row per model pack.

        ..
        """
        models = []
        for spec in self._specs.values():
            job = self._job(spec.id)
            done, total = job.totals()
            models.append({
                "id": spec.id,
                "category": spec.category,
                "label": spec.label,
                "repo": spec.repo,
                "desc": spec.desc,
                "size_bytes": spec.size_bytes,
                "installed": self._installed(spec),
                "activate": dict(spec.activate),
                "state": job.state,
                "progress": self._progress(job, done, total),
                "bytes_done": done,
                "bytes_total": total,
                "error": job.error,
            })
        return {
            "categories": [
                {"id": key, "label": CATEGORY_LABELS[key]}
                for key in CATEGORY_ORDER
            ],
            "models": models,
        }

    def start(self, model_id: str) -> dict:
        """Start one background download, or report the running job.

        ..
        """
        key = str(model_id or "").strip()
        spec = self._specs.get(key)
        if spec is None:
            return {"kind": "error",
                    "message": f"unknown model {model_id!r}; "
                               f"available: {sorted(self._specs)}"}
        job = self._job(key)
        with job.lock:
            running = job.state == "downloading"
            if not running:
                job.state = "downloading"
                job.error = ""
                job.bars = []
                threading.Thread(
                    target=self._download,
                    args=(spec, job),
                    daemon=True,
                    name=f"model-download-{key}",
                ).start()
        return {"kind": "ok", "id": key, "state": job.state}

    def _download(self, spec: ModelSpec, job: _Job) -> None:
        """Fetch one pack and record done/error on its job.

        ..
        """
        try:
            snapshot_download(
                spec.repo,
                allow_patterns=list(spec.patterns) or None,
                tqdm_class=_bar_class(job),
            )
            with job.lock:
                job.state = "done"
        except Exception as exc:
            with job.lock:
                job.state = "error"
                job.error = f"{type(exc).__name__}: {exc}"[:300]


catalog = ModelCatalog()
"""Process-wide catalog singleton used by the service layer."""
