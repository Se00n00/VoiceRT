"""
Download every cataloged local model pack from the command line.

Same repo filters as the in-app downloader (``src.models.catalog``), so
CLI and Settings cannot drift. Silero VAD ships inside the pip wheel, so
it is not listed. Run: ``PYTHONPATH=. python -m src.models.download``.
"""

import argparse

from huggingface_hub import snapshot_download

from src.models.catalog import CATALOG

__all__ = ["main"]


def main(argv: list | None = None) -> int:
    """Fetch each catalog pack, reporting failures without stopping.

    ..
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=None,
                    help="kept for compatibility; HF cache decides the path")
    ap.parse_args(argv)
    failures = []
    for spec in CATALOG:
        try:
            path = snapshot_download(
                spec.repo,
                allow_patterns=list(spec.patterns) or None,
            )
            print(f"hf {spec.repo} -> {path}")
        except Exception as exc:
            print(f"FAILED hf {spec.repo}: {exc}")
            failures.append(spec.id)
    if failures:
        print(f"OMITTED/FAILED: {failures}")
        return 1
    print("all models downloaded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
