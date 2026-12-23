"""Fetch a relocatable CPython runtime from python-build-standalone.

Downloads the install-only archive for the requested target and extracts it
to ``<dest>/python`` so the backend bundle can run without a system Python.
"""

import argparse
import json
import os
import platform
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

API_LATEST = (
    "https://api.github.com/repos/astral-sh/python-build-standalone/"
    "releases/latest"
)
API_TAG = (
    "https://api.github.com/repos/astral-sh/python-build-standalone/"
    "releases/tags/{tag}"
)
TRIPLES = {
    "linux": "x86_64-unknown-linux-gnu",
    "macos-arm64": "aarch64-apple-darwin",
    "macos-x64": "x86_64-apple-darwin",
    "windows": "x86_64-pc-windows-msvc",
}
PYTHON_SERIES = "3.12"


def host_target() -> str:
    """Return the packaging target name for the current host platform.

    ..
    """
    system = platform.system().lower()
    if system == "windows":
        return "windows"
    if system == "darwin":
        machine = platform.machine().lower()
        return "macos-x64" if machine in ("x86_64", "amd64") else "macos-arm64"
    return "linux"


class PythonRuntime:
    """Download and unpack one relocatable CPython runtime."""

    def __init__(self, target: str, dest: Path, tag: str = "",
                 force: bool = False) -> None:
        self.target = str(target or "").strip().lower()
        self.dest = Path(dest)
        self.tag = str(tag or "").strip()
        self.force = bool(force)
        self.release_tag = self.tag
        if self.target not in TRIPLES:
            raise ValueError(
                f"unknown target {target!r}; use "
                f"{', '.join(sorted(TRIPLES))}")

    def asset_name(self, release: dict) -> str:
        """Pick the install-only archive for this target.

        ..
        """
        triple = TRIPLES[self.target]
        for asset in release.get("assets") or []:
            name = str(asset.get("name", ""))
            if not name.startswith(f"cpython-{PYTHON_SERIES}."):
                continue
            if triple not in name:
                continue
            if name.endswith("-install_only.tar.gz"):
                return name
        raise RuntimeError(
            f"no {PYTHON_SERIES} install_only asset for {self.target}")

    def release(self) -> dict:
        """Fetch the pinned or latest release metadata.

        ..
        """
        url = API_TAG.format(tag=self.tag) if self.tag else API_LATEST
        request = urllib.request.Request(
            url, headers={"User-Agent": "voicert-packaging"})
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)

    def download(self, name: str) -> Path:
        """Download one release asset into a temporary file.

        ..
        """
        url = (
            "https://github.com/astral-sh/python-build-standalone/"
            f"releases/download/{self.release_tag}/{name}"
        )
        handle, path = tempfile.mkstemp(prefix="voicert-python-", suffix=".tar.gz")
        os.close(handle)
        request = urllib.request.Request(
            url, headers={"User-Agent": "voicert-packaging"})
        with urllib.request.urlopen(request, timeout=300) as response:
            with open(path, "wb") as out:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
        return Path(path)

    def extract(self, archive: Path) -> Path:
        """Extract the archive so ``dest/python`` is the interpreter root.

        ..
        """
        python_dir = self.dest / "python"
        if python_dir.exists():
            if self.interpreter().is_file() and not self.force:
                return python_dir
            shutil.rmtree(python_dir)
        self.dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tar:
            try:
                tar.extractall(self.dest, filter="data")
            except TypeError:
                tar.extractall(self.dest)
        return python_dir

    def interpreter(self) -> Path:
        """Path to the runtime's Python executable.

        ..
        """
        if self.target == "windows":
            return self.dest / "python" / "python.exe"
        return self.dest / "python" / "bin" / "python3"

    def ensure(self) -> Path:
        """Download and extract the runtime when absent.

        ..
        """
        existing = self.interpreter()
        if existing.is_file() and not self.force:
            return existing
        release = self.release()
        self.release_tag = str(release.get("tag_name", ""))
        name = self.asset_name(release)
        archive = self.download(name)
        try:
            self.extract(archive)
        finally:
            archive.unlink(missing_ok=True)
        return self.interpreter()


def main(argv: list[str] | None = None) -> int:
    """Run the downloader from the command line.

    ..
    """
    parser = argparse.ArgumentParser(description="fetch python-build-standalone")
    parser.add_argument("--target", default="linux", choices=sorted(TRIPLES))
    parser.add_argument("--dest", default="src/frontend/src-tauri/backend-dist")
    parser.add_argument("--tag", default="")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    runtime = PythonRuntime(args.target, Path(args.dest), args.tag, args.force)
    print(runtime.ensure())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
