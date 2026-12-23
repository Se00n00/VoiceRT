"""Build the relocatable Python backend bundle consumed by Tauri.

Installs runtime wheels and the English spaCy model into
``backend-dist/site-packages``, copies ``src`` and ``engine`` next to a
fetched CPython, and verifies the imports.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from fetch_python import TRIPLES, PythonRuntime, host_target

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = ROOT / "src" / "frontend" / "src-tauri" / "backend-dist"
REQUIREMENTS = Path(__file__).with_name("requirements-runtime.txt")
SPACY_MODEL_URL = (
    "https://huggingface.co/spacy/en_core_web_sm/resolve/"
    "8fb6f8155286360bf5486fe399e2738d1df7ded2/"
    "en_core_web_sm-any-py3-none-any.whl")
SPACY_MODEL_VERSION = "3.7.1"
SPACY_MODEL_WHEEL = f"en_core_web_sm-{SPACY_MODEL_VERSION}-py3-none-any.whl"
IGNORE = shutil.ignore_patterns(
    "__pycache__", "*.pyc", "*.pyo", "frontend", "node_modules", "target")
HOST_TARGET = host_target()


class BackendBundle:
    """One backend-dist build for a target platform."""

    def __init__(self, target: str, dest: Path, python: str = "",
                 force: bool = False, skip_python: bool = False,
                 skip_deps: bool = False, verify: bool = True,
                 clean: bool = False) -> None:
        self.target = str(target or HOST_TARGET).strip().lower()
        self.dest = Path(dest).resolve()
        self.python = str(python or "").strip()
        self.force = bool(force)
        self.skip_python = bool(skip_python)
        self.skip_deps = bool(skip_deps)
        self.verify_enabled = bool(verify)
        self.clean = bool(clean)

    def _check_host(self) -> None:
        """Refuse a native build for the wrong host platform.

        ..
        """
        if self.target == HOST_TARGET:
            return
        if self.skip_python and self.skip_deps:
            return
        raise SystemExit(
            f"target {self.target} must be built on a {self.target} host "
            f"(this host is {HOST_TARGET})")

    def interpreter(self) -> Path:
        """Resolve the bundled or supplied Python executable.

        ..
        """
        if self.python:
            path = Path(self.python).resolve()
            if not path.is_file():
                raise SystemExit(f"python not found: {path}")
            return path
        if self.skip_python:
            name = "python.exe" if self.target == "windows" else "python3"
            path = (self.dest / "python" / name
                    if self.target == "windows"
                    else self.dest / "python" / "bin" / name)
            if not path.is_file():
                raise SystemExit(f"bundled python not found: {path}")
            return path
        runtime = PythonRuntime(
            self.target, self.dest, force=self.force)
        return runtime.ensure()

    def install_deps(self, python: Path) -> None:
        """Install runtime wheels into the bundle's site-packages.

        ..
        """
        uv = shutil.which("uv")
        if not uv:
            raise SystemExit("uv not found on PATH")
        site = self.dest / "site-packages"
        site.mkdir(parents=True, exist_ok=True)
        index_args = []
        if not self.target.startswith("macos"):
            index_args = [
                "--index-url", "https://download.pytorch.org/whl/cpu",
                "--extra-index-url", "https://pypi.org/simple",
                "--index-strategy", "unsafe-best-match",
            ]
        cmd = [
            uv, "pip", "install",
            "--python", str(python),
            "--target", str(site),
            "--link-mode", "copy",
            *index_args,
            "-r", str(REQUIREMENTS),
        ]
        print("+", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        self.install_spacy_model(python, site)

    def install_spacy_model(self, python: Path, site: Path) -> None:
        """Bundle the English spaCy model misaki loads during TTS warm.

        Downloads the pinned Hugging Face wheel, gives it a PEP 440 version,
        and installs it without letting uv touch the existing spaCy.
        """
        uv = shutil.which("uv")
        if not uv:
            raise SystemExit("uv not found on PATH")
        installed = site / f"en_core_web_sm-{SPACY_MODEL_VERSION}.dist-info"
        if installed.is_dir():
            print("+ spaCy model already bundled", flush=True)
            return
        with tempfile.TemporaryDirectory() as tmp:
            wheel = Path(tmp) / SPACY_MODEL_WHEEL
            print(f"+ download {SPACY_MODEL_URL}", flush=True)
            with urllib.request.urlopen(SPACY_MODEL_URL, timeout=120) as src:
                wheel.write_bytes(src.read())
            cmd = [
                uv, "pip", "install",
                "--python", str(python),
                "--target", str(site),
                "--link-mode", "copy",
                "--no-deps",
                str(wheel),
            ]
            print("+", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)

    def copy_code(self) -> None:
        """Copy the runtime source tree into the bundle.

        ..
        """
        self.dest.mkdir(parents=True, exist_ok=True)
        for name in ("src", "engine"):
            source = ROOT / name
            target = self.dest / name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(source, target, ignore=IGNORE)

    def bundle_inference(self) -> None:
        """Build the pure-Rust inference binary and place it in the bundle.

        ..
        """
        cargo = shutil.which("cargo")
        if not cargo:
            raise SystemExit("cargo not found on PATH (required for voicert-infer)")
        crate = ROOT / "src" / "models" / "inference"
        subprocess.run([cargo, "build", "--release"], cwd=crate, check=True)
        exe = "voicert-infer.exe" if self.target == "windows" else "voicert-infer"
        built = crate / "target" / "release" / exe
        if not built.is_file():
            raise SystemExit(f"Rust inference binary missing: {built}")
        bin_dir = self.dest / "src" / "models" / "inference" / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built, bin_dir / exe)
        print(f"inference binary: {bin_dir / exe}", flush=True)

    def version(self) -> str:
        """Describe the checked-out revision for the bundle stamp.

        ..
        """
        try:
            result = subprocess.run(
                ["git", "-C", str(ROOT), "describe", "--tags", "--always",
                 "--dirty"],
                capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                return result.stdout.strip() or "dev"
        except Exception:
            pass
        return "dev"

    def verify(self, python: Path) -> None:
        """Import the critical backend modules from the bundle.

        ..
        """
        site = self.dest / "site-packages"
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(self.dest), str(site)])
        code = (
            "import fastapi, uvicorn, torch, transformers, soundfile, spacy, silero_vad; "
            "spacy.load('en_core_web_sm', enable=['tok2vec', 'tagger']); "
            "print('backend imports ok')"
        )
        subprocess.run([str(python), "-c", code], cwd=self.dest,
                       env=env, check=True)

    def build(self) -> Path:
        """Run the full bundle build and return the bundle or interpreter.

        ..
        """
        self._check_host()
        if self.clean and self.dest.exists():
            shutil.rmtree(self.dest)
        python = None
        if not (self.skip_python and self.skip_deps):
            python = self.interpreter()
        if python is not None and not self.skip_deps:
            self.install_deps(python)
        self.copy_code()
        self.bundle_inference()
        (self.dest / "VERSION").write_text(self.version() + "\n",
                                           encoding="utf-8")
        if python is not None and self.verify_enabled:
            self.verify(python)
        print(f"backend bundle: {self.dest}")
        if python is not None:
            print(f"python: {python}")
        return python or self.dest


def main(argv: list[str] | None = None) -> int:
    """Build the backend bundle from the command line.

    ..
    """
    parser = argparse.ArgumentParser(description="build backend-dist")
    parser.add_argument("--target", default=HOST_TARGET,
                        choices=tuple(sorted(TRIPLES)))
    parser.add_argument("--dest", default=str(DEFAULT_DEST))
    parser.add_argument("--python", default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--skip-python", action="store_true")
    parser.add_argument("--skip-deps", action="store_true")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args(argv)
    bundle = BackendBundle(
        args.target, Path(args.dest), python=args.python,
        force=args.force, skip_python=args.skip_python,
        skip_deps=args.skip_deps, verify=not args.no_verify,
        clean=args.clean)
    bundle.build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
