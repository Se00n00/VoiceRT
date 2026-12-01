"""Build the bundled backend and Tauri installer for one host.

Contract: writes ``src/tauri/src-tauri/backend-dist`` and installer files under
``src/tauri/src-tauri/target/release/bundle``. Dependencies: fetch_python,
uv, npm, cargo/tauri. Called by release operators and CI.
"""

import argparse
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from build_backend import DEFAULT_DEST, BackendBundle

ROOT = Path(__file__).resolve().parent.parent
TAURI = ROOT / "src" / "tauri"
HOST_TARGET = "windows" if os.name == "nt" else "linux"
DEFAULT_BUNDLES = {"linux": "deb", "windows": "nsis"}
BUNDLE_DIRS = {
    "appimage": "appimage",
    "deb": "deb",
    "msi": "msi",
    "nsis": "nsis",
    "rpm": "rpm",
}
BUNDLE_SUFFIXES = {
    "appimage": ".AppImage",
    "deb": ".deb",
    "msi": ".msi",
    "nsis": ".exe",
    "rpm": ".rpm",
}


class ReleaseBuilder:
    """One backend plus Tauri release build for a single host."""

    def __init__(self, target: str, bundles: str, dest: Path,
                 skip_backend: bool = False, skip_npm_install: bool = False,
                 skip_installer: bool = False, clean: bool = False,
                 verify: bool = True) -> None:
        self.target = str(target or HOST_TARGET).strip().lower()
        self.bundles = self._parse_bundles(bundles)
        self.npm = shutil.which("npm") or "npm"
        self.dest = Path(dest).resolve()
        self.skip_backend = bool(skip_backend)
        self.skip_npm_install = bool(skip_npm_install)
        self.skip_installer = bool(skip_installer)
        self.clean = bool(clean)
        self.verify = bool(verify)

    def _parse_bundles(self, raw: str) -> str:
        """Normalise the requested Tauri bundle list.

        ..
        """
        names = [part.strip().lower() for part in str(raw).split(",")
                 if part.strip()]
        if not names:
            raise SystemExit("no Tauri bundles requested")
        unknown = sorted(set(names) - set(BUNDLE_DIRS))
        if unknown:
            raise SystemExit(f"unknown bundles: {', '.join(unknown)}")
        return ",".join(names)

    def _run(self, command: Sequence[str], cwd: Path) -> None:
        """Run one release command from the requested directory.

        ..
        """
        print("+", " ".join(command), flush=True)
        subprocess.run(list(command), cwd=cwd, check=True)

    def build_backend(self) -> None:
        """Build the relocatable Python backend bundle.

        ..
        """
        bundle = BackendBundle(
            self.target, self.dest, clean=self.clean, verify=self.verify)
        bundle.build()

    def install_frontend(self) -> None:
        """Install the Tauri frontend dependencies from the lockfile.

        ..
        """
        self._run((self.npm, "ci"), TAURI)

    def build_installer(self) -> None:
        """Build the requested Tauri installer bundles.

        ..
        """
        self._run(
            (self.npm, "run", "tauri:build", "--", "--bundles", self.bundles),
            TAURI)

    def artifacts(self) -> list[Path]:
        """Return the installer files for the requested bundles.

        ..
        """
        bundle_root = (
            ROOT / "src" / "tauri" / "src-tauri" / "target" / "release"
            / "bundle"
        )
        found: list[Path] = []
        for name in self.bundles.split(","):
            folder = bundle_root / BUNDLE_DIRS[name]
            suffix = BUNDLE_SUFFIXES[name]
            found.extend(sorted(folder.glob(f"*{suffix}")))
        return found

    def build(self) -> list[Path]:
        """Run the backend, frontend, and installer build steps.

        ..
        """
        if not self.skip_backend:
            self.build_backend()
        if not self.skip_npm_install:
            self.install_frontend()
        if not self.skip_installer:
            self.build_installer()
        found = self.artifacts()
        if self.verify and not self.skip_installer:
            if not found:
                raise SystemExit("installer artifact not found")
            for path in found:
                print(f"installer: {path} ({path.stat().st_size} bytes)")
        return found


def main(argv: list[str] | None = None) -> int:
    """Build one host release from the command line.

    ..
    """
    parser = argparse.ArgumentParser(description="build bundled release")
    parser.add_argument("--target", default=HOST_TARGET,
                        choices=("linux", "windows"))
    parser.add_argument("--bundles", default="")
    parser.add_argument("--dest", default=str(DEFAULT_DEST))
    parser.add_argument("--skip-backend", action="store_true")
    parser.add_argument("--skip-npm-install", action="store_true")
    parser.add_argument("--skip-installer", action="store_true")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args(argv)
    bundles = args.bundles or DEFAULT_BUNDLES[args.target]
    builder = ReleaseBuilder(
        args.target, bundles, Path(args.dest),
        skip_backend=args.skip_backend,
        skip_npm_install=args.skip_npm_install,
        skip_installer=args.skip_installer,
        clean=args.clean, verify=not args.no_verify)
    builder.build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
