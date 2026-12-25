"""
Single local setup owner: XDG dirs, config seeds and session stores.

contract idempotent ensure()/check() for every file the app needs,
dependencies stdlib + yaml + src.paths + src.app_config + src.agent.store,
who calls it server get_agent, provider seed and `python -m src.setup`.

"""

import argparse
import json
import os

import yaml

from src.agent.store import LumoStore
from src.app_config import DEFAULT_BACKEND, DEFAULT_MCP_YAML, DEFAULT_MODELS, DEFAULT_SETTINGS
from src.paths import LumoPaths

__all__ = ["LumoSetup", "main"]


class LumoSetup:
    """Create and verify the complete local config and data layout."""

    @staticmethod
    def ensure() -> dict:
        """Create every config file, directory and store. Idempotent.

        ..
        """
        created: list[str] = []
        cfg = LumoSetup._dir(LumoPaths.config_dir(), created)
        LumoSetup._dir(LumoPaths.skills_dir(), created)
        LumoSetup._file(LumoPaths.mcp_path(), DEFAULT_MCP_YAML, created)
        models = yaml.safe_dump(
            {"default_backend": DEFAULT_BACKEND, "models": dict(DEFAULT_MODELS)},
            sort_keys=True,
        ) + "\n"
        LumoSetup._file(LumoPaths.models_path(), models, created)
        settings = json.dumps(
            DEFAULT_SETTINGS, indent=2, sort_keys=True
        ) + "\n"
        LumoSetup._file(LumoPaths.settings_path(), settings, created)
        data = LumoSetup._dir(LumoPaths.data_dir(), created)
        LumoSetup._dir(LumoPaths.sessions_dir(), created)
        LumoSetup._dir(LumoPaths.memory_dir(), created)
        LumoSetup._dir(LumoPaths.tool_outputs_dir(), created)
        if not os.path.isfile(LumoPaths.db_path()):
            created.append(LumoPaths.db_path())
        LumoStore().ensure()
        return {"config_dir": cfg, "data_dir": data, "created": created}

    @staticmethod
    def check() -> list[str]:
        """Paths still missing from the local setup (empty when ready).

        ..
        """
        wanted = [
            LumoPaths.config_dir(),
            LumoPaths.skills_dir(),
            LumoPaths.mcp_path(),
            LumoPaths.models_path(),
            LumoPaths.settings_path(),
            LumoPaths.data_dir(),
            LumoPaths.sessions_dir(),
            LumoPaths.memory_dir(),
            LumoPaths.tool_outputs_dir(),
            LumoPaths.db_path(),
        ]
        return [path for path in wanted if not os.path.exists(path)]

    @staticmethod
    def _dir(path: str, created: list[str]) -> str:
        """Create one directory when absent and record it.

        ..
        """
        if not os.path.isdir(path):
            os.makedirs(path, exist_ok=True)
            created.append(path)
        return path

    @staticmethod
    def _file(path: str, text: str, created: list[str]) -> bool:
        """Write one seed file when absent and record it.

        ..
        """
        if os.path.isfile(path):
            return False
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        created.append(path)
        return True


def main(argv: list[str] | None = None) -> int:
    """Run setup from the command line, or only check readiness.

    ..
    """
    ap = argparse.ArgumentParser(description="create local lumo state")
    ap.add_argument("--check", action="store_true",
                    help="list missing paths and exit non-zero")
    args = ap.parse_args(argv)
    if args.check:
        missing = LumoSetup.check()
        if missing:
            print("missing:")
            for path in missing:
                print(f"  {path}")
            return 1
        print("setup ok")
        return 0
    result = LumoSetup.ensure()
    print(f"config: {result['config_dir']}")
    print(f"data:   {result['data_dir']}")
    if result["created"]:
        for path in result["created"]:
            print(f"created: {path}")
    else:
        print("already set up")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
