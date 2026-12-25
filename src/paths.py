"""
XDG locations for global config and local data. Plus file metadata:
contract pure path resolution with env overrides, dependencies stdlib
only, who calls it provider/mcp/delegate/store/server bootstrap.
"""

import os

__all__ = ["LumoPaths"]


class LumoPaths:
    """Global config dir and local data dir for lumo.

    ..
    """

    APP = "lumo"

    @staticmethod
    def config_dir() -> str:
        """Global config dir, XDG_CONFIG_HOME or ~/.config/lumo.

        ..
        """
        override = os.environ.get("LUMO_CONFIG_DIR", "").strip()
        if override:
            return os.path.expanduser(override)
        base = os.environ.get("XDG_CONFIG_HOME", "").strip()
        if base:
            return os.path.join(os.path.expanduser(base), LumoPaths.APP)
        return os.path.expanduser(os.path.join("~", ".config", LumoPaths.APP))

    @staticmethod
    def data_dir() -> str:
        """Local data dir, XDG_DATA_HOME or ~/.local/share/lumo.

        ..
        """
        override = os.environ.get("LUMO_DATA_DIR", "").strip()
        if override:
            return os.path.expanduser(override)
        base = os.environ.get("XDG_DATA_HOME", "").strip()
        if base:
            return os.path.join(os.path.expanduser(base), LumoPaths.APP)
        return os.path.expanduser(os.path.join("~", ".local", "share", LumoPaths.APP))

    @staticmethod
    def sessions_dir() -> str:
        """Local JSON session directory path.

        ..
        """
        return os.path.join(LumoPaths.data_dir(), "sessions")

    @staticmethod
    def memory_dir() -> str:
        """Local memory directory path.

        ..
        """
        return os.path.join(LumoPaths.data_dir(), "memory")

    @staticmethod
    def skills_dir() -> str:
        """Global skills directory path.

        ..
        """
        return os.path.join(LumoPaths.config_dir(), "skills")

    @staticmethod
    def mcp_path() -> str:
        """Global mcp.yaml path.

        ..
        """
        return os.path.join(LumoPaths.config_dir(), "mcp.yaml")

    @staticmethod
    def models_path() -> str:
        """Global models.yaml path.

        ..
        """
        return os.path.join(LumoPaths.config_dir(), "models.yaml")

    @staticmethod
    def settings_path() -> str:
        """Global lumo.json path.

        ..
        """
        return os.path.join(LumoPaths.config_dir(), "lumo.json")

    @staticmethod
    def log_path() -> str:
        """Local lumo.log path.

        ..
        """
        return os.path.join(LumoPaths.data_dir(), "lumo.log")

    @staticmethod
    def db_path() -> str:
        """Local lumo.db path.

        ..
        """
        return os.path.join(LumoPaths.data_dir(), "lumo.db")

    @staticmethod
    def tool_outputs_dir() -> str:
        """Local tool_outputs directory path.

        ..
        """
        return os.path.join(LumoPaths.data_dir(), "tool_outputs")
