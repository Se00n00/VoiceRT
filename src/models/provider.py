"""
Chat model factory behind one match switch for cloud backends.

contract, dependencies, who calls it: ChatModel.get(backend) returns a
LangChain BaseChatModel with key from arg/env/keychain/.env and model
from arg/global-file/.env/builtin; is_cloud_backend gates the switch
and chat_text flattens replies; defaults live in
~/.config/voicert/models.yaml seeded on first start and edited via
save_model, keys via save_key into .env; depends on langchain provider
packages, python-dotenv and src.agent.keystore + src.app_config; used
by VoiceAgent, eval instead of branching inline.
"""

import os
import uuid
from typing import Any

from dotenv import load_dotenv, set_key
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from src.agent.keystore import get_secret, has_secret
from src.app_config import AppConfig
from src.models import integrations
from src.setup import VoicertSetup

__all__ = ["ChatModel"]


class _OpenCodeChat(ChatOpenAI):
    """ChatOpenAI that drops participant names rejected by OpenCode Go.

    Named subagent agents stamp ``name`` on their messages; OpenCode Go
    answers 400 "Responses cannot preserve named conversation participants".
    """

    def _get_request_payload(self, input_: Any, *, stop: list[str] | None = None, **kwargs: Any) -> dict:
        """Build the chat payload with message-level ``name`` fields removed.

        ..
        """
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        for message in payload.get("messages", []):
            if isinstance(message, dict):
                message.pop("name", None)
        return payload


class ChatModel:
    """One factory for every cloud chat backend."""

    BACKENDS = (
        "opencode",
        "github_copilot",
        "groq",
        "gemini",
        "anthropic",
        "openai",
        "openrouter",
        "deepseek",
        "openai_compat",
    )

    DEFAULTS = {
        "opencode": "subq-savant-1.5",
        "github_copilot": "gpt-4o-mini",
        "groq": "openai/gpt-oss-120b",
        "gemini": "gemini-3.5-flash",
        "anthropic": "claude-sonnet-4-5",
        "openai": "gpt-4o-mini",
        "openrouter": "deepseek/deepseek-chat",
        "deepseek": "deepseek-chat",
    }

    KEY_ENVS = {
        "opencode": ("OPENCODE_API_KEY",),
        "github_copilot": ("GITHUB_COPILOT_TOKEN",),
        "groq": ("GROQ_API_KEY",),
        "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "anthropic": ("ANTHROPIC_API_KEY",),
        "openai": ("OPENAI_API_KEY",),
        "openrouter": ("OPENROUTER_API_KEY",),
        "deepseek": ("DEEPSEEK_API_KEY",),
        "openai_compat": ("OPENAI_COMPAT_API_KEY",),
    }

    OPENCODE_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
    OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
    DEEPSEEK_BASE_URL = "https://api.deepseek.com"
    COPILOT_BASE_URL = "https://api.githubcopilot.com"

    GLOBAL_DIR = "~/.config/voicert"
    GLOBAL_FILE = "models.yaml"

    MODEL_ENVS = {
        "opencode": ("OPENCODE_MODEL",),
        "github_copilot": ("GITHUB_COPILOT_MODEL", "COPILOT_MODEL"),
        "groq": ("GROQ_MODEL",),
        "gemini": ("GEMINI_MODEL",),
        "anthropic": ("ANTHROPIC_MODEL",),
        "openai": ("OPENAI_MODEL",),
        "openrouter": ("OPENROUTER_MODEL",),
        "deepseek": ("DEEPSEEK_MODEL",),
        "openai_compat": ("OPENAI_COMPAT_MODEL",),
    }

    _LOADED = False
    _OPENCODE_SESSION = ""

    @staticmethod
    def _dotenv_path() -> str:
        """Repo-root .env path for key load/save.

        Two dirs up from this file is the root.
        ..
        """
        here = os.path.abspath(__file__)
        return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(here))), ".env")

    @classmethod
    def _load_env(cls) -> None:
        """Load repo-root .env into os.environ once.

        Missing file is fine; process env keeps winning.
        ..
        """
        if cls._LOADED:
            return
        cls._LOADED = True
        path = cls._dotenv_path()
        if os.path.isfile(path):
            load_dotenv(dotenv_path=path)

    @staticmethod
    def _global_path() -> str:
        """Global models file path, seeded on first open.

        XDG config dir; VOICERT_CONFIG_DIR overrides for tests.
        ..
        """
        from src.paths import VoicertPaths

        return VoicertPaths.models_path()

    @classmethod
    def _seed_global(cls, path: str) -> dict:
        """Write builtin defaults to a missing global file.

        Returns the seeded mapping for immediate use.
        ..
        """
        VoicertSetup.ensure()
        return AppConfig.load_models()

    @classmethod
    def _global_models(cls) -> dict:
        """Global model map, seeded on first open, else defaults.

        A corrupt file falls back to builtins without crashing.
        ..
        """
        return AppConfig.load_models()

    @classmethod
    def default_model(cls, backend: str) -> str:
        """Default model id for one backend id.

        Global file wins, then .env model var, then builtin.
        ..
        """
        cls._load_env()
        name = str(backend or "").lower().strip()
        hit = str(cls._global_models().get(name, "") or "").strip()
        if hit:
            return hit
        for env in cls.MODEL_ENVS.get(name, ()):
            val = os.environ.get(env, "").strip()
            if val:
                return val
        if name == "openai_compat":
            return ""
        return cls.DEFAULTS.get(name, "")

    @classmethod
    def save_model(cls, backend: str, model: str) -> str:
        """Save one backend default model into the global file.

        Returns the global file path written for confirmation.
        ..
        """
        return AppConfig.save_model(backend, model)

    @classmethod
    def save_key(cls, backend: str, api_key: str) -> str:
        """Save one backend key into .env and process env.

        Returns the .env path written for confirmation.
        ..
        """
        name = str(backend or "").lower().strip()
        if name not in cls.KEY_ENVS:
            raise ValueError(f"unknown chat backend {backend!r}")
        value = str(api_key or "").strip()
        if not value:
            raise ValueError("refusing to save an empty API key")
        env = cls.KEY_ENVS[name][0]
        path = cls._dotenv_path()
        set_key(path, env, value)
        os.environ[env] = value
        return path

    @staticmethod
    def _resolve_key(backend: str, api_key: str = "") -> str:
        """Resolve the API key for one backend id.

        Explicit arg wins, else env -> keychain -> .env.
        ..
        """
        if str(api_key or "").strip():
            return str(api_key).strip()
        name = str(backend or "").lower().strip()
        envs = ChatModel.KEY_ENVS.get(name, ())
        if not envs:
            return ""
        ChatModel._load_env()
        hit = get_secret(name, *envs)
        if hit:
            return hit
        return integrations.resolve_key(name)

    @staticmethod
    def _need_key(backend: str, api_key: str, label: str) -> str:
        """Resolved key or abort telling where to put it.

        Empty key exits with env/login hints from discovery.
        ..
        """
        hit = ChatModel._resolve_key(backend, api_key)
        if hit:
            return hit
        name = str(backend or "").lower()
        envs = ChatModel.KEY_ENVS.get(name, ("API_KEY",))
        hint = integrations.login_hint(name)
        extra = f" {hint}" if hint else ""
        raise SystemExit(
            f"ABORT: no {label} API key. Set {envs[0]} in the environment "
            f"or save it in Settings.{extra}"
        )

    @classmethod
    def discover_status(cls) -> dict:
        """Per-backend credential availability and source (no secret values).

        ..
        """
        out: dict = {}
        for name in cls.BACKENDS:
            found = integrations.discover(name)
            env_hit = any(os.environ.get(env, "").strip()
                          for env in cls.KEY_ENVS.get(name, ()))
            stored = has_secret(name)
            source = str(found.get("source") or "")
            if env_hit:
                source = "environment"
            elif stored and not source:
                source = "keychain"
            available = bool(env_hit or stored or found.get("available"))
            if name == "openai_compat":
                available = bool(
                    env_hit or stored
                    or os.environ.get("OPENAI_COMPAT_BASE_URL", "").strip()
                )
            out[name] = {
                "available": available,
                "source": source,
                "login_hint": str(found.get("login_hint") or ""),
                "oauth": bool(found.get("oauth")),
                "login_url": str(found.get("login_url") or ""),
            }
        return out

    @classmethod
    def _opencode_session(cls) -> str:
        """Stable per-process session id required by OpenCode Go routing.

        OPENCODE_SESSION_ID overrides when set; otherwise one UUID per process.
        ..
        """
        override = os.environ.get("OPENCODE_SESSION_ID", "").strip()
        if override:
            return override
        if not cls._OPENCODE_SESSION:
            cls._OPENCODE_SESSION = str(uuid.uuid4())
        return cls._OPENCODE_SESSION

    @staticmethod
    def _openai_compat(model: str, key: str, base_url: str | None, headers: dict | None = None,
                       strip_names: bool = False) -> object:
        """Build ChatOpenAI for one OpenAI-compatible endpoint.

        Never touches the network, only binds model/key/url; ``strip_names``
        swaps in the OpenCode payload sanitiser for named subagents.
        ..
        """
        kwargs: dict = {"model": str(model), "api_key": key, "temperature": 0.0}
        if base_url:
            kwargs["base_url"] = str(base_url)
        if headers:
            kwargs["default_headers"] = dict(headers)
        return (_OpenCodeChat if strip_names else ChatOpenAI)(**kwargs)

    @classmethod
    def get(cls, backend: str, model: str = "", api_key: str = "", base_url: str = "") -> object:
        """Build the stock chat model for one backend id.

        Backend selects the branch via match; model/key/url fall
        ..
        """
        cls._load_env()
        name = str(backend or "").lower().strip()
        want = str(model or "").strip()
        url = str(base_url or "").strip()
        match name:
            case "opencode":
                key = cls._need_key("opencode", api_key, "OpenCode")
                base = url or os.environ.get("OPENCODE_BASE_URL", "").strip() or cls.OPENCODE_BASE_URL
                headers = {"x-opencode-session": cls._opencode_session()}
                return cls._openai_compat(want or cls.default_model("opencode"), key, base, headers, strip_names=True)
            case "github_copilot":
                raw = cls._need_key("github_copilot", api_key, "GitHub Copilot")
                try:
                    tok = integrations.copilot_api_token(raw)
                except Exception as exc:
                    raise SystemExit(f"ABORT: GitHub Copilot login failed: {exc}")
                headers = {
                    "Editor-Version": "vscode/1.99.3",
                    "Editor-Plugin-Version": "copilot-chat/0.26.7",
                    "Copilot-Integration-Id": "vscode-chat",
                    "Openai-Intent": "conversation-panel",
                    "User-Agent": "GitHubCopilotChat/0.26.7",
                }
                base = url or os.environ.get(
                    "GITHUB_COPILOT_BASE_URL", "").strip() or tok["base_url"] or cls.COPILOT_BASE_URL
                return cls._openai_compat(
                    want or cls.default_model("github_copilot"),
                    tok["token"], base, headers)
            case "groq":
                key = cls._need_key("groq", api_key, "Groq")
                return ChatGroq(
                    model=want or cls.default_model("groq"),
                    api_key=key,
                    temperature=0.0,
                    reasoning_effort="low",
                )
            
            case "gemini":
                key = cls._need_key("gemini", api_key, "Gemini")
                return ChatGoogleGenerativeAI(
                    model=want or cls.default_model("gemini"),
                    api_key=key,
                    temperature=0.0,
                )
            
            case "anthropic":
                key = cls._need_key("anthropic", api_key, "Anthropic")
                return ChatAnthropic(
                    model=want or cls.default_model("anthropic"),
                    api_key=key,
                    temperature=0.0,
                )
            
            case "openai":
                key = cls._need_key("openai", api_key, "OpenAI")
                return cls._openai_compat(want or cls.default_model("openai"), key, None)
            
            case "openrouter":
                key = cls._need_key("openrouter", api_key, "OpenRouter")
                base = url or os.environ.get("OPENROUTER_BASE_URL", "").strip() or cls.OPENROUTER_BASE_URL
                headers: dict = {}
                site = os.environ.get("OPENROUTER_SITE_URL", "").strip()
                if site:
                    headers["HTTP-Referer"] = site
                title = os.environ.get("OPENROUTER_APP_NAME", "").strip()
                if title:
                    headers["X-Title"] = title
                return cls._openai_compat(want or cls.default_model("openrouter"), key, base, headers or None)
            
            case "deepseek":
                key = cls._need_key("deepseek", api_key, "DeepSeek")
                base = url or os.environ.get("DEEPSEEK_BASE_URL", "").strip() or cls.DEEPSEEK_BASE_URL
                return cls._openai_compat(want or cls.default_model("deepseek"), key, base)
            
            case "openai_compat":
                base = url or os.environ.get("OPENAI_COMPAT_BASE_URL", "").strip()
                if not base:
                    raise SystemExit(
                        "ABORT: no OpenAI-compatible endpoint. Set "
                        "OPENAI_COMPAT_BASE_URL (or pass base_url) plus "
                        "OPENAI_COMPAT_MODEL / OPENAI_COMPAT_API_KEY."
                    )
                resolved = want or cls.default_model("openai_compat")
                if not resolved:
                    raise SystemExit(
                        "ABORT: no model for the OpenAI-compatible endpoint. Set "
                        "OPENAI_COMPAT_MODEL or pass the model id explicitly."
                    )
                key = cls._resolve_key("openai_compat", api_key) or "not-needed"
                return cls._openai_compat(resolved, key, base)
            
            case _:
                raise ValueError(f"unknown chat backend {backend!r}")

    @staticmethod
    def is_cloud_backend(backend: str) -> bool:
        """Whether the backend id selects a stock cloud model.

        Local legs (qwen, bonsai, ...) read False everywhere.
        ..
        """
        return str(backend or "").lower().strip() in ChatModel.BACKENDS

    @staticmethod
    def chat_text(content) -> str:
        """LangChain content (str or list blocks) -> plain text.

        List blocks contribute their text parts in order.
        ..
        """
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for b in content:
                if isinstance(b, dict):
                    t = b.get("text", "")
                    if isinstance(t, str) and t:
                        parts.append(t)
                elif isinstance(b, str):
                    parts.append(b)
            return "".join(parts)
        return str(content or "")
