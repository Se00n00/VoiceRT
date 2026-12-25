"""Domain routers for the voice-term bridge (mounted by ``src.server``)."""

from .chat import router as chat_router
from .files import router as files_router
from .hyde import router as hyde_router
from .keys import router as keys_router
from .models import router as models_router
from .pair import router as pair_router
from .profile import router as profile_router
from .sessions import router as sessions_router
from .system import router as system_router
from .talk import router as talk_router
from .turns import router as turns_router
from .update import router as update_router
from .voice import router as voice_router

__all__ = [
    "chat_router",
    "files_router",
    "hyde_router",
    "keys_router",
    "models_router",
    "pair_router",
    "profile_router",
    "sessions_router",
    "system_router",
    "talk_router",
    "turns_router",
    "update_router",
    "voice_router",
]
