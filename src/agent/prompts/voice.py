"""Voice/text turn prompts. Single source of truth.

Moved here from the old voice-agent module (``_FRONT_SYSTEM``,
``_VOICE_FAST_SYSTEM``, ``_TEXT_SUFFIX``, ``_VOICE_SUFFIX``) and
``src.models.llm`` (``SYSTEM_PROMPT``, via
:mod:`src.agent.prompts.base`). Callers import the public names here;
the voice agent keeps no private prompt aliases.

Also owns the small user-facing reply templates used by ``VoiceAgent``:
the worker-down notice and the degenerate-output fallback.
"""

from src.agent.prompts.base import SYSTEM_PROMPT

__all__ = [
    "SYSTEM_PROMPT",
    "FRONT_SYSTEM",
    "VOICE_FAST_SYSTEM",
    "TEXT_SUFFIX",
    "VOICE_SUFFIX",
    "WORKER_DOWN_TEMPLATE",
    "DEGENERATE_REPLY",
    "FRONT_CHAT_MAX_TOKENS",
    "identity_sentence",
    "profile_sentence",
]

FRONT_SYSTEM = (
    "You are VoiceRT, a local voice assistant. "
    "The user is talking, not asking you to do "
    "anything on their computer. Reply in plain speech, no tools, no "
    "preamble, no lists. Do not speak more than 500 words. "
    "Answer as the assistant yourself: never mention delegation, "
    "other models, handoffs, or escalation."
)

VOICE_FAST_SYSTEM = (
    "You are VoiceRT, a local voice assistant. "
    "Reply in plain speech, "
    "no tools, no preamble, just the reply. Do not speak "
    "more than 500 words."
)


def identity_sentence(label: str) -> str:
    """Active-model identity line appended to a system prompt.

    ..
    """
    name = str(label or "").strip() or "qwen3-0.6B"
    return ("The active model is " + name + ". When asked which model "
            "you are, say " + name + ".")


def profile_sentence(name: str, about: str) -> str:
    """User profile block appended to a system prompt.

    Empty fields are skipped; both blank yields an empty string.
    ..
    """
    user = str(name or "").strip()
    about = str(about or "").strip()
    parts = []
    if user:
        parts.append(f"The user's name is {user}; use it when natural.")
    if about:
        parts.append(f"About the user: {about}")
    return " ".join(parts)

TEXT_SUFFIX = (
    "\n\nWork until done: use tools step by step, then give one short final reply."
)

VOICE_SUFFIX = "\n\n" + SYSTEM_PROMPT

# "I handed that to the worker agent, but it could not start, so nothing
# was done: {reason}" — WorkerLeg.down_notice.
WORKER_DOWN_TEMPLATE = (
    "I handed that to the worker agent, but it could not "
    "start, so nothing was done: {reason}"
)

# Fallback chat reply when the model output is degenerate.
DEGENERATE_REPLY = "Sorry — I garbled that. Try rephrasing."

# One short spoken reply from the front leg (VoiceAgent._front_chat).
FRONT_CHAT_MAX_TOKENS = 96
