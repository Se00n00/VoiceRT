# 05 — Models

Four legs, one config object, and the backends behind them.

## 5.1 The legs

| Leg | Module | What it does |
|---|---|---|
| VAD | `src/models/vad.py` | speech/silence, per chunk |
| STT | `src/models/stt.py` | audio → text |
| LLM | `src/models/llm.py` | text → text (+ tools) |
| TTS | `src/models/tts.py` | text → audio |

Each is a thin async facade over a concrete engine. The rule that makes them
cheap: a facade imports its backend **lazily inside `_backend()`**, so
`import src.models.llm` never loads weights.

Voice and STT implementations: `src/models/vad.py` (Silero, unchanged),
`stt.py`, `tts.py`, and `llm.py`, all backed by the pure-Rust engine in
`src/models/inference/` (`qwen`, `whisper`, `kokoro`, `bonsai`) through the
persistent `src/models/rust_engine.py` JSON-lines client.

## 5.2 `LlmConfig`

`src/models/llm.py:LlmConfig`. Defaults:

| Field | Default | Note |
|---|---|---|
| `model` | `Qwen/Qwen3-0.6B` | tokenizer + Qwen pack id |
| `backend` | `qwen` | or `bonsai`; cloud backends live in `provider.py` |
| `max_tokens` | 48 | voice reply cap |
| `max_seq` | 8192 | Qwen3 native window; Bonsai engine cap is 2048 |
| `thinking` | `False` | Qwen3 template switch |

`max_tokens: 48` is the single most consequential default in the file. A voice
reply is a sentence, not an essay, and the tail of a decode is where small
models start rambling.

`thinking` controls whether Qwen3 `<think>` traces are requested; callers split and strip them with
`LlmModel.split_thinking`.

## 5.3 Backends

Offline legs run in the pure-Rust `voicert-infer` crate
(`src/models/inference/`): `qwen` (Qwen3-0.6B), `whisper` (Whisper-base),
`kokoro` (Kokoro-82M), and `bonsai` (Ternary Bonsai 2 27B GGUF, PTQ1_0).
They share one persistent `serve` sidecar (JSON-lines RPC) and run on
CPU/RAM.

| Backend | Weights | Engine |
|---|---|---|
| `qwen` | `Qwen/Qwen3-0.6B` | Rust `qwen` module |
| `bonsai` | `prism-ml/Ternary-Bonsai-2-27B-gguf` PTQ1_0 | Rust `bonsai` module |

Cloud backends run through `src/models/provider.py:ChatModel`; they hold
no local weights. STT/TTS/VAD are unchanged in role, with Whisper and
Kokoro inference now in Rust.

## 5.4 Readiness

`LlmModel.assert_ready_leg` is the backend-aware gate used by evals and
benchmarks. For `qwen` and `bonsai` it constructs the Rust leg and checks the
shared `voicert-infer` sidecar answers `ping`; the legacy CUDA check remains
only for retired GPU weight legs, so a missing Rust binary fails fast with a
clear build hint instead of silently falling back.

## 5.5 Streaming

`LlmModel.stream` is an async generator yielding `LlmToken`; `LlmResult`
carries the assembled text, timings, output ids and tool calls.

`LocalChatModel._stream_raw` (`src/models/chat_model.py`) consumes it
and does two things worth noting:

1. **Groups consecutive think pieces into one `<think>…</think>` block**
   (`chat_model.py:314-328`) rather than emitting a fragment per token.
2. **Re-decodes the whole id list** when the stream exposed ids
   (`chat_model.py:299-308`), so the final text is authoritative rather than an
   accumulation of deltas.

Non-streaming `generate` is the fallback (`chat_model.py:332-342`).

## 5.6 Memory as a model concern

`src/models/runtime/` holds device, memory, profiler, capacity and
scheduler helpers. The offline compute itself lives only in the Rust
crate; Python facades send token ids and audio over the sidecar protocol.

## 5.7 Memory and VRAM

The Rust offline legs use CPU/RAM; `VOICE_GUARD` preflight checks RAM for
Qwen, Whisper, Kokoro and Bonsai and leaves GPU checks to any optional CUDA
work. Attention and KV caches stay inside the Rust engine; Bonsai's cache
is capped at `MAX_CTX=2048` and the agent budget follows that cap.

Cloud backends (`opencode`, `github_copilot`, `groq`, `gemini`,
`anthropic`, `openai`, `openrouter`, `deepseek`, `openai_compat`) use
stock LangChain chat models and hold no local weights. Local login discovery
(OpenCode/Copilot), in-app GitHub device-code OAuth (`src/models/oauth.py`
via `/keys/login/{provider}`), browser login-page links, and BYOK status are
exposed through `/keys` and `/model`; the bottom Settings panel renders
offline downloads and cloud choices in one click-to-select list.

## 5.8 See also

- [01-agent.md](01-agent.md) — how the planner uses the model
- [07-inference.md](07-inference.md) — retired runtime note
