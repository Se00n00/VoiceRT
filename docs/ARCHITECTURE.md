# ARCHITECTURE — VoiceRT voice-pipeline (single file)

System design, component contracts, and dependency rules. DOCUMENTS
the current code — nothing here is a proposal unless labeled
**PROPOSAL**. No application code was modified to write this.

## 1. System purpose and scope

VoiceRT is a local-first voice agent: microphone audio in, spoken
audio out, with a tool-using agent in the middle. One 4GB laptop GPU
runs the whole stack (measured: 551ms fast-path turn end-to-end).
Cloud chat models are supported as backends, but the default path is
fully local: no audio or text leaves the machine.

In scope: entry points, server, agent harness, voice pipeline, model
legs, engine helpers, eval/benchmark harnesses, desktop client.
Out of scope: weight training, dataset curation, the Tauri Rust
shell internals.

## 2. Component diagram

```mermaid
flowchart TB
    subgraph UI["Desktop client"]
        TAURI[src/frontend: SolidJS app]
    end
    subgraph SRV["Backend :8004"]
        API[src/server: FastAPI + WS]
    end
    subgraph AGT["Agent"]
        VA[src/agent/voice_agent/agent.py: VoiceAgent]
        HRN[src/agent/long_running/agent.py: LongRunningAgent]
        CAS[src/agent/voice_agent/cascade.py: voice pipeline]
    end
    subgraph LEGS["Model legs"]
        VAD[vad.py: Silero]
        STT[stt.py → RustWhisperLeg]
        LLM[llm.py → RustQwenLeg / RustBonsaiLeg]
        TTS[tts.py → RustKokoroLeg]
        RUST[rust_engine.py → voicert-infer serve]
        PROV[provider.py: 9 cloud backends]
        LC[chat_model.py: LangChain face]
    end
    subgraph ENG["Engine + eval"]
        ENGP[engine/: audio/streaming/session]
        EVAL[eval/ + benchmarks/]
    end
    TAURI -->|HTTP/WS 127.0.0.1:8004| API
    API --> VA
    VA --> HRN
    VA --> CAS
    HRN --> LC
    LC --> LLM
    HRN --> PROV
    CAS --> VAD & STT & LLM & TTS
    STT & LLM & TTS --> RUST
    HRN -.-> ENGP
    EVAL -.-> HRN
    EVAL -.-> LEGS
```

## 3. Data flow

```mermaid
flowchart LR
    MIC([mic/wav]) --> VADQ[VAD spans]
    VADQ --> STTQ[STT text]
    STTQ --> TURN{turn}
    TURN --> AGENT[deep agent + tools]
    AGENT --> REP[reply text]
    REP --> TTSQ[TTS wav]
    TTSQ --> SPK([speakers])
    TXT([text turn]) --> TURN
```

- Voice: `CascadePipeline` (`src/agent/voice_agent/cascade.py`) runs VAD → STT →
  harness text turn → TTS; per-leg node timings ride `AgentEvent`s.
- Text: `LongRunningAgent.__call__(text, sid) -> str`
  (`src/agent/long_running/agent.py`) delegates to `TurnRunner` → scheduler →
  worker ensure → `TurnBox` → `builder` → graph stream. Session load/write-back
  lives in `SessionMiddleware`; memory and turn context are middleware too.
- Cloud backends skip `LlmModel`: the harness holds a stock
  LangChain chat model from `provider.ChatModel.get` instead.
- Sessions persist as `~/.local/share/voicert/sessions/*.json`;
  RAM windows are the live source of truth.

## 4. External dependencies, model runtimes, hardware

| Area | Verified fact |
|---|---|
| Runtime | Python 3.13.12, pydantic 2.13.5, Rust 1.99 (`voicert-infer` pure-Rust offline engine); torch CPU stays only for Silero VAD/audio |
| Agent framework | deepagents 0.7.16 over langgraph 1.2.11, langchain-core 1.6.10 |
| Server | FastAPI 0.141.1 + uvicorn, one backend on `:8004` (`src/server/__main__.py`, 10 routers) |
| Desktop | Tauri + SolidJS 1.9.12, HTTP/WS to `127.0.0.1:8004`, no Tauri commands (pure fetch client) |
| Local legs | Silero VAD (CPU ONNX); pure-Rust `voicert-infer` sidecar: Whisper-base STT, Kokoro-82M TTS, Qwen3-0.6B LLM, Bonsai 2 27B PTQ1_0 GGUF |
| Cloud legs | opencode/github_copilot/groq/gemini/anthropic/openai/openrouter/deepseek/openai_compat via LangChain provider packages, local login auto-discovery, in-app GitHub Copilot OAuth device login, browser key-page links, and BYOK (`OPENAI_COMPAT_*` env) |
| Secrets | explicit arg → env → OS keychain (`src/agent/keystore.py`) → repo `.env`; `/keys` bridge routes |
| Hardware bound | 4GB target; offline legs run on CPU/RAM via the Rust engine, with preflight RAM checks (`src/models/runtime/guard.py`); cloud profiles need no local weights |
| Repro | `PYTHONPATH=.` required; build the Rust engine with `cd src/models/inference && cargo build --release --offline` |

## 5. Component contracts

| Component | Responsibility | Inputs → Outputs | Errors |
|---|---|---|---|
| `src/server` (`__main__`, `__init__`, `state`, `routes/*`) | process-wide agent, HTTP+WS API, model switching | HTTP/WS → JSON/events; `switch_model(name)` | error dicts, never raises (`switch_model`); refusal latches |
| `VoiceAgent` (`src/agent/voice_agent/agent.py`) | text + voice entries over harness + cascade | audio/text → reply/events | worker-down text, never raises turns |
| `LongRunningAgent` (`src/agent/long_running/agent.py`) | model legs, stores, public entries; turn work in `TurnRunner` + services | text → reply str / events | `ValueError` empty; down-notice; `TurnBoxError` inside box only |
| `CascadePipeline` (`src/agent/voice_agent/cascade.py`) | VAD/STT/LLM/TTS voice turns | wav → wav + node timings | leg failures as events |
| `LlmModel` (`src/models/llm.py`) | local LLM facade, template extraction | msgs → `LlmResult(text, tool_calls, ttft, tps)` | `SystemExit` on cloud backend / sick driver |
| `voicert-infer` + `rust_engine.py` (`src/models/inference/`) | pure-Rust offline legs (Whisper, Kokoro, Qwen3, Bonsai GGUF) over one JSON-lines sidecar | ids/audio/text → text/audio | `RuntimeError` with stderr tail |
| `ChatModel` (`src/models/provider.py`) | 9 cloud backends, discovery + key/model save | ids → LC chat model | `SystemExit` missing key; `ValueError` unknown backend |
| `LocalChatModel` (`src/models/chat_model.py`) | LC face, verbatim tool calls | LC msgs → `AIMessage` | never raises on model content |
| `engine/` | audio resample, streaming, engine sessions | wav/tokens → wav/tokens | thin helpers, caller-handled |
| `eval/` + `benchmarks/` | GAIA/BFCL + perf harnesses | configs → results JSON | smoke flags only truncate; full runs default |
| Tauri app (`src/frontend/src`) | UI, keys via `/keys`, `/model` switching | user → HTTP/WS | bridge-down notes, never crashes turns |

State ownership: sessions own transcripts (`JsonSessionMemory`);
the Rust engine owns offline weights and KV caches (CPU/RAM); VAD owns its
ONNX session; `TurnBox` owns cwd/containers per turn; `_current_model`
(server) owns the active-profile label; `TurnScheduler` owns per-session
serialization; `SessionMiddleware` owns transcript load/write-back.
Concurrency: one turn per session at a time (`asyncio.Lock` + contender
queue); the Rust sidecar serves one request at a time over JSON-lines RPC.

## 6. Verified facts vs assumptions and unknowns

Verified (read the file): entry command and `:8004` single backend;
10 routers; Tauri pure-fetch client; all leg classes and backends;
pure-Rust `voicert-infer` wiring for qwen/whisper/kokoro/bonsai; RAM
preflight table; keychain→`.env` chain; cloud discovery + BYOK status
(`/keys`, `/model`); front-model removal (no `front_llm`/`delegate_cfg`
in code). Live smoke checks on this box: Qwen and Whisper parity, Kokoro
synth + voice switch, Bonsai greedy `"4"` for `2+2`.

Assumptions (believed, not re-measured here): legacy 551ms E2E and
per-leg RTFs in `docs/benchmarks.md` are historical; current Rust CPU
latencies observed locally (Kokoro ~1–2 s/clause, Whisper ~3.5 s for a
few-second clip, Qwen ~2.6 s load + fast decode, Bonsai ~95 s for a short
turn) are representative.

Unknowns: full `eval/` cost on CPU/RAM; behavior with two concurrent
voice sessions; Bonsai context beyond the engine's `MAX_CTX=2048` cap.

## 7. Resolved architectural problems

1. **Orphaned modules removed** (2026-12-16): `src/agent/delegate.py`,
   `src/agent/prompts/delegate.py`, `src/agent/long_running/simtask.py`
   plus its prompts, `engine/inference_engine.py`, and the unwired
   `verifier/` duplicate of `src/agent/mcp` — no importers existed.
2. **Two provider homes resolved**: `src/agent/cloud_models.py` is gone;
   `src/models/provider.py` is the only provider home.

## 8. Dependency rules

```mermaid
flowchart LR
    UI[src/frontend] -->|HTTP/WS only| SRV[src/server]
    SRV --> AGT[src/agent/voice_agent/agent + long_running + cascade]
    AGT --> LEGS[src/models]
    AGT --> MISC[src/agent + prompts + sandbox + engine]
    LEGS -.->|never| AGT
    MISC -.->|never into turns| AGT
    EVAL[eval + benchmarks] --> AGT
    EVAL --> LEGS
```

1. UI → server over HTTP/WS only. No imports, no shared code.
2. Server → agent harness + legs for switching only; turns go
   through `VoiceAgent` entries, never leg internals.
3. Harness imports (top of file only): legs, tool assembly,
   middleware, stores, prompts, sandbox, `deepagents`/`langchain`.
4. Legs never import the harness, the server, or each other
   (except documented leg→engine helpers, e.g. facades →
   `src/models/rust_engine.py` — offline compute lives only in
   `src/models/inference/`).
5. `src/agent/*` never imports `src/server/*`.
6. Prompts are data: code may import prompts, prompts import nothing.
7. Eval/benchmarks may import anything but nothing imports them.
8. Secrets flow one way: callers → `keystore`/`.env`; keys never
   appear in logs, events, or results JSON.

Dependency inversion: legs and stores sit behind facades the
harness constructs (`LlmModel`, `JsonSessionMemory`,
`create_deep_agent`); callers depend on the facade, never the
engine file. Injection: model/backend/paths arrive via frozen
pydantic configs (`LlmConfig`, `LongRunningConfig`), never globals.

### Enforcement (PROPOSAL — not yet implemented)

Existing tooling suffices, no new dependencies: a `bash`+`rg`
boundary script (stdlib only) run beside the evals. Required checks,
each failing the run on violation:

- `rg 'from src\.server import' src/models/` → must be empty (rule 4).
- `rg 'from src\.agent\.(voice_agent|long_running|sandbox) import' src/models/`
  → empty; models import only data/prompt helpers from `src.agent`.
- `rg '^ +(from|import) ' src/agent/long_running/agent.py src/agent/voice_agent/agent.py` →
  empty (all imports top-level, `AGENTS.md: Imports`).
- `rg 'import src\.agent\.chat_model|src/agent/chat_model' src/`
  → empty (moved to `src/models/chat_model.py`).
- `python -m py_compile` over `src/` (import-time cycles fail loud).
- `tsc --noEmit` in `src/frontend` (UI contract gate).

Unit/integration requirements: every new leg ships a no-weights
pure-function test (extraction, budgets, guards) plus a results-JSON
smoke (`benchmarks/results/<name>_<tag>_<ts>.json`) before its numbers
enter `docs/benchmarks.md`.

## Files inspected

`src/server/__main__.py`, `src/server/__init__.py`,
`src/server/state.py`, `src/agent/long_running/agent.py`, `src/agent/voice_agent/agent.py`,
`src/agent/voice_agent/cascade.py`, `src/models/llm.py`, `src/models/rust_engine.py`,
`src/models/inference/src/{server,qwen,whisper,kokoro,bonsai}.rs`,
`src/models/provider.py`, `src/models/chat_model.py`,
`src/models/vad.py`, `src/models/stt.py`, `src/models/tts.py`,
`src/models/runtime/guard.py`, `src/agent/keystore.py`,
`src/frontend/package.json`, `src/frontend/src/api/client.ts`,
`docs/architecture/README.md`, `docs/architecture/01-agent.md`,
`README.md`, `AGENTS.md`.
