<img src="docs/misc/VoiceRT.png">

---

<img src="docs/app.png" alt="VoiceRT desktop app">

<p align="center">
  <a href="https://x.com/Se00n001">
    <img src="https://img.shields.io/badge/X%2FTwitter-000000?style=flat&logo=x&logoColor=white" alt="Twitter">
  </a>
  <a href="docs/README.md">
    <img src="https://img.shields.io/badge/Documentations-FF6F00?style=flat&logo=readthedocs&logoColor=white" alt="Docs">
  </a>
  <a href="https://github.com/Se00n00/VoiceRT/releases">
    <img src="https://img.shields.io/badge/Release-8E24AA?style=flat&logo=github&logoColor=white" alt="Release">
  </a>
  <a href="docs/guide.md">
    <img src="https://img.shields.io/badge/Usage%20Guide-00897B?style=flat&logo=bookstack&logoColor=white" alt="Usage">
  </a>
</p>

___

VoiceRT is a real-time voice agent for one small GPU — mic in, VAD → STT → LLM → TTS out in ≈0.5–1.0 s, local or cloud.
One planner runs the agentic loop, handing steps to tag-narrowed specialists on the same model.
Sessions persist, memory compounds, and the local path fits a 4GB card.
A Tauri desktop client, FastAPI backend, and XDG-managed local state keep the loop on your machine.


## DOCS INDEX

#### Whole

| # | Part | |
|---|---|---|
| 00 | [Architecture](docs/architecture/README.md) | diagrams, legs, engine, kernels |
| 01 | [ARCHITECTURE](docs/ARCHITECTURE.md) | system design, contracts, dependency rules |
| 02 | [Changelog](docs/CHANGELOG.md) | current release, version bump order |

#### Agent harness

| # | Part | |
|---|---|---|
| 03 | [Agent](docs/architecture/01-agent.md) | warm order, turn loop, budgets |
| 04 | [Tools](docs/architecture/02-tools.md) | every tool, params, parser, router, policy |
| 05 | [Memory](docs/architecture/03-memory.md) | L1 window, L2 episodes, L3 facts |
| 06 | [Sessions](docs/architecture/04-sessions.md) | identity, persistence, resume |

#### Software

| # | Part | |
|---|---|---|
| 07 | [Models](docs/architecture/05-models.md) | four legs, backends, streaming, VRAM |
| 08 | [Processes](docs/architecture/06-processes.md) | backend endpoints, startup-warm trap |
| 09 | [Inference](docs/architecture/07-inference.md) | retired custom runtime |
| 10 | [Packaging](docs/packaging.md) | bundled backend, installers, release CI |

## ARCHITECTURE

```
─── 01 ~  / HIGH LEVEL ARCHITECTURE ─────────────────────────────────────────────────────────────────

        ┌──────────────┐   ┌─────────────────────┐   ┌───────────────┐   ┌──────────────┐
  wav |>  |    VAD     | |> |       STT)         | |> |   TINY LLM   | |> |     TTS     | |> wav
        └──────────────┘   └─────────────────────┘   └───────────────┘   └──────────────┘
                                                       -| ROUTER |-
                                              ┌───────────────────────────┐
                                               |  BONSAI AGENT HARNESS   |
                                              └───────────────────────────┘




─── 02 ~ 1 HARNESS / CONTEXT BUDGET ──────────────────────────────────────────────────────────────────

  BUDGET 16K - pack_prompt cuts obs → hist, never system/facts
  ┌────────────┬───────────┬──────────────────────┬───────────────┬────────────┐
  │ system +   │ tool      │ history              │ observations  │ reserve    │
  │ preamble   │ specs     │ elastic - newest-    │ 1500 → 500    │ 256 / 512  │
  │ ~2.5K      │ ~1K       │ first fill           │ → drop        │ floor      │
  │ FIXED      │ FIXED     │ ELASTIC              │ ELASTIC       │ FIXED      │
  └────────────┴───────────┴──────────────────────┴───────────────┴────────────┘
  count: /tokenize exact, else chars/3.5 - per-backend rows in budget.py:BUDGETS

─── 02 ~ 2 HARNESS / TOOLS ───────────────────────────────────────────────────────────────────────────

  28 MCP tools (src/agent/mcp/specs.py) + write_todos + done
  shell/files: bash python_exec read write edit list glob grep move delete
  web: webfetch websearch open_url browser_click browser_type browser_scroll download_file
  gui: screenshot click type_text press_key scroll get_active_window list_windows open_app
  meta: task question skill
  planner: Main group (12) + deepagents write_todos/task/filesystem built-ins

  model text ──▶ 5 parsers, tried in order ──▶ action ──▶ 2 gates ──▶ run
                gemma → functiongemma         ┌──────────────┐
                → toolcall-dict → terminal    │ DENY  fork   │
                → xml                         │ bomb rm -rf /│
                                              ├──────────────┤
                 edit = ANCHORED replace      │ CONFIRM sudo │
                 fails if anchor missing      │ rm docker ssh│
                                              └──────────────┘
  router: bge-small-en-v1.5 embeds the request, top-k=5 ops + deps, ContextVar → prompt
  MCP: the same 28 tools over stdio, merged into one tag-filtered tool pool

─── 02 ~ 3 HARNESS / MEMORY ──────────────────────────────────────────────────────────────────────────

  L1 evict -> L2 store - L2/L3 recall -> prompt (every turn)
  ┌────────────────────┐
  │ L1 WORKING         │
  │ sessions/*.json    │
  │ window+tok-TTL-LRU │
  └─────────┬──────────┘
             │ evict → summarize_turns → store()
             ▼
  ┌────────────────────┐                 ┌──────────────────────┐
  │ L2 EPISODIC bge    │ ──────────────▶ │ ASSEMBLED PROMPT     │
  └────────────────────┘ [Past episodes] │ facts → episodes →   │
  ┌────────────────────┐                 │ hist newest-first    │
  │ L3 FACTS s-P-o     │ ──────────────▶ │ + CWD trailer        │
  └────────────────────┘ [User facts]    └──────────────────────┘
  L2 = ~/.local/share/voicert/memory/episodic.db - L3 = .../memory/facts.md (newer wins)

  TURNS - middleware in order, then pack
  ┌──────────┐    ┌────────────┐    ┌────────────┐    ┌─────────────┐
  │ write_   │───▶│ TrimObs    │───▶│ InjectTool │───▶│ Summarizer  │──▶ pack_prompt
  │ todos    │    │ head 1500  │    │ sem top-k  │    │ trg .9xctx  │
  │ (plan)   │    │ + omitted  │    │ ~1K specs  │    │ keep 6      │
  └──────────┘    └────────────┘    └────────────┘    └─────────────┘

  COMPACTION - cross-turn
  ┌───────────────┐                     ┌────────────────┐
  │ model-switch  │ ──────────────────▶ │ compacted sess │
  │ model-switch  │  <=150w + last 2    │ summary + 2    │
  └───────────────┘  per-target skip    └────────────────┘

  SIM-AGENT - depth 1, never nested, max 6
  ┌──────────────┐    ┌────────────────┐    ┌──────────────────┐    ┌───────────┐
  │ plan         │───▶│ stash frame    │───▶│ lean subtask x N │───▶│ envelope  │
  │ 1 cheap call │    │ sim_<sid>.json │    │ sliver+preamble  │    │ > parent  │
  │ numbered     │    │                │    │ scratch session  │    │ + restore │
  └──────────────┘    └────────────────┘    └──────────────────┘    └───────────┘

─── 03 ~ / MODELS ─────────────────────────────────────────────────────────────────────────────────────

  leg  backend     port   notes
  ───  ──────────  ─────  ─────────────────────────────────────────────────────────────
  VAD  —           —      Silero ONNX, CPU, RTF 0.01
  STT  —           —      Whisper-base, RTF 0.02
  LLM  qwen        fused  Qwen3-0.6B, max_tokens 48, max_seq 8192
  LLM  bonsai      8081   Ternary-Bonsai-2-27B GGUF  ← the worker
  TTS  —           —      Kokoro-82M, RTF 0.045

  bonsai speaks HTTP as a sidecar; qwen is fused in-process.
  assert_cuda_leg() fails fast, so a CPU fallback can never fake a benchmark.
  ONE GPU process at a time - two models on a 4GB card is an OOM, not a slowdown.

  ┌── TTS voices (Kokoro catalogue: 54 voices · 9 languages) ───────────────────┐
  │  list_voices(lang, gender)     describe_voices()   * = current voice        │
  │  set_voice(name)               set_lang(code|alias)   next_voice()          │
  │  speak(text, voice=…)          per-call override, restored after            │
  │  voice_info() suggests typos (af_hear → af_heart); strict lang guard        │
  ├─────────────────────────────────────────────────────────────────────────────├
  │  a/b AmE/British English · e es · f fr · h hi · i it · j ja · p pt · z zh   │
  │  prefix = lang+gender: af_=AmE-female … zf_=zh-female (17 prefixes)         │
  │  gender swaps free (am_michael ← af_heart); lang must match set_lang()      │
  └─────────────────────────────────────────────────────────────────────────────└

```


## Feedback

- **In the app:** open **Settings → Feedback** to report a bug or request a feature.
- **From GitHub:** [Open a bug report](https://github.com/Se00n00/VoiceRT/issues/new?template=bug_report.yml) or [request a feature](https://github.com/Se00n00/VoiceRT/issues/new?template=feature_request.yml).
- **Need help?** Read the [docs](docs/README.md) or [ask on X](https://x.com/Se00n001).

## Changelog

**v0.0.1 — First Light — Dec 3, 2026**

- **Voice** — four-leg Silero VAD → Whisper-base STT → LLM → Kokoro-82M TTS loop with clause-streamed audio, 54 voices across 9 languages, full-duplex WebRTC calls, barge-in, and a fast single-shot lane measured at 551 ms TTFA on a 4 GB laptop GPU.
- **Agent harness** — one planner with tag-narrowed specialists, 10 middleware layers, 28 MCP tools behind deny/confirm gates, Docker turn sandboxing, and three-tier L1/L2/L3 memory with SQLite sessions.
- **Models** — fused Triton Qwen3-0.6B, a 27B Ternary Bonsai sidecar, seven cloud LLM profiles, live hot-swap, and OS-keychain API keys.
- **Desktop & packaging** — Tauri 2 app on `:8004` with dictation, metrics, sessions, and a WebRTC overlay; relocatable CPython 3.12 runtime and native Linux `.deb` / Windows `.exe` installers.
- **License** — source-available under the Business Source License 1.1, converting to Apache 2.0 on 2030-12-31.

Full feature list, install steps, fixes, and known gaps: [docs/CHANGELOG.md](docs/CHANGELOG.md).
