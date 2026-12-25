# lumo-inference

Pure-Rust local inference engine for Lumo offline legs:
STT (Whisper), TTS (Kokoro), LLM (Qwen3), big LLM (Bonsai 2 GGUF).
VAD stays on the existing Silero leg.

Weights are resolved from the HuggingFace cache (no API key for public
repos) or downloaded keylessly from `huggingface.co` into the same cache.

Build: `cargo build --release` inside `src/models/inference`.
