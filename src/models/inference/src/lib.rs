//! VoiceRT pure-Rust local inference engine.
//!
//! Modules implement one offline leg each over shared tensor/HF helpers:
//! `qwen` (small LLM), `whisper` (STT), `kokoro` (TTS), `bonsai` (big LLM).

pub mod hf;
pub mod safetensors;
pub mod tensor;
pub mod tokenizer;

pub mod qwen;
pub mod whisper;
pub mod server;

pub mod bonsai;

pub mod kokoro;
