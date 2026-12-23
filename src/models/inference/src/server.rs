//! Persistent JSON-lines sidecar server used by the Python model facades.
//!
//! Keeps loaded Rust models resident across turns; each stdin line is one
//! request object and each stdout line is one response object.

use std::io::{self, BufRead, Write};
use std::time::Instant;

use base64::Engine as _;
use serde_json::{json, Value};

use crate::bonsai::BonsaiModel;
use crate::kokoro::KokoroModel;
use crate::qwen::QwenModel;
use crate::whisper::WhisperModel;

/// Resident model set, loaded lazily per backend.
#[derive(Default)]
pub struct ModelSet {
    qwen: Option<QwenModel>,
    whisper: Option<WhisperModel>,
    bonsai: Option<BonsaiModel>,
    bonsai_packing: String,
    kokoro: Option<KokoroModel>,
}

impl ModelSet {
    /// Load the small Qwen model on first use and reuse it afterwards.
    /// ..
    fn qwen(&mut self) -> Result<&mut QwenModel, String> {
        if self.qwen.is_none() {
            self.qwen = Some(QwenModel::load()?);
        }
        Ok(self.qwen.as_mut().unwrap())
    }

    /// Load Whisper-base on first use and reuse it afterwards.
    /// ..
    fn whisper(&mut self) -> Result<&mut WhisperModel, String> {
        if self.whisper.is_none() {
            self.whisper = Some(WhisperModel::load()?);
        }
        Ok(self.whisper.as_mut().unwrap())
    }

    /// Load Bonsai for one packing and reuse it unless the packing changes.
    /// ..
    fn bonsai(&mut self, packing: &str) -> Result<&mut BonsaiModel, String> {
        let want = if packing.trim().is_empty() {
            "ptq1_0"
        } else {
            packing.trim()
        };
        if self.bonsai.is_none() || self.bonsai_packing != want {
            self.bonsai = Some(BonsaiModel::load(want)?);
            self.bonsai_packing = want.to_string();
        }
        Ok(self.bonsai.as_mut().unwrap())
    }

    /// Load Kokoro on first use; voices are swapped lazily when speaking.
    /// ..
    fn kokoro(&mut self, voice: &str) -> Result<&mut KokoroModel, String> {
        if self.kokoro.is_none() {
            let want = if voice.trim().is_empty() {
                "af_heart"
            } else {
                voice.trim()
            };
            self.kokoro = Some(KokoroModel::load(want)?);
        }
        Ok(self.kokoro.as_mut().unwrap())
    }
}

/// Decode little-endian f32 samples from a base64 request field.
/// ..
fn decode_f32_b64(text: &str) -> Result<Vec<f32>, String> {
    let raw = base64::engine::general_purpose::STANDARD
        .decode(text.as_bytes())
        .map_err(|e| format!("wav_b64 base64: {e}"))?;
    if raw.len() % 4 != 0 {
        return Err(format!("wav_b64 length {} not multiple of 4", raw.len()));
    }
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Encode little-endian f32 samples as base64 for a response field.
/// ..
fn encode_f32_b64(samples: &[f32]) -> String {
    let mut raw = Vec::with_capacity(samples.len() * 4);
    for s in samples {
        raw.extend_from_slice(&s.to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(raw)
}

/// Linear resample mono f32 samples from one rate to another.
/// ..
fn resample_linear(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if samples.is_empty() || from == 0 || to == 0 || from == to {
        return samples.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let out_len = ((samples.len() as f64) * ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    let last = samples.len() - 1;
    for i in 0..out_len {
        let pos = (i as f64) / ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let a = samples[idx.min(last)];
        let b = samples[(idx + 1).min(last)];
        out.push(a + (b - a) * frac);
    }
    out
}

/// Read an unsigned integer field from a request object.
/// ..
fn field_u64(req: &Value, key: &str, default: usize) -> usize {
    req.get(key)
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(default)
}

/// Read a float field from a request object.
/// ..
fn field_f32(req: &Value, key: &str, default: f32) -> f32 {
    req.get(key)
        .and_then(|v| v.as_f64())
        .map(|n| n as f32)
        .unwrap_or(default)
}

/// Read a string field from a request object, falling back to `default`.
/// ..
fn field_str<'a>(req: &'a Value, key: &str, default: &'a str) -> &'a str {
    req.get(key).and_then(|v| v.as_str()).unwrap_or(default)
}

/// Collect integer token ids from the request `ids` array.
/// ..
fn id_list(req: &Value) -> Vec<u32> {
    req.get("ids")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_u64().map(|n| n as u32))
                .collect()
        })
        .unwrap_or_default()
}

/// Dispatch one request object against the resident model set.
/// ..
fn dispatch(models: &mut ModelSet, req: &Value) -> Result<Value, String> {
    let op = field_str(req, "op", "");
    match op {
        "ping" => Ok(json!({"pong": true, "modules": module_names()})),
        "qwen.load" => {
            models.qwen()?;
            Ok(json!({"loaded": true}))
        }
        "qwen.generate" => {
            let prompt = field_str(req, "prompt", "");
            let system = req.get("system").and_then(|v| v.as_str());
            let max_tokens = field_u64(req, "max_tokens", 48);
            let temperature = field_f32(req, "temperature", 0.0);
            let no_think = req.get("no_think").and_then(|v| v.as_bool()).unwrap_or(true);
            let model = models.qwen()?;
            let text = model.generate(prompt, system, max_tokens, temperature, no_think)?;
            Ok(json!({"text": text}))
        }
        "qwen.generate_ids" => {
            let ids: Vec<u32> = id_list(req);
            let max_tokens = field_u64(req, "max_tokens", 48);
            let temperature = field_f32(req, "temperature", 0.0);
            let model = models.qwen()?;
            let out = model.generate_ids(&ids, max_tokens, temperature)?;
            Ok(json!({"ids": out}))
        }
        "qwen.tokenize" => {
            let text = field_str(req, "text", "");
            let add_special = req
                .get("add_special")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let path = crate::qwen::load_tokenizer()?;
            Ok(json!({"ids": path.encode(text, add_special)}))
        }
        "qwen.decode" => {
            let ids: Vec<u32> = id_list(req);
            let skip_special = req
                .get("skip_special")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let path = crate::qwen::load_tokenizer()?;
            Ok(json!({"text": path.decode(&ids, skip_special)}))
        }
        "whisper.load" => {
            models.whisper()?;
            Ok(json!({"loaded": true}))
        }
        "whisper.transcribe" => {
            let wav_b64 = field_str(req, "wav_b64", "");
            let wav = decode_f32_b64(wav_b64)?;
            let sample_rate = field_u64(req, "sample_rate", 16000) as u32;
            let max_tokens = field_u64(req, "max_tokens", 64);
            let model = models.whisper()?;
            let text = model.transcribe(&wav, sample_rate, max_tokens)?;
            Ok(json!({"text": text}))
        }
        "bonsai.load" => {
            let packing = field_str(req, "packing", "ptq1_0");
            models.bonsai(packing)?;
            Ok(json!({"loaded": true, "packing": packing}))
        }
        "bonsai.generate" => {
            let prompt = field_str(req, "prompt", "");
            let max_tokens = field_u64(req, "max_tokens", 32);
            let temperature = field_f32(req, "temperature", 0.0);
            let t0 = Instant::now();
            let model = models.bonsai(field_str(req, "packing", "ptq1_0"))?;
            let text = model.generate(prompt, max_tokens, temperature)?;
            let wall = t0.elapsed().as_secs_f64().max(1e-6);
            let toks = if text.trim().is_empty() { 0 } else { max_tokens };
            Ok(json!({"text": text, "tps": toks as f64 / wall, "wall_s": wall}))
        }
        "bonsai.tokenize" => {
            let text = field_str(req, "text", "");
            let model = models.bonsai(field_str(req, "packing", "ptq1_0"))?;
            Ok(json!({"ids": model.tokenize(text)}))
        }
        "bonsai.decode" => {
            let ids: Vec<u32> = id_list(req);
            let model = models.bonsai(field_str(req, "packing", "ptq1_0"))?;
            Ok(json!({"text": model.decode_tokens(&ids)}))
        }
        "kokoro.load" => {
            let voice = field_str(req, "voice", "af_heart");
            models.kokoro(voice)?;
            Ok(json!({"loaded": true, "voice": voice, "sample_rate": crate::kokoro::SAMPLE_RATE}))
        }
        "kokoro.speak" => {
            let text = field_str(req, "text", "");
            let voice = field_str(req, "voice", "");
            let speed = field_f32(req, "speed", 1.0);
            let want_sr = field_u64(req, "sample_rate", crate::kokoro::SAMPLE_RATE as usize) as u32;
            let voice_opt = if voice.trim().is_empty() { None } else { Some(voice) };
            let model = models.kokoro(voice)?;
            let native_sr = model.sample_rate();
            let wav = model.speak(text, voice_opt, speed)?;
            let out_sr = if want_sr == 0 { native_sr } else { want_sr };
            let wav = if out_sr != native_sr {
                resample_linear(&wav, native_sr, out_sr)
            } else {
                wav
            };
            Ok(json!({"wav_b64": encode_f32_b64(&wav), "sr": out_sr}))
        }
        "unload" => {
            let target = field_str(req, "model", "");
            if target.is_empty() || target == "qwen" {
                models.qwen = None;
            }
            if target.is_empty() || target == "whisper" {
                models.whisper = None;
            }
            if target.is_empty() || target == "bonsai" {
                models.bonsai = None;
                models.bonsai_packing.clear();
            }
            if target.is_empty() || target == "kokoro" {
                models.kokoro = None;
            }
            Ok(json!({"unloaded": target}))
        }
        other => Err(format!("unknown op {other:?}")),
    }
}

/// Module names compiled into this server build.
/// ..
fn module_names() -> Vec<&'static str> {
    vec!["qwen", "whisper", "kokoro", "bonsai"]
}

/// Serve JSON-line requests from stdin until EOF, writing responses to stdout.
/// ..
pub fn serve() -> Result<(), String> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut models = ModelSet::default();
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| format!("stdin: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let resp = json!({"id": 0, "ok": false, "error": format!("bad json: {e}")});
                writeln!(stdout, "{resp}").map_err(|e| e.to_string())?;
                stdout.flush().map_err(|e| e.to_string())?;
                continue;
            }
        };
        let id = req.get("id").cloned().unwrap_or_else(|| json!(0));
        let resp = match dispatch(&mut models, &req) {
            Ok(result) => json!({"id": id, "ok": true, "result": result}),
            Err(error) => json!({"id": id, "ok": false, "error": error}),
        };
        writeln!(stdout, "{resp}").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}
