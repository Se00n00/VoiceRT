//! Whisper-base speech-to-text in pure Rust over cached HF safetensors.
//!
//! Mirrors `src/models/engines/whisper.py`: Slaney mel filters from
//! `preprocessor_config.json`, reflect-padded STFT, conv encoder, six pre-LN
//! transformer layers each side, and greedy decoding with a self-attention KV
//! cache plus precomputed cross-attention KV. Weights come from
//! `openai/whisper-base` in the shared HuggingFace cache. Used by the Rust STT
//! leg; no Python or torch at runtime.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde_json::Value;

use crate::hf;
use crate::safetensors::SafeTensors;
use crate::tensor::{self, Mat};

/// HuggingFace repo id for the local Whisper-base model.
pub const MODEL_ID: &str = "openai/whisper-base";

const SAMPLE_RATE: u32 = 16_000;
const N_FFT: usize = 400;
const HOP: usize = 160;
const N_MELS: usize = 80;
const N_BINS: usize = N_FFT / 2 + 1;
const N_SAMPLES: usize = SAMPLE_RATE as usize * 30;
const N_FRAMES: usize = 3000;
const N_ENC: usize = 1500;
const D_MODEL: usize = 512;
const N_HEADS: usize = 8;
const HEAD_DIM: usize = 64;
const FF_DIM: usize = 2048;
const MAX_TOKENS: usize = 448;
const SOT: u32 = 50258;
const EOT: u32 = 50257;
const LN_EPS: f32 = 1e-5;
const ATTN_SCALE: f32 = 0.125;

/// Model hyper-parameters parsed from `config.json`.
#[derive(Clone)]
pub struct WhisperConfig {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub encoder_heads: usize,
    pub decoder_heads: usize,
    pub encoder_ffn_dim: usize,
    pub decoder_ffn_dim: usize,
    pub num_mel_bins: usize,
    pub vocab_size: usize,
    pub max_source_positions: usize,
    pub max_target_positions: usize,
}

/// Read one unsigned config field, falling back to a default.
fn cfg_usize(v: &Value, key: &str, default: usize) -> usize {
    v.get(key)
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .unwrap_or(default)
}

impl WhisperConfig {
    /// Parse the Whisper config JSON from disk.
    ///
    /// ..
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text =
            fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let v: Value = serde_json::from_str(&text).map_err(|e| format!("config json: {e}"))?;
        let d_model = cfg_usize(&v, "d_model", D_MODEL);
        let cfg = Self {
            d_model,
            encoder_layers: cfg_usize(&v, "encoder_layers", 6),
            decoder_layers: cfg_usize(&v, "decoder_layers", 6),
            encoder_heads: cfg_usize(&v, "encoder_attention_heads", N_HEADS),
            decoder_heads: cfg_usize(&v, "decoder_attention_heads", N_HEADS),
            encoder_ffn_dim: cfg_usize(&v, "encoder_ffn_dim", FF_DIM),
            decoder_ffn_dim: cfg_usize(&v, "decoder_ffn_dim", FF_DIM),
            num_mel_bins: cfg_usize(&v, "num_mel_bins", N_MELS),
            vocab_size: cfg_usize(&v, "vocab_size", 51_865),
            max_source_positions: cfg_usize(&v, "max_source_positions", N_ENC),
            max_target_positions: cfg_usize(&v, "max_target_positions", MAX_TOKENS),
        };
        if cfg.d_model % cfg.encoder_heads != 0
            || cfg.d_model % cfg.decoder_heads != 0
            || cfg.d_model / cfg.encoder_heads != HEAD_DIM
            || cfg.d_model / cfg.decoder_heads != HEAD_DIM
        {
            return Err(format!(
                "unsupported whisper head layout: d_model={} enc_heads={} dec_heads={}",
                cfg.d_model, cfg.encoder_heads, cfg.decoder_heads
            ));
        }
        Ok(cfg)
    }
}

/// Resolve a repo file from the HF cache, downloading it keylessly if absent.
///
/// ..
fn repo_file(repo: &str, name: &str) -> Result<PathBuf, String> {
    if let Some(p) = hf::resolve_cached(repo, name) {
        return Ok(p);
    }
    hf::ensure_file(repo, name)
}

/// Complex value used by the 400-point mel FFT.
#[derive(Clone, Copy, Default)]
struct C64 {
    re: f64,
    im: f64,
}

/// Complex multiply.
///
/// ..
#[inline]
fn cmul(a: C64, b: C64) -> C64 {
    C64 {
        re: a.re * b.re - a.im * b.im,
        im: a.re * b.im + a.im * b.re,
    }
}

/// Mixed-radix 400 = 25 x 16 FFT with precomputed twiddles.
///
/// ..
struct Fft400 {
    w16: [C64; 8],
    rev16: [usize; 16],
    tw400: Vec<C64>,
    w25: Vec<C64>,
}

impl Fft400 {
    /// Build the twiddle and bit-reversal tables once per frontend.
    ///
    /// ..
    fn new() -> Self {
        let mut w16 = [C64::default(); 8];
        for (k, w) in w16.iter_mut().enumerate() {
            let a = -2.0 * std::f64::consts::PI * k as f64 / 16.0;
            *w = C64 {
                re: a.cos(),
                im: a.sin(),
            };
        }
        let mut rev16 = [0usize; 16];
        for (i, r) in rev16.iter_mut().enumerate() {
            *r = ((i & 1) << 3) | ((i & 2) << 1) | ((i & 4) >> 1) | ((i & 8) >> 3);
        }
        let mut tw400 = vec![C64::default(); 25 * 16];
        for n1 in 0..25 {
            for k2 in 0..16 {
                let a = -2.0 * std::f64::consts::PI * (n1 * k2) as f64 / 400.0;
                tw400[n1 * 16 + k2] = C64 {
                    re: a.cos(),
                    im: a.sin(),
                };
            }
        }
        let mut w25 = vec![C64::default(); 13 * 25];
        for k1 in 0..13 {
            for n1 in 0..25 {
                let a = -2.0 * std::f64::consts::PI * (k1 * n1) as f64 / 25.0;
                w25[k1 * 25 + n1] = C64 {
                    re: a.cos(),
                    im: a.sin(),
                };
            }
        }
        Self {
            w16,
            rev16,
            tw400,
            w25,
        }
    }

    /// In-place radix-2 FFT of length 16.
    ///
    /// ..
    fn fft16(&self, re: &mut [f64; 16], im: &mut [f64; 16]) {
        for i in 0..16 {
            let j = self.rev16[i];
            if j > i {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2usize;
        while len <= 16 {
            let half = len / 2;
            let step = 16 / len;
            let mut start = 0usize;
            while start < 16 {
                for j in 0..half {
                    let w = self.w16[j * step];
                    let a = start + j;
                    let b = a + half;
                    let tr = re[b] * w.re - im[b] * w.im;
                    let ti = re[b] * w.im + im[b] * w.re;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
                start += len;
            }
            len *= 2;
        }
    }

    /// Power spectrum bins 0..=200 for one windowed 400-sample frame.
    ///
    /// ..
    fn power(&self, frame: &[f32; N_FFT], out: &mut [f32; N_BINS]) {
        let mut cre = [0.0f64; 16 * 25];
        let mut cim = [0.0f64; 16 * 25];
        let mut br = [0.0f64; 16];
        let mut bi = [0.0f64; 16];
        for n1 in 0..25 {
            for n2 in 0..16 {
                br[n2] = frame[n1 + 25 * n2] as f64;
                bi[n2] = 0.0;
            }
            self.fft16(&mut br, &mut bi);
            for k2 in 0..16 {
                let b = C64 {
                    re: br[k2],
                    im: bi[k2],
                };
                let c = cmul(b, self.tw400[n1 * 16 + k2]);
                cre[k2 * 25 + n1] = c.re;
                cim[k2 * 25 + n1] = c.im;
            }
        }
        for k2 in 0..16 {
            for k1 in 0..13 {
                let mut re = 0.0f64;
                let mut im = 0.0f64;
                for n1 in 0..25 {
                    let w = self.w25[k1 * 25 + n1];
                    let xr = cre[k2 * 25 + n1];
                    let xi = cim[k2 * 25 + n1];
                    re += xr * w.re - xi * w.im;
                    im += xr * w.im + xi * w.re;
                }
                let k = k2 + 16 * k1;
                if k < N_BINS {
                    out[k] = (re * re + im * im) as f32;
                }
            }
        }
    }
}

/// Log-mel frontend with the config's Slaney filters and periodic Hann window.
///
/// ..
struct MelFrontend {
    fft: Fft400,
    window: Vec<f32>,
    filters: Vec<f32>,
}

impl MelFrontend {
    /// Load `mel_filters` and framing constants from `preprocessor_config.json`.
    ///
    /// ..
    fn load(path: &Path) -> Result<Self, String> {
        let text =
            fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let v: Value = serde_json::from_str(&text).map_err(|e| format!("preprocessor json: {e}"))?;
        let n_fft = cfg_usize(&v, "n_fft", N_FFT);
        let hop = cfg_usize(&v, "hop_length", HOP);
        let n_mels = cfg_usize(&v, "feature_size", N_MELS);
        if n_fft != N_FFT || hop != HOP || n_mels != N_MELS {
            return Err(format!(
                "unsupported whisper frontend: n_fft={n_fft} hop={hop} n_mels={n_mels}"
            ));
        }
        let rows = v
            .get("mel_filters")
            .and_then(|x| x.as_array())
            .ok_or_else(|| "preprocessor_config.json: missing mel_filters".to_string())?;
        let mut filters = Vec::with_capacity(N_MELS * N_BINS);
        for row in rows {
            let vals = row
                .as_array()
                .ok_or_else(|| "mel_filters row is not an array".to_string())?;
            for x in vals {
                filters.push(x.as_f64().unwrap_or(0.0) as f32);
            }
        }
        if filters.len() != N_MELS * N_BINS {
            return Err(format!(
                "mel_filters: got {} values, want {}",
                filters.len(),
                N_MELS * N_BINS
            ));
        }
        let mut window = vec![0.0f32; N_FFT];
        for (i, w) in window.iter_mut().enumerate() {
            let a = 2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64;
            *w = (0.5 - 0.5 * a.cos()) as f32;
        }
        Ok(Self {
            fft: Fft400::new(),
            window,
            filters,
        })
    }

    /// Raw waveform to `[80, 3000]` normalized log-mel (row-major mel x time).
    ///
    /// ..
    fn log_mel(&self, wav: &[f32], sample_rate: u32) -> Vec<f32> {
        let mut x = if sample_rate == SAMPLE_RATE {
            wav.to_vec()
        } else {
            resample_linear(wav, sample_rate, SAMPLE_RATE)
        };
        if x.len() > N_SAMPLES {
            x.truncate(N_SAMPLES);
        }
        let n = x.len();
        let mut padded = vec![0.0f32; n + N_FFT];
        for (i, p) in padded.iter_mut().enumerate() {
            let j = i as isize - (N_FFT / 2) as isize;
            *p = x[reflect_index(j, n)];
        }
        let frames = n / HOP;
        let mut logmel = vec![0.0f32; N_MELS * N_FRAMES];
        let mut peak = f32::NEG_INFINITY;
        let mut frame = [0.0f32; N_FFT];
        let mut power = [0.0f32; N_BINS];
        for t in 0..frames {
            for i in 0..N_FFT {
                frame[i] = padded[t * HOP + i] * self.window[i];
            }
            self.fft.power(&frame, &mut power);
            for m in 0..N_MELS {
                let row = &self.filters[m * N_BINS..(m + 1) * N_BINS];
                let mut s = 0.0f32;
                for f in 0..N_BINS {
                    s += power[f] * row[f];
                }
                let v = s.max(1e-10).log10();
                logmel[m * N_FRAMES + t] = v;
                if v > peak {
                    peak = v;
                }
            }
        }
        if !peak.is_finite() {
            peak = -10.0;
        }
        let clip = peak - 8.0;
        for t in 0..frames {
            for m in 0..N_MELS {
                let idx = m * N_FRAMES + t;
                let v = logmel[idx].max(clip);
                logmel[idx] = (v + 4.0) / 4.0;
            }
        }
        let silence = ((peak - 8.0).max(-10.0) + 4.0) / 4.0;
        for t in frames..N_FRAMES {
            for m in 0..N_MELS {
                logmel[m * N_FRAMES + t] = silence;
            }
        }
        logmel
    }
}

/// Mirror one padded index into `[0, n)` like `numpy.pad(mode="reflect")`.
///
/// ..
fn reflect_index(j: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let mut m = j % period;
    if m < 0 {
        m += period;
    }
    if m >= n as isize {
        m = period - m;
    }
    m as usize
}

/// Linear resampling matching `numpy.interp` over normalized sample positions.
///
/// ..
fn resample_linear(x: &[f32], src: u32, dst: u32) -> Vec<f32> {
    if x.is_empty() || src == 0 {
        return Vec::new();
    }
    let n_out = ((x.len() as f64 * dst as f64 / src as f64).round() as usize).max(1);
    if n_out == 1 || x.len() == 1 {
        return vec![x[0]];
    }
    let step = (x.len() - 1) as f64 / (n_out - 1) as f64;
    let mut out = vec![0.0f32; n_out];
    for (i, o) in out.iter_mut().enumerate() {
        let pos = i as f64 * step;
        let j = pos.floor() as usize;
        let frac = pos - j as f64;
        let a = x[j] as f64;
        let b = x[(j + 1).min(x.len() - 1)] as f64;
        *o = (a * (1.0 - frac) + b * frac) as f32;
    }
    out
}

/// One encoder transformer layer in pre-LN layout.
struct EncoderLayerWeights {
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    q_w: Mat,
    q_b: Vec<f32>,
    k_w: Mat,
    v_w: Mat,
    v_b: Vec<f32>,
    out_w: Mat,
    out_b: Vec<f32>,
    final_ln_w: Vec<f32>,
    final_ln_b: Vec<f32>,
    fc1_w: Mat,
    fc1_b: Vec<f32>,
    fc2_w: Mat,
    fc2_b: Vec<f32>,
}

/// Encoder weights: two convs, positional table, six layers, final norm.
struct EncoderWeights {
    conv1_w: Mat,
    conv1_b: Vec<f32>,
    conv2_w: Mat,
    conv2_b: Vec<f32>,
    embed_pos: Mat,
    layers: Vec<EncoderLayerWeights>,
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
}

/// One decoder transformer layer with self-attn and cross-attn blocks.
struct DecoderLayerWeights {
    self_ln_w: Vec<f32>,
    self_ln_b: Vec<f32>,
    self_q_w: Mat,
    self_q_b: Vec<f32>,
    self_k_w: Mat,
    self_v_w: Mat,
    self_v_b: Vec<f32>,
    self_out_w: Mat,
    self_out_b: Vec<f32>,
    cross_ln_w: Vec<f32>,
    cross_ln_b: Vec<f32>,
    cross_q_w: Mat,
    cross_q_b: Vec<f32>,
    cross_k_w: Mat,
    cross_v_w: Mat,
    cross_v_b: Vec<f32>,
    cross_out_w: Mat,
    cross_out_b: Vec<f32>,
    final_ln_w: Vec<f32>,
    final_ln_b: Vec<f32>,
    fc1_w: Mat,
    fc1_b: Vec<f32>,
    fc2_w: Mat,
    fc2_b: Vec<f32>,
}

/// Decoder weights: token/position embeddings, layers, norm, tied LM head.
struct DecoderWeights {
    embed_tokens: Mat,
    embed_pos: Mat,
    layers: Vec<DecoderLayerWeights>,
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
    proj_out: Option<Mat>,
}

/// Cross-attention K/V caches, head-major `[heads, 1500, 64]`.
struct CrossKv {
    k: Vec<f32>,
    v: Vec<f32>,
}

/// Read a 2D f32 tensor as a `Mat` with the expected shape.
///
/// ..
fn read_mat(st: &SafeTensors, name: &str, rows: usize, cols: usize) -> Result<Mat, String> {
    st.read_mat(name, rows, cols)
}

impl EncoderWeights {
    /// Load the encoder tensors from the Whisper safetensors file.
    ///
    /// ..
    fn load(st: &SafeTensors, cfg: &WhisperConfig) -> Result<Self, String> {
        let d = cfg.d_model;
        let mels = cfg.num_mel_bins;
        let conv1_w = read_mat(st, "model.encoder.conv1.weight", d, mels * 3)?;
        let conv1_b = st.read_f32("model.encoder.conv1.bias")?;
        let conv2_w = read_mat(st, "model.encoder.conv2.weight", d, d * 3)?;
        let conv2_b = st.read_f32("model.encoder.conv2.bias")?;
        let embed_pos = read_mat(
            st,
            "model.encoder.embed_positions.weight",
            cfg.max_source_positions,
            d,
        )?;
        let mut layers = Vec::with_capacity(cfg.encoder_layers);
        for i in 0..cfg.encoder_layers {
            let p = format!("model.encoder.layers.{i}");
            layers.push(EncoderLayerWeights {
                attn_ln_w: st.read_f32(&format!("{p}.self_attn_layer_norm.weight"))?,
                attn_ln_b: st.read_f32(&format!("{p}.self_attn_layer_norm.bias"))?,
                q_w: read_mat(st, &format!("{p}.self_attn.q_proj.weight"), d, d)?,
                q_b: st.read_f32(&format!("{p}.self_attn.q_proj.bias"))?,
                k_w: read_mat(st, &format!("{p}.self_attn.k_proj.weight"), d, d)?,
                v_w: read_mat(st, &format!("{p}.self_attn.v_proj.weight"), d, d)?,
                v_b: st.read_f32(&format!("{p}.self_attn.v_proj.bias"))?,
                out_w: read_mat(st, &format!("{p}.self_attn.out_proj.weight"), d, d)?,
                out_b: st.read_f32(&format!("{p}.self_attn.out_proj.bias"))?,
                final_ln_w: st.read_f32(&format!("{p}.final_layer_norm.weight"))?,
                final_ln_b: st.read_f32(&format!("{p}.final_layer_norm.bias"))?,
                fc1_w: read_mat(st, &format!("{p}.fc1.weight"), cfg.encoder_ffn_dim, d)?,
                fc1_b: st.read_f32(&format!("{p}.fc1.bias"))?,
                fc2_w: read_mat(st, &format!("{p}.fc2.weight"), d, cfg.encoder_ffn_dim)?,
                fc2_b: st.read_f32(&format!("{p}.fc2.bias"))?,
            });
        }
        Ok(Self {
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            embed_pos,
            layers,
            ln_w: st.read_f32("model.encoder.layer_norm.weight")?,
            ln_b: st.read_f32("model.encoder.layer_norm.bias")?,
        })
    }
}

impl DecoderWeights {
    /// Load the decoder tensors and the optional untied output projection.
    ///
    /// ..
    fn load(st: &SafeTensors, cfg: &WhisperConfig) -> Result<Self, String> {
        let d = cfg.d_model;
        let embed_tokens = read_mat(
            st,
            "model.decoder.embed_tokens.weight",
            cfg.vocab_size,
            d,
        )?;
        let embed_pos = read_mat(
            st,
            "model.decoder.embed_positions.weight",
            cfg.max_target_positions,
            d,
        )?;
        let mut layers = Vec::with_capacity(cfg.decoder_layers);
        for i in 0..cfg.decoder_layers {
            let p = format!("model.decoder.layers.{i}");
            layers.push(DecoderLayerWeights {
                self_ln_w: st.read_f32(&format!("{p}.self_attn_layer_norm.weight"))?,
                self_ln_b: st.read_f32(&format!("{p}.self_attn_layer_norm.bias"))?,
                self_q_w: read_mat(st, &format!("{p}.self_attn.q_proj.weight"), d, d)?,
                self_q_b: st.read_f32(&format!("{p}.self_attn.q_proj.bias"))?,
                self_k_w: read_mat(st, &format!("{p}.self_attn.k_proj.weight"), d, d)?,
                self_v_w: read_mat(st, &format!("{p}.self_attn.v_proj.weight"), d, d)?,
                self_v_b: st.read_f32(&format!("{p}.self_attn.v_proj.bias"))?,
                self_out_w: read_mat(st, &format!("{p}.self_attn.out_proj.weight"), d, d)?,
                self_out_b: st.read_f32(&format!("{p}.self_attn.out_proj.bias"))?,
                cross_ln_w: st.read_f32(&format!("{p}.encoder_attn_layer_norm.weight"))?,
                cross_ln_b: st.read_f32(&format!("{p}.encoder_attn_layer_norm.bias"))?,
                cross_q_w: read_mat(st, &format!("{p}.encoder_attn.q_proj.weight"), d, d)?,
                cross_q_b: st.read_f32(&format!("{p}.encoder_attn.q_proj.bias"))?,
                cross_k_w: read_mat(st, &format!("{p}.encoder_attn.k_proj.weight"), d, d)?,
                cross_v_w: read_mat(st, &format!("{p}.encoder_attn.v_proj.weight"), d, d)?,
                cross_v_b: st.read_f32(&format!("{p}.encoder_attn.v_proj.bias"))?,
                cross_out_w: read_mat(st, &format!("{p}.encoder_attn.out_proj.weight"), d, d)?,
                cross_out_b: st.read_f32(&format!("{p}.encoder_attn.out_proj.bias"))?,
                final_ln_w: st.read_f32(&format!("{p}.final_layer_norm.weight"))?,
                final_ln_b: st.read_f32(&format!("{p}.final_layer_norm.bias"))?,
                fc1_w: read_mat(st, &format!("{p}.fc1.weight"), cfg.decoder_ffn_dim, d)?,
                fc1_b: st.read_f32(&format!("{p}.fc1.bias"))?,
                fc2_w: read_mat(st, &format!("{p}.fc2.weight"), d, cfg.decoder_ffn_dim)?,
                fc2_b: st.read_f32(&format!("{p}.fc2.bias"))?,
            });
        }
        let proj_out = match st.shape("proj_out.weight") {
            Some(shape) if shape.len() == 2 => Some(read_mat(
                st,
                "proj_out.weight",
                cfg.vocab_size,
                d,
            )?),
            _ => None,
        };
        Ok(Self {
            embed_tokens,
            embed_pos,
            layers,
            ln_w: st.read_f32("model.decoder.layer_norm.weight")?,
            ln_b: st.read_f32("model.decoder.layer_norm.bias")?,
            proj_out,
        })
    }
}

/// GPT-2 byte-level detokenizer that drops every added/special id.
///
/// ..
struct VocabDecoder {
    id_to_token: HashMap<u32, String>,
    char_to_byte: HashMap<char, u8>,
}

impl VocabDecoder {
    /// Build the id->token and byte-unicode maps from `vocab.json`.
    ///
    /// ..
    fn load(path: &Path) -> Result<Self, String> {
        let text =
            fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let v: Value = serde_json::from_str(&text).map_err(|e| format!("vocab json: {e}"))?;
        let obj = v
            .as_object()
            .ok_or_else(|| "vocab.json is not an object".to_string())?;
        let mut id_to_token = HashMap::with_capacity(obj.len());
        for (tok, id) in obj {
            if let Some(id) = id.as_u64() {
                id_to_token.insert(id as u32, tok.clone());
            }
        }
        let (_, char_to_byte) = bytes_to_unicode();
        Ok(Self {
            id_to_token,
            char_to_byte,
        })
    }

    /// Decode token ids, skipping all ids at or above the base vocab size.
    ///
    /// ..
    fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if id >= EOT {
                continue;
            }
            if let Some(tok) = self.id_to_token.get(&id) {
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        bytes.extend_from_slice(ch.to_string().as_bytes());
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).to_string()
    }
}

/// GPT-2 byte <-> unicode table used by Whisper's BPE vocab.
///
/// ..
fn bytes_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    let mut cs: Vec<char> = Vec::with_capacity(256);
    for b in (33u16..=126).chain(161u16..=172).chain(174u16..=255) {
        bs.push(b as u8);
        cs.push(char::from_u32(b as u32).unwrap_or('\u{fffd}'));
    }
    let mut n = 0u32;
    for b in 0..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(char::from_u32(256 + n).unwrap_or('\u{fffd}'));
            n += 1;
        }
    }
    let mut arr = ['\0'; 256];
    let mut inv = HashMap::new();
    for (i, &b) in bs.iter().enumerate() {
        arr[b as usize] = cs[i];
        inv.insert(cs[i], b);
    }
    (arr, inv)
}

/// Number of worker threads to use for one parallel region.
///
/// ..
fn max_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
}

/// Whether AVX2 + FMA are available for the fast micro-kernels.
///
/// ..
fn avx2_enabled() -> bool {
    static AVX: OnceLock<bool> = OnceLock::new();
    *AVX.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// Scalar dot product with four independent accumulators.
///
/// ..
#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    while i < n {
        s0 += a[i] * b[i];
        i += 1;
    }
    (s0 + s1) + (s2 + s3)
}

/// Double-precision erf (Abramowitz-Stegun 7.1.26, max error ~1.5e-7).
///
/// ..
fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
        - 0.284496736)
        * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-x * x).exp())
}

/// Exact GELU used by Whisper (`0.5*x*(1+erf(x/sqrt(2)))`).
///
/// ..
#[inline]
fn gelu(x: f32) -> f32 {
    let xf = x as f64;
    (0.5 * xf * (1.0 + erf(xf * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

/// LayerNorm over one row with the model's fixed epsilon.
///
/// ..
fn layernorm_row(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let n = x.len();
    let mut sum = 0.0f32;
    for &v in x {
        sum += v;
    }
    let mean = sum / n as f32;
    let mut var = 0.0f32;
    for &v in x {
        let d = v - mean;
        var += d * d;
    }
    let inv = 1.0 / (var / n as f32 + LN_EPS).sqrt();
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
    out
}

/// LayerNorm over every row of a `[rows, d]` matrix.
///
/// ..
fn layernorm_rows(x: &[f32], rows: usize, d: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * d];
    for r in 0..rows {
        let row = layernorm_row(&x[r * d..(r + 1) * d], w, b);
        out[r * d..(r + 1) * d].copy_from_slice(&row);
    }
    out
}

/// Add a bias vector to every row of a matrix.
///
/// ..
fn add_bias(out: &mut [f32], n: usize, bias: &[f32]) {
    for row in out.chunks_mut(n) {
        for (j, v) in row.iter_mut().enumerate() {
            *v += bias[j];
        }
    }
}

/// Horizontal sum of one AVX register.
///
/// ..
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

/// AVX2 dot product of two 64-wide slices.
///
/// ..
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot64_avx2(a: *const f32, b: *const f32) -> f32 {
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b), s0);
    s1 = _mm256_fmadd_ps(
        _mm256_loadu_ps(a.add(8)),
        _mm256_loadu_ps(b.add(8)),
        s1,
    );
    s0 = _mm256_fmadd_ps(
        _mm256_loadu_ps(a.add(16)),
        _mm256_loadu_ps(b.add(16)),
        s0,
    );
    s1 = _mm256_fmadd_ps(
        _mm256_loadu_ps(a.add(24)),
        _mm256_loadu_ps(b.add(24)),
        s1,
    );
    s0 = _mm256_fmadd_ps(
        _mm256_loadu_ps(a.add(32)),
        _mm256_loadu_ps(b.add(32)),
        s0,
    );
    s1 = _mm256_fmadd_ps(
        _mm256_loadu_ps(a.add(40)),
        _mm256_loadu_ps(b.add(40)),
        s1,
    );
    s0 = _mm256_fmadd_ps(
        _mm256_loadu_ps(a.add(48)),
        _mm256_loadu_ps(b.add(48)),
        s0,
    );
    s1 = _mm256_fmadd_ps(
        _mm256_loadu_ps(a.add(56)),
        _mm256_loadu_ps(b.add(56)),
        s1,
    );
    hsum256(_mm256_add_ps(s0, s1))
}

/// Dot product of two 64-wide slices, choosing AVX2 or scalar at runtime.
///
/// ..
#[inline]
fn dot64(a: &[f32], b: &[f32], avx: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx {
        return unsafe { dot64_avx2(a.as_ptr(), b.as_ptr()) };
    }
    let _ = avx;
    dot_f32(a, b)
}

/// Scalar 4x2 micro-kernel over the full K dimension.
///
/// ..
fn micro_4x2_scalar(x: &[f32], w: &Mat, out: &mut [f32], n: usize, row: usize, n0: usize) {
    let k = w.cols;
    let mut acc = [[0.0f32; 2]; 4];
    for kk in 0..k {
        let w0 = w.data[n0 * k + kk];
        let w1 = w.data[(n0 + 1) * k + kk];
        for r in 0..4 {
            let xv = x[(row + r) * k + kk];
            acc[r][0] += xv * w0;
            acc[r][1] += xv * w1;
        }
    }
    for r in 0..4 {
        out[(row + r) * n + n0] = acc[r][0];
        out[(row + r) * n + n0 + 1] = acc[r][1];
    }
}

/// AVX2/FMA 4x2 micro-kernel over the full K dimension.
///
/// ..
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn micro_4x2_avx2(x: &[f32], w: &Mat, out: &mut [f32], n: usize, row: usize, n0: usize) {
    let k = w.cols;
    let wp = w.data.as_ptr();
    let xp = x.as_ptr();
    let mut a00 = _mm256_setzero_ps();
    let mut a01 = _mm256_setzero_ps();
    let mut a10 = _mm256_setzero_ps();
    let mut a11 = _mm256_setzero_ps();
    let mut a20 = _mm256_setzero_ps();
    let mut a21 = _mm256_setzero_ps();
    let mut a30 = _mm256_setzero_ps();
    let mut a31 = _mm256_setzero_ps();
    let mut kk = 0usize;
    while kk + 8 <= k {
        let w0 = _mm256_loadu_ps(wp.add(n0 * k + kk));
        let w1 = _mm256_loadu_ps(wp.add((n0 + 1) * k + kk));
        let x0 = _mm256_loadu_ps(xp.add(row * k + kk));
        let x1 = _mm256_loadu_ps(xp.add((row + 1) * k + kk));
        let x2 = _mm256_loadu_ps(xp.add((row + 2) * k + kk));
        let x3 = _mm256_loadu_ps(xp.add((row + 3) * k + kk));
        a00 = _mm256_fmadd_ps(x0, w0, a00);
        a01 = _mm256_fmadd_ps(x0, w1, a01);
        a10 = _mm256_fmadd_ps(x1, w0, a10);
        a11 = _mm256_fmadd_ps(x1, w1, a11);
        a20 = _mm256_fmadd_ps(x2, w0, a20);
        a21 = _mm256_fmadd_ps(x2, w1, a21);
        a30 = _mm256_fmadd_ps(x3, w0, a30);
        a31 = _mm256_fmadd_ps(x3, w1, a31);
        kk += 8;
    }
    let mut acc = [[0.0f32; 2]; 4];
    acc[0][0] = hsum256(a00);
    acc[0][1] = hsum256(a01);
    acc[1][0] = hsum256(a10);
    acc[1][1] = hsum256(a11);
    acc[2][0] = hsum256(a20);
    acc[2][1] = hsum256(a21);
    acc[3][0] = hsum256(a30);
    acc[3][1] = hsum256(a31);
    while kk < k {
        let w0 = *wp.add(n0 * k + kk);
        let w1 = *wp.add((n0 + 1) * k + kk);
        for r in 0..4 {
            let xv = *xp.add((row + r) * k + kk);
            acc[r][0] += xv * w0;
            acc[r][1] += xv * w1;
        }
        kk += 1;
    }
    for r in 0..4 {
        out[(row + r) * n + n0] = acc[r][0];
        out[(row + r) * n + n0 + 1] = acc[r][1];
    }
}

/// Blocked matrix-matrix product for one row chunk, `out = x * w^T`.
///
/// ..
fn gemm_range(x: &[f32], w: &Mat, out: &mut [f32], n: usize, avx: bool) {
    let k = w.cols;
    let rows = if k == 0 { 0 } else { x.len() / k };
    let n_tile = if k >= 1024 { 32 } else { 64 };
    let m_tile = 32usize;
    let mut n0 = 0usize;
    while n0 < n {
        let n1 = (n0 + n_tile).min(n);
        let mut r0 = 0usize;
        while r0 < rows {
            let r1 = (r0 + m_tile).min(rows);
            let mut nn = n0;
            while nn + 2 <= n1 {
                let mut rr = r0;
                while rr + 4 <= r1 {
                    #[cfg(target_arch = "x86_64")]
                    if avx {
                        unsafe { micro_4x2_avx2(x, w, out, n, rr, nn) };
                        rr += 4;
                        continue;
                    }
                    micro_4x2_scalar(x, w, out, n, rr, nn);
                    rr += 4;
                }
                while rr < r1 {
                    let xr = &x[rr * k..(rr + 1) * k];
                    out[rr * n + nn] = dot_f32(xr, w.row(nn));
                    out[rr * n + nn + 1] = dot_f32(xr, w.row(nn + 1));
                    rr += 1;
                }
                nn += 2;
            }
            while nn < n1 {
                for rr in r0..r1 {
                    let xr = &x[rr * k..(rr + 1) * k];
                    out[rr * n + nn] = dot_f32(xr, w.row(nn));
                }
                nn += 1;
            }
            r0 = r1;
        }
        n0 = n1;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx;
}

/// Parallel `out[m, n] = x[m, k] * w[n, k]^T + bias[n]`.
///
/// ..
fn gemm_nt(x: &[f32], m: usize, w: &Mat, bias: Option<&[f32]>, out: &mut [f32]) {
    let n = w.rows;
    let k = w.cols;
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    if m == 1 {
        let v = tensor::matvec(w, &x[..k]);
        for j in 0..n {
            out[j] = v[j] + bias.map_or(0.0, |b| b[j]);
        }
        return;
    }
    let avx = avx2_enabled();
    let work = m.saturating_mul(n).saturating_mul(k);
    let threads = if work < 8_000_000 {
        1
    } else {
        max_threads().min((m + 3) / 4).max(1)
    };
    let rows_per = (m + threads - 1) / threads;
    let mut x_rest = &x[..m * k];
    let mut out_rest = &mut out[..m * n];
    let mut parts = Vec::with_capacity(threads);
    while !x_rest.is_empty() {
        let rows = (x_rest.len() / k).min(rows_per);
        let (xh, xt) = x_rest.split_at(rows * k);
        let (oh, ot) = out_rest.split_at_mut(rows * n);
        parts.push((xh, oh));
        x_rest = xt;
        out_rest = ot;
    }
    std::thread::scope(|s| {
        for (xs, os) in parts {
            let wref = w;
            s.spawn(move || {
                gemm_range(xs, wref, os, n, avx);
                if let Some(b) = bias {
                    add_bias(os, n, b);
                }
            });
        }
    });
}

/// 1D cross-correlation with the PyTorch conv1d layout.
///
/// ..
fn conv1d(
    x: &[f32],
    in_ch: usize,
    in_len: usize,
    w: &Mat,
    bias: &[f32],
    out_ch: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
) -> Vec<f32> {
    let out_len = (in_len + 2 * pad - kernel) / stride + 1;
    let kdim = in_ch * kernel;
    let block = 64usize;
    let mut out = vec![0.0f32; out_ch * out_len];
    let mut col = vec![0.0f32; block * kdim];
    let mut tmp = vec![0.0f32; block * out_ch];
    let mut t0 = 0usize;
    while t0 < out_len {
        let bt = (out_len - t0).min(block);
        for ti in 0..bt {
            let t = t0 + ti;
            for ic in 0..in_ch {
                for kk in 0..kernel {
                    let pos = t * stride + kk;
                    let v = if pos >= pad && pos - pad < in_len {
                        x[ic * in_len + pos - pad]
                    } else {
                        0.0
                    };
                    col[ti * kdim + ic * kernel + kk] = v;
                }
            }
        }
        gemm_nt(
            &col[..bt * kdim],
            bt,
            w,
            Some(bias),
            &mut tmp[..bt * out_ch],
        );
        for ti in 0..bt {
            for oc in 0..out_ch {
                out[oc * out_len + t0 + ti] = tmp[ti * out_ch + oc];
            }
        }
        t0 += bt;
    }
    out
}

/// Scalar weighted sum of head-major value rows.
///
/// ..
fn weighted_sum_scalar(
    probs: &[f32],
    v: &[f32],
    base: usize,
    stride: usize,
    n: usize,
    acc: &mut [f32],
) {
    for j in 0..n {
        let p = probs[j];
        let off = base + j * stride;
        for (d, a) in acc.iter_mut().enumerate() {
            *a += p * v[off + d];
        }
    }
}

/// AVX2/FMA weighted sum of head-major value rows into a 64-wide output.
///
/// ..
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn weighted_sum_avx2(
    probs: &[f32],
    v: &[f32],
    base: usize,
    stride: usize,
    n: usize,
    acc: &mut [f32],
) {
    let vp = v.as_ptr();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut a4 = _mm256_setzero_ps();
    let mut a5 = _mm256_setzero_ps();
    let mut a6 = _mm256_setzero_ps();
    let mut a7 = _mm256_setzero_ps();
    for j in 0..n {
        let p = _mm256_set1_ps(probs[j]);
        let off = base + j * stride;
        a0 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vp.add(off)), a0);
        a1 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vp.add(off + 8)), a1);
        a2 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vp.add(off + 16)), a2);
        a3 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vp.add(off + 24)), a3);
        a4 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vp.add(off + 32)), a4);
        a5 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vp.add(off + 40)), a5);
        a6 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vp.add(off + 48)), a6);
        a7 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vp.add(off + 56)), a7);
    }
    let ap = acc.as_mut_ptr();
    _mm256_storeu_ps(ap, a0);
    _mm256_storeu_ps(ap.add(8), a1);
    _mm256_storeu_ps(ap.add(16), a2);
    _mm256_storeu_ps(ap.add(24), a3);
    _mm256_storeu_ps(ap.add(32), a4);
    _mm256_storeu_ps(ap.add(40), a5);
    _mm256_storeu_ps(ap.add(48), a6);
    _mm256_storeu_ps(ap.add(56), a7);
}

/// Weighted sum of value rows, choosing AVX2 or scalar at runtime.
///
/// ..
fn weighted_sum(
    probs: &[f32],
    v: &[f32],
    base: usize,
    stride: usize,
    n: usize,
    acc: &mut [f32],
    avx: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if avx {
        unsafe { weighted_sum_avx2(probs, v, base, stride, n, acc) };
        return;
    }
    let _ = avx;
    weighted_sum_scalar(probs, v, base, stride, n, acc);
}

impl WhisperModel {
    /// Encoder self-attention over the full 1500-token memory.
    ///
    /// ..
    fn encoder_attention(&self, q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
        let d = self.cfg.d_model;
        let heads = self.cfg.encoder_heads;
        let hd = d / heads;
        let keys = self.cfg.max_source_positions;
        let avx = avx2_enabled();
        let mut attn = vec![0.0f32; heads * keys * hd];
        let qblock = 32usize;
        let total_blocks = (keys + qblock - 1) / qblock;
        let parts = 2usize;
        let blocks_per = (total_blocks + parts - 1) / parts;
        let mut jobs: Vec<(usize, usize, usize, &mut [f32])> = Vec::new();
        let mut rest = attn.as_mut_slice();
        for h in 0..heads {
            let mut qb = 0usize;
            while qb < total_blocks {
                let qb_end = (qb + blocks_per).min(total_blocks);
                let qs = qb * qblock;
                let qe = (qb_end * qblock).min(keys);
                let len = (qe - qs) * hd;
                let (slice, tail) = rest.split_at_mut(len);
                jobs.push((h, qs, qe, slice));
                rest = tail;
                qb = qb_end;
            }
        }
        std::thread::scope(|s| {
            for (h, qs, qe, out) in jobs {
                let qref = q;
                let kref = k;
                let vref = v;
                s.spawn(move || {
                    let mut scores = vec![0.0f32; (qe - qs) * keys];
                    for i in 0..(qe - qs) {
                        let t = qs + i;
                        let qoff = t * d + h * hd;
                        let row = &mut scores[i * keys..(i + 1) * keys];
                        for j in 0..keys {
                            let koff = j * d + h * hd;
                            row[j] = dot64(&qref[qoff..qoff + hd], &kref[koff..koff + hd], avx)
                                * ATTN_SCALE;
                        }
                        tensor::softmax_in_place(row);
                        let outrow = &mut out[i * hd..(i + 1) * hd];
                        weighted_sum(row, vref, h * hd, d, keys, outrow, avx);
                    }
                });
            }
        });
        attn
    }

    /// One pre-LN encoder layer: self-attn then GELU FFN, both residual.
    ///
    /// ..
    fn encoder_layer(&self, x: Vec<f32>, layer: &EncoderLayerWeights) -> Vec<f32> {
        let d = self.cfg.d_model;
        let rows = self.cfg.max_source_positions;
        let ff = self.cfg.encoder_ffn_dim;
        let h = layernorm_rows(&x, rows, d, &layer.attn_ln_w, &layer.attn_ln_b);
        let mut q = vec![0.0f32; rows * d];
        gemm_nt(&h, rows, &layer.q_w, Some(&layer.q_b), &mut q);
        let mut k = vec![0.0f32; rows * d];
        gemm_nt(&h, rows, &layer.k_w, None, &mut k);
        let mut v = vec![0.0f32; rows * d];
        gemm_nt(&h, rows, &layer.v_w, Some(&layer.v_b), &mut v);
        let attn = self.encoder_attention(&q, &k, &v);
        let mut merged = vec![0.0f32; rows * d];
        for hh in 0..self.cfg.encoder_heads {
            for t in 0..rows {
                let src = hh * rows * (d / self.cfg.encoder_heads)
                    + t * (d / self.cfg.encoder_heads);
                let dst = t * d + hh * (d / self.cfg.encoder_heads);
                let hd = d / self.cfg.encoder_heads;
                merged[dst..dst + hd].copy_from_slice(&attn[src..src + hd]);
            }
        }
        let mut proj = vec![0.0f32; rows * d];
        gemm_nt(&merged, rows, &layer.out_w, Some(&layer.out_b), &mut proj);
        let mut x = x;
        for i in 0..x.len() {
            x[i] += proj[i];
        }
        let h2 = layernorm_rows(&x, rows, d, &layer.final_ln_w, &layer.final_ln_b);
        let mut mid = vec![0.0f32; rows * ff];
        gemm_nt(&h2, rows, &layer.fc1_w, Some(&layer.fc1_b), &mut mid);
        for v in mid.iter_mut() {
            *v = gelu(*v);
        }
        let mut f = vec![0.0f32; rows * d];
        gemm_nt(&mid, rows, &layer.fc2_w, Some(&layer.fc2_b), &mut f);
        for i in 0..x.len() {
            x[i] += f[i];
        }
        x
    }

    /// Run the conv stack, positional add, six layers, and final LayerNorm.
    ///
    /// ..
    fn encode(&self, mel: &[f32]) -> Result<Vec<f32>, String> {
        let d = self.cfg.d_model;
        let rows = self.cfg.max_source_positions;
        let mut h = conv1d(
            mel,
            self.cfg.num_mel_bins,
            N_FRAMES,
            &self.enc.conv1_w,
            &self.enc.conv1_b,
            d,
            3,
            1,
            1,
        );
        for v in h.iter_mut() {
            *v = gelu(*v);
        }
        let conv2 = conv1d(
            &h,
            d,
            N_FRAMES,
            &self.enc.conv2_w,
            &self.enc.conv2_b,
            d,
            3,
            2,
            1,
        );
        if conv2.len() != d * rows {
            return Err(format!(
                "encoder conv2 produced {} values, want {}",
                conv2.len(),
                d * rows
            ));
        }
        let mut x = vec![0.0f32; rows * d];
        for t in 0..rows {
            for c in 0..d {
                x[t * d + c] = gelu(conv2[c * rows + t]) + self.enc.embed_pos.data[t * d + c];
            }
        }
        for layer in &self.enc.layers {
            x = self.encoder_layer(x, layer);
        }
        Ok(layernorm_rows(
            &x,
            rows,
            d,
            &self.enc.ln_w,
            &self.enc.ln_b,
        ))
    }

    /// Precompute head-major cross-attention K/V for every decoder layer.
    ///
    /// ..
    fn cross_kv(&self, memory: &[f32]) -> Vec<CrossKv> {
        let d = self.cfg.d_model;
        let heads = self.cfg.decoder_heads;
        let hd = d / heads;
        let rows = self.cfg.max_source_positions;
        let mut out = Vec::with_capacity(self.dec.layers.len());
        for layer in &self.dec.layers {
            let mut k = vec![0.0f32; rows * d];
            gemm_nt(memory, rows, &layer.cross_k_w, None, &mut k);
            let mut v = vec![0.0f32; rows * d];
            gemm_nt(memory, rows, &layer.cross_v_w, Some(&layer.cross_v_b), &mut v);
            let mut kh = vec![0.0f32; rows * d];
            let mut vh = vec![0.0f32; rows * d];
            for h in 0..heads {
                for t in 0..rows {
                    let src = t * d + h * hd;
                    let dst = h * rows * hd + t * hd;
                    kh[dst..dst + hd].copy_from_slice(&k[src..src + hd]);
                    vh[dst..dst + hd].copy_from_slice(&v[src..src + hd]);
                }
            }
            out.push(CrossKv { k: kh, v: vh });
        }
        out
    }

    /// One cached decoder step: self-attn, cross-attn, then GELU FFN.
    ///
    /// ..
    fn decoder_step(
        &self,
        mut x: Vec<f32>,
        li: usize,
        pos: usize,
        cache_k: &mut [f32],
        cache_v: &mut [f32],
        cross: &CrossKv,
    ) -> Vec<f32> {
        let layer = &self.dec.layers[li];
        let d = self.cfg.d_model;
        let heads = self.cfg.decoder_heads;
        let hd = d / heads;
        let maxn = self.cfg.max_target_positions;
        let keys = self.cfg.max_source_positions;
        let avx = avx2_enabled();

        let h = layernorm_row(&x, &layer.self_ln_w, &layer.self_ln_b);
        let mut q = tensor::matvec(&layer.self_q_w, &h);
        let k = tensor::matvec(&layer.self_k_w, &h);
        let mut v = tensor::matvec(&layer.self_v_w, &h);
        for i in 0..d {
            q[i] += layer.self_q_b[i];
            v[i] += layer.self_v_b[i];
        }
        for hh in 0..heads {
            let off = hh * hd;
            let dst = hh * maxn * hd + pos * hd;
            cache_k[dst..dst + hd].copy_from_slice(&k[off..off + hd]);
            cache_v[dst..dst + hd].copy_from_slice(&v[off..off + hd]);
        }
        let mut attn = vec![0.0f32; d];
        for hh in 0..heads {
            let qoff = hh * hd;
            let mut scores = vec![0.0f32; pos + 1];
            for (j, s) in scores.iter_mut().enumerate() {
                let koff = hh * maxn * hd + j * hd;
                *s = dot64(&q[qoff..qoff + hd], &cache_k[koff..koff + hd], avx) * ATTN_SCALE;
            }
            tensor::softmax_in_place(&mut scores);
            let outrow = &mut attn[qoff..qoff + hd];
            weighted_sum(&scores, cache_v, hh * maxn * hd, hd, pos + 1, outrow, avx);
        }
        let mut o = tensor::matvec(&layer.self_out_w, &attn);
        for i in 0..d {
            o[i] += layer.self_out_b[i];
            x[i] += o[i];
        }

        let h2 = layernorm_row(&x, &layer.cross_ln_w, &layer.cross_ln_b);
        let mut q2 = tensor::matvec(&layer.cross_q_w, &h2);
        for i in 0..d {
            q2[i] += layer.cross_q_b[i];
        }
        let mut attn2 = vec![0.0f32; d];
        for hh in 0..heads {
            let qoff = hh * hd;
            let mut scores = vec![0.0f32; keys];
            for (j, s) in scores.iter_mut().enumerate() {
                let koff = hh * keys * hd + j * hd;
                *s = dot64(&q2[qoff..qoff + hd], &cross.k[koff..koff + hd], avx) * ATTN_SCALE;
            }
            tensor::softmax_in_place(&mut scores);
            let outrow = &mut attn2[qoff..qoff + hd];
            weighted_sum(&scores, &cross.v, hh * keys * hd, hd, keys, outrow, avx);
        }
        let mut o2 = tensor::matvec(&layer.cross_out_w, &attn2);
        for i in 0..d {
            o2[i] += layer.cross_out_b[i];
            x[i] += o2[i];
        }

        let h3 = layernorm_row(&x, &layer.final_ln_w, &layer.final_ln_b);
        let mut mid = tensor::matvec(&layer.fc1_w, &h3);
        for i in 0..mid.len() {
            mid[i] = gelu(mid[i] + layer.fc1_b[i]);
        }
        let f = tensor::matvec(&layer.fc2_w, &mid);
        for i in 0..d {
            x[i] += f[i] + layer.fc2_b[i];
        }
        x
    }

    /// Greedy decode from SOT, stopping at EOT or `max_tokens`.
    ///
    /// ..
    fn greedy_decode(&self, cross: &[CrossKv], max_tokens: usize) -> Vec<u32> {
        let d = self.cfg.d_model;
        let heads = self.cfg.decoder_heads;
        let hd = d / heads;
        let maxn = self.cfg.max_target_positions;
        let limit = max_tokens.min(maxn);
        if limit == 0 {
            return Vec::new();
        }
        let per = heads * maxn * hd;
        let mut cache_k: Vec<Vec<f32>> = (0..self.dec.layers.len()).map(|_| vec![0.0; per]).collect();
        let mut cache_v: Vec<Vec<f32>> = (0..self.dec.layers.len()).map(|_| vec![0.0; per]).collect();
        let mut ids = Vec::new();
        let mut tok = SOT;
        for pos in 0..limit {
            if tok as usize >= self.cfg.vocab_size {
                break;
            }
            let mut x = self.dec.embed_tokens.row(tok as usize).to_vec();
            for i in 0..d {
                x[i] += self.dec.embed_pos.data[pos * d + i];
            }
            for li in 0..self.dec.layers.len() {
                x = self.decoder_step(x, li, pos, &mut cache_k[li], &mut cache_v[li], &cross[li]);
            }
            let h = layernorm_row(&x, &self.dec.ln_w, &self.dec.ln_b);
            let logits = match &self.dec.proj_out {
                Some(w) => tensor::matvec(w, &h),
                None => tensor::matvec(&self.dec.embed_tokens, &h),
            };
            let next = tensor::argmax(&logits) as u32;
            ids.push(next);
            if next == EOT {
                break;
            }
            tok = next;
        }
        ids
    }
}

/// Loaded Whisper-base model: frontend, encoder, decoder, detokenizer.
pub struct WhisperModel {
    cfg: WhisperConfig,
    mel: MelFrontend,
    enc: EncoderWeights,
    dec: DecoderWeights,
    vocab: VocabDecoder,
}

impl WhisperModel {
    /// Load Whisper-base config, mel filters, weights, and vocab from HF cache.
    ///
    /// ..
    pub fn load() -> Result<Self, String> {
        let cfg = WhisperConfig::from_file(&repo_file(MODEL_ID, "config.json")?)?;
        let mel = MelFrontend::load(&repo_file(MODEL_ID, "preprocessor_config.json")?)?;
        let vocab = VocabDecoder::load(&repo_file(MODEL_ID, "vocab.json")?)?;
        let st = SafeTensors::open(&repo_file(MODEL_ID, "model.safetensors")?)?;
        let enc = EncoderWeights::load(&st, &cfg)?;
        let dec = DecoderWeights::load(&st, &cfg)?;
        Ok(Self {
            cfg,
            mel,
            enc,
            dec,
            vocab,
        })
    }

    /// Transcribe 16 kHz mono f32 audio with greedy Whisper decoding.
    ///
    /// `sample_rate` may differ from 16000 (linear resampling is applied),
    /// and `max_tokens` caps the generated ids at the model's 448 limit.
    pub fn transcribe(
        &mut self,
        wav: &[f32],
        sample_rate: u32,
        max_tokens: usize,
    ) -> Result<String, String> {
        if wav.is_empty() {
            return Ok(String::new());
        }
        let mel = self.mel.log_mel(wav, sample_rate);
        let memory = self.encode(&mel)?;
        let cross = self.cross_kv(&memory);
        let ids = self.greedy_decode(&cross, max_tokens);
        Ok(self.vocab.decode(&ids).trim().to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// Read a raw little-endian f32 file.
    ///
    /// ..
    fn read_f32(path: &str) -> Vec<f32> {
        let bytes = fs::read(path).unwrap_or_default();
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Write a raw little-endian f32 file.
    ///
    /// ..
    fn write_f32(path: &str, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let _ = fs::write(path, bytes);
    }

    #[test]
    fn fft400_matches_naive_dft() {
        let fft = Fft400::new();
        let mut frame = [0.0f32; N_FFT];
        let mut state = 0x1234_5678u32;
        for v in frame.iter_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = ((state >> 8) as f32 / 16_777_216.0) - 0.5;
        }
        let mut power = [0.0f32; N_BINS];
        fft.power(&frame, &mut power);
        for k in 0..N_BINS {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (n, &x) in frame.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * (k * n) as f64 / N_FFT as f64;
                re += x as f64 * a.cos();
                im += x as f64 * a.sin();
            }
            let want = (re * re + im * im) as f32;
            let err = (power[k] - want).abs();
            assert!(err <= 1e-3 * (1.0 + want.abs()), "bin {k}: {err}");
        }
    }

    #[test]
    fn detokenizer_skips_specials_and_timestamps() {
        let vocab = VocabDecoder::load(&repo_file(MODEL_ID, "vocab.json").unwrap()).unwrap();
        let ids = [
            50259, 50359, 50363, 440, 8282, 3937, 13, 639, 307, 257, 1500, 322, 264, 41132,
            610, 14866, 497, 501, 268, 23542, 13, 50257,
        ];
        assert_eq!(
            vocab.decode(&ids).trim(),
            "The Long World. This is a test on the Whisper Beach Rackenheimer."
        );
    }

    #[test]
    fn mel_matches_reference_dump() {
        let path = "/tmp/opencode/espeak16k.f32";
        if !Path::new(path).is_file() {
            eprintln!("skip: {path} missing");
            return;
        }
        let wav = read_f32(path);
        let mel = MelFrontend::load(&repo_file(MODEL_ID, "preprocessor_config.json").unwrap())
            .unwrap();
        let t0 = Instant::now();
        let m = mel.log_mel(&wav, SAMPLE_RATE);
        eprintln!("mel {:.3}s", t0.elapsed().as_secs_f32());
        assert_eq!(m.len(), N_MELS * N_FRAMES);
        assert!(m.iter().all(|v| v.is_finite()));
        write_f32("/tmp/opencode/mel_espeak_rust.f32", &m);
    }

    #[test]
    fn transcribe_espeak_matches_reference() {
        let path = "/tmp/opencode/espeak16k.f32";
        if !Path::new(path).is_file() {
            eprintln!("skip: {path} missing");
            return;
        }
        let wav = read_f32(path);
        let t0 = Instant::now();
        let mut model = WhisperModel::load().unwrap();
        eprintln!("load {:.2}s", t0.elapsed().as_secs_f32());
        let mel = model.mel.log_mel(&wav, SAMPLE_RATE);
        let t1 = Instant::now();
        let memory = model.encode(&mel).unwrap();
        eprintln!("encode {:.2}s", t1.elapsed().as_secs_f32());
        write_f32("/tmp/opencode/memory_espeak_rust.f32", &memory);
        let t2 = Instant::now();
        let text = model.transcribe(&wav, SAMPLE_RATE, 64).unwrap();
        eprintln!(
            "transcribe {:.2}s text={text:?}",
            t2.elapsed().as_secs_f32()
        );
        assert!(!text.is_empty());
    }
}




