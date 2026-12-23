//! Qwen3 small LLM forward pass over cached HuggingFace safetensors.
//!
//! Loads `Qwen/Qwen3-0.6B` from the shared HF cache, runs RMSNorm + RoPE +
//! SwiGLU decode with a KV cache and greedy/temperature sampling.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

use crate::hf;
use crate::safetensors::SafeTensors;
use crate::tensor::{self, Mat};
use crate::tokenizer::{Pattern, Tokenizer};

/// HuggingFace repo id for the small local Qwen model.
pub const MODEL_ID: &str = "Qwen/Qwen3-0.6B";

const EOS_IM_END: u32 = 151645;
const EOS_EOT: u32 = 151643;

/// Model hyper-parameters parsed from `config.json`.
#[derive(Clone)]
pub struct QwenConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub vocab_size: usize,
}

fn read_u64(v: &Value, key: &str, default: Option<u64>) -> Result<usize, String> {
    /// Read an unsigned integer field from config JSON.
    /// ..
    match v.get(key).and_then(|x| x.as_u64()).or(default) {
        Some(n) => Ok(n as usize),
        None => Err(format!("config missing {key}")),
    }
}

impl QwenConfig {
    /// Parse the Qwen3 config JSON from disk.
    /// ..
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let v: Value = serde_json::from_str(&text).map_err(|e| format!("config json: {e}"))?;
        let hidden_size = read_u64(&v, "hidden_size", None)?;
        let num_attention_heads = read_u64(&v, "num_attention_heads", None)?;
        let head_dim = read_u64(
            &v,
            "head_dim",
            Some((hidden_size / num_attention_heads) as u64),
        )?;
        Ok(Self {
            hidden_size,
            intermediate_size: read_u64(&v, "intermediate_size", None)?,
            num_hidden_layers: read_u64(&v, "num_hidden_layers", None)?,
            num_attention_heads,
            num_key_value_heads: read_u64(&v, "num_key_value_heads", None)?,
            head_dim,
            rms_norm_eps: v
                .get("rms_norm_eps")
                .and_then(|x| x.as_f64())
                .unwrap_or(1e-6) as f32,
            rope_theta: v
                .get("rope_theta")
                .and_then(|x| x.as_f64())
                .unwrap_or(1_000_000.0) as f32,
            tie_word_embeddings: v
                .get("tie_word_embeddings")
                .and_then(|x| x.as_bool())
                .unwrap_or(true),
            vocab_size: read_u64(&v, "vocab_size", None)?,
        })
    }
}

struct LayerWeights {
    input_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q_proj: Mat,
    k_proj: Mat,
    v_proj: Mat,
    o_proj: Mat,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gate_proj: Mat,
    up_proj: Mat,
    down_proj: Mat,
}

/// Loaded Qwen3 model with reusable KV cache.
pub struct QwenModel {
    cfg: QwenConfig,
    tokenizer: Tokenizer,
    layers: Vec<LayerWeights>,
    embed: Mat,
    lm_head: Option<Mat>,
    final_norm: Vec<f32>,
    kv_k: Vec<Vec<f32>>,
    kv_v: Vec<Vec<f32>>,
    seq_len: usize,
}

/// Resolve a repo file from the HF cache, downloading it keylessly if absent.
/// ..
fn repo_file(repo: &str, name: &str) -> Result<PathBuf, String> {
    if let Some(p) = hf::resolve_cached(repo, name) {
        return Ok(p);
    }
    hf::ensure_file(repo, name)
}

/// Load only the Qwen tokenizer from the shared cache.
/// ..
pub fn load_tokenizer() -> Result<Tokenizer, String> {
    let path = repo_file(MODEL_ID, "tokenizer.json")?;
    Tokenizer::from_file(&path, Pattern::Qwen)
}

impl QwenModel {
    /// Load all Qwen3 weights from the shared HF cache into memory.
    /// ..
    pub fn load() -> Result<Self, String> {
        let cfg_path = repo_file(MODEL_ID, "config.json")?;
        let cfg = QwenConfig::from_file(&cfg_path)?;
        let tokenizer = load_tokenizer()?;
        let weights_path = repo_file(MODEL_ID, "model.safetensors")?;
        let st = SafeTensors::open(&weights_path)?;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            layers.push(LayerWeights {
                input_norm: st.read_f32(&format!("{p}.input_layernorm.weight"))?,
                post_norm: st.read_f32(&format!("{p}.post_attention_layernorm.weight"))?,
                q_proj: st.read_mat(&format!("{p}.self_attn.q_proj.weight"), q_dim, h)?,
                k_proj: st.read_mat(&format!("{p}.self_attn.k_proj.weight"), kv_dim, h)?,
                v_proj: st.read_mat(&format!("{p}.self_attn.v_proj.weight"), kv_dim, h)?,
                o_proj: st.read_mat(&format!("{p}.self_attn.o_proj.weight"), h, q_dim)?,
                q_norm: st.read_f32(&format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: st.read_f32(&format!("{p}.self_attn.k_norm.weight"))?,
                gate_proj: st.read_mat(
                    &format!("{p}.mlp.gate_proj.weight"),
                    cfg.intermediate_size,
                    h,
                )?,
                up_proj: st.read_mat(
                    &format!("{p}.mlp.up_proj.weight"),
                    cfg.intermediate_size,
                    h,
                )?,
                down_proj: st.read_mat(
                    &format!("{p}.mlp.down_proj.weight"),
                    h,
                    cfg.intermediate_size,
                )?,
            });
        }
        let embed = st.read_mat("model.embed_tokens.weight", cfg.vocab_size, h)?;
        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(st.read_mat("lm_head.weight", cfg.vocab_size, h)?)
        };
        let final_norm = st.read_f32("model.norm.weight")?;
        let n = cfg.num_hidden_layers;
        Ok(Self {
            cfg,
            tokenizer,
            layers,
            embed,
            lm_head,
            final_norm,
            kv_k: vec![Vec::new(); n],
            kv_v: vec![Vec::new(); n],
            seq_len: 0,
        })
    }
}

impl QwenModel {
    /// Clear the per-layer KV cache before a new generation.
    /// ..
    fn reset_cache(&mut self) {
        for v in self.kv_k.iter_mut() {
            v.clear();
        }
        for v in self.kv_v.iter_mut() {
            v.clear();
        }
        self.seq_len = 0;
    }

    /// Run one decode step for `token` and return next-token logits.
    /// ..
    fn forward(&mut self, token: u32) -> Vec<f32> {
        let cfg = &self.cfg;
        let hsize = cfg.hidden_size;
        let n_heads = cfg.num_attention_heads;
        let kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;
        let kv_dim = kv_heads * head_dim;
        let eps = cfg.rms_norm_eps;
        let pos = self.seq_len;
        self.seq_len += 1;
        let mut x = self.embed.row(token as usize).to_vec();
        let (cos, sin) = tensor::rope_tables(pos, head_dim, cfg.rope_theta);
        for li in 0..self.layers.len() {
            let layer = &self.layers[li];
            let h = tensor::rmsnorm(&x, &layer.input_norm, eps);
            let mut q = tensor::matvec(&layer.q_proj, &h);
            let mut k = tensor::matvec(&layer.k_proj, &h);
            let v = tensor::matvec(&layer.v_proj, &h);
            for head in 0..n_heads {
                let off = head * head_dim;
                let normed = tensor::rmsnorm(&q[off..off + head_dim], &layer.q_norm, eps);
                q[off..off + head_dim].copy_from_slice(&normed);
            }
            for head in 0..kv_heads {
                let off = head * head_dim;
                let normed = tensor::rmsnorm(&k[off..off + head_dim], &layer.k_norm, eps);
                k[off..off + head_dim].copy_from_slice(&normed);
            }
            tensor::apply_rope(&mut q, &cos, &sin, head_dim);
            tensor::apply_rope(&mut k, &cos, &sin, head_dim);
            let kcache = &mut self.kv_k[li];
            let vcache = &mut self.kv_v[li];
            kcache.extend_from_slice(&k);
            vcache.extend_from_slice(&v);
            let seq = kcache.len() / kv_dim;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let mut attn = vec![0.0f32; n_heads * head_dim];
            for head in 0..n_heads {
                let kv_h = head * kv_heads / n_heads;
                let qoff = head * head_dim;
                let mut scores = vec![0.0f32; seq];
                for p in 0..seq {
                    let koff = p * kv_dim + kv_h * head_dim;
                    let mut s = 0.0f32;
                    for d in 0..head_dim {
                        s += q[qoff + d] * kcache[koff + d];
                    }
                    scores[p] = s * scale;
                }
                tensor::softmax_in_place(&mut scores);
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for p in 0..seq {
                        acc += scores[p] * vcache[p * kv_dim + kv_h * head_dim + d];
                    }
                    attn[qoff + d] = acc;
                }
            }
            let o = tensor::matvec(&layer.o_proj, &attn);
            for i in 0..hsize {
                x[i] += o[i];
            }
            let h2 = tensor::rmsnorm(&x, &layer.post_norm, eps);
            let gate = tensor::matvec(&layer.gate_proj, &h2);
            let up = tensor::matvec(&layer.up_proj, &h2);
            let mut act = vec![0.0f32; gate.len()];
            for i in 0..gate.len() {
                act[i] = tensor::silu(gate[i]) * up[i];
            }
            let down = tensor::matvec(&layer.down_proj, &act);
            for i in 0..hsize {
                x[i] += down[i];
            }
        }
        let h = tensor::rmsnorm(&x, &self.final_norm, eps);
        match &self.lm_head {
            Some(head) => tensor::matvec(head, &h),
            None => tensor::matvec(&self.embed, &h),
        }
    }

    /// Generate an assistant reply for one user prompt with greedy or sampled decoding.
    /// ..
    pub fn generate(
        &mut self,
        prompt: &str,
        system: Option<&str>,
        max_tokens: usize,
        temperature: f32,
        no_think: bool,
    ) -> Result<String, String> {
        let text = format_chat(system, prompt, no_think);
        let prompt_ids = self.tokenizer.encode(&text, true);
        let ids = self.generate_ids(&prompt_ids, max_tokens, temperature)?;
        Ok(self.tokenizer.decode(&ids, true))
    }

    /// Encode text with the Qwen tokenizer (special tokens optional).
    /// ..
    pub fn encode_text(&self, text: &str, add_special: bool) -> Vec<u32> {
        self.tokenizer.encode(text, add_special)
    }

    /// Decode token ids with the Qwen tokenizer.
    /// ..
    pub fn decode_ids(&self, ids: &[u32], skip_special: bool) -> String {
        self.tokenizer.decode(ids, skip_special)
    }

    /// Generate token ids from prompt ids with greedy or sampled decoding.
    /// ..
    pub fn generate_ids(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: usize,
        temperature: f32,
    ) -> Result<Vec<u32>, String> {
        if prompt_ids.is_empty() {
            return Err("empty prompt".to_string());
        }
        self.reset_cache();
        let mut logits = Vec::new();
        for &t in prompt_ids {
            logits = self.forward(t);
        }
        let mut rng = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9e37_79b9_7f4a_7c15)
            | 1;
        let mut out_ids = Vec::new();
        for _ in 0..max_tokens {
            let next = sample(&logits, temperature, &mut rng);
            if next == EOS_IM_END || next == EOS_EOT {
                break;
            }
            out_ids.push(next);
            logits = self.forward(next);
        }
        Ok(out_ids)
    }
}

/// Apply Qwen3 chat template around one user prompt.
/// ..
pub fn format_chat(system: Option<&str>, user: &str, no_think: bool) -> String {
    let mut out = String::new();
    if let Some(sys) = system {
        if !sys.is_empty() {
            out.push_str("<|im_start|>system\n");
            out.push_str(sys);
            out.push_str("<|im_end|>\n");
        }
    }
    out.push_str("<|im_start|>user\n");
    out.push_str(user);
    out.push_str("<|im_end|>\n<|im_start|>assistant\n");
    if no_think {
        out.push_str("<think>\n\n</think>\n\n");
    }
    out
}

/// Pick the next token from logits using greedy or temperature sampling.
/// ..
fn sample(logits: &[f32], temperature: f32, rng: &mut u64) -> u32 {
    if temperature <= 0.0 {
        return tensor::argmax(logits) as u32;
    }
    let inv = 1.0 / temperature;
    let mut probs: Vec<f32> = logits.iter().map(|&v| v * inv).collect();
    tensor::softmax_in_place(&mut probs);
    let mut r = *rng;
    r ^= r << 13;
    r ^= r >> 7;
    r ^= r << 17;
    *rng = r;
    let u = (r >> 11) as f32 / ((1u64 << 53) as f32);
    let mut cum = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        cum += p;
        if cum >= u {
            return i as u32;
        }
    }
    probs.len().saturating_sub(1) as u32
}
