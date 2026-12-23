//! Pure-Rust Bonsai 2 27B (Qwen3.5 hybrid) GGUF inference.
//!
//! Reads the Prism PTQ1_0 GGUF directly: GGUF v3 metadata, embedded GPT-2
//! tokenizer, mmap weights, ternary dequant on the fly, Qwen3.5 full-attention
//! and Gated-DeltaNet layers, and Prism's folded Hadamard basis. CPU only,
//! std threads, no C/C++ linkage. Public API: `BonsaiModel::load` and
//! `BonsaiModel::generate`; used by the inference coordinator.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::hf;

const REPO: &str = "prism-ml/Ternary-Bonsai-2-27B-gguf";
const MODEL_FILE: &str = "Ternary-Bonsai-2-27B-PTQ1_0.gguf";
const HADAMARD_BLOCK: usize = 1024;
const MAX_CTX: usize = 2048;

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;

extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

struct Mmap {
    ptr: *mut u8,
    len: usize,
}

impl Mmap {
    fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let len = file
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len() as usize;
        if len == 0 {
            return Err(format!("empty file: {}", path.display()));
        }
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr.is_null() || ptr == usize::MAX as *mut c_void {
            return Err(format!("mmap failed: {}", path.display()));
        }
        Ok(Self {
            ptr: ptr as *mut u8,
            len,
        })
    }

    fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        unsafe {
            munmap(self.ptr as *mut c_void, self.len);
        }
    }
}

unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

#[derive(Debug, Clone)]
enum Val {
    U(u64),
    I(i64),
    F(f64),
    S(String),
    A(Vec<Val>),
}

impl Val {
    fn u(&self) -> Option<u64> {
        match self {
            Val::U(v) => Some(*v),
            Val::I(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    fn i(&self) -> Option<i64> {
        match self {
            Val::I(v) => Some(*v),
            Val::U(v) => Some(*v as i64),
            _ => None,
        }
    }

    fn f(&self) -> Option<f64> {
        match self {
            Val::F(v) => Some(*v),
            Val::U(v) => Some(*v as f64),
            Val::I(v) => Some(*v as f64),
            _ => None,
        }
    }

    fn s(&self) -> Option<&str> {
        match self {
            Val::S(v) => Some(v),
            _ => None,
        }
    }

    fn a(&self) -> Option<&[Val]> {
        match self {
            Val::A(v) => Some(v),
            _ => None,
        }
    }
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn need(&self, n: usize) -> Result<(), String> {
        if self.pos + n > self.b.len() {
            return Err(format!(
                "gguf truncated at {} (need {}, len {})",
                self.pos,
                n,
                self.b.len()
            ));
        }
        Ok(())
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        self.need(n)?;
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn i8(&mut self) -> Result<i8, String> {
        Ok(self.u8()? as i8)
    }

    fn i16(&mut self) -> Result<i16, String> {
        Ok(self.u16()? as i16)
    }

    fn i32(&mut self) -> Result<i32, String> {
        Ok(self.u32()? as i32)
    }

    fn i64(&mut self) -> Result<i64, String> {
        Ok(self.u64()? as i64)
    }

    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()? as usize;
        if n > self.b.len() {
            return Err("gguf string length out of range".into());
        }
        let b = self.take(n)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }

    fn value(&mut self, t: u32) -> Result<Val, String> {
        match t {
            0 => Ok(Val::U(self.u8()? as u64)),
            1 => Ok(Val::I(self.i8()? as i64)),
            2 => Ok(Val::U(self.u16()? as u64)),
            3 => Ok(Val::I(self.i16()? as i64)),
            4 => Ok(Val::U(self.u32()? as u64)),
            5 => Ok(Val::I(self.i32()? as i64)),
            6 => Ok(Val::F(self.f32()? as f64)),
            7 => Ok(Val::U(self.u8()? as u64)),
            8 => Ok(Val::S(self.string()?)),
            9 | 20 | 21 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                if n > 20_000_000 {
                    return Err(format!("gguf array too large: {n}"));
                }
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    out.push(self.value(et)?);
                }
                Ok(Val::A(out))
            }
            10 => Ok(Val::U(self.u64()?)),
            11 => Ok(Val::I(self.i64()?)),
            12 => Ok(Val::F(self.f64()?)),
            _ => Err(format!("unsupported gguf value type {t}")),
        }
    }
}

#[derive(Debug)]
struct TensorInfo {
    dims: Vec<usize>,
    dtype: u32,
    offset: usize,
}

impl TensorInfo {
    fn ne0(&self) -> usize {
        self.dims.first().copied().unwrap_or(0)
    }

    fn rows(&self) -> usize {
        self.dims.iter().skip(1).product::<usize>().max(1)
    }

    fn row_bytes(&self) -> usize {
        match self.dtype {
            0 => self.ne0() * 4,
            30 => self.ne0() * 2,
            143 => (self.ne0() / 128) * 28,
            _ => 0,
        }
    }

    fn nbytes(&self) -> usize {
        self.row_bytes() * self.rows()
    }
}

struct Gguf {
    mmap: Mmap,
    kv: HashMap<String, Val>,
    tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
    data_start: usize,
}

impl Gguf {
    fn parse(path: &Path) -> Result<Self, String> {
        let mmap = Mmap::open(path)?;
        let mut r = Reader {
            b: mmap.bytes(),
            pos: 0,
        };
        if r.take(4)? != b"GGUF" {
            return Err("not a GGUF file".into());
        }
        let version = r.u32()?;
        if version < 2 {
            return Err(format!("unsupported GGUF version {version}"));
        }
        let n_tensors = r.u64()? as usize;
        let n_kv = r.u64()? as usize;
        if n_tensors > 100_000 || n_kv > 1_000_000 {
            return Err("implausible gguf counts".into());
        }
        let mut kv = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let k = r.string()?;
            let t = r.u32()?;
            let v = r.value(t)?;
            kv.insert(k, v);
        }
        let mut tensors = Vec::with_capacity(n_tensors);
        let mut index = HashMap::with_capacity(n_tensors);
        for i in 0..n_tensors {
            let name = r.string()?;
            let nd = r.u32()? as usize;
            if nd > 8 {
                return Err(format!("tensor {name} has {nd} dims"));
            }
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(r.u64()? as usize);
            }
            let dtype = r.u32()?;
            let offset = r.u64()? as usize;
            index.insert(name, i);
            tensors.push(TensorInfo {
                dims,
                dtype,
                offset,
            });
        }
        let align = kv
            .get("general.alignment")
            .and_then(|v| v.u())
            .unwrap_or(32) as usize;
        let align = align.max(1);
        let data_start = (r.pos + align - 1) / align * align;
        if data_start > mmap.len {
            return Err("gguf data offset past end".into());
        }
        Ok(Self {
            mmap,
            kv,
            tensors,
            index,
            data_start,
        })
    }

    fn kv(&self, k: &str) -> Result<&Val, String> {
        self.kv.get(k).ok_or_else(|| format!("missing gguf key {k}"))
    }

    fn kv_u(&self, k: &str) -> Result<u64, String> {
        self.kv(k)?
            .u()
            .ok_or_else(|| format!("gguf key {k} is not unsigned"))
    }

    fn kv_f(&self, k: &str) -> Result<f64, String> {
        self.kv(k)?
            .f()
            .ok_or_else(|| format!("gguf key {k} is not numeric"))
    }

    fn kv_s(&self, k: &str) -> Result<&str, String> {
        self.kv(k)?
            .s()
            .ok_or_else(|| format!("gguf key {k} is not a string"))
    }

    fn kv_a(&self, k: &str) -> Result<&[Val], String> {
        self.kv(k)?
            .a()
            .ok_or_else(|| format!("gguf key {k} is not an array"))
    }

    fn arr_strings(&self, k: &str) -> Result<Vec<String>, String> {
        let mut out = Vec::new();
        for v in self.kv_a(k)? {
            out.push(v.s().ok_or_else(|| format!("{k}: non-string"))?.to_string());
        }
        Ok(out)
    }

    fn arr_u32(&self, k: &str) -> Result<Vec<u32>, String> {
        let mut out = Vec::new();
        for v in self.kv_a(k)? {
            out.push(v.u().ok_or_else(|| format!("{k}: non-uint"))? as u32);
        }
        Ok(out)
    }

    fn arr_i32(&self, k: &str) -> Result<Vec<i32>, String> {
        let mut out = Vec::new();
        for v in self.kv_a(k)? {
            out.push(v.i().ok_or_else(|| format!("{k}: non-int"))? as i32);
        }
        Ok(out)
    }

    fn tid(&self, name: &str) -> Result<usize, String> {
        self.index
            .get(name)
            .copied()
            .ok_or_else(|| format!("missing tensor {name}"))
    }

    fn bytes(&self, id: usize) -> &[u8] {
        let t = &self.tensors[id];
        let start = self.data_start + t.offset;
        let end = start + t.nbytes();
        &self.mmap.bytes()[start..end]
    }

    fn f32_tensor(&self, id: usize) -> Result<Vec<f32>, String> {
        let t = &self.tensors[id];
        let n = t.ne0() * t.rows();
        let b = self.bytes(id);
        match t.dtype {
            0 => {
                let mut out = Vec::with_capacity(n);
                for c in b.chunks_exact(4) {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                Ok(out)
            }
            30 => {
                let mut out = Vec::with_capacity(n);
                for c in b.chunks_exact(2) {
                    out.push(f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16));
                }
                Ok(out)
            }
            _ => Err(format!("tensor {id}: unsupported f32 dtype {}", t.dtype)),
        }
    }
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

struct BonsaiTokenizer {
    tokens: Vec<String>,
    types: Vec<u32>,
    vocab: HashMap<String, u32>,
    merges: HashMap<String, u32>,
    specials: Vec<(String, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    eos: u32,
    im_end: u32,
}

impl BonsaiTokenizer {
    fn from_gguf(g: &Gguf) -> Result<Self, String> {
        if g.kv_s("tokenizer.ggml.model")? != "gpt2" {
            return Err("only gpt2 tokenizer is supported".into());
        }
        let tokens = g.arr_strings("tokenizer.ggml.tokens")?;
        let types = g.arr_u32("tokenizer.ggml.token_type")?;
        if tokens.len() != types.len() {
            return Err("token/token_type length mismatch".into());
        }
        let merges_raw = g.arr_strings("tokenizer.ggml.merges")?;
        let mut vocab = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            vocab.insert(t.clone(), i as u32);
        }
        let mut merges = HashMap::with_capacity(merges_raw.len());
        for (rank, m) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                merges.insert(format!("{a}\u{0}{b}"), rank as u32);
            }
        }
        let mut specials = Vec::new();
        for (i, t) in tokens.iter().enumerate() {
            let ty = types[i];
            if ty == 3 || ty == 4 {
                specials.push((t.clone(), i as u32));
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let (byte_to_char, char_to_byte) = byte_tables();
        let eos = g.kv_u("tokenizer.ggml.eos_token_id")? as u32;
        let im_end = vocab.get("<|im_end|>").copied().unwrap_or(eos);
        Ok(Self {
            tokens,
            types,
            vocab,
            merges,
            specials,
            byte_to_char,
            char_to_byte,
            eos,
            im_end,
        })
    }

    #[cfg(test)]
    fn token(&self, id: u32) -> &str {
        self.tokens.get(id as usize).map(|s| s.as_str()).unwrap_or("")
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut plain = String::new();
        let mut i = 0usize;
        while i < text.len() {
            let rest = &text[i..];
            let mut hit: Option<(usize, u32)> = None;
            for (s, id) in &self.specials {
                if rest.starts_with(s.as_str()) {
                    hit = Some((s.len(), *id));
                    break;
                }
            }
            if let Some((n, id)) = hit {
                self.encode_plain(&plain, &mut out);
                plain.clear();
                out.push(id);
                i += n;
            } else {
                let ch = rest.chars().next().unwrap();
                plain.push(ch);
                i += ch.len_utf8();
            }
        }
        self.encode_plain(&plain, &mut out);
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for piece in self.pretokenize(text) {
            self.bpe(&piece, out);
        }
    }

    fn pretokenize(&self, text: &str) -> Vec<String> {
        let ch: Vec<char> = text.chars().collect();
        let n = ch.len();
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < n {
            if ch[i] == '\'' && i + 1 < n {
                let c1 = ch[i + 1].to_ascii_lowercase();
                let mut len = 0usize;
                if i + 2 < n {
                    let c2 = ch[i + 2].to_ascii_lowercase();
                    if (c1 == 'r' && c2 == 'e')
                        || (c1 == 'v' && c2 == 'e')
                        || (c1 == 'l' && c2 == 'l')
                    {
                        len = 3;
                    }
                }
                if len == 0 && matches!(c1, 's' | 't' | 'm' | 'd') {
                    len = 2;
                }
                if len > 0 {
                    out.push(ch[i..i + len].iter().collect());
                    i += len;
                    continue;
                }
            }
            let is_word = |c: char| is_letter(c) || is_mark(c);
            let mut j = i;
            if !matches!(ch[i], '\r' | '\n') && !is_letter(ch[i]) && !is_number(ch[i]) {
                if i + 1 < n && is_word(ch[i + 1]) {
                    j = i + 1;
                }
            }
            let run_start = j;
            while j < n && is_word(ch[j]) {
                j += 1;
            }
            if j > run_start {
                out.push(ch[i..j].iter().collect());
                i = j;
                continue;
            }
            if is_number(ch[i]) {
                out.push(ch[i].to_string());
                i += 1;
                continue;
            }
            let mut j = i;
            if ch[i] == ' ' && i + 1 < n && is_symbol(ch[i + 1]) {
                j = i + 1;
            }
            if j < n && is_symbol(ch[j]) {
                while j < n && is_symbol(ch[j]) {
                    j += 1;
                }
                while j < n && matches!(ch[j], '\r' | '\n') {
                    j += 1;
                }
                out.push(ch[i..j].iter().collect());
                i = j;
                continue;
            }
            if is_space(ch[i]) {
                let mut j = i;
                while j < n && is_space(ch[j]) {
                    j += 1;
                }
                let mut last_nl = None;
                for (k, &c) in ch.iter().enumerate().take(j).skip(i) {
                    if c == '\n' || c == '\r' {
                        last_nl = Some(k);
                    }
                }
                if let Some(k) = last_nl {
                    out.push(ch[i..=k].iter().collect());
                    i = k + 1;
                } else {
                    out.push(ch[i..j].iter().collect());
                    i = j;
                }
                continue;
            }
            out.push(ch[i].to_string());
            i += 1;
        }
        out
    }

    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        let mut syms: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();
        while syms.len() > 1 {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..syms.len() - 1 {
                let key = format!("{}\u{0}{}", syms[i], syms[i + 1]);
                if let Some(&rank) = self.merges.get(&key) {
                    if best.map(|(_, r)| rank < r).unwrap_or(true) {
                        best = Some((i, rank));
                    }
                }
            }
            let Some((at, _)) = best else { break };
            let a = syms[at].clone();
            let b = syms[at + 1].clone();
            let mut merged = Vec::with_capacity(syms.len() - 1);
            let mut i = 0usize;
            while i < syms.len() {
                if i + 1 < syms.len() && syms[i] == a && syms[i + 1] == b {
                    merged.push(format!("{}{}", syms[i], syms[i + 1]));
                    i += 2;
                } else {
                    merged.push(syms[i].clone());
                    i += 1;
                }
            }
            syms = merged;
        }
        for s in syms {
            if let Some(&id) = self.vocab.get(&s) {
                out.push(id);
            } else {
                for c in s.chars() {
                    if let Some(&id) = self.vocab.get(&c.to_string()) {
                        out.push(id);
                    }
                }
            }
        }
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let idx = id as usize;
            if idx >= self.tokens.len() {
                continue;
            }
            let ty = self.types[idx];
            if ty == 3 || ty == 4 {
                continue;
            }
            for c in self.tokens[idx].chars() {
                if let Some(&b) = self.char_to_byte.get(&c) {
                    bytes.push(b);
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn is_mark(c: char) -> bool {
    let u = c as u32;
    (0x0300..=0x036F).contains(&u)
        || (0x0483..=0x0489).contains(&u)
        || (0x0591..=0x05BD).contains(&u)
        || (0x0610..=0x061A).contains(&u)
        || (0x064B..=0x065F).contains(&u)
        || (0x0900..=0x0903).contains(&u)
        || (0x093A..=0x094F).contains(&u)
        || (0x0E31..=0x0E3A).contains(&u)
        || (0x1AB0..=0x1AFF).contains(&u)
        || (0x1DC0..=0x1DFF).contains(&u)
        || (0x20D0..=0x20FF).contains(&u)
        || (0xFE20..=0xFE2F).contains(&u)
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic() && !is_mark(c)
}

fn is_number(c: char) -> bool {
    c.is_numeric()
}

fn is_space(c: char) -> bool {
    c.is_whitespace()
}

fn is_symbol(c: char) -> bool {
    !is_space(c) && !is_letter(c) && !is_mark(c) && !is_number(c)
}

fn byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs = Vec::new();
    for b in 0u32..256 {
        if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
            bs.push(b as u8);
        }
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&(b as u8)) {
            bs.push(b as u8);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::new();
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap_or('\0');
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

// ---------------------------------------------------------------------------
// Model structures
// ---------------------------------------------------------------------------

struct Config {
    n_layer: usize,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_rot: usize,
    freq_base: f32,
    eps: f32,
    conv_k: usize,
    d_state: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_inner: usize,
    vocab: usize,
    full_interval: usize,
}

struct Layer {
    is_full: bool,
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    wqkv: usize,
    wz: usize,
    wssm_out: usize,
    conv_w: Vec<f32>,
    dt_bias: Vec<f32>,
    ssm_a: Vec<f32>,
    beta_w: usize,
    alpha_w: usize,
    ssm_norm: Vec<f32>,
    w_ffn_gate: usize,
    w_ffn_up: usize,
    w_ffn_down: usize,
}

struct Cache {
    pos: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    conv: Vec<Vec<f32>>,
    ssm: Vec<Vec<f32>>,
}

pub struct BonsaiModel {
    gguf: Gguf,
    cfg: Config,
    tok: BonsaiTokenizer,
    layers: Vec<Layer>,
    tok_embd: usize,
    output: usize,
    output_norm: Vec<f32>,
    signs: HashMap<usize, Vec<f32>>,
    cache: Cache,
    threads: usize,
}

impl BonsaiModel {
    /// Loads the Bonsai 2 27B PTQ1_0 GGUF.
    ///
    /// `packing` is `"ptq1_0"` (default) or a direct path to a `.gguf` file.
    /// ..
    pub fn load(packing: &str) -> Result<Self, String> {
        let p = packing.trim();
        let path = if p.ends_with(".gguf") && Path::new(p).is_file() {
            PathBuf::from(p)
        } else {
            let file = match p.to_ascii_lowercase().as_str() {
                "" | "ptq1_0" | "ptq1" => MODEL_FILE,
                "pq2_0" | "pq2" => {
                    return Err("PQ2_0 packing is not implemented; use ptq1_0".into())
                }
                other => return Err(format!("unknown packing '{other}'")),
            };
            hf::resolve_cached(REPO, file).ok_or_else(|| {
                format!("cached GGUF not found for {REPO}/{file}; download it first")
            })?
        };
        Self::load_path(&path)
    }

    /// Loads a Bonsai GGUF from an explicit path.
    ///
    /// Validates metadata, tensor types, and Prism folded-weight coverage.
    /// ..
    pub fn load_path(path: &Path) -> Result<Self, String> {
        let gguf = Gguf::parse(path)?;
        if gguf.kv_s("general.architecture")? != "qwen35" {
            return Err("not a qwen35 GGUF".into());
        }
        let cfg = Config {
            n_layer: gguf.kv_u("qwen35.block_count")? as usize,
            n_embd: gguf.kv_u("qwen35.embedding_length")? as usize,
            n_ff: gguf.kv_u("qwen35.feed_forward_length")? as usize,
            n_head: gguf.kv_u("qwen35.attention.head_count")? as usize,
            n_head_kv: gguf.kv_u("qwen35.attention.head_count_kv")? as usize,
            head_dim: gguf.kv_u("qwen35.attention.key_length")? as usize,
            n_rot: gguf.kv_u("qwen35.rope.dimension_count")? as usize,
            freq_base: gguf.kv_f("qwen35.rope.freq_base")? as f32,
            eps: gguf.kv_f("qwen35.attention.layer_norm_rms_epsilon")? as f32,
            conv_k: gguf.kv_u("qwen35.ssm.conv_kernel")? as usize,
            d_state: gguf.kv_u("qwen35.ssm.state_size")? as usize,
            n_k_heads: gguf.kv_u("qwen35.ssm.group_count")? as usize,
            n_v_heads: gguf.kv_u("qwen35.ssm.time_step_rank")? as usize,
            d_inner: gguf.kv_u("qwen35.ssm.inner_size")? as usize,
            vocab: 0,
            full_interval: gguf.kv_u("qwen35.full_attention_interval")? as usize,
        };
        if cfg.head_dim % 2 != 0 || cfg.n_rot % 2 != 0 || cfg.n_rot > cfg.head_dim {
            return Err("unsupported rope geometry".into());
        }
        if cfg.n_embd % HADAMARD_BLOCK != 0
            || cfg.d_inner % HADAMARD_BLOCK != 0
            || cfg.n_ff % HADAMARD_BLOCK != 0
        {
            return Err("model widths are not Hadamard-block aligned".into());
        }
        let tok = BonsaiTokenizer::from_gguf(&gguf)?;
        let cfg = Config {
            vocab: tok.tokens.len(),
            ..cfg
        };

        if gguf.kv_u("prism.hadamard.version").unwrap_or(0) != 1 {
            return Err("only Prism hadamard version 1 is supported".into());
        }
        let hblock = gguf.kv_u("prism.hadamard.block_size").unwrap_or(1024) as usize;
        if hblock != HADAMARD_BLOCK {
            return Err(format!("unsupported hadamard block size {hblock}"));
        }
        let widths = gguf.arr_u32("prism.hadamard.sign_widths")?;
        let values = gguf.arr_i32("prism.hadamard.sign_values")?;
        let total: usize = widths.iter().map(|&w| w as usize).sum();
        if total != values.len() {
            return Err("hadamard sign width/value mismatch".into());
        }
        let mut signs = HashMap::new();
        let mut off = 0usize;
        for w in widths {
            let w = w as usize;
            let v: Vec<f32> = values[off..off + w]
                .iter()
                .map(|&x| if x < 0 { -1.0 } else { 1.0 })
                .collect();
            signs.insert(w, v);
            off += w;
        }
        let folded: HashSet<String> = gguf
            .arr_strings("prism.hadamard.weight_names")?
            .into_iter()
            .collect();
        let inverse: HashSet<String> = gguf
            .arr_strings("prism.hadamard.inverse_weight_names")?
            .into_iter()
            .collect();

        let check_folded = |name: &str| -> Result<(), String> {
            if !folded.contains(name) {
                return Err(format!("tensor {name} is not in Prism folded weight set"));
            }
            Ok(())
        };
        let weight = |name: &str| -> Result<usize, String> {
            let id = gguf.tid(name)?;
            if gguf.tensors[id].dtype != 143 {
                return Err(format!(
                    "tensor {name}: expected PTQ1_0, got type {}",
                    gguf.tensors[id].dtype
                ));
            }
            check_folded(name)?;
            Ok(id)
        };

        let tok_embd = gguf.tid("token_embd.weight")?;
        if gguf.tensors[tok_embd].dtype != 143 {
            return Err("token_embd is not PTQ1_0".into());
        }
        if !inverse.contains("token_embd.weight") {
            return Err("token_embd is not in Prism inverse weight set".into());
        }
        let output = weight("output.weight")?;
        let output_norm = gguf.f32_tensor(gguf.tid("output_norm.weight")?)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let is_full = cfg.full_interval > 0 && (il + 1) % cfg.full_interval == 0;
            let p = format!("blk.{il}.");
            let attn_norm = gguf.f32_tensor(gguf.tid(&format!("{p}attn_norm.weight"))?)?;
            let post_norm = gguf.f32_tensor(gguf.tid(&format!("{p}post_attention_norm.weight"))?)?;
            let mut l = Layer {
                is_full,
                attn_norm,
                post_norm,
                wq: 0,
                wk: 0,
                wv: 0,
                wo: 0,
                q_norm: Vec::new(),
                k_norm: Vec::new(),
                wqkv: 0,
                wz: 0,
                wssm_out: 0,
                conv_w: Vec::new(),
                dt_bias: Vec::new(),
                ssm_a: Vec::new(),
                beta_w: 0,
                alpha_w: 0,
                ssm_norm: Vec::new(),
                w_ffn_gate: weight(&format!("{p}ffn_gate.weight"))?,
                w_ffn_up: weight(&format!("{p}ffn_up.weight"))?,
                w_ffn_down: weight(&format!("{p}ffn_down.weight"))?,
            };
            if is_full {
                l.wq = weight(&format!("{p}attn_q.weight"))?;
                l.wk = weight(&format!("{p}attn_k.weight"))?;
                l.wv = weight(&format!("{p}attn_v.weight"))?;
                l.wo = weight(&format!("{p}attn_output.weight"))?;
                l.q_norm = gguf.f32_tensor(gguf.tid(&format!("{p}attn_q_norm.weight"))?)?;
                l.k_norm = gguf.f32_tensor(gguf.tid(&format!("{p}attn_k_norm.weight"))?)?;
            } else {
                l.wqkv = weight(&format!("{p}attn_qkv.weight"))?;
                l.wz = weight(&format!("{p}attn_gate.weight"))?;
                l.wssm_out = weight(&format!("{p}ssm_out.weight"))?;
                l.conv_w = gguf.f32_tensor(gguf.tid(&format!("{p}ssm_conv1d.weight"))?)?;
                l.dt_bias = gguf.f32_tensor(gguf.tid(&format!("{p}ssm_dt.bias"))?)?;
                l.ssm_a = gguf.f32_tensor(gguf.tid(&format!("{p}ssm_a"))?)?;
                l.beta_w = gguf.tid(&format!("{p}ssm_beta.weight"))?;
                l.alpha_w = gguf.tid(&format!("{p}ssm_alpha.weight"))?;
                l.ssm_norm = gguf.f32_tensor(gguf.tid(&format!("{p}ssm_norm.weight"))?)?;
            }
            layers.push(l);
        }

        let mut cache = Cache {
            pos: 0,
            k: vec![Vec::new(); cfg.n_layer],
            v: vec![Vec::new(); cfg.n_layer],
            conv: vec![Vec::new(); cfg.n_layer],
            ssm: vec![Vec::new(); cfg.n_layer],
        };
        let kv_len = MAX_CTX * cfg.n_head_kv * cfg.head_dim;
        let qkv_dim = (2 * cfg.n_k_heads + cfg.n_v_heads) * cfg.d_state;
        for (il, l) in layers.iter().enumerate() {
            if l.is_full {
                cache.k[il] = vec![0.0; kv_len];
                cache.v[il] = vec![0.0; kv_len];
            } else {
                cache.conv[il] = vec![0.0; cfg.conv_k.saturating_sub(1) * qkv_dim];
                cache.ssm[il] = vec![0.0; cfg.n_v_heads * cfg.d_state * cfg.d_state];
            }
        }
        let threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16);
        Ok(Self {
            gguf,
            cfg,
            tok,
            layers,
            tok_embd,
            output,
            output_norm,
            signs,
            cache,
            threads,
        })
    }

    fn hadamard(x: &mut [f32]) {
        if x.is_empty() || x.len() % HADAMARD_BLOCK != 0 {
            return;
        }
        for block in x.chunks_mut(HADAMARD_BLOCK) {
            let n = block.len();
            let mut len = 1usize;
            while len < n {
                let step = len * 2;
                let mut i = 0usize;
                while i < n {
                    for j in 0..len {
                        let a = block[i + j];
                        let b = block[i + j + len];
                        block[i + j] = a + b;
                        block[i + j + len] = a - b;
                    }
                    i += step;
                }
                len = step;
            }
            let scale = 1.0f32 / (n as f32).sqrt();
            for v in block.iter_mut() {
                *v *= scale;
            }
        }
    }

    fn fold_act(&self, x: &mut [f32]) {
        if let Some(s) = self.signs.get(&x.len()) {
            for (v, &s) in x.iter_mut().zip(s.iter()) {
                *v *= s;
            }
        }
        Self::hadamard(x);
    }

    fn unfold_embd(&self, x: &mut [f32]) {
        Self::hadamard(x);
        if let Some(s) = self.signs.get(&x.len()) {
            for (v, &s) in x.iter_mut().zip(s.iter()) {
                *v *= s;
            }
        }
    }

    fn reset_cache(&mut self) {
        self.cache.pos = 0;
        for v in self.cache.k.iter_mut() {
            v.fill(0.0);
        }
        for v in self.cache.v.iter_mut() {
            v.fill(0.0);
        }
        for v in self.cache.conv.iter_mut() {
            v.fill(0.0);
        }
        for v in self.cache.ssm.iter_mut() {
            v.fill(0.0);
        }
    }

    fn dequant_row(&self, id: usize, row: usize) -> Result<Vec<f32>, String> {
        let t = &self.gguf.tensors[id];
        let ne0 = t.ne0();
        if row >= t.rows() {
            return Err(format!("row {row} out of range for tensor {id}"));
        }
        let rb = t.row_bytes();
        let b = &self.gguf.bytes(id)[row * rb..(row + 1) * rb];
        match t.dtype {
            143 => {
                let mut out = vec![0.0f32; ne0];
                let mut trits = [0i8; 128];
                for blk in 0..ne0 / 128 {
                    let src = &b[blk * 28..blk * 28 + 28];
                    let d = f16_to_f32(u16::from_le_bytes([src[26], src[27]]));
                    decode_ptq(src, &mut trits);
                    for i in 0..128 {
                        out[blk * 128 + i] = trits[i] as f32 * d;
                    }
                }
                Ok(out)
            }
            0 => {
                let mut out = Vec::with_capacity(ne0);
                for c in b.chunks_exact(4) {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                Ok(out)
            }
            30 => {
                let mut out = Vec::with_capacity(ne0);
                for c in b.chunks_exact(2) {
                    out.push(f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16));
                }
                Ok(out)
            }
            _ => Err(format!("unsupported embedding dtype {}", t.dtype)),
        }
    }

    fn matmul(&self, w: usize, xs: &[Vec<f32>]) -> Result<Vec<f32>, String> {
        let t = &self.gguf.tensors[w];
        if t.dtype != 143 {
            return Err(format!("matmul weight {w}: not PTQ1_0"));
        }
        let ne0 = t.ne0();
        let rows = t.rows();
        let nt = xs.len();
        if nt == 0 {
            return Ok(Vec::new());
        }
        for x in xs {
            if x.len() != ne0 {
                return Err(format!(
                    "matmul weight {w}: input {} != {ne0}",
                    x.len()
                ));
            }
        }
        if ne0 % 128 != 0 {
            return Err("PTQ1_0 width is not a multiple of 128".into());
        }
        let row_bytes = t.row_bytes();
        let data = self.gguf.bytes(w);
        let mut out = vec![0.0f32; rows * nt];
        let threads = self.threads.min(rows).max(1);
        let rows_per = (rows + threads - 1) / threads;
        thread::scope(|scope| {
            for (ci, chunk) in out.chunks_mut(rows_per * nt).enumerate() {
                let r0 = ci * rows_per;
                let nr = chunk.len() / nt;
                let xs = xs;
                scope.spawn(move || {
                    let nb = ne0 / 128;
                    let mut trits = [0i8; 128];
                    let mut acc = vec![0.0f32; nt];
                    for r in 0..nr {
                        let row = &data[(r0 + r) * row_bytes..(r0 + r + 1) * row_bytes];
                        for a in acc.iter_mut() {
                            *a = 0.0;
                        }
                        for blk in 0..nb {
                            let src = &row[blk * 28..blk * 28 + 28];
                            let d = f16_to_f32(u16::from_le_bytes([src[26], src[27]]));
                            decode_ptq(src, &mut trits);
                            let base = blk * 128;
                            for ti in 0..nt {
                                let xv = &xs[ti][base..base + 128];
                                let mut s = 0.0f32;
                                for k in 0..128 {
                                    s += trits[k] as f32 * xv[k];
                                }
                                acc[ti] += s * d;
                            }
                        }
                        for ti in 0..nt {
                            chunk[r * nt + ti] = acc[ti];
                        }
                    }
                });
            }
        });
        Ok(out)
    }

    fn matmul_bf16(&self, w: usize, xs: &[Vec<f32>]) -> Result<Vec<f32>, String> {
        let t = &self.gguf.tensors[w];
        if t.dtype != 30 {
            return Err(format!("bf16 matmul weight {w}: dtype {}", t.dtype));
        }
        let ne0 = t.ne0();
        let rows = t.rows();
        let nt = xs.len();
        let data = self.gguf.bytes(w);
        let row_bytes = ne0 * 2;
        let mut out = vec![0.0f32; rows * nt];
        for r in 0..rows {
            let row = &data[r * row_bytes..(r + 1) * row_bytes];
            let wv: Vec<f32> = row
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect();
            for ti in 0..nt {
                let mut s = 0.0f32;
                for i in 0..ne0 {
                    s += wv[i] * xs[ti][i];
                }
                out[r * nt + ti] = s;
            }
        }
        Ok(out)
    }

    fn project(&self, w: usize, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, String> {
        let flat = self.matmul(w, xs)?;
        let rows = self.gguf.tensors[w].rows();
        let nt = xs.len();
        if nt == 1 {
            return Ok(vec![flat]);
        }
        let mut out = vec![vec![0.0f32; rows]; nt];
        for r in 0..rows {
            for ti in 0..nt {
                out[ti][r] = flat[r * nt + ti];
            }
        }
        Ok(out)
    }
}

const fn trit_table() -> [[i8; 5]; 256] {
    let pow3 = [1u32, 3, 9, 27, 81];
    let mut t = [[0i8; 5]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut n = 0usize;
        while n < 5 {
            let q = ((b as u32 * pow3[n]) & 0xFF) as u32;
            t[b][n] = (((q * 3) >> 8) as i8) - 1;
            n += 1;
        }
        b += 1;
    }
    t
}

static TRITS: [[i8; 5]; 256] = trit_table();

fn f16_to_f32(bits: u16) -> f32 {
    let sign = (bits >> 15) & 1;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x3FF;
    let val = if exp == 0 {
        (mant as f32) * 2.0f32.powi(-24)
    } else if exp == 0x1F {
        if mant == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + mant as f32 / 1024.0) * 2.0f32.powi(exp as i32 - 15)
    };
    if sign == 1 {
        -val
    } else {
        val
    }
}

fn decode_ptq(block: &[u8], out: &mut [i8; 128]) {
    let qs = &block[0..24];
    let qh = &block[24..26];
    let mut o = 0usize;
    for n in 0..5 {
        for m in 0..16 {
            out[o] = TRITS[qs[m] as usize][n];
            o += 1;
        }
    }
    for n in 0..5 {
        for m in 0..8 {
            out[o] = TRITS[qs[16 + m] as usize][n];
            o += 1;
        }
    }
    for n in 0..4 {
        for h in 0..2 {
            out[o] = TRITS[qh[h] as usize][n];
            o += 1;
        }
    }
}

fn rmsnorm_w(v: &mut [f32], w: &[f32], eps: f32) {
    let n = v.len();
    let mut sum = 0.0f32;
    for &x in v.iter() {
        sum += x * x;
    }
    let scale = 1.0f32 / (sum / n as f32 + eps).sqrt();
    for i in 0..n {
        v[i] *= scale * w[i];
    }
}

fn rmsnorm_inplace(v: &mut [f32], w: &[f32], eps: f32) {
    rmsnorm_w(v, w, eps);
}

fn norm_tokens(xs: &[Vec<f32>], w: &[f32], eps: f32) -> Vec<Vec<f32>> {
    xs.iter()
        .map(|x| {
            let mut y = x.clone();
            rmsnorm_inplace(&mut y, w, eps);
            y
        })
        .collect()
}

fn l2norm_head(v: &mut [f32], eps: f32) {
    let mut sum = 0.0f32;
    for &x in v.iter() {
        sum += x * x;
    }
    let scale = 1.0f32 / (sum + eps).sqrt();
    for x in v.iter_mut() {
        *x *= scale;
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

fn apply_rope(v: &mut [f32], nrot: usize, pos: usize, freq_base: f32) {
    let half = nrot / 2;
    for i in 0..half {
        let theta = pos as f32 * freq_base.powf(-2.0 * i as f32 / nrot as f32);
        let (s, c) = theta.sin_cos();
        let a = v[i];
        let b = v[i + half];
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
    }
}

impl BonsaiModel {
    fn forward(
        &mut self,
        ids: &[u32],
        start_pos: usize,
        want_logits: bool,
    ) -> Result<Vec<f32>, String> {
        let nt = ids.len();
        if nt == 0 {
            return Err("empty token sequence".into());
        }
        if start_pos != self.cache.pos {
            return Err(format!(
                "position mismatch: forward at {start_pos}, cache at {}",
                self.cache.pos
            ));
        }
        if start_pos + nt > MAX_CTX {
            return Err(format!("context {} exceeds limit {MAX_CTX}", start_pos + nt));
        }
        let n_layer = self.cfg.n_layer;
        let n_embd = self.cfg.n_embd;
        let n_ff = self.cfg.n_ff;
        let eps = self.cfg.eps;
        let n_head = self.cfg.n_head;
        let n_head_kv = self.cfg.n_head_kv;
        let head_dim = self.cfg.head_dim;
        let n_k_heads = self.cfg.n_k_heads;
        let n_v_heads = self.cfg.n_v_heads;
        let d_state = self.cfg.d_state;
        let d_inner = self.cfg.d_inner;
        let conv_k = self.cfg.conv_k;
        let n_rot = self.cfg.n_rot;
        let freq_base = self.cfg.freq_base;

        let mut x = Vec::with_capacity(nt);
        for &id in ids {
            if id as usize >= self.cfg.vocab {
                return Err(format!("token id {id} out of range"));
            }
            let mut v = self.dequant_row(self.tok_embd, id as usize)?;
            self.unfold_embd(&mut v);
            x.push(v);
        }

        for il in 0..n_layer {
            let is_full = self.layers[il].is_full;
            let normed = norm_tokens(&x, &self.layers[il].attn_norm, eps);
            let mut rot = normed.clone();
            for v in rot.iter_mut() {
                self.fold_act(v);
            }
            if is_full {
                let wq = self.layers[il].wq;
                let wk = self.layers[il].wk;
                let wv = self.layers[il].wv;
                let wo = self.layers[il].wo;
                let mut q = self.project(wq, &rot)?;
                let mut k = self.project(wk, &rot)?;
                let v = self.project(wv, &rot)?;
                let mut out = vec![vec![0.0f32; n_head * head_dim]; nt];
                {
                    let kc = &mut self.cache.k[il];
                    let vc = &mut self.cache.v[il];
                    let q_norm_w = self.layers[il].q_norm.clone();
                    let k_norm_w = self.layers[il].k_norm.clone();
                    let pos_stride = n_head_kv * head_dim;
                    let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
                    let group = n_head / n_head_kv;
                    let mut scores = vec![0.0f32; start_pos + nt];
                    for ti in 0..nt {
                        let pos = start_pos + ti;
                        {
                            let qv = &mut q[ti];
                            for h in 0..n_head {
                                let base = h * head_dim * 2;
                                rmsnorm_w(&mut qv[base..base + head_dim], &q_norm_w, eps);
                                apply_rope(&mut qv[base..base + head_dim], n_rot, pos, freq_base);
                            }
                        }
                        {
                            let kv = &mut k[ti];
                            for h in 0..n_head_kv {
                                let base = h * head_dim;
                                rmsnorm_w(&mut kv[base..base + head_dim], &k_norm_w, eps);
                                apply_rope(&mut kv[base..base + head_dim], n_rot, pos, freq_base);
                            }
                        }
                        let k_row = &k[ti][..pos_stride];
                        let v_row = &v[ti][..pos_stride];
                        kc[pos * pos_stride..(pos + 1) * pos_stride].copy_from_slice(k_row);
                        vc[pos * pos_stride..(pos + 1) * pos_stride].copy_from_slice(v_row);
                        let qv = &q[ti];
                        for h in 0..n_head {
                            let kvh = h / group;
                            let hd = &qv[h * head_dim * 2..h * head_dim * 2 + head_dim];
                            let mut m = f32::NEG_INFINITY;
                            for p in 0..=pos {
                                let ks = &kc[p * pos_stride + kvh * head_dim
                                    ..p * pos_stride + kvh * head_dim + head_dim];
                                let sc = dot(hd, ks) * attn_scale;
                                scores[p] = sc;
                                if sc > m {
                                    m = sc;
                                }
                            }
                            let mut sum = 0.0f32;
                            for p in 0..=pos {
                                let e = (scores[p] - m).exp();
                                scores[p] = e;
                                sum += e;
                            }
                            let inv = 1.0f32 / sum;
                            let mut acc = vec![0.0f32; head_dim];
                            for p in 0..=pos {
                                let wgt = scores[p];
                                let vs = &vc[p * pos_stride + kvh * head_dim
                                    ..p * pos_stride + kvh * head_dim + head_dim];
                                for d in 0..head_dim {
                                    acc[d] += wgt * vs[d];
                                }
                            }
                            let gate_base = h * head_dim * 2 + head_dim;
                            let ob = h * head_dim;
                            for d in 0..head_dim {
                                out[ti][ob + d] =
                                    acc[d] * inv * sigmoid(qv[gate_base + d]);
                            }
                        }
                    }
                }
                let mut wo_in = out;
                for v in wo_in.iter_mut() {
                    self.fold_act(v);
                }
                let wo_out = self.project(wo, &wo_in)?;
                for ti in 0..nt {
                    for j in 0..n_embd {
                        x[ti][j] += wo_out[ti][j];
                    }
                }
            } else {
                let wqkv = self.layers[il].wqkv;
                let wz = self.layers[il].wz;
                let wssm_out = self.layers[il].wssm_out;
                let qkv = self.project(wqkv, &rot)?;
                let z = self.project(wz, &rot)?;
                let beta_flat = self.matmul_bf16(self.layers[il].beta_w, &normed)?;
                let alpha_flat = self.matmul_bf16(self.layers[il].alpha_w, &normed)?;
                let mut gdn = vec![vec![0.0f32; d_inner]; nt];
                {
                    let layer = &self.layers[il];
                    let conv_state = &mut self.cache.conv[il];
                    let ssm_state = &mut self.cache.ssm[il];
                    let conv_hist = conv_k.saturating_sub(1);
                    let q_dim = n_k_heads * d_state;
                    let k_dim = q_dim;
                    let v_off = q_dim + k_dim;
                    let conv_dim = v_off + d_inner;
                    let mut conv_out = vec![0.0f32; conv_dim];
                    let mut delta = vec![0.0f32; d_state];
                    let qscale = 1.0f32 / (d_state as f32).sqrt();
                    for ti in 0..nt {
                        let qv = &qkv[ti];
                        for c in 0..conv_dim {
                            let wb = c * conv_k;
                            let sb = c * conv_hist;
                            let mut y = 0.0f32;
                            for k in 0..conv_hist {
                                y += conv_state[sb + k] * layer.conv_w[wb + k];
                            }
                            y += qv[c] * layer.conv_w[wb + conv_k - 1];
                            conv_out[c] = silu(y);
                            for k in 0..conv_hist.saturating_sub(1) {
                                conv_state[sb + k] = conv_state[sb + k + 1];
                            }
                            if conv_hist > 0 {
                                conv_state[sb + conv_hist - 1] = qv[c];
                            }
                        }
                        for h in 0..n_k_heads {
                            l2norm_head(
                                &mut conv_out[h * d_state..(h + 1) * d_state],
                                eps,
                            );
                            l2norm_head(
                                &mut conv_out[q_dim + h * d_state..q_dim + (h + 1) * d_state],
                                eps,
                            );
                        }
                        let out_t = &mut gdn[ti];
                        for h in 0..n_v_heads {
                            let kh = h % n_k_heads;
                            let qv_h = &conv_out[kh * d_state..(kh + 1) * d_state];
                            let kv_h = &conv_out[q_dim + kh * d_state..q_dim + (kh + 1) * d_state];
                            let vv_h = &conv_out[v_off + h * d_state..v_off + (h + 1) * d_state];
                            let beta = sigmoid(beta_flat[h * nt + ti]);
                            let g = layer.ssm_a[h]
                                * softplus(alpha_flat[h * nt + ti] + layer.dt_bias[h]);
                            let decay = g.exp();
                            let st = &mut ssm_state
                                [h * d_state * d_state..(h + 1) * d_state * d_state];
                            for s in st.iter_mut() {
                                *s *= decay;
                            }
                            for j in 0..d_state {
                                let mut sk = 0.0f32;
                                for i in 0..d_state {
                                    sk += st[i * d_state + j] * kv_h[i];
                                }
                                delta[j] = (vv_h[j] - sk) * beta;
                            }
                            for i in 0..d_state {
                                let ki = kv_h[i];
                                let row = &mut st[i * d_state..(i + 1) * d_state];
                                for j in 0..d_state {
                                    row[j] += ki * delta[j];
                                }
                            }
                            for j in 0..d_state {
                                let mut sq = 0.0f32;
                                for i in 0..d_state {
                                    sq += st[i * d_state + j] * qv_h[i];
                                }
                                out_t[h * d_state + j] = sq * qscale;
                            }
                        }
                        for h in 0..n_v_heads {
                            let base = h * d_state;
                            rmsnorm_w(
                                &mut out_t[base..base + d_state],
                                &layer.ssm_norm,
                                eps,
                            );
                            let zb = &z[ti][base..base + d_state];
                            for d in 0..d_state {
                                out_t[base + d] *= silu(zb[d]);
                            }
                        }
                    }
                }
                let reps = n_v_heads / n_k_heads;
                let mut so_in = gdn;
                for ti in 0..nt {
                    let mut p = vec![0.0f32; d_inner];
                    for h in 0..n_v_heads {
                        let nk = h % n_k_heads;
                        let r = h / n_k_heads;
                        let dh = r + reps * nk;
                        for d in 0..d_state {
                            p[d + d_state * dh] = so_in[ti][d + d_state * h];
                        }
                    }
                    self.fold_act(&mut p);
                    so_in[ti] = p;
                }
                let ssm_out = self.project(wssm_out, &so_in)?;
                for ti in 0..nt {
                    for j in 0..n_embd {
                        x[ti][j] += ssm_out[ti][j];
                    }
                }
            }

            let post = norm_tokens(&x, &self.layers[il].post_norm, eps);
            let mut rot2 = post;
            for v in rot2.iter_mut() {
                self.fold_act(v);
            }
            let gate = self.project(self.layers[il].w_ffn_gate, &rot2)?;
            let up = self.project(self.layers[il].w_ffn_up, &rot2)?;
            let mut act = vec![vec![0.0f32; n_ff]; nt];
            for ti in 0..nt {
                for j in 0..n_ff {
                    act[ti][j] = silu(gate[ti][j]) * up[ti][j];
                }
                self.fold_act(&mut act[ti]);
            }
            let down = self.project(self.layers[il].w_ffn_down, &act)?;
            for ti in 0..nt {
                for j in 0..n_embd {
                    x[ti][j] += down[ti][j];
                }
            }
        }

        self.cache.pos = start_pos + nt;
        if !want_logits {
            return Ok(Vec::new());
        }
        let mut h = x[nt - 1].clone();
        rmsnorm_w(&mut h, &self.output_norm, eps);
        self.fold_act(&mut h);
        self.matmul(self.output, &[h])
    }

    fn chat_prompt(&self, prompt: &str) -> String {
        format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n thinking\n\n</think>\n\n",
            prompt
        )
    }

    /// Encodes text with the model's embedded GPT-2/Qwen3.5 tokenizer.
    ///
    /// Special control tokens are recognized literally.
    /// ..
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        self.tok.encode(text)
    }

    /// Decodes token ids back to UTF-8 text, skipping control tokens.
    ///
    /// Byte-level BPE pieces are concatenated before UTF-8 decoding.
    /// ..
    pub fn decode_tokens(&self, ids: &[u32]) -> String {
        self.tok.decode(ids)
    }

    /// Generates up to `max_tokens` from a chat-formatted prompt.
    ///
    /// Uses greedy decoding when `temperature <= 0`, else softmax sampling.
    /// ..
    pub fn generate(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
    ) -> Result<String, String> {
        self.reset_cache();
        if max_tokens == 0 {
            return Ok(String::new());
        }
        let ids = self.tok.encode(&self.chat_prompt(prompt));
        if ids.is_empty() {
            return Err("prompt encoded to zero tokens".into());
        }
        if ids.len() + max_tokens > MAX_CTX {
            return Err(format!(
                "prompt {} + max_tokens {max_tokens} exceeds context {MAX_CTX}",
                ids.len()
            ));
        }
        let mut logits = self.forward(&ids, 0, true)?;
        let mut seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E3779B97F4A7C15)
            ^ (std::process::id() as u64).wrapping_mul(0xBF58476D1CE4E5B9);
        if seed == 0 {
            seed = 1;
        }
        let mut generated = Vec::new();
        for step in 0..max_tokens {
            let next = sample_logits(&logits, temperature, &mut seed);
            if next == self.tok.eos || next == self.tok.im_end {
                break;
            }
            generated.push(next);
            if step + 1 == max_tokens {
                break;
            }
            let pos = self.cache.pos;
            logits = self.forward(&[next], pos, true)?;
        }
        Ok(self.tok.decode(&generated))
    }
}

fn sample_logits(logits: &[f32], temperature: f32, seed: &mut u64) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if !(temperature > 0.0) || !temperature.is_finite() {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > bv {
                bv = v;
                best = i;
            }
        }
        return best as u32;
    }
    let mut m = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if v > m {
            m = v;
        }
    }
    let inv_t = 1.0f32 / temperature;
    let mut sum = 0.0f64;
    let mut probs = Vec::with_capacity(logits.len());
    for &v in logits.iter() {
        let p = ((v - m) * inv_t).exp() as f64;
        probs.push(p);
        sum += p;
    }
    if !(sum > 0.0) || !sum.is_finite() {
        return sample_logits(logits, 0.0, seed);
    }
    let r = next_u64(seed) as f64 / (u64::MAX as f64) * sum;
    let mut acc = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if r < acc {
            return i as u32;
        }
    }
    (logits.len() - 1) as u32
}

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545F4914F6CDD1D)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn bonsai_smoke() {
        if std::env::var("BONSAI_RUN").ok().as_deref() != Some("1") {
            return;
        }
        let t0 = Instant::now();
        let mut m = BonsaiModel::load("ptq1_0").expect("load bonsai");
        println!(
            "loaded in {:?}: layers={} embd={} vocab={} threads={}",
            t0.elapsed(),
            m.cfg.n_layer,
            m.cfg.n_embd,
            m.cfg.vocab,
            m.threads
        );
        let prompt = std::env::var("BONSAI_PROMPT")
            .unwrap_or_else(|_| "What is 2+2? Answer briefly.".into());
        let max_tokens: usize = std::env::var("BONSAI_MAX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let ids = m.tokenize(&m.chat_prompt(&prompt));
        println!(
            "prompt tokens ({}): {:?}",
            ids.len(),
            ids.iter().map(|&i| (i, m.tok.token(i))).collect::<Vec<_>>()
        );
        let t1 = Instant::now();
        let logits = m.forward(&ids, 0, true).expect("prefill");
        let dt = t1.elapsed().as_secs_f32();
        println!(
            "prefill {} tokens in {:.2}s ({:.2} tok/s)",
            ids.len(),
            dt,
            ids.len() as f32 / dt.max(1e-6)
        );
        let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let top10: Vec<(u32, String, f32)> = top
            .iter()
            .take(10)
            .map(|&(i, v)| (i as u32, m.tok.token(i as u32).to_string(), v))
            .collect();
        println!("top logits: {:?}", top10);
        m.reset_cache();
        let t2 = Instant::now();
        let out = m.generate(&prompt, max_tokens, 0.0).expect("generate");
        println!("generate in {:?}: {:?}", t2.elapsed(), out);
        println!("FINAL {:?}", out);
    }
}
