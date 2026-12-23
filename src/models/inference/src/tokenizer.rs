//! Byte-level BPE tokenizer reading HuggingFace `tokenizer.json`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use serde_json::Value;

/// Pre-tokenization flavor matching the model family's tokenizer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Pattern {
    Qwen,
    Whisper,
}

/// Byte-level BPE tokenizer with added special tokens.
pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    added: Vec<(String, u32)>,
    added_special: HashSet<u32>,
    added_text: HashMap<u32, String>,
    merges: HashMap<(String, String), u32>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pattern: Pattern,
}

fn bytes_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    /// GPT-2 byte <-> unicode character table.
    ///
    /// ..
    let mut chars: Vec<char> = Vec::with_capacity(256);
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
    chars.clear();
    (arr, inv)
}

fn is_punct_char(c: char) -> bool {
    !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric()
}

impl Tokenizer {
    /// Load a tokenizer from a `tokenizer.json` file.
    ///
    /// ..
    pub fn from_file(path: &Path, pattern: Pattern) -> Result<Self, String> {
        let text =
            fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_json_str(&text, pattern)
    }

    /// Load a tokenizer from JSON text.
    ///
    /// ..
    pub fn from_json_str(text: &str, pattern: Pattern) -> Result<Self, String> {
        let root: Value =
            serde_json::from_str(text).map_err(|e| format!("tokenizer json: {e}"))?;
        let mut vocab = HashMap::new();
        let mut id_to_token = HashMap::new();
        if let Some(obj) = root
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(|v| v.as_object())
        {
            for (k, v) in obj {
                if let Some(id) = v.as_u64() {
                    let id = id as u32;
                    vocab.insert(k.clone(), id);
                    id_to_token.insert(id, k.clone());
                }
            }
        }
        let mut merges = HashMap::new();
        if let Some(arr) = root
            .get("model")
            .and_then(|m| m.get("merges"))
            .and_then(|v| v.as_array())
        {
            for (rank, item) in arr.iter().enumerate() {
                let pair = if let Some(a) = item.as_array() {
                    match (
                        a.first().and_then(|v| v.as_str()),
                        a.get(1).and_then(|v| v.as_str()),
                    ) {
                        (Some(x), Some(y)) => Some((x.to_string(), y.to_string())),
                        _ => None,
                    }
                } else if let Some(s) = item.as_str() {
                    s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string()))
                } else {
                    None
                };
                if let Some((a, b)) = pair {
                    merges.entry((a, b)).or_insert(rank as u32);
                }
            }
        }
        let mut added = Vec::new();
        let mut added_special = HashSet::new();
        let mut added_text = HashMap::new();
        if let Some(arr) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in arr {
                let content = item.get("content").and_then(|v| v.as_str());
                let id = item.get("id").and_then(|v| v.as_u64());
                if let (Some(c), Some(id)) = (content, id) {
                    let id = id as u32;
                    added.push((c.to_string(), id));
                    added_text.insert(id, c.to_string());
                    id_to_token.entry(id).or_insert_with(|| c.to_string());
                    let special = item.get("special").and_then(|v| v.as_bool()).unwrap_or(true);
                    if special {
                        added_special.insert(id);
                    }
                }
            }
        }
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let (byte_to_char, char_to_byte) = bytes_to_unicode();
        Ok(Self {
            vocab,
            id_to_token,
            added,
            added_special,
            added_text,
            merges,
            byte_to_char,
            char_to_byte,
            pattern,
        })
    }

    /// Encode text, optionally matching added special-token strings.
    ///
    /// ..
    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut buf = String::new();
        let mut idx = 0usize;
        while idx < text.len() {
            let rest = &text[idx..];
            let mut hit: Option<(usize, u32)> = None;
            if allow_special {
                for (content, id) in &self.added {
                    if !content.is_empty() && rest.starts_with(content.as_str()) {
                        hit = Some((content.len(), *id));
                        break;
                    }
                }
            }
            if let Some((len, id)) = hit {
                self.flush_text(&buf, &mut ids);
                buf.clear();
                ids.push(id);
                idx += len;
            } else {
                let ch = rest.chars().next().unwrap_or('\0');
                buf.push(ch);
                idx += ch.len_utf8();
            }
        }
        self.flush_text(&buf, &mut ids);
        ids
    }

    fn flush_text(&self, text: &str, ids: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        for piece in self.pretokenize(text) {
            self.bpe_piece(&piece, ids);
        }
    }

    fn pretokenize(&self, text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let mut out = Vec::new();
        let mut i = 0usize;
        let ci = self.pattern == Pattern::Qwen;
        let eq = |a: char, b: char| -> bool {
            if ci {
                a.to_ascii_lowercase() == b
            } else {
                a == b
            }
        };
        while i < n {
            let c = chars[i];
            // 1. contractions
            if c == '\'' {
                let mut matched = 0usize;
                if i + 2 < n && eq(chars[i + 1], 'r') && eq(chars[i + 2], 'e') {
                    matched = 3;
                } else if i + 2 < n
                    && eq(chars[i + 1], 'v')
                    && eq(chars[i + 2], 'e')
                {
                    matched = 3;
                } else if i + 2 < n
                    && eq(chars[i + 1], 'l')
                    && eq(chars[i + 2], 'l')
                {
                    matched = 3;
                } else if i + 1 < n
                    && (eq(chars[i + 1], 's')
                        || eq(chars[i + 1], 't')
                        || eq(chars[i + 1], 'm')
                        || eq(chars[i + 1], 'd'))
                {
                    matched = 2;
                }
                if matched > 0 {
                    out.push(chars[i..i + matched].iter().collect());
                    i += matched;
                    continue;
                }
            }
            // 2. optional leading non-letter + letters
            if c.is_alphabetic() {
                let mut j = i + 1;
                while j < n && chars[j].is_alphabetic() {
                    j += 1;
                }
                out.push(chars[i..j].iter().collect());
                i = j;
                continue;
            }
            if c != '\r'
                && c != '\n'
                && !c.is_alphabetic()
                && !c.is_numeric()
                && i + 1 < n
                && chars[i + 1].is_alphabetic()
            {
                let mut j = i + 2;
                while j < n && chars[j].is_alphabetic() {
                    j += 1;
                }
                out.push(chars[i..j].iter().collect());
                i = j;
                continue;
            }
            // 3. numbers
            let whisper = self.pattern == Pattern::Whisper;
            if whisper && c == ' ' && i + 1 < n && chars[i + 1].is_numeric() {
                let mut j = i + 2;
                while j < n && chars[j].is_numeric() {
                    j += 1;
                }
                out.push(chars[i..j].iter().collect());
                i = j;
                continue;
            }
            if c.is_numeric() {
                if whisper {
                    let mut j = i + 1;
                    while j < n && chars[j].is_numeric() {
                        j += 1;
                    }
                    out.push(chars[i..j].iter().collect());
                    i = j;
                } else {
                    out.push(c.to_string());
                    i += 1;
                }
                continue;
            }
            // 4. optional space + punctuation run + trailing newlines
            if (c == ' ' && i + 1 < n && is_punct_char(chars[i + 1]))
                || is_punct_char(c)
            {
                let start = i;
                let mut j = if c == ' ' { i + 1 } else { i };
                while j < n && is_punct_char(chars[j]) {
                    j += 1;
                }
                while j < n && (chars[j] == '\r' || chars[j] == '\n') {
                    j += 1;
                }
                out.push(chars[start..j].iter().collect());
                i = j;
                continue;
            }
            // 5/6. whitespace runs
            if c.is_whitespace() {
                let mut j = i + 1;
                while j < n && chars[j].is_whitespace() {
                    j += 1;
                }
                let has_nl = chars[i..j].iter().any(|&x| x == '\r' || x == '\n');
                if !has_nl && j < n && j - i > 1 {
                    j -= 1;
                }
                out.push(chars[i..j].iter().collect());
                i = j;
                continue;
            }
            out.push(c.to_string());
            i += 1;
        }
        out
    }

    fn bpe_piece(&self, piece: &str, ids: &mut Vec<u32>) {
        let mut word = String::new();
        for b in piece.as_bytes() {
            word.push(self.byte_to_char[*b as usize]);
        }
        let mut syms: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        while syms.len() >= 2 {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..syms.len() - 1 {
                let key = (syms[i].clone(), syms[i + 1].clone());
                if let Some(&rank) = self.merges.get(&key) {
                    if best.map_or(true, |(_, br)| rank < br) {
                        best = Some((i, rank));
                    }
                }
            }
            let Some((i, _)) = best else { break };
            let merged = format!("{}{}", syms[i], syms[i + 1]);
            syms.splice(i..i + 2, [merged]);
        }
        for s in syms {
            if let Some(&id) = self.vocab.get(&s) {
                ids.push(id);
            } else {
                ids.push(0);
            }
        }
    }

    /// Decode token ids back to text, optionally skipping specials.
    ///
    /// ..
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if self.added_special.contains(&id) {
                if skip_special {
                    continue;
                }
                if let Some(t) = self.added_text.get(&id) {
                    bytes.extend_from_slice(t.as_bytes());
                }
                continue;
            }
            let Some(tok) = self.id_to_token.get(&id) else {
                continue;
            };
            for ch in tok.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    bytes.extend_from_slice(ch.to_string().as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).to_string()
    }

    /// Whether an id is one of the tokenizer's special tokens.
    ///
    /// ..
    pub fn is_special(&self, id: u32) -> bool {
        self.added_special.contains(&id)
    }
}
