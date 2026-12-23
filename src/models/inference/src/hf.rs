//! Keyless HuggingFace cache lookup and download for public model repos.
//!
//! Reads the same `models--org--name/snapshots/<rev>/<file>` layout that
//! `huggingface_hub` writes, so Python and the Rust engine share weights.
//! Public repos need no token; gated repos still fail with HF's message.

use std::env;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Once;
use std::time::Duration;

use serde_json::Value;

static CRYPTO_INIT: Once = Once::new();

fn ensure_crypto_provider() {
    /// Install the ring provider once before reqwest builds a TLS client.
    ///
    /// ..
    CRYPTO_INIT.call_once(|| {
        #[allow(deprecated)]
        let provider = rustls::crypto::ring::default_provider();
        let _ = rustls::crypto::CryptoProvider::install_default(provider);
    });
}

/// Home directory of the current user.
///
/// ..
pub fn home_dir() -> PathBuf {
    env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Root directory for HuggingFace state (`HF_HOME` or `~/.cache/huggingface`).
///
/// ..
pub fn hf_home() -> PathBuf {
    match env::var_os("HF_HOME") {
        Some(v) if !v.is_empty() => PathBuf::from(v),
        _ => home_dir().join(".cache").join("huggingface"),
    }
}

/// Hub cache directory holding `models--org--name` folders.
///
/// ..
pub fn hub_cache() -> PathBuf {
    match env::var_os("HUGGINGFACE_HUB_CACHE") {
        Some(v) if !v.is_empty() => PathBuf::from(v),
        _ => hf_home().join("hub"),
    }
}

/// Cache folder name for a `org/name` repo id.
///
/// ..
pub fn repo_folder(repo: &str) -> String {
    format!("models--{}", repo.trim().replace('/', "--"))
}

/// All snapshot dirs for one repo, newest first when timestamps exist.
///
/// ..
pub fn snapshot_dirs(repo: &str) -> Vec<PathBuf> {
    let dir = hub_cache().join(repo_folder(repo)).join("snapshots");
    let mut out: Vec<PathBuf> = fs::read_dir(&dir)
        .map(|rd| {
            rd.flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out.reverse();
    out
}

/// Resolve one file from the local HF cache, if present.
///
/// ..
pub fn resolve_cached(repo: &str, file: &str) -> Option<PathBuf> {
    for snap in snapshot_dirs(repo) {
        let p = snap.join(file);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Resolve a cached snapshot directory for one repo.
///
/// ..
pub fn resolve_snapshot(repo: &str) -> Option<PathBuf> {
    snapshot_dirs(repo).into_iter().next()
}

fn http_client() -> Result<reqwest::blocking::Client, String> {
    /// Blocking HTTPS client used for keyless public downloads.
    ///
    /// ..
    ensure_crypto_provider();
    reqwest::blocking::Client::builder()
        .user_agent("voicert-inference/0.1")
        .timeout(Duration::from_secs(600))
        .build()
        .map_err(|e| format!("http client: {e}"))
}

/// Latest commit sha for a repo from the public HF API.
///
/// ..
pub fn remote_revision(repo: &str) -> Result<String, String> {
    let url = format!("https://huggingface.co/api/models/{repo}");
    let body = http_client()?
        .get(&url)
        .send()
        .map_err(|e| format!("hf api {repo}: {e}"))?
        .text()
        .map_err(|e| format!("hf api body: {e}"))?;
    let value: Value =
        serde_json::from_str(&body).map_err(|e| format!("hf api json: {e}"))?;
    value
        .get("sha")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| format!("hf api {repo}: no sha in response"))
}

/// Download one repo file keylessly into the HF snapshot cache.
///
/// ..
pub fn ensure_file(repo: &str, file: &str) -> Result<PathBuf, String> {
    if let Some(p) = resolve_cached(repo, file) {
        return Ok(p);
    }
    let rev = remote_revision(repo)?;
    let target = hub_cache()
        .join(repo_folder(repo))
        .join("snapshots")
        .join(&rev)
        .join(file);
    if target.is_file() {
        return Ok(target);
    }
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let url = format!("https://huggingface.co/{repo}/resolve/{rev}/{file}");
    let mut resp = http_client()?
        .get(&url)
        .send()
        .map_err(|e| format!("download {repo}/{file}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!(
            "download {repo}/{file}: HTTP {}",
            resp.status().as_u16()
        ));
    }
    let tmp = target.with_extension("part");
    let mut out = fs::File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
    let mut buf = [0u8; 1 << 20];
    loop {
        let n = resp
            .read(&mut buf)
            .map_err(|e| format!("read {repo}/{file}: {e}"))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
    }
    drop(out);
    fs::rename(&tmp, &target).map_err(|e| format!("rename {}: {e}", target.display()))?;
    Ok(target)
}

/// List repo files via the public HF tree API as (path, size).
///
/// ..
pub fn list_files(repo: &str) -> Result<Vec<(String, u64)>, String> {
    let url = format!("https://huggingface.co/api/models/{repo}/tree/main?recursive=true");
    let body = http_client()?
        .get(&url)
        .send()
        .map_err(|e| format!("hf tree {repo}: {e}"))?
        .text()
        .map_err(|e| format!("hf tree body: {e}"))?;
    let value: Value =
        serde_json::from_str(&body).map_err(|e| format!("hf tree json: {e}"))?;
    let arr = value
        .as_array()
        .ok_or_else(|| format!("hf tree {repo}: not an array"))?;
    let mut out = Vec::new();
    for item in arr {
        if item.get("type").and_then(|v| v.as_str()) != Some("file") {
            continue;
        }
        if let Some(path) = item.get("path").and_then(|v| v.as_str()) {
            let size = item.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
            out.push((path.to_string(), size));
        }
    }
    Ok(out)
}

/// Whether a cached path exists as a readable file.
///
/// ..
pub fn is_file(path: &Path) -> bool {
    path.is_file()
}
