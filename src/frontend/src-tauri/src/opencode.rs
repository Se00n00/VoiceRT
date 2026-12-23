//! Native OpenCode chat proxy for the Tauri shell (mobile standalone + desktop).
//!
//! Contract: invoke("opencode_chat") returns {ok, status, text, error}; avoids
//! WebView CORS by sending the OpenAI-compatible request from Rust. Depends on
//! reqwest/rustls; used by src/frontend/src/api/opencode.ts.

use std::sync::Once;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

const DEFAULT_BASE_URL: &str = "https://opencode.ai/inference/go/openai/v1";
const REQUEST_TIMEOUT_S: u64 = 120;
const MAX_ERROR_CHARS: usize = 500;

#[derive(Debug, Deserialize, Serialize)]
pub struct OpenCodeMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenCodeRequest {
    #[serde(default)]
    pub api_key: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub session_id: String,
    #[serde(default)]
    pub messages: Vec<OpenCodeMessage>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Serialize)]
pub struct OpenCodeReply {
    pub ok: bool,
    pub status: u16,
    pub text: String,
    pub error: String,
}

static CRYPTO_INIT: Once = Once::new();

/// Generate a fallback session id when the caller did not provide one.
///
/// OpenCode Go routing requires an x-opencode-session header on every request.
/// ..
fn fallback_session_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("voicert-{}-{nanos}", std::process::id())
}

/// Install the ring crypto provider once before reqwest builds a TLS client.
///
/// Idempotent; a duplicate install error is ignored because another caller won.
/// ..
fn ensure_crypto_provider() {
    CRYPTO_INIT.call_once(|| {
        #[allow(deprecated)]
        let provider = rustls::crypto::ring::default_provider();
        let _ = rustls::crypto::CryptoProvider::install_default(provider);
    });
}

/// Load Android's system CA store as reqwest roots so the native client
/// never touches rustls-platform-verifier (which needs JNI setup).
///
/// Reads the Conscrypt APEX and legacy system CA directories; empty means
/// no readable roots and the caller keeps reqwest defaults.
#[cfg(target_os = "android")]
fn android_root_certs() -> Vec<reqwest::Certificate> {
    let mut pem = Vec::new();
    for dir in ["/apex/com.android.conscrypt/cacerts", "/system/etc/security/cacerts"] {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                if let Ok(contents) = std::fs::read(entry.path()) {
                    pem.extend_from_slice(&contents);
                    pem.push(b'\n');
                }
            }
        }
    }
    if pem.is_empty() {
        return Vec::new();
    }
    reqwest::Certificate::from_pem_bundle(&pem).unwrap_or_default()
}

/// Pull a concise error message from an OpenCode error response body.
///
/// Handles JSON `error.message` shapes and falls back to the truncated body.
/// ..
fn parse_error(body: &str, status: u16) -> String {
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(body) {
        let msg = value
            .get("error")
            .and_then(|e| {
                e.get("message")
                    .and_then(|m| m.as_str())
                    .or_else(|| e.as_str())
            })
            .or_else(|| value.get("message").and_then(|m| m.as_str()));
        if let Some(text) = msg {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                return trimmed.chars().take(MAX_ERROR_CHARS).collect();
            }
        }
    }
    let trimmed = body.trim();
    if trimmed.is_empty() {
        format!("OpenCode returned HTTP {status}")
    } else {
        trimmed.chars().take(MAX_ERROR_CHARS).collect()
    }
}

/// Extract the assistant text from an OpenAI-compatible chat completion body.
///
/// Supports string content and text-part arrays; empty when absent.
/// ..
fn extract_text(value: &serde_json::Value) -> String {
    let content = value
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"));
    match content {
        Some(serde_json::Value::String(s)) => s.trim().to_string(),
        Some(serde_json::Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                if let Some(t) = part.get("text").and_then(|t| t.as_str()) {
                    out.push_str(t);
                }
            }
            out.trim().to_string()
        }
        _ => String::new(),
    }
}

/// Send one non-streaming chat completion to the OpenCode inference API.
///
/// Returns structured HTTP status and text/error so the UI can show FreeUsageLimit
/// and other API messages without parsing thrown errors.
/// ..
#[tauri::command]
pub async fn opencode_chat(request: OpenCodeRequest) -> Result<OpenCodeReply, String> {
    let key = request.api_key.trim();
    let model = request.model.trim();
    if key.is_empty() {
        return Ok(OpenCodeReply {
            ok: false,
            status: 0,
            text: String::new(),
            error: "No OpenCode API key configured. Open Settings → OpenCode and add one.".into(),
        });
    }
    if model.is_empty() {
        return Ok(OpenCodeReply {
            ok: false,
            status: 0,
            text: String::new(),
            error: "No OpenCode model configured.".into(),
        });
    }
    if request.messages.is_empty() {
        return Ok(OpenCodeReply {
            ok: false,
            status: 0,
            text: String::new(),
            error: "No messages to send.".into(),
        });
    }
    ensure_crypto_provider();
    #[allow(unused_mut)]
    let mut builder = reqwest::Client::builder()
        .timeout(Duration::from_secs(REQUEST_TIMEOUT_S));
    #[cfg(target_os = "android")]
    {
        let roots = android_root_certs();
        if !roots.is_empty() {
            builder = builder.tls_certs_only(roots);
        }
    }
    let client = builder
        .build()
        .map_err(|e| format!("OpenCode client init failed: {e}"))?;
    let base = request.base_url.trim().trim_end_matches('/');
    let base = if base.is_empty() { DEFAULT_BASE_URL } else { base };
    let url = format!("{base}/chat/completions");
    let session = request.session_id.trim();
    let session = if session.is_empty() {
        fallback_session_id()
    } else {
        session.to_string()
    };
    let mut body = serde_json::json!({
        "model": model,
        "messages": request.messages,
        "stream": false,
    });
    if let Some(max_tokens) = request.max_tokens {
        body["max_tokens"] = serde_json::json!(max_tokens);
    }
    let resp = client
        .post(&url)
        .header("Authorization", format!("Bearer {key}"))
        .header("x-opencode-session", session)
        .header("Content-Type", "application/json")
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("OpenCode request failed: {e}"))?;
    let status = resp.status().as_u16();
    let raw = resp.text().await.unwrap_or_default();
    let parsed = serde_json::from_str::<serde_json::Value>(&raw).ok();
    if (200..300).contains(&status) {
        let text = parsed
            .as_ref()
            .map(extract_text)
            .unwrap_or_default();
        if text.is_empty() {
            return Ok(OpenCodeReply {
                ok: false,
                status,
                text: String::new(),
                error: "OpenCode returned an empty reply.".into(),
            });
        }
        return Ok(OpenCodeReply {
            ok: true,
            status,
            text,
            error: String::new(),
        });
    }
    Ok(OpenCodeReply {
        ok: false,
        status,
        text: String::new(),
        error: parse_error(&raw, status),
    })
}
