//! Command-line entry point for the VoiceRT Rust inference engine.
//!
//! Exposes `tokenize` and `generate` subcommands used for local testing and
//! as a sidecar boundary for the Python model facades.

use std::env;
use std::process;
use std::time::Instant;

use voicert_inference::qwen;

/// Return the value following a `--flag`.
/// ..
fn flag_value(args: &[String], key: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == key).map(|w| w[1].clone())
}

/// Whether a bare `--flag` is present.
/// ..
fn has_flag(args: &[String], key: &str) -> bool {
    args.iter().any(|a| a == key)
}

/// Parse a numeric flag or fall back to a default.
/// ..
fn parse_or<T: std::str::FromStr>(args: &[String], key: &str, default: T) -> Result<T, String> {
    match flag_value(args, key) {
        Some(v) => v
            .parse::<T>()
            .map_err(|_| format!("bad value for {key}: {v}")),
        None => Ok(default),
    }
}

/// Run the selected subcommand.
/// ..
fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        return Err("usage: voicert-infer <tokenize|generate|serve> [options]".to_string());
    };
    match cmd.as_str() {
        "serve" => voicert_inference::server::serve(),
        "generate" => {
            let prompt = flag_value(&args, "--prompt").unwrap_or_else(|| "Hello".to_string());
            let system = flag_value(&args, "--system");
            let max_tokens = parse_or(&args, "--max-tokens", 32usize)?;
            let temperature = parse_or(&args, "--temperature", 0.7f32)?;
            let no_think = has_flag(&args, "--no-think");
            let t0 = Instant::now();
            let mut model = qwen::QwenModel::load()?;
            let load_s = t0.elapsed().as_secs_f32();
            let t1 = Instant::now();
            let out = model.generate(
                &prompt,
                system.as_deref(),
                max_tokens,
                temperature,
                no_think,
            )?;
            eprintln!(
                "qwen load {:.2}s generate {:.2}s",
                load_s,
                t1.elapsed().as_secs_f32()
            );
            println!("{out}");
            Ok(())
        }
        "tokenize" => {
            let text = flag_value(&args, "--text").unwrap_or_default();
            let tok = qwen::load_tokenizer()?;
            let ids = tok.encode(&text, true);
            let json = serde_json::to_string(&ids).map_err(|e| e.to_string())?;
            println!("{json}");
            Ok(())
        }
        other => Err(format!("unknown command: {other}")),
    }
}

/// Entry point: report command errors on stderr and exit non-zero.
/// ..
fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        process::exit(1);
    }
}
