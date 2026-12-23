//! Bundled Python backend lifecycle for the Tauri shell.
//!
//! Spawns `backend-dist/python -m src.server` in release builds, points it at
//! writable app data, streams logs, and kills the process on app exit.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

use tauri::{AppHandle, Manager};

#[cfg(target_os = "linux")]
use std::os::unix::process::CommandExt;
#[cfg(windows)]
use std::os::windows::process::CommandExt;

const BACKEND_URL: &str = "127.0.0.1:8004";
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x08000000;

pub struct BackendState {
    child: Mutex<Option<Child>>,
}

impl BackendState {
    pub fn new() -> Self {
        Self { child: Mutex::new(None) }
    }
}

impl Default for BackendState {
    fn default() -> Self {
        Self::new()
    }
}

fn backend_ready() -> bool {
    let Ok(addr) = BACKEND_URL.parse::<SocketAddr>() else {
        return false;
    };
    TcpStream::connect_timeout(&addr, Duration::from_millis(250)).is_ok()
}

fn python_path(backend: &PathBuf) -> PathBuf {
    if cfg!(windows) {
        backend.join("python").join("python.exe")
    } else {
        backend.join("python").join("bin").join("python3")
    }
}

fn log_line(path: &PathBuf, message: &str) {
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(file, "{message}");
    }
}

/// Start the bundled backend unless one is already listening.
pub fn spawn(app: &AppHandle, state: &BackendState) -> Result<(), String> {
    if cfg!(debug_assertions)
        && std::env::var("VOICERT_SPAWN_BACKEND").ok().as_deref() != Some("1")
    {
        return Ok(());
    }
    if backend_ready() {
        return Ok(());
    }
    let resource_dir = app
        .path()
        .resource_dir()
        .map_err(|e| format!("resource dir unavailable: {e}"))?;
    let backend = resource_dir.join("backend-dist");
    if !backend.is_dir() {
        return Err(format!("backend-dist missing at {}", backend.display()));
    }
    let python = python_path(&backend);
    if !python.is_file() {
        return Err(format!("bundled python missing at {}", python.display()));
    }
    let data_dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("app data dir unavailable: {e}"))?;
    let config_dir = app
        .path()
        .app_config_dir()
        .map_err(|e| format!("app config dir unavailable: {e}"))?;
    let models_dir = data_dir.join("models");
    let workspace = data_dir.join("workspace");
    let logs_dir = data_dir.join("logs");
    for dir in [&data_dir, &config_dir, &models_dir, &workspace, &logs_dir] {
        fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    }
    let log_path = logs_dir.join("backend.log");
    log_line(&log_path, "--- starting bundled backend ---");
    let site_packages = backend.join("site-packages");
    let pythonpath = std::env::join_paths([backend.as_path(), site_packages.as_path()])
        .map_err(|e| format!("PYTHONPATH: {e}"))?;
    let mut cmd = Command::new(&python);
    cmd.arg("-m")
        .arg("src.server")
        .arg("--host")
        .arg("0.0.0.0")
        .current_dir(&backend)
        .env("PYTHONPATH", pythonpath)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("TOKENIZERS_PARALLELISM", "false")
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .env("VOICERT_PACKAGED", "1")
        .env("VOICERT_LOCAL_LLM", "1")
        .env("VOICERT_ENABLE_BONSAI", "1")
        .env("VOICERT_CONFIG_DIR", &config_dir)
        .env("VOICERT_DATA_DIR", &data_dir)
        .env("HF_HOME", &models_dir)
        .env("VOICE_WORKDIR", &workspace)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(target_os = "linux")]
    unsafe {
        cmd.pre_exec(|| {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::getppid() == 1 {
                libc::_exit(0);
            }
            Ok(())
        });
    }
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("spawn {}: {e}", python.display()))?;
    if let Some(stdout) = child.stdout.take() {
        let path = log_path.clone();
        std::thread::spawn(move || {
            use std::io::{BufRead, BufReader};
            for line in BufReader::new(stdout).lines().flatten() {
                log_line(&path, &line);
            }
        });
    }
    if let Some(stderr) = child.stderr.take() {
        let path = log_path.clone();
        std::thread::spawn(move || {
            use std::io::{BufRead, BufReader};
            for line in BufReader::new(stderr).lines().flatten() {
                log_line(&path, &line);
            }
        });
    }
    let pid = child.id();
    log_line(&log_path, &format!("backend pid {pid}"));
    *state
        .child
        .lock()
        .map_err(|_| "backend child lock poisoned".to_string())? = Some(child);
    Ok(())
}

/// Stop the bundled backend and its process tree.
pub fn kill(state: &BackendState) {
    let child = state
        .child
        .lock()
        .ok()
        .and_then(|mut guard| guard.take());
    let Some(mut child) = child else {
        return;
    };
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/PID", &child.id().to_string(), "/T", "/F"])
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}
