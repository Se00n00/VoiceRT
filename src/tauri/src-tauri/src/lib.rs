//! VoiceRT Tauri library target: shared desktop/mobile setup and run loop.
//! Desktop spawns the bundled backend; Android runs standalone OpenCode chat
//! and can optionally pair with a PC backend.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(desktop)]
mod backend;
mod opencode;

#[cfg(desktop)]
use tauri::Manager;
use tauri::webview::{PermissionKind, PermissionResponse};

/// Build and run the VoiceRT Tauri application on desktop or mobile.
///
/// Grants microphone/camera requests from the webview and, on desktop,
/// spawns and tears down the bundled Python backend alongside the window.
///
/// ..
#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let builder = tauri::Builder::default();
    #[cfg(desktop)]
    let builder = builder.plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| {
        if let Some(window) = app.get_webview_window("main") {
            let _ = window.set_focus();
        }
    }));
    let builder = builder
        .plugin(tauri_plugin_opener::init())
        .invoke_handler(tauri::generate_handler![opencode::opencode_chat])
        .on_permission_request(|_, kind| match kind {
            PermissionKind::Microphone => PermissionResponse::Allow,
            PermissionKind::Camera => PermissionResponse::Allow,
            _ => PermissionResponse::Default,
        });
    #[cfg(desktop)]
    let builder = builder.setup(|app| {
        let state = backend::BackendState::new();
        if let Err(err) = backend::spawn(app.handle(), &state) {
            eprintln!("backend start failed: {err}");
        }
        app.manage(state);
        Ok(())
    });
    let app = builder
        .build(tauri::generate_context!())
        .expect("error while building tauri application");
    app.run(|_app, _event| {
        #[cfg(desktop)]
        if matches!(
            _event,
            tauri::RunEvent::Exit | tauri::RunEvent::ExitRequested { .. }
        ) {
            if let Some(state) = _app.try_state::<backend::BackendState>() {
                backend::kill(&state);
            }
        }
    });
}
