//! VoiceRT Tauri desktop/mobile binary entry point.
//! Delegates all setup to the library target so Android can link it.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    voicert_tauri_lib::run();
}
