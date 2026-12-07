mod audio;
mod backend;
mod setup;

use audio::{AudioDevicesResponse, AudioManager, RecordingResult};
use backend::{ensure_backend_running, BackendInfo, BackendState};
use setup::{SetupStatus, SystemDiagnosticsReport};
use std::sync::Arc;
use tauri::{AppHandle, RunEvent, State};

#[tauri::command]
async fn get_setup_status(
    app: AppHandle,
    state: State<'_, Arc<BackendState>>,
) -> Result<SetupStatus, String> {
    setup::get_setup_status(&app, state.current_port()).await
}

#[tauri::command]
async fn run_system_diagnostics(
    app: AppHandle,
    state: State<'_, Arc<BackendState>>,
) -> Result<SystemDiagnosticsReport, String> {
    setup::run_system_diagnostics(&app, &state).await
}

#[tauri::command]
async fn install_python_backend(
    app: AppHandle,
    state: State<'_, Arc<BackendState>>,
) -> Result<String, String> {
    let backend_state = Arc::clone(&state);
    setup::install_python_backend(app, backend_state).await
}

#[tauri::command]
async fn install_sherpa_dependency(
    app: AppHandle,
    state: State<'_, Arc<BackendState>>,
) -> Result<SetupStatus, String> {
    let backend_state = Arc::clone(&state);
    setup::install_sherpa_dependency(app, backend_state).await
}

#[tauri::command]
async fn save_onboarding_prefs(
    app: AppHandle,
    state: State<'_, Arc<BackendState>>,
    hf_token: Option<String>,
    local_speaker_name: Option<String>,
    onboarding_completed: bool,
    stt_provider: Option<String>,
    diarization_provider: Option<String>,
) -> Result<SetupStatus, String> {
    setup::save_onboarding_prefs(
        hf_token,
        local_speaker_name,
        onboarding_completed,
        stt_provider,
        diarization_provider,
    )?;
    setup::get_setup_status(&app, state.current_port()).await
}

#[tauri::command]
async fn get_backend_info(
    app: AppHandle,
    state: State<'_, Arc<BackendState>>,
) -> Result<BackendInfo, String> {
    ensure_backend_running(&app, &state).await
}

#[tauri::command]
async fn restart_backend(
    app: AppHandle,
    state: State<'_, Arc<BackendState>>,
) -> Result<BackendInfo, String> {
    let state_for_stop = Arc::clone(&state);
    let _ = tokio::task::spawn_blocking(move || state_for_stop.shutdown()).await;
    ensure_backend_running(&app, &state).await
}

#[tauri::command]
fn get_backend_logs(state: State<'_, Arc<BackendState>>) -> Vec<String> {
    state.recent_logs()
}

#[tauri::command]
async fn list_audio_devices() -> Result<AudioDevicesResponse, String> {
    tokio::task::spawn_blocking(audio::list_audio_devices)
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn start_audio_preview(
    app: AppHandle,
    audio_mgr: State<'_, Arc<AudioManager>>,
    mic_source: Option<String>,
    sys_source: Option<String>,
) -> Result<(), String> {
    audio_mgr.start_preview(app, mic_source, sys_source)
}

#[tauri::command]
async fn stop_audio_preview(audio_mgr: State<'_, Arc<AudioManager>>) -> Result<(), String> {
    audio_mgr.stop_preview();
    Ok(())
}

#[tauri::command]
async fn start_recording(
    app: AppHandle,
    audio_mgr: State<'_, Arc<AudioManager>>,
    title: String,
    mode: String,
    output_dir: String,
    mic_source: Option<String>,
    sys_source: Option<String>,
) -> Result<(), String> {
    audio_mgr.start_recording(app, title, mode, output_dir, mic_source, sys_source)
}

#[tauri::command]
async fn pause_recording(
    audio_mgr: State<'_, Arc<AudioManager>>,
    paused: bool,
) -> Result<bool, String> {
    audio_mgr.set_paused(paused)
}

#[tauri::command]
async fn stop_recording(
    app: AppHandle,
    audio_mgr: State<'_, Arc<AudioManager>>,
) -> Result<RecordingResult, String> {
    let mgr = Arc::clone(&audio_mgr);
    tokio::task::spawn_blocking(move || mgr.stop_recording(app))
        .await
        .map_err(|e| e.to_string())?
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let backend_state = Arc::new(BackendState::new(8765));
    let audio_mgr = Arc::new(AudioManager::new());

    let backend_for_exit = Arc::clone(&backend_state);
    let audio_for_exit = Arc::clone(&audio_mgr);

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(backend_state)
        .manage(audio_mgr)
        .invoke_handler(tauri::generate_handler![
            get_setup_status,
            run_system_diagnostics,
            install_python_backend,
            install_sherpa_dependency,
            save_onboarding_prefs,
            get_backend_info,
            restart_backend,
            get_backend_logs,
            list_audio_devices,
            start_audio_preview,
            stop_audio_preview,
            start_recording,
            pause_recording,
            stop_recording,
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(move |_app_handle, event| {
        if let RunEvent::Exit = event {
            audio_for_exit.stop_all();
            backend_for_exit.shutdown();
        }
    });
}
