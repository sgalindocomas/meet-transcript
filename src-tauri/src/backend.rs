use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager};

const MAX_LOG_LINES: usize = 200;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendInfo {
    pub url: String,
    pub port: u16,
    pub managed: bool,
    pub api_token: Option<String>,
}

fn generate_api_token() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};

    let mut out = String::with_capacity(64);
    for i in 0..4u64 {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(i);
        out.push_str(&format!("{:016x}", h.finish()));
    }
    out
}

pub struct BackendState {
    child: Mutex<Option<Child>>,
    logs: Arc<Mutex<VecDeque<String>>>,
    pub port: u16,
    pub api_token: String,
}

impl BackendState {
    pub fn new(port: u16) -> Self {
        Self {
            child: Mutex::new(None),
            logs: Arc::new(Mutex::new(VecDeque::with_capacity(MAX_LOG_LINES))),
            port,
            api_token: generate_api_token(),
        }
    }

    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn recent_logs(&self) -> Vec<String> {
        self.logs
            .lock()
            .map(|g| g.iter().cloned().collect())
            .unwrap_or_default()
    }

    fn clear_logs(&self) {
        if let Ok(mut g) = self.logs.lock() {
            g.clear();
        }
    }

    fn append_log_to(logs: &Arc<Mutex<VecDeque<String>>>, line: String) {
        if let Ok(mut g) = logs.lock() {
            if g.len() >= MAX_LOG_LINES {
                g.pop_front();
            }
            g.push_back(line);
        }
    }

    pub fn shutdown(&self) {
        let should_request_graceful = self
            .child
            .lock()
            .map(|g| g.is_some())
            .unwrap_or(false);

        if should_request_graceful {
            use std::net::{SocketAddr, TcpStream};
            let addr = SocketAddr::from(([127, 0, 0, 1], self.port));
            if let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(250)) {
                let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
                let req = format!(
                    "POST /shutdown HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nX-API-Token: {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    self.port, self.api_token
                );
                let _ = stream.write_all(req.as_bytes());
                let _ = stream.flush();
            }
        }

        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut child) = guard.take() {
                for _ in 0..8 {
                    if let Ok(Some(_)) = child.try_wait() {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

pub fn backend_log_file_path() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| home_dir().join(".local").join("share"))
        .join("meet-transcript")
        .join("backend.log")
}

fn spawn_log_reader<R: std::io::Read + Send + 'static>(
    reader: R,
    prefix: &'static str,
    logs: Arc<Mutex<VecDeque<String>>>,
    app: AppHandle,
    log_file: Arc<Mutex<Option<fs::File>>>,
) {
    std::thread::spawn(move || {
        let buf = BufReader::new(reader);
        for line in buf.lines().map_while(Result::ok) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let formatted = format!("[{}] {}", prefix, trimmed);
            BackendState::append_log_to(&logs, formatted.clone());
            if let Ok(mut f_guard) = log_file.lock() {
                if let Some(ref mut f) = *f_guard {
                    let _ = writeln!(f, "{}", formatted);
                    let _ = f.flush();
                }
            }
            let _ = app.emit("backend://log", formatted);
        }
    });
}

pub fn home_dir() -> PathBuf {
    dirs::home_dir().unwrap_or_else(std::env::temp_dir)
}

pub fn settings_file_path() -> PathBuf {
    if cfg!(target_os = "linux") {
        home_dir()
            .join(".config")
            .join("meet-transcript")
            .join("settings.json")
    } else {
        dirs::config_dir()
            .unwrap_or_else(|| home_dir().join("AppData").join("Roaming"))
            .join("meet-transcript")
            .join("settings.json")
    }
}

pub fn managed_venv_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| home_dir().join(".local").join("share"))
        .join("meet-transcript")
        .join("venv")
}

pub fn managed_venv_python() -> PathBuf {
    let venv = managed_venv_dir();
    if cfg!(target_os = "windows") {
        venv.join("Scripts").join("python.exe")
    } else {
        venv.join("bin").join("python")
    }
}

fn python_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    let home = home_dir();

    if let Ok(explicit) = std::env::var("MEET_TRANSCRIPT_PYTHON") {
        if !explicit.trim().is_empty() {
            candidates.push(PathBuf::from(explicit.trim()));
        }
    }

    if let Ok(conda_prefix) = std::env::var("CONDA_PREFIX") {
        let prefix = PathBuf::from(conda_prefix.trim());
        #[cfg(target_os = "windows")]
        candidates.push(prefix.join("python.exe"));
        #[cfg(not(target_os = "windows"))]
        candidates.push(prefix.join("bin").join("python"));
    }

    #[cfg(target_os = "windows")]
    {
        if let Some(local_app_data) = dirs::data_local_dir() {
            candidates.push(
                local_app_data
                    .join("meet-transcript")
                    .join("venv")
                    .join("Scripts")
                    .join("python.exe"),
            );
            for distro in ["miniconda3", "anaconda3", "miniforge3", "mambaforge"] {
                candidates.push(
                    local_app_data
                        .join(distro)
                        .join("envs")
                        .join("whisperx")
                        .join("python.exe"),
                );
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join("python-env").join("python.exe"));
                candidates.push(dir.join(".venv").join("Scripts").join("python.exe"));
            }
        }
        for distro in ["miniconda3", "anaconda3", "miniforge3", "mambaforge"] {
            candidates.push(
                home.join(distro)
                    .join("envs")
                    .join("whisperx")
                    .join("python.exe"),
            );
        }
    }

    #[cfg(not(target_os = "windows"))]
    {
        for distro in ["miniconda3", "miniforge3", "mambaforge", "anaconda3"] {
            candidates.push(
                home.join(distro)
                    .join("envs")
                    .join("whisperx")
                    .join("bin")
                    .join("python"),
            );
        }
        if let Some(local_data) = dirs::data_local_dir() {
            candidates.push(
                local_data
                    .join("meet-transcript")
                    .join("venv")
                    .join("bin")
                    .join("python"),
            );
        }
    }

    candidates
}

pub fn resolve_python_executable() -> String {
    let settings_path = settings_file_path();
    if let Ok(content) = std::fs::read_to_string(&settings_path) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&content) {
            if let Some(py) = val.get("conda_python").and_then(|v| v.as_str()) {
                let p = PathBuf::from(py);
                if !py.trim().is_empty() && p.exists() {
                    return py.to_string();
                }
            }
        }
    }

    for candidate in python_candidates() {
        if candidate.exists() {
            return candidate.to_string_lossy().to_string();
        }
    }

    if cfg!(target_os = "windows") {
        "python".to_string()
    } else {
        "python3".to_string()
    }
}

pub fn resolve_backend_dir(app: &AppHandle) -> PathBuf {
    // 1. Check workspace / dev path relative to cwd
    if let Ok(cwd) = std::env::current_dir() {
        let direct = cwd.join("python-backend");
        if direct.join("app.py").exists() {
            return direct;
        }
        if let Some(parent) = cwd.parent() {
            let up = parent.join("python-backend");
            if up.join("app.py").exists() {
                return up;
            }
        }
    }
    // 2. Check Tauri bundled resource directory (NSIS / MSI / RPM / installed package)
    if let Ok(res_dir) = app.path().resource_dir() {
        for sub in ["python-backend", "_up_/python-backend"] {
            let candidate = res_dir.join(sub);
            if candidate.join("app.py").exists() {
                return candidate;
            }
        }
    }
    // 3. Check next to executable
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let bundled = dir.join("python-backend");
            if bundled.join("app.py").exists() {
                return bundled;
            }
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join("python-backend")
}

fn emit_backend_status(app: &AppHandle, msg: &str) {
    let _ = app.emit("backend://status", msg.to_string());
}

fn format_log_tail(logs: &[String], max_lines: usize) -> String {
    if logs.is_empty() {
        return "(sin salida en stdout/stderr)".to_string();
    }
    let start = logs.len().saturating_sub(max_lines);
    logs[start..].join("\n")
}

pub async fn ensure_backend_running(app: &AppHandle, state: &BackendState) -> Result<BackendInfo, String> {
    let url = state.base_url();
    let health_url = format!("{}/health", url);
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_millis(1200))
        .build()
        .map_err(|e| e.to_string())?;

    emit_backend_status(app, "Comprobando si el servidor Python ya está activo...");

    // If already running (externally or previously started), reuse it
    if let Ok(resp) = client.get(&health_url).send().await {
        if resp.status().is_success() {
            let managed = state.child.lock().map(|g| g.is_some()).unwrap_or(false);
            return Ok(BackendInfo {
                url,
                port: state.port,
                managed,
                api_token: if managed {
                    Some(state.api_token.clone())
                } else {
                    None
                },
            });
        }
    }

    let python = resolve_python_executable();
    let backend_dir = resolve_backend_dir(app);
    if !backend_dir.join("app.py").exists() {
        return Err(format!(
            "No se encontró python-backend/app.py en {}",
            backend_dir.display()
        ));
    }

    let log_path = backend_log_file_path();
    if let Some(parent) = log_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let log_file = Arc::new(Mutex::new(
        OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_path)
            .ok(),
    ));

    {
        let mut guard = state.child.lock().map_err(|e| e.to_string())?;
        // Clean up any dead child from a previous failed attempt
        if let Some(ref mut existing) = *guard {
            if let Ok(Some(_)) = existing.try_wait() {
                *guard = None;
            }
        }

        if guard.is_none() {
            state.clear_logs();
            let start_msg = format!(
                "Lanzando backend: {} -m uvicorn app:app (dir: {})",
                python,
                backend_dir.display()
            );
            emit_backend_status(app, "Iniciando servidor local Python (uvicorn)...");
            BackendState::append_log_to(&state.logs, start_msg.clone());
            let _ = app.emit("backend://log", start_msg);

            let mut cmd = Command::new(&python);
            cmd.args([
                "-u",
                "-m",
                "uvicorn",
                "app:app",
                "--host",
                "127.0.0.1",
                "--port",
                &state.port.to_string(),
            ])
            .current_dir(&backend_dir)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .env("MEET_TRANSCRIPT_API_TOKEN", &state.api_token)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

            #[cfg(target_os = "windows")]
            {
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }

            let mut child = cmd.spawn().map_err(|e| {
                format!(
                    "Error iniciando Python ({}) en {}: {}",
                    python,
                    backend_dir.display(),
                    e
                )
            })?;

            if let Some(stdout) = child.stdout.take() {
                spawn_log_reader(
                    stdout,
                    "stdout",
                    Arc::clone(&state.logs),
                    app.clone(),
                    Arc::clone(&log_file),
                );
            }
            if let Some(stderr) = child.stderr.take() {
                spawn_log_reader(
                    stderr,
                    "stderr",
                    Arc::clone(&state.logs),
                    app.clone(),
                    Arc::clone(&log_file),
                );
            }

            *guard = Some(child);
        }
    }

    // Wait up to 45s (180 * 250ms) because first-run PyTorch/CUDA DLL loading on Windows can be slow
    for attempt in 0..180 {
        tokio::time::sleep(Duration::from_millis(250)).await;

        if attempt > 0 && attempt % 8 == 0 {
            let secs = (attempt * 250) / 1000;
            emit_backend_status(
                app,
                &format!("Esperando al backend Python y detección de hardware ({secs}s)..."),
            );
        }

        if let Ok(resp) = client.get(&health_url).send().await {
            if resp.status().is_success() {
                return Ok(BackendInfo {
                    url,
                    port: state.port,
                    managed: true,
                    api_token: Some(state.api_token.clone()),
                });
            }
            let status_code = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(format!(
                "El backend respondió con error HTTP {} en /health: {}",
                status_code, body
            ));
        }

        // Fail fast if the spawned Python process has already crashed/exited
        let exit_status = {
            let mut guard = state.child.lock().map_err(|e| e.to_string())?;
            if let Some(ref mut child) = *guard {
                match child.try_wait() {
                    Ok(Some(st)) => {
                        *guard = None;
                        Some(st)
                    }
                    _ => None,
                }
            } else {
                None
            }
        };

        if let Some(status) = exit_status {
            // Give log reader threads a moment to flush remaining stderr lines
            tokio::time::sleep(Duration::from_millis(150)).await;
            let tail = format_log_tail(&state.recent_logs(), 25);
            return Err(format!(
                "El proceso Python terminó inesperadamente ({}).\nIntérprete: {}\nCarpeta: {}\nLog: {}\n\nÚltima salida:\n{}",
                status,
                python,
                backend_dir.display(),
                log_path.display(),
                tail
            ));
        }
    }

    let tail = format_log_tail(&state.recent_logs(), 25);
    Err(format!(
        "El backend Python tardó demasiado en responder en {} (45s).\nIntérprete: {}\nCarpeta: {}\nLog: {}\n\nÚltima salida:\n{}",
        health_url,
        python,
        backend_dir.display(),
        log_path.display(),
        tail
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_path_is_non_empty() {
        let p = settings_file_path();
        assert!(p.ends_with("settings.json"));
    }

    #[test]
    fn python_candidates_include_whisperx() {
        let list = python_candidates();
        assert!(list.iter().any(|p| p.to_string_lossy().contains("whisperx")));
    }
}
