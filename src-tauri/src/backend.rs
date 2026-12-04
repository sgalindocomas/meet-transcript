use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;
use tauri::{AppHandle, Manager};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendInfo {
    pub url: String,
    pub port: u16,
    pub managed: bool,
}

pub struct BackendState {
    child: Mutex<Option<Child>>,
    pub port: u16,
}

impl BackendState {
    pub fn new(port: u16) -> Self {
        Self {
            child: Mutex::new(None),
            port,
        }
    }

    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn shutdown(&self) {
        let should_request_graceful = self
            .child
            .lock()
            .map(|g| g.is_some())
            .unwrap_or(false);

        if should_request_graceful {
            use std::io::Write;
            use std::net::{SocketAddr, TcpStream};
            let addr = SocketAddr::from(([127, 0, 0, 1], self.port));
            if let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(250)) {
                let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
                let req = format!(
                    "POST /shutdown HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    self.port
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

pub async fn ensure_backend_running(app: &AppHandle, state: &BackendState) -> Result<BackendInfo, String> {
    let url = state.base_url();
    let health_url = format!("{}/health", url);
    let client = reqwest::Client::builder()
        .timeout(Duration::from_millis(800))
        .build()
        .map_err(|e| e.to_string())?;

    // If already running (externally or previously started), reuse it
    if let Ok(resp) = client.get(&health_url).send().await {
        if resp.status().is_success() {
            let managed = state.child.lock().map(|g| g.is_some()).unwrap_or(false);
            return Ok(BackendInfo {
                url,
                port: state.port,
                managed,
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

    {
        let mut guard = state.child.lock().map_err(|e| e.to_string())?;
        if guard.is_none() {
            let mut cmd = Command::new(&python);
            cmd.args([
                "-m",
                "uvicorn",
                "app:app",
                "--host",
                "127.0.0.1",
                "--port",
                &state.port.to_string(),
            ])
            .current_dir(&backend_dir)
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

            #[cfg(target_os = "windows")]
            {
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }

            let child = cmd
                .spawn()
                .map_err(|e| format!("Error iniciando Python ({}): {}", python, e))?;
            *guard = Some(child);
        }
    }

    for _ in 0..30 {
        tokio::time::sleep(Duration::from_millis(250)).await;
        if let Ok(resp) = client.get(&health_url).send().await {
            if resp.status().is_success() {
                return Ok(BackendInfo {
                    url,
                    port: state.port,
                    managed: true,
                });
            }
        }
    }

    Err("El backend Python tardó demasiado en responder en /health".to_string())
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
