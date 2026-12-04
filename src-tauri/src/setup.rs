use crate::backend::{
    home_dir, managed_venv_dir, managed_venv_python, resolve_backend_dir,
    resolve_python_executable, settings_file_path,
};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetupStatus {
    pub python_ready: bool,
    pub python_path: Option<String>,
    pub nvidia_gpu: Option<String>,
    pub vram_mb: Option<u64>,
    pub uv_available: bool,
    pub onboarding_completed: bool,
    pub hf_token_present: bool,
    pub local_speaker_name: String,
    pub os: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetupProgressEvent {
    pub stage: String,
    pub progress: f32,
    pub title: String,
    pub explanation: String,
    pub log: Option<String>,
}

fn apply_no_window(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(target_os = "windows"))]
    let _ = cmd;
}

fn app_bin_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| home_dir().join(".local").join("share"))
        .join("meet-transcript")
        .join("bin")
}

fn uv_binary_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "uv.exe"
    } else {
        "uv"
    }
}

fn run_output_with_timeout(
    cmd: &mut Command,
    timeout: Duration,
) -> Result<std::process::Output, String> {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| e.to_string())?;
    let start = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return child.wait_with_output().map_err(|e| e.to_string()),
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("Tiempo de espera agotado ({}s)", timeout.as_secs()));
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => {
                let _ = child.kill();
                return Err(e.to_string());
            }
        }
    }
}

fn find_uv_executable(app: &AppHandle) -> Option<PathBuf> {
    let bin_name = uv_binary_name();

    let local_bin = app_bin_dir().join(bin_name);
    if local_bin.exists() {
        return Some(local_bin);
    }

    if let Ok(res_dir) = app.path().resource_dir() {
        for candidate in [res_dir.join(bin_name), res_dir.join("bin").join(bin_name)] {
            if candidate.exists() {
                return Some(candidate);
            }
        }
    }

    let mut cmd = Command::new(bin_name);
    cmd.arg("--version");
    apply_no_window(&mut cmd);
    if let Ok(out) = run_output_with_timeout(&mut cmd, Duration::from_secs(3)) {
        if out.status.success() {
            return Some(PathBuf::from(bin_name));
        }
    }

    None
}

fn detect_nvidia_gpu() -> (Option<String>, Option<u64>) {
    let mut candidates = vec![PathBuf::from("nvidia-smi")];
    if cfg!(target_os = "windows") {
        candidates.push(PathBuf::from(r"C:\Windows\System32\nvidia-smi.exe"));
        candidates.push(PathBuf::from(
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ));
    }

    for exe in candidates {
        let mut cmd = Command::new(&exe);
        cmd.args([
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ]);
        apply_no_window(&mut cmd);
        if let Ok(out) = run_output_with_timeout(&mut cmd, Duration::from_secs(4)) {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                if let Some(first_line) = text.lines().next() {
                    let parts: Vec<&str> = first_line.split(',').collect();
                    let name = parts
                        .first()
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty());
                    let vram = parts
                        .get(1)
                        .and_then(|s| s.trim().parse::<u64>().ok());
                    if name.is_some() {
                        return (name, vram);
                    }
                }
            }
        }
    }

    (None, None)
}

fn verify_python_environment_fast(python_exe: &str) -> bool {
    let mut cmd = Command::new(python_exe);
    cmd.args([
        "-c",
        "import importlib.util, sys; mods=('fastapi','uvicorn','whisperx','torch'); sys.exit(0 if all(importlib.util.find_spec(m) for m in mods) else 1)",
    ]);
    apply_no_window(&mut cmd);
    run_output_with_timeout(&mut cmd, Duration::from_secs(5))
        .map(|out| out.status.success())
        .unwrap_or(false)
}

fn verify_python_environment(python_exe: &str) -> bool {
    let mut cmd = Command::new(python_exe);
    cmd.args([
        "-c",
        "import fastapi, uvicorn, whisperx, torch; print('OK')",
    ]);
    apply_no_window(&mut cmd);
    if let Ok(out) = run_output_with_timeout(&mut cmd, Duration::from_secs(60)) {
        if out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            return stdout.contains("OK");
        }
    }
    false
}

fn read_settings_json() -> serde_json::Map<String, serde_json::Value> {
    let path = settings_file_path();
    if let Ok(raw) = std::fs::read_to_string(&path) {
        if let Ok(serde_json::Value::Object(map)) = serde_json::from_str(&raw) {
            return map;
        }
    }
    serde_json::Map::new()
}

fn write_settings_json(map: &serde_json::Map<String, serde_json::Value>) -> Result<(), String> {
    let path = settings_file_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let formatted = serde_json::to_string_pretty(map).map_err(|e| e.to_string())?;
    std::fs::write(&path, formatted).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

fn has_hf_token_in_env_or_cache(settings_map: &serde_json::Map<String, serde_json::Value>) -> bool {
    if settings_map
        .get("hf_token")
        .and_then(|v| v.as_str())
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false)
    {
        return true;
    }
    for key in ["HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"] {
        if std::env::var(key)
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false)
        {
            return true;
        }
    }
    let cached = home_dir().join(".cache").join("huggingface").join("token");
    if let Ok(txt) = std::fs::read_to_string(cached) {
        if !txt.trim().is_empty() {
            return true;
        }
    }
    false
}

fn default_speaker_name(settings_map: &serde_json::Map<String, serde_json::Value>) -> String {
    if let Some(s) = settings_map
        .get("local_speaker_name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
    {
        return s.to_string();
    }
    for env_var in ["USER", "USERNAME"] {
        if let Ok(u) = std::env::var(env_var) {
            let trimmed = u.trim();
            if !trimmed.is_empty() {
                let mut chars = trimmed.chars();
                if let Some(first) = chars.next() {
                    return format!("{}{}", first.to_uppercase(), chars.as_str());
                }
            }
        }
    }
    "Local".to_string()
}

pub async fn get_setup_status(app: &AppHandle, port: u16) -> Result<SetupStatus, String> {
    let _ = app.emit("backend://status", "Verificando entorno Python y GPU...".to_string());
    let app_clone = app.clone();
    let (python_ready, python_path, nvidia_gpu, vram_mb, uv_available) =
        tokio::task::spawn_blocking(move || {
            let candidate = resolve_python_executable();
            let ready = verify_python_environment_fast(&candidate);
            let (gpu, vram) = detect_nvidia_gpu();
            let uv_ok = find_uv_executable(&app_clone).is_some();
            (ready, Some(candidate), gpu, vram, uv_ok)
        })
        .await
        .map_err(|e| e.to_string())?;

    // Also allow dev mode where an external backend is already listening on /health
    let mut final_ready = python_ready;
    if !final_ready {
        if let Ok(client) = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_millis(500))
            .build()
        {
            let url = format!("http://127.0.0.1:{}/health", port);
            if let Ok(resp) = client.get(&url).send().await {
                if resp.status().is_success() {
                    final_ready = true;
                }
            }
        }
    }

    let settings_map = read_settings_json();
    let onboarding_completed = settings_map
        .get("onboarding_completed")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let hf_token_present = has_hf_token_in_env_or_cache(&settings_map);
    let local_speaker_name = default_speaker_name(&settings_map);

    Ok(SetupStatus {
        python_ready: final_ready,
        python_path: if final_ready { python_path } else { None },
        nvidia_gpu,
        vram_mb,
        uv_available,
        onboarding_completed,
        hf_token_present,
        local_speaker_name,
        os: std::env::consts::OS.to_string(),
    })
}

fn emit_progress(
    app: &AppHandle,
    stage: &str,
    progress: f32,
    title: &str,
    explanation: &str,
    log: Option<String>,
) {
    let _ = app.emit(
        "setup://progress",
        SetupProgressEvent {
            stage: stage.to_string(),
            progress,
            title: title.to_string(),
            explanation: explanation.to_string(),
            log,
        },
    );
}

async fn ensure_uv(app: &AppHandle) -> Result<PathBuf, String> {
    if let Some(existing) = find_uv_executable(app) {
        return Ok(existing);
    }

    emit_progress(
        app,
        "uv",
        5.0,
        "Preparando gestor de paquetes uv",
        "Descargando el gestor ligero 'uv' para crear un entorno Python aislado sin tocar tu sistema.",
        Some("Descargando uv desde GitHub Releases...".to_string()),
    );

    let bin_dir = app_bin_dir();
    std::fs::create_dir_all(&bin_dir).map_err(|e| e.to_string())?;

    let url = if cfg!(target_os = "windows") {
        "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
    } else if cfg!(target_arch = "aarch64") {
        "https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-unknown-linux-gnu.tar.gz"
    } else {
        "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz"
    };

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(120))
        .build()
        .map_err(|e| e.to_string())?;
    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("Error descargando uv: {}", e))?;
    if !resp.status().is_success() {
        return Err(format!("Error HTTP descargando uv: {}", resp.status()));
    }
    let bytes = resp
        .bytes()
        .await
        .map_err(|e| format!("Error leyendo descarga de uv: {}", e))?;

    let archive_name = if cfg!(target_os = "windows") {
        ".uv-download.zip"
    } else {
        ".uv-download.tar.gz"
    };
    let archive_path = bin_dir.join(archive_name);
    std::fs::write(&archive_path, &bytes).map_err(|e| e.to_string())?;

    let extract_res: Result<(), String> = if cfg!(target_os = "windows") {
        let mut tar_cmd = Command::new("tar.exe");
        tar_cmd
            .arg("-xf")
            .arg(&archive_path)
            .arg("-C")
            .arg(&bin_dir);
        apply_no_window(&mut tar_cmd);
        let tar_ok = tar_cmd.status().map(|s| s.success()).unwrap_or(false);

        if !tar_ok {
            let mut ps_cmd = Command::new("powershell");
            ps_cmd
                .env("UV_ARCHIVE_PATH", &archive_path)
                .env("UV_DEST_DIR", &bin_dir)
                .args([
                    "-NoProfile",
                    "-Command",
                    "Expand-Archive -LiteralPath $env:UV_ARCHIVE_PATH -DestinationPath $env:UV_DEST_DIR -Force",
                ]);
            apply_no_window(&mut ps_cmd);
            let ps_status = ps_cmd
                .status()
                .map_err(|e| format!("No se pudo descomprimir uv: {}", e))?;
            if !ps_status.success() {
                Err("Error extrayendo uv.exe".to_string())
            } else {
                Ok(())
            }
        } else {
            Ok(())
        }
    } else {
        let status = Command::new("tar")
            .arg("-xzf")
            .arg(&archive_path)
            .arg("--strip-components=1")
            .arg("-C")
            .arg(&bin_dir)
            .status()
            .map_err(|e| format!("Error extrayendo uv: {}", e))?;
        if !status.success() {
            Err("No se pudo extraer uv.tar.gz".to_string())
        } else {
            Ok(())
        }
    };

    let _ = std::fs::remove_file(&archive_path);
    extract_res?;
    let target_uv = bin_dir.join(uv_binary_name());
    if !target_uv.exists() {
        // Check nested directory in case archive wrapped a folder
        if let Ok(entries) = std::fs::read_dir(&bin_dir) {
            for entry in entries.flatten() {
                let nested = entry.path().join(uv_binary_name());
                if nested.exists() {
                    let _ = std::fs::copy(&nested, &target_uv);
                    break;
                }
            }
        }
    }

    if !target_uv.exists() {
        return Err(format!(
            "No se encontró {} después de extraer",
            target_uv.display()
        ));
    }

    Ok(target_uv)
}

fn run_streaming_command(
    app: &AppHandle,
    stage: &str,
    progress: f32,
    title: &str,
    explanation: &str,
    program: &Path,
    args: &[String],
) -> Result<(), String> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .env("NO_COLOR", "1")
        .env("CLICOLOR", "0")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    apply_no_window(&mut cmd);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Error ejecutando {}: {}", program.display(), e))?;

    let stderr = child.stderr.take();
    let app_err = app.clone();
    let stage_s = stage.to_string();
    let title_s = title.to_string();
    let exp_s = explanation.to_string();
    let err_handle = std::thread::spawn(move || {
        if let Some(err_pipe) = stderr {
            let reader = BufReader::new(err_pipe);
            for line in reader.lines().map_while(Result::ok) {
                let clean = line.trim();
                if !clean.is_empty() {
                    emit_progress(
                        &app_err,
                        &stage_s,
                        progress,
                        &title_s,
                        &exp_s,
                        Some(clean.to_string()),
                    );
                }
            }
        }
    });

    if let Some(out_pipe) = child.stdout.take() {
        let reader = BufReader::new(out_pipe);
        for line in reader.lines().map_while(Result::ok) {
            let clean = line.trim();
            if !clean.is_empty() {
                emit_progress(
                    app,
                    stage,
                    progress,
                    title,
                    explanation,
                    Some(clean.to_string()),
                );
            }
        }
    }

    let _ = err_handle.join();
    let status = child.wait().map_err(|e| e.to_string())?;
    if !status.success() {
        return Err(format!(
            "El paso '{}' falló con código de salida {:?}",
            title,
            status.code()
        ));
    }
    Ok(())
}

pub async fn install_python_backend(app: AppHandle) -> Result<String, String> {
    let uv_path = ensure_uv(&app).await?;
    let backend_dir = resolve_backend_dir(&app);
    let req_path = backend_dir.join("requirements.txt");
    if !req_path.exists() {
        return Err(format!(
            "No se encontró requirements.txt en {}",
            req_path.display()
        ));
    }

    let app_clone = app.clone();
    let result_python = tokio::task::spawn_blocking(move || -> Result<String, String> {
        // 1. Hardware check
        emit_progress(
            &app_clone,
            "hardware",
            15.0,
            "Detectando hardware del equipo",
            "Comprobando si hay una GPU NVIDIA compatible con CUDA para acelerar las transcripciones.",
            None,
        );
        let (gpu_name, vram_mb) = detect_nvidia_gpu();
        let has_cuda = gpu_name.is_some();
        let hw_log = if let Some(ref g) = gpu_name {
            format!(
                "GPU NVIDIA detectada: {} ({} MiB VRAM) -> se instalará PyTorch CUDA 12.4",
                g,
                vram_mb.unwrap_or(0)
            )
        } else {
            "Sin GPU NVIDIA detectada -> se instalará PyTorch CPU (puede ir más lento)".to_string()
        };
        emit_progress(
            &app_clone,
            "hardware",
            20.0,
            "Hardware detectado",
            &hw_log,
            Some(hw_log.clone()),
        );

        // 2. Create isolated Python 3.11 venv via uv
        let venv_dir = managed_venv_dir();
        if let Some(parent) = venv_dir.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let venv_str = venv_dir.to_string_lossy().to_string();
        let venv_exp = format!(
            "Descargando Python 3.11 portable y creando un entorno aislado en {} (sin alterar otros programas).",
            venv_str
        );
        emit_progress(
            &app_clone,
            "venv",
            25.0,
            "Creando entorno Python 3.11 aislado",
            &venv_exp,
            Some(format!("uv venv {} --python 3.11 --seed", venv_str)),
        );
        run_streaming_command(
            &app_clone,
            "venv",
            32.0,
            "Creando entorno Python 3.11 aislado",
            &venv_exp,
            &uv_path,
            &[
                "venv".to_string(),
                venv_str.clone(),
                "--python".to_string(),
                "3.11".to_string(),
                "--seed".to_string(),
                "--allow-existing".to_string(),
            ],
        )?;

        let venv_python = managed_venv_python();
        let venv_py_str = venv_python.to_string_lossy().to_string();

        // 3. Install PyTorch (CUDA or CPU)
        let torch_index = if has_cuda {
            "https://download.pytorch.org/whl/cu124"
        } else {
            "https://download.pytorch.org/whl/cpu"
        };
        let torch_exp = if has_cuda {
            "Descargando e instalando PyTorch + TorchAudio con soporte CUDA para tu GPU NVIDIA."
        } else {
            "Descargando e instalando PyTorch + TorchAudio optimizado para CPU."
        };
        emit_progress(
            &app_clone,
            "pytorch",
            45.0,
            "Instalando motor PyTorch",
            torch_exp,
            Some(format!("Instalando torch y torchaudio desde {}", torch_index)),
        );
        run_streaming_command(
            &app_clone,
            "pytorch",
            55.0,
            "Instalando motor PyTorch",
            torch_exp,
            &uv_path,
            &[
                "pip".to_string(),
                "install".to_string(),
                "--python".to_string(),
                venv_py_str.clone(),
                "torch".to_string(),
                "torchaudio".to_string(),
                "--index-url".to_string(),
                torch_index.to_string(),
            ],
        )?;

        // 4. Install WhisperX + backend requirements (FastAPI, Uvicorn, imageio-ffmpeg, etc.)
        let wx_exp = "Instalando WhisperX, PyAnnote (diarización de hablantes), FastAPI y FFmpeg embebido.";
        emit_progress(
            &app_clone,
            "whisperx",
            72.0,
            "Instalando WhisperX y servidor local",
            wx_exp,
            Some("Instalando whisperx y dependencias de python-backend/requirements.txt...".to_string()),
        );
        run_streaming_command(
            &app_clone,
            "whisperx",
            82.0,
            "Instalando WhisperX y servidor local",
            wx_exp,
            &uv_path,
            &[
                "pip".to_string(),
                "install".to_string(),
                "--python".to_string(),
                venv_py_str.clone(),
                "whisperx".to_string(),
                "-r".to_string(),
                req_path.to_string_lossy().to_string(),
            ],
        )?;

        // 5. Verify installation & save path in settings.json
        emit_progress(
            &app_clone,
            "verify",
            94.0,
            "Verificando instalación",
            "Comprobando que WhisperX, PyTorch y FastAPI cargan correctamente.",
            None,
        );
        if !verify_python_environment(&venv_py_str) {
            return Err("La verificación final de Python/WhisperX falló.".to_string());
        }

        let mut settings_map = read_settings_json();
        settings_map.insert(
            "conda_python".to_string(),
            serde_json::Value::String(venv_py_str.clone()),
        );
        write_settings_json(&settings_map)?;

        emit_progress(
            &app_clone,
            "done",
            100.0,
            "Motor WhisperX instalado",
            "El backend local está listo para transcribir tus reuniones.",
            Some(format!("Entorno listo en {}", venv_py_str)),
        );

        Ok(venv_py_str)
    })
    .await
    .map_err(|e| e.to_string())?;

    if let Err(ref err_msg) = result_python {
        emit_progress(
            &app,
            "error",
            0.0,
            "Error en la instalación",
            err_msg,
            Some(err_msg.clone()),
        );
    }

    result_python
}

pub fn save_onboarding_prefs(
    hf_token: Option<String>,
    local_speaker_name: Option<String>,
    onboarding_completed: bool,
) -> Result<(), String> {
    let mut map = read_settings_json();
    if let Some(tok) = hf_token {
        let trimmed = tok.trim();
        if !trimmed.is_empty() {
            map.insert(
                "hf_token".to_string(),
                serde_json::Value::String(trimmed.to_string()),
            );
        }
    }
    if let Some(name) = local_speaker_name {
        let trimmed = name.trim();
        if !trimmed.is_empty() {
            map.insert(
                "local_speaker_name".to_string(),
                serde_json::Value::String(trimmed.to_string()),
            );
        }
    }
    map.insert(
        "onboarding_completed".to_string(),
        serde_json::Value::Bool(onboarding_completed),
    );
    write_settings_json(&map)
}
