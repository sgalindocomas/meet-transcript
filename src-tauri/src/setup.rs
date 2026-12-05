use crate::audio;
use crate::backend::{
    app_data_dir, apply_no_window, augment_python_env_path, backend_log_file_path, home_dir,
    managed_venv_dir, managed_venv_python, probe_meet_transcript_health, resolve_backend_dir,
    resolve_python_executable, run_output_with_timeout, settings_file_path,
    verify_python_environment_fast, BackendState,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticCheck {
    pub id: String,
    pub category: String,
    pub title: String,
    pub status: String, // "ok" | "warning" | "error"
    pub summary: String,
    pub remediation: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemDiagnosticsReport {
    pub generated_at: String,
    pub os: String,
    pub arch: String,
    pub app_version: String,
    pub backend_url: String,
    pub backend_reachable: bool,
    pub settings_path: String,
    pub data_dir: String,
    pub backend_dir: String,
    pub backend_log_path: String,
    pub python_path: Option<String>,
    pub checks: Vec<DiagnosticCheck>,
    pub recent_logs: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetupStatus {
    pub python_ready: bool,
    pub python_path: Option<String>,
    pub nvidia_gpu: Option<String>,
    pub nvidia_driver: Option<String>,
    pub vram_mb: Option<u64>,
    pub free_disk_mb: Option<u64>,
    pub uv_available: bool,
    pub onboarding_completed: bool,
    pub hf_token_present: bool,
    pub local_speaker_name: String,
    pub os: String,
    pub preflight_issues: Vec<DiagnosticCheck>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetupProgressEvent {
    pub stage: String,
    pub progress: f32,
    pub title: String,
    pub explanation: String,
    pub log: Option<String>,
}

#[derive(Debug, Clone, Default)]
struct NvidiaGpuProbe {
    name: Option<String>,
    vram_mb: Option<u64>,
    driver_version: Option<String>,
}

fn app_bin_dir() -> PathBuf {
    app_data_dir().join("bin")
}

fn uv_binary_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "uv.exe"
    } else {
        "uv"
    }
}

fn uv_supports_torch_backend(uv_exe: &Path) -> bool {
    let mut cmd = Command::new(uv_exe);
    cmd.args(["pip", "install", "--help"]);
    apply_no_window(&mut cmd);
    if let Ok(out) = run_output_with_timeout(&mut cmd, Duration::from_secs(4)) {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            return text.contains("--torch-backend");
        }
    }
    false
}

fn find_uv_executable(app: &AppHandle, require_torch_backend: bool) -> Option<PathBuf> {
    let bin_name = uv_binary_name();

    let mut candidates: Vec<PathBuf> = vec![app_bin_dir().join(bin_name)];

    if let Ok(res_dir) = app.path().resource_dir() {
        candidates.push(res_dir.join(bin_name));
        candidates.push(res_dir.join("bin").join(bin_name));
    }

    for candidate in candidates {
        if candidate.exists() && (!require_torch_backend || uv_supports_torch_backend(&candidate)) {
            return Some(candidate);
        }
    }

    let sys_uv = PathBuf::from(bin_name);
    let mut cmd = Command::new(&sys_uv);
    cmd.arg("--version");
    apply_no_window(&mut cmd);
    if let Ok(out) = run_output_with_timeout(&mut cmd, Duration::from_secs(3)) {
        if out.status.success() && (!require_torch_backend || uv_supports_torch_backend(&sys_uv)) {
            return Some(sys_uv);
        }
    }

    None
}

fn detect_nvidia_gpu() -> NvidiaGpuProbe {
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
            "--query-gpu=name,memory.total,driver_version",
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
                    let vram_mb = parts
                        .get(1)
                        .and_then(|s| s.trim().parse::<u64>().ok());
                    let driver_version = parts
                        .get(2)
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty());
                    if name.is_some() {
                        return NvidiaGpuProbe {
                            name,
                            vram_mb,
                            driver_version,
                        };
                    }
                }
            }
        }
    }

    NvidiaGpuProbe::default()
}

fn parse_driver_major(driver: Option<&str>) -> Option<u32> {
    let drv = driver?.trim();
    let major_str = drv.split('.').next()?;
    major_str.parse::<u32>().ok()
}

#[cfg(target_os = "windows")]
pub fn available_disk_mb(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(
            lpDirectoryName: *const u16,
            lpFreeBytesAvailableToCaller: *mut u64,
            lpTotalNumberOfBytes: *mut u64,
            lpTotalNumberOfFreeBytes: *mut u64,
        ) -> i32;
    }

    let mut check = path.to_path_buf();
    while !check.exists() {
        if !check.pop() {
            break;
        }
    }
    if check.as_os_str().is_empty() {
        check = PathBuf::from(r"C:\");
    }

    let wide: Vec<u16> = check
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut free_avail: u64 = 0;
    let mut total: u64 = 0;
    let mut total_free: u64 = 0;
    let ok = unsafe {
        GetDiskFreeSpaceExW(wide.as_ptr(), &mut free_avail, &mut total, &mut total_free)
    };
    if ok != 0 {
        Some(free_avail / (1024 * 1024))
    } else {
        None
    }
}

#[cfg(not(target_os = "windows"))]
pub fn available_disk_mb(path: &Path) -> Option<u64> {
    let mut check = path.to_path_buf();
    while !check.exists() {
        if !check.pop() {
            break;
        }
    }
    if check.as_os_str().is_empty() {
        check = PathBuf::from("/");
    }

    let mut cmd = Command::new("df");
    cmd.env("LC_ALL", "C").arg("-Pm").arg(&check);
    let out = run_output_with_timeout(&mut cmd, Duration::from_secs(3)).ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let data_line = stdout.lines().nth(1)?;
    let cols: Vec<&str> = data_line.split_whitespace().collect();
    cols.get(3)?.parse::<u64>().ok()
}

fn check_os_runtime_dependencies() -> DiagnosticCheck {
    #[cfg(target_os = "windows")]
    {
        let sys_root = std::env::var("SystemRoot").unwrap_or_else(|_| r"C:\Windows".to_string());
        let sys32 = PathBuf::from(sys_root).join("System32");
        let required = ["vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"];
        let missing: Vec<&str> = required
            .iter()
            .copied()
            .filter(|dll| !sys32.join(dll).exists())
            .collect();

        if missing.is_empty() {
            DiagnosticCheck {
                id: "os_runtime".to_string(),
                category: "Sistema".to_string(),
                title: "Microsoft Visual C++ Redistributable (x64)".to_string(),
                status: "ok".to_string(),
                summary: "Librerías nativas VC++ detectadas correctamente en Windows.".to_string(),
                remediation: None,
            }
        } else {
            DiagnosticCheck {
                id: "os_runtime".to_string(),
                category: "Sistema".to_string(),
                title: "Microsoft Visual C++ Redistributable (x64)".to_string(),
                status: "error".to_string(),
                summary: format!(
                    "Faltan librerías C++ requeridas por PyTorch y WhisperX ({}).",
                    missing.join(", ")
                ),
                remediation: Some(
                    "Descarga e instala Microsoft Visual C++ 2015–2022 Redistributable (x64) desde https://aka.ms/vs/17/release/vc_redist.x64.exe (o ejecuta en PowerShell: winget install Microsoft.VCRedist.2015+.x64) y vuelve a intentarlo.".to_string(),
                ),
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        let mut tar_cmd = Command::new("tar");
        tar_cmd.arg("--version");
        let tar_ok = run_output_with_timeout(&mut tar_cmd, Duration::from_secs(2))
            .map(|o| o.status.success())
            .unwrap_or(false);

        if tar_ok {
            DiagnosticCheck {
                id: "os_runtime".to_string(),
                category: "Sistema".to_string(),
                title: "Utilidades base de Linux (tar)".to_string(),
                status: "ok".to_string(),
                summary: "Utilidad 'tar' disponible para descomprimir entornos portables.".to_string(),
                remediation: None,
            }
        } else {
            DiagnosticCheck {
                id: "os_runtime".to_string(),
                category: "Sistema".to_string(),
                title: "Utilidades base de Linux (tar)".to_string(),
                status: "error".to_string(),
                summary: "No se encontró el comando 'tar' en el sistema.".to_string(),
                remediation: Some(
                    "Instala 'tar' con tu gestor de paquetes (ej: sudo apt install tar o sudo dnf install tar).".to_string(),
                ),
            }
        }
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        DiagnosticCheck {
            id: "os_runtime".to_string(),
            category: "Sistema".to_string(),
            title: "Sistema operativo".to_string(),
            status: "warning".to_string(),
            summary: format!("SO actual: {}", std::env::consts::OS),
            remediation: None,
        }
    }
}

fn check_audio_subsystem() -> DiagnosticCheck {
    match audio::list_audio_devices() {
        Ok(devs) => {
            if devs.mics.is_empty() && devs.monitors.is_empty() {
                let hint = if cfg!(target_os = "windows") {
                    "Conecta un micrófono o altavoz y revisa Configuración de Windows -> Privacidad y seguridad -> Micrófono."
                } else {
                    "Comprueba que PipeWire o PulseAudio estén activos (systemctl --user status pipewire pipewire-pulse)."
                };
                DiagnosticCheck {
                    id: "audio".to_string(),
                    category: "Audio".to_string(),
                    title: "Captura de audio y micrófono".to_string(),
                    status: "warning".to_string(),
                    summary: "El subsistema de audio responde, pero no se detectaron micrófonos ni salidas activas.".to_string(),
                    remediation: Some(hint.to_string()),
                }
            } else if devs.mics.is_empty() {
                DiagnosticCheck {
                    id: "audio".to_string(),
                    category: "Audio".to_string(),
                    title: "Captura de audio y micrófono".to_string(),
                    status: "warning".to_string(),
                    summary: format!(
                        "Sin micrófonos detectados ({} salidas de sistema disponibles). Puedes transcribir audio del PC o archivos importados.",
                        devs.monitors.len()
                    ),
                    remediation: Some(if cfg!(target_os = "windows") {
                        "Conecta un micrófono o habilita el acceso al micrófono en Privacidad de Windows.".to_string()
                    } else {
                        "Conecta un micrófono o revisa las entradas en la configuración de sonido.".to_string()
                    }),
                }
            } else {
                DiagnosticCheck {
                    id: "audio".to_string(),
                    category: "Audio".to_string(),
                    title: "Captura de audio y micrófono".to_string(),
                    status: "ok".to_string(),
                    summary: format!(
                        "{} micrófono(s) y {} fuente(s) de sistema detectados.",
                        devs.mics.len(),
                        devs.monitors.len()
                    ),
                    remediation: None,
                }
            }
        }
        Err(err) => DiagnosticCheck {
            id: "audio".to_string(),
            category: "Audio".to_string(),
            title: "Captura de audio y micrófono".to_string(),
            status: "error".to_string(),
            summary: err,
            remediation: Some(if cfg!(target_os = "linux") {
                "Instala 'pulseaudio-utils' (sudo apt install pulseaudio-utils en Debian/Ubuntu o sudo dnf install pulseaudio-utils en Fedora) y verifica que PipeWire/PulseAudio esté en ejecución.".to_string()
            } else {
                "Verifica que el servicio Windows Audio esté activo y que ningún programa bloquee el dispositivo en modo exclusivo.".to_string()
            }),
        },
    }
}

fn check_disk_space(has_gpu: bool, python_ready: bool) -> (Option<u64>, DiagnosticCheck) {
    let data_dir = app_data_dir();
    let free_mb = available_disk_mb(&data_dir);
    let Some(mb) = free_mb else {
        return (
            None,
            DiagnosticCheck {
                id: "disk".to_string(),
                category: "Almacenamiento".to_string(),
                title: "Espacio libre en disco".to_string(),
                status: "ok".to_string(),
                summary: format!("Carpeta de datos: {}", data_dir.display()),
                remediation: None,
            },
        );
    };

    let gb = mb as f64 / 1024.0;
    let min_install_mb: u64 = if has_gpu { 4500 } else { 1800 };
    let critical_install_mb: u64 = if has_gpu { 2500 } else { 900 };

    if !python_ready && mb < critical_install_mb {
        (
            Some(mb),
            DiagnosticCheck {
                id: "disk".to_string(),
                category: "Almacenamiento".to_string(),
                title: "Espacio libre en disco".to_string(),
                status: "error".to_string(),
                summary: format!(
                    "Solo quedan {:.1} GB libres en {}. La instalación inicial requiere al menos {:.1} GB.",
                    gb,
                    data_dir.display(),
                    min_install_mb as f64 / 1024.0
                ),
                remediation: Some(
                    "Libera espacio en el disco principal antes de iniciar la instalación de PyTorch y WhisperX.".to_string(),
                ),
            },
        )
    } else if (!python_ready && mb < min_install_mb) || mb < 1024 {
        (
            Some(mb),
            DiagnosticCheck {
                id: "disk".to_string(),
                category: "Almacenamiento".to_string(),
                title: "Espacio libre en disco".to_string(),
                status: "warning".to_string(),
                summary: format!(
                    "Quedan {:.1} GB libres en {}. Puede resultar justo al descargar modelos WhisperX o grabar reuniones largas.",
                    gb,
                    data_dir.display()
                ),
                remediation: Some(
                    "Se recomienda disponer de al menos 5 GB libres para modelos y grabaciones WAV.".to_string(),
                ),
            },
        )
    } else {
        (
            Some(mb),
            DiagnosticCheck {
                id: "disk".to_string(),
                category: "Almacenamiento".to_string(),
                title: "Espacio libre en disco".to_string(),
                status: "ok".to_string(),
                summary: format!("{:.1} GB disponibles en {}.", gb, data_dir.display()),
                remediation: None,
            },
        )
    }
}

fn check_gpu_probe(gpu: &NvidiaGpuProbe) -> DiagnosticCheck {
    if let Some(ref name) = gpu.name {
        let drv = gpu.driver_version.as_deref().unwrap_or("desconocido");
        let vram_txt = gpu
            .vram_mb
            .map(|m| format!("{} MiB VRAM", m))
            .unwrap_or_else(|| "VRAM N/D".to_string());

        if let Some(major) = parse_driver_major(gpu.driver_version.as_deref()) {
            if major < 525 {
                return DiagnosticCheck {
                    id: "gpu".to_string(),
                    category: "Hardware".to_string(),
                    title: "GPU NVIDIA y controlador".to_string(),
                    status: "warning".to_string(),
                    summary: format!(
                        "{} ({}) detectada con driver antiguo ({}). PyTorch moderno requiere driver >= 525 para CUDA 12.",
                        name, vram_txt, drv
                    ),
                    remediation: Some(
                        "Actualiza el controlador oficial de NVIDIA para aprovechar aceleración CUDA completa; de lo contrario se usará una versión compatible anterior o CPU.".to_string(),
                    ),
                };
            }
        }

        DiagnosticCheck {
            id: "gpu".to_string(),
            category: "Hardware".to_string(),
            title: "GPU NVIDIA y controlador".to_string(),
            status: "ok".to_string(),
            summary: format!("{} ({}) · Driver NVIDIA {}", name, vram_txt, drv),
            remediation: None,
        }
    } else {
        DiagnosticCheck {
            id: "gpu".to_string(),
            category: "Hardware".to_string(),
            title: "Aceleración por hardware".to_string(),
            status: "warning".to_string(),
            summary: "No se detectó GPU NVIDIA compatible con CUDA. Se utilizará modo CPU (int8).".to_string(),
            remediation: Some(
                "En modo CPU la transcripción funciona 100 % en local pero más lenta; usa el modelo 'small' o 'medium'.".to_string(),
            ),
        }
    }
}

fn verify_python_environment_detailed(
    python_exe: &str,
    backend_dir: &Path,
) -> Result<String, String> {
    let mut cmd = Command::new(python_exe);
    if backend_dir.is_dir() {
        cmd.current_dir(backend_dir);
    }
    cmd.args([
        "-c",
        "import sys, fastapi, uvicorn, whisperx, torch; import hardware; f=hardware.find_ffmpeg(); print(f'OK|py={sys.version.split()[0]}|torch={torch.__version__}|cuda={torch.cuda.is_available()}|ffmpeg={bool(f)}')",
    ]);
    augment_python_env_path(&mut cmd, python_exe);
    apply_no_window(&mut cmd);

    let out = run_output_with_timeout(&mut cmd, Duration::from_secs(60))
        .map_err(|e| format!("Error ejecutando verificación de Python ({}): {}", python_exe, e))?;

    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();

    if out.status.success() && stdout.contains("OK|") {
        Ok(stdout)
    } else {
        let mut detail = String::new();
        if !stderr.is_empty() {
            detail.push_str(&stderr);
        }
        if !stdout.is_empty() {
            if !detail.is_empty() {
                detail.push('\n');
            }
            detail.push_str(&stdout);
        }
        if detail.is_empty() {
            detail = format!("Código de salida {:?}", out.status.code());
        }
        Err(detail)
    }
}

fn verify_core_imports_detailed(python_exe: &str) -> Result<(), String> {
    let mut cmd = Command::new(python_exe);
    cmd.args([
        "-c",
        "import fastapi, uvicorn, whisperx, torch; print('OK')",
    ]);
    augment_python_env_path(&mut cmd, python_exe);
    apply_no_window(&mut cmd);

    let out = run_output_with_timeout(&mut cmd, Duration::from_secs(60))
        .map_err(|e| format!("No se pudo lanzar {} para verificar módulos: {}", python_exe, e))?;

    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();

    if out.status.success() && stdout.contains("OK") {
        Ok(())
    } else {
        let combined = if !stderr.is_empty() {
            stderr
        } else if !stdout.is_empty() {
            stdout
        } else {
            format!("Proceso terminó con estado {:?}", out.status.code())
        };
        let hint = classify_install_error(&combined);
        Err(format!(
            "La verificación final de Python/WhisperX falló.{}\n\nDetalle técnico:\n{}",
            hint, combined
        ))
    }
}

fn classify_install_error(raw: &str) -> String {
    let lower = raw.to_lowercase();
    if lower.contains("winerror 126")
        || lower.contains("dll load failed")
        || lower.contains("vcruntime140")
        || lower.contains("msvcp140")
        || lower.contains("fbgemm.dll")
        || lower.contains("c10.dll")
    {
        return "\n\nCausa detectada: Falta Microsoft Visual C++ Redistributable (x64) en Windows.\nSolución: Instala https://aka.ms/vs/17/release/vc_redist.x64.exe (o ejecuta `winget install Microsoft.VCRedist.2015+.x64`) y pulsa Reintentar.".to_string();
    }
    if lower.contains("no space left on device")
        || lower.contains("os error 28")
        || lower.contains("os error 112")
        || lower.contains("not enough space")
        || lower.contains("espacio insuficiente")
    {
        return "\n\nCausa detectada: No hay suficiente espacio libre en disco para descargar e instalar PyTorch/WhisperX.\nSolución: Libera al menos 5 GB (GPU) o 2 GB (CPU) y vuelve a intentarlo.".to_string();
    }
    if lower.contains("os error 206") || lower.contains("filename or extension is too long") {
        return "\n\nCausa detectada: Ruta demasiado larga en Windows (límite clásico de 260 caracteres).\nSolución: Activa 'Win32 Long Paths' en Windows o ejecuta en PowerShell como Administrador:\nNew-ItemProperty -Path 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\FileSystem' -Name 'LongPathsEnabled' -Value 1 -PropertyType DWORD -Force".to_string();
    }
    if lower.contains("certificate")
        || lower.contains("ssl")
        || lower.contains("unknown issuer")
        || lower.contains("tls")
    {
        return "\n\nCausa detectada: Error de certificado SSL/TLS (posible proxy corporativo o inspección HTTPS de antivirus).\nSolución: Verifica tu conexión, desactiva temporalmente la inspección SSL o configura el certificado raíz del sistema.".to_string();
    }
    if lower.contains("access is denied")
        || lower.contains("permission denied")
        || lower.contains("os error 5")
        || lower.contains("os error 13")
        || lower.contains("os error 32")
    {
        return "\n\nCausa detectada: Permiso denegado o archivo bloqueado por otro proceso / antivirus.\nSolución: Cierra otras ventanas de Meet Transcript o procesos python.exe activos y verifica que tu antivirus no bloquee la carpeta local de la app.".to_string();
    }
    if lower.contains("dns error")
        || lower.contains("failed to lookup")
        || lower.contains("connection reset")
        || lower.contains("connection refused")
        || lower.contains("timed out")
        || lower.contains("tiempo de espera")
        || lower.contains("network is unreachable")
    {
        return "\n\nCausa detectada: Fallo de conexión a Internet descargando paquetes desde GitHub / PyPI / PyTorch.\nSolución: Comprueba tu conexión a Internet y vuelve a pulsar Instalar (la descarga se reanudará usando la caché local).".to_string();
    }
    String::new()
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
    let _ = app.emit(
        "backend://status",
        "Verificando entorno Python, audio y hardware...".to_string(),
    );
    let app_clone = app.clone();
    let (python_ready, python_path, gpu_probe, uv_available, free_disk_mb, preflight_issues) =
        tokio::task::spawn_blocking(move || {
            let candidate = resolve_python_executable();
            let ready = verify_python_environment_fast(&candidate);
            let gpu = detect_nvidia_gpu();
            let uv_ok = find_uv_executable(&app_clone, false).is_some();

            let os_check = check_os_runtime_dependencies();
            let audio_check = check_audio_subsystem();
            let (disk_mb, disk_check) = check_disk_space(gpu.name.is_some(), ready);
            let gpu_check = check_gpu_probe(&gpu);

            let mut issues = Vec::new();
            for chk in [os_check, audio_check, disk_check, gpu_check] {
                if chk.status != "ok" {
                    issues.push(chk);
                }
            }

            (ready, Some(candidate), gpu, uv_ok, disk_mb, issues)
        })
        .await
        .map_err(|e| e.to_string())?;

    // Also allow dev mode where an external Meet Transcript backend is already listening on /health
    let mut final_ready = python_ready;
    if !final_ready {
        if let Ok(client) = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_millis(500))
            .build()
        {
            if let Ok(true) = probe_meet_transcript_health(&client, port).await {
                final_ready = true;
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
        nvidia_gpu: gpu_probe.name,
        nvidia_driver: gpu_probe.driver_version,
        vram_mb: gpu_probe.vram_mb,
        free_disk_mb,
        uv_available,
        onboarding_completed,
        hf_token_present,
        local_speaker_name,
        os: std::env::consts::OS.to_string(),
        preflight_issues,
    })
}

pub async fn run_system_diagnostics(
    app: &AppHandle,
    state: &BackendState,
) -> Result<SystemDiagnosticsReport, String> {
    let port = state.current_port();
    let backend_url = state.base_url();
    let recent_logs = state.recent_logs();
    let app_clone = app.clone();

    let backend_reachable = if let Ok(client) = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_millis(800))
        .build()
    {
        matches!(probe_meet_transcript_health(&client, port).await, Ok(true))
    } else {
        false
    };

    let (checks, python_path, backend_dir, disk_logs) = tokio::task::spawn_blocking(move || {
        let mut checks = Vec::new();
        let backend_dir = resolve_backend_dir(&app_clone);

        // 1. OS Runtime (VC++ on Windows / tar on Linux)
        checks.push(check_os_runtime_dependencies());

        // 2. Audio Subsystem (WASAPI / PipeWire / PulseAudio)
        checks.push(check_audio_subsystem());

        // 3. GPU & Driver
        let gpu = detect_nvidia_gpu();
        checks.push(check_gpu_probe(&gpu));

        // 4. Python + WhisperX + PyTorch + FFmpeg
        let py_candidate = resolve_python_executable();
        let py_fast_ok = verify_python_environment_fast(&py_candidate);

        // 5. Disk space
        let (_, disk_check) = check_disk_space(gpu.name.is_some(), py_fast_ok);
        checks.push(disk_check);

        // 6. Bundled backend files
        if backend_dir.join("app.py").exists() {
            checks.push(DiagnosticCheck {
                id: "backend_files".to_string(),
                category: "Aplicación".to_string(),
                title: "Archivos del servidor local (python-backend)".to_string(),
                status: "ok".to_string(),
                summary: format!("Ubicados en {}", backend_dir.display()),
                remediation: None,
            });
        } else {
            checks.push(DiagnosticCheck {
                id: "backend_files".to_string(),
                category: "Aplicación".to_string(),
                title: "Archivos del servidor local (python-backend)".to_string(),
                status: "error".to_string(),
                summary: format!("No se encontró app.py en {}", backend_dir.display()),
                remediation: Some(
                    "Reinstala el paquete oficial de Meet Transcript (.exe/.msi/.deb/.rpm/.AppImage).".to_string(),
                ),
            });
        }

        // Detailed Python + FFmpeg probe
        if py_fast_ok {
            match verify_python_environment_detailed(&py_candidate, &backend_dir) {
                Ok(info) => {
                    let has_cuda = info.contains("cuda=True");
                    let has_ffmpeg = info.contains("ffmpeg=True");
                    checks.push(DiagnosticCheck {
                        id: "python_env".to_string(),
                        category: "Motor IA".to_string(),
                        title: "Entorno Python, PyTorch y WhisperX".to_string(),
                        status: if gpu.name.is_some() && !has_cuda {
                            "warning".to_string()
                        } else {
                            "ok".to_string()
                        },
                        summary: format!("Intérprete válido ({}) -> {}", py_candidate, info),
                        remediation: if gpu.name.is_some() && !has_cuda {
                            Some("Tienes una GPU NVIDIA, pero este entorno Python tiene PyTorch sin CUDA activo. Puedes reinstalar el entorno desde el Asistente inicial.".to_string())
                        } else {
                            None
                        },
                    });
                    checks.push(DiagnosticCheck {
                        id: "ffmpeg".to_string(),
                        category: "Motor IA".to_string(),
                        title: "Decodificador de audio FFmpeg".to_string(),
                        status: if has_ffmpeg { "ok".to_string() } else { "error".to_string() },
                        summary: if has_ffmpeg {
                            "FFmpeg disponible en el sistema o embebido vía imageio-ffmpeg.".to_string()
                        } else {
                            "No se encontró FFmpeg en PATH ni en imageio-ffmpeg.".to_string()
                        },
                        remediation: if has_ffmpeg {
                            None
                        } else {
                            Some("Ejecuta el Asistente inicial para instalar imageio-ffmpeg o instala ffmpeg en tu sistema.".to_string())
                        },
                    });
                }
                Err(err) => {
                    let hint = classify_install_error(&err);
                    checks.push(DiagnosticCheck {
                        id: "python_env".to_string(),
                        category: "Motor IA".to_string(),
                        title: "Entorno Python, PyTorch y WhisperX".to_string(),
                        status: "error".to_string(),
                        summary: format!("Fallo importando módulos en {}: {}", py_candidate, err),
                        remediation: Some(if !hint.is_empty() {
                            hint.trim().to_string()
                        } else {
                            "Abre el Asistente inicial para reinstalar o reparar el motor WhisperX.".to_string()
                        }),
                    });
                }
            }
        } else {
            checks.push(DiagnosticCheck {
                id: "python_env".to_string(),
                category: "Motor IA".to_string(),
                title: "Entorno Python, PyTorch y WhisperX".to_string(),
                status: "error".to_string(),
                summary: format!(
                    "Todavía no hay un entorno Python con WhisperX listo (candidato probado: {}).",
                    py_candidate
                ),
                remediation: Some(
                    "Abre el Asistente de configuración inicial y pulsa 'Instalar motor WhisperX'.".to_string(),
                ),
            });
        }

        // Read tail of backend.log on disk if memory logs are empty
        let log_file_lines: Vec<String> = std::fs::read_to_string(backend_log_file_path())
            .map(|txt| {
                let all: Vec<String> = txt.lines().map(|l| l.to_string()).collect();
                let start = all.len().saturating_sub(40);
                all[start..].to_vec()
            })
            .unwrap_or_default();

        (checks, Some(py_candidate), backend_dir, log_file_lines)
    })
    .await
    .map_err(|e| e.to_string())?;

    let mut final_checks = checks;
    final_checks.push(DiagnosticCheck {
        id: "backend_http".to_string(),
        category: "Servidor".to_string(),
        title: "Servidor API local (FastAPI / Uvicorn)".to_string(),
        status: if backend_reachable {
            "ok".to_string()
        } else {
            "warning".to_string()
        },
        summary: if backend_reachable {
            format!("Conectado y respondiendo en {}/health", backend_url)
        } else {
            format!("El servidor aún no está respondiendo en {}/health", backend_url)
        },
        remediation: if backend_reachable {
            None
        } else {
            Some("Si el entorno Python ya está instalado, pulsa 'Reintentar inicio' y revisa los logs inferiores.".to_string())
        },
    });

    let logs_out = if !recent_logs.is_empty() {
        let start = recent_logs.len().saturating_sub(40);
        recent_logs[start..].to_vec()
    } else {
        disk_logs
    };

    let now_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    Ok(SystemDiagnosticsReport {
        generated_at: format!("unix:{}", now_secs),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        app_version: app.package_info().version.to_string(),
        backend_url,
        backend_reachable,
        settings_path: settings_file_path().to_string_lossy().to_string(),
        data_dir: app_data_dir().to_string_lossy().to_string(),
        backend_dir: backend_dir.to_string_lossy().to_string(),
        backend_log_path: backend_log_file_path().to_string_lossy().to_string(),
        python_path,
        checks: final_checks,
        recent_logs: logs_out,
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
    if let Some(existing) = find_uv_executable(app, true) {
        return Ok(existing);
    }

    emit_progress(
        app,
        "uv",
        5.0,
        "Preparando gestor de paquetes uv",
        "Descargando el gestor ligero 'uv' actualizado para crear un entorno Python aislado sin tocar tu sistema.",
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
    let resp = client.get(url).send().await.map_err(|e| {
        let raw = format!("Error descargando uv desde {}: {}", url, e);
        format!("{}{}", raw, classify_install_error(&raw))
    })?;
    if !resp.status().is_success() {
        return Err(format!(
            "Error HTTP {} descargando uv desde {}",
            resp.status(),
            url
        ));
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
            let ps_out = run_output_with_timeout(&mut ps_cmd, Duration::from_secs(60))
                .map_err(|e| format!("No se pudo descomprimir uv.zip: {}", e))?;
            if !ps_out.status.success() {
                let err_txt = String::from_utf8_lossy(&ps_out.stderr);
                Err(format!("Error extrayendo uv.exe: {}", err_txt.trim()))
            } else {
                Ok(())
            }
        } else {
            Ok(())
        }
    } else {
        let mut tar_cmd = Command::new("tar");
        tar_cmd
            .arg("-xzf")
            .arg(&archive_path)
            .arg("--strip-components=1")
            .arg("-C")
            .arg(&bin_dir);
        let out = run_output_with_timeout(&mut tar_cmd, Duration::from_secs(30))
            .map_err(|e| format!("Error ejecutando 'tar' para extraer uv: {}", e))?;
        if !out.status.success() {
            let err_txt = String::from_utf8_lossy(&out.stderr);
            Err(format!("No se pudo extraer uv.tar.gz: {}", err_txt.trim()))
        } else {
            Ok(())
        }
    };

    let _ = std::fs::remove_file(&archive_path);
    extract_res?;
    let target_uv = bin_dir.join(uv_binary_name());
    if !target_uv.exists() {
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

    #[cfg(unix)]
    if target_uv.exists() {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&target_uv, std::fs::Permissions::from_mode(0o755));
    }

    if !target_uv.exists() {
        return Err(format!(
            "No se encontró {} después de extraer el archivo descargado.",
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

    let recent_lines: Arc<Mutex<VecDeque<String>>> =
        Arc::new(Mutex::new(VecDeque::with_capacity(24)));

    let stderr = child.stderr.take();
    let app_err = app.clone();
    let stage_s = stage.to_string();
    let title_s = title.to_string();
    let exp_s = explanation.to_string();
    let recent_err = Arc::clone(&recent_lines);
    let err_handle = std::thread::spawn(move || {
        if let Some(err_pipe) = stderr {
            let reader = BufReader::new(err_pipe);
            for line in reader.lines().map_while(Result::ok) {
                let clean = line.trim();
                if !clean.is_empty() {
                    if let Ok(mut buf) = recent_err.lock() {
                        if buf.len() >= 24 {
                            buf.pop_front();
                        }
                        buf.push_back(clean.to_string());
                    }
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
                if let Ok(mut buf) = recent_lines.lock() {
                    if buf.len() >= 24 {
                        buf.pop_front();
                    }
                    buf.push_back(clean.to_string());
                }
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
        let tail: String = recent_lines
            .lock()
            .map(|b| b.iter().cloned().collect::<Vec<_>>().join("\n"))
            .unwrap_or_default();
        let hint = classify_install_error(&tail);
        let detail_section = if tail.is_empty() {
            String::new()
        } else {
            format!("\n\nÚltimas líneas de salida:\n{}", tail)
        };
        return Err(format!(
            "El paso '{}' falló (código {:?}).{}{}",
            title,
            status.code(),
            hint,
            detail_section
        ));
    }
    Ok(())
}

pub async fn install_python_backend(app: AppHandle) -> Result<String, String> {
    let backend_dir = resolve_backend_dir(&app);
    let req_path = backend_dir.join("requirements.txt");
    if !req_path.exists() {
        let msg = format!(
            "No se encontró requirements.txt en {}. Reinstala la aplicación.",
            req_path.display()
        );
        emit_progress(&app, "error", 0.0, "Error en la instalación", &msg, Some(msg.clone()));
        return Err(msg);
    }

    // Check blocking OS dependencies upfront (e.g., missing VC++ Redistributable on Windows or tar on Linux)
    let os_check = check_os_runtime_dependencies();
    if os_check.status == "error" {
        let msg = format!(
            "{}\n\n{}",
            os_check.summary,
            os_check.remediation.unwrap_or_default()
        );
        emit_progress(
            &app,
            "error",
            0.0,
            "Requisito previo del sistema pendiente",
            &msg,
            Some(msg.clone()),
        );
        return Err(msg);
    }

    let uv_path = match ensure_uv(&app).await {
        Ok(p) => p,
        Err(e) => {
            emit_progress(&app, "error", 0.0, "Error preparando uv", &e, Some(e.clone()));
            return Err(e);
        }
    };

    let app_clone = app.clone();
    let result_python = tokio::task::spawn_blocking(move || -> Result<String, String> {
        // 1. Hardware & disk space check
        emit_progress(
            &app_clone,
            "hardware",
            15.0,
            "Detectando hardware y espacio disponible",
            "Comprobando GPU NVIDIA, controlador CUDA y almacenamiento libre en disco.",
            None,
        );
        let gpu = detect_nvidia_gpu();
        let has_cuda = gpu.name.is_some();

        let (_, disk_chk) = check_disk_space(has_cuda, false);
        if disk_chk.status == "error" {
            return Err(format!(
                "{}\n{}",
                disk_chk.summary,
                disk_chk.remediation.unwrap_or_default()
            ));
        }

        // Use uv's --torch-backend so Step 4 (whisperx) never overwrites CUDA PyTorch with CPU PyPI wheels on Windows
        // and never downloads 3.5 GB of CUDA libraries on CPU-only Linux machines.
        let torch_backend = if has_cuda { "auto" } else { "cpu" };

        let hw_log = if let Some(ref g) = gpu.name {
            format!(
                "GPU NVIDIA detectada: {} ({} MiB VRAM, driver {}) -> backend PyTorch seleccionado automáticamente (CUDA)",
                g,
                gpu.vram_mb.unwrap_or(0),
                gpu.driver_version.as_deref().unwrap_or("N/D")
            )
        } else {
            "Sin GPU NVIDIA detectada -> se instalará PyTorch ligero optimizado para CPU".to_string()
        };
        emit_progress(
            &app_clone,
            "hardware",
            20.0,
            "Hardware verificado",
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

        // 3. Install PyTorch + TorchAudio matching hardware backend
        let torch_exp = if has_cuda {
            "Descargando e instalando PyTorch + TorchAudio con soporte CUDA compatible con tu controlador NVIDIA."
        } else {
            "Descargando e instalando PyTorch + TorchAudio optimizado para CPU."
        };
        emit_progress(
            &app_clone,
            "pytorch",
            45.0,
            "Instalando motor PyTorch",
            torch_exp,
            Some(format!(
                "uv pip install torch torchaudio --torch-backend={}",
                torch_backend
            )),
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
                format!("--torch-backend={}", torch_backend),
                "torch".to_string(),
                "torchaudio".to_string(),
            ],
        )?;

        // 4. Install WhisperX + backend requirements keeping the exact same --torch-backend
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
                format!("--torch-backend={}", torch_backend),
                "whisperx".to_string(),
                "-r".to_string(),
                req_path.to_string_lossy().to_string(),
            ],
        )?;

        // 5. Verify installation with detailed error capture & save path in settings.json
        emit_progress(
            &app_clone,
            "verify",
            94.0,
            "Verificando instalación",
            "Comprobando que WhisperX, PyTorch y FastAPI cargan correctamente.",
            None,
        );
        verify_core_imports_detailed(&venv_py_str)?;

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
            Some(format!("Entorno verificado en {}", venv_py_str)),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_install_error_detects_vcredist_and_disk_space() {
        let vc = classify_install_error("OSError: [WinError 126] Error loading fbgemm.dll");
        assert!(vc.contains("Visual C++"));

        let disk = classify_install_error("OSError: [Errno 28] No space left on device");
        assert!(disk.contains("espacio libre"));
    }

    #[test]
    fn available_disk_mb_returns_value_for_temp_dir() {
        let mb = available_disk_mb(&std::env::temp_dir());
        assert!(mb.is_some());
    }
}
