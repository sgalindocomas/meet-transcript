use crate::audio;
use crate::backend::{
    app_data_dir, apply_no_window, augment_python_env_path, backend_log_file_path,
    ensure_backend_running, home_dir, managed_venv_dir, managed_venv_python,
    probe_meet_transcript_health, resolve_backend_dir, resolve_python_executable,
    run_output_with_timeout, settings_file_path, verify_python_environment_fast, BackendState,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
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
    pub impact: Option<String>,
    pub remediation: Option<String>,
    pub repair_action: Option<String>, // "repair_python" | "install_sherpa" | "prepare_sherpa_models" | "restart_backend" | "apply_recommended" | "open_settings" | "open_onboarding" | "copy_command" | "recheck"
    pub repair_label: Option<String>,
    pub repair_command: Option<String>,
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
    pub cuda_ready: bool,
    pub sherpa_ready: bool,
    pub sherpa_models_ready: bool,
    pub stt_provider: String,
    pub diarization_provider: String,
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

const ENV_MANIFEST_SCHEMA_VERSION: u32 = 1;
const ENV_MANIFEST_FILENAME: &str = ".env-manifest.json";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct EnvManifest {
    schema_version: u32,
    app_version: String,
    profile_id: String,
    torch_backend: String,
    gpu_name: Option<String>,
    compute_cap: Option<String>,
    driver_major: Option<u32>,
    #[serde(default)]
    packages: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Default)]
struct NvidiaGpuProbe {
    name: Option<String>,
    vram_mb: Option<u64>,
    driver_version: Option<String>,
    compute_cap: Option<String>,
}

impl NvidiaGpuProbe {
    fn compute_cap_tuple(&self) -> Option<(u32, u32)> {
        let cap = self.compute_cap.as_deref()?.trim();
        let mut parts = cap.split('.');
        let maj = parts.next()?.parse::<u32>().ok()?;
        let min = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
        Some((maj, min))
    }

    fn compute_major(&self) -> Option<u32> {
        self.compute_cap_tuple().map(|(maj, _)| maj)
    }

    fn is_pre_pascal(&self) -> bool {
        self.compute_major().map(|m| m < 6).unwrap_or(false)
    }

    fn is_blackwell_or_newer(&self) -> bool {
        if let Some(maj) = self.compute_major() {
            return maj >= 10;
        }
        if let Some(ref raw_name) = self.name {
            let lower = raw_name.to_lowercase();
            return lower.contains("rtx 50")
                || lower.contains("rtx pro")
                || lower.contains("blackwell")
                || lower.contains("gb10")
                || lower.contains("gb20")
                || lower.contains("b100")
                || lower.contains("b200");
        }
        false
    }
}

fn resolve_hardware_profile_id(gpu: &NvidiaGpuProbe) -> &'static str {
    if gpu.name.is_none() || gpu.is_pre_pascal() {
        return "cpu";
    }
    let min_cu12_driver: u32 = if cfg!(target_os = "windows") { 528 } else { 525 };
    let min_blackwell: u32 = if cfg!(target_os = "windows") { 572 } else { 570 };
    let drv_major = parse_driver_major(gpu.driver_version.as_deref());

    if gpu.is_blackwell_or_newer() {
        return match drv_major {
            Some(m) if m < min_blackwell => "cpu",
            _ => "cuda128",
        };
    }

    match drv_major {
        Some(m) if m >= 570 => "cuda128",
        Some(m) if m >= min_cu12_driver => "cuda126",
        Some(_) => "cpu",
        None => "cuda128",
    }
}

fn torch_package_specs(torch_backend: &str) -> [&'static str; 3] {
    if torch_backend == "cu130" {
        ["torch", "torchvision", "torchaudio"]
    } else {
        ["torch>=2.8.0,<2.9.0", "torchvision>=0.23.0,<0.24.0", "torchaudio>=2.8.0,<2.9.0"]
    }
}

fn ai_package_specs() -> [&'static str; 3] {
    [
        "whisperx>=3.8.4,<4.0",
        "faster-whisper>=1.1.0",
        "ctranslate2>=4.5.0",
    ]
}

/// Returns ordered PyTorch `--torch-backend` candidates tailored to the detected NVIDIA GPU & driver.
/// Avoids `--torch-backend=auto` pitfalls where:
/// 1) CUDA 13 drivers (e.g. RTX 5060) resolve `auto` -> `cu130`, which lacks `torch~=2.8.0` required by WhisperX >= 3.8.4, causing silent downgrades of WhisperX.
/// 2) Windows DCH drivers omit `nvml.dll` from `System32`, causing `auto` to silently fall back to CPU.
/// 3) Legacy drivers (< 525/528) or pre-Pascal GPUs (< sm_60) cannot run modern CTranslate2 CUDA 12 builds, so we target clean CPU instead of broken hybrids.
fn select_cuda_backend_candidates(gpu: &NvidiaGpuProbe) -> Vec<&'static str> {
    match resolve_hardware_profile_id(gpu) {
        "cuda128" if gpu.is_blackwell_or_newer() => vec!["cu128", "cu129"],
        "cuda128" => vec!["cu128", "cu126", "cu129"],
        "cuda126" => vec!["cu126", "cu128"],
        _ => vec!["cpu"],
    }
}

fn parse_torch_version_py_cuda(contents: &str) -> Option<String> {
    for raw_line in contents.lines() {
        let line = raw_line.trim();
        let Some(rest) = line.strip_prefix("cuda") else {
            continue;
        };
        let rest = rest.trim_start();
        let Some(eq_pos) = rest.find('=') else {
            continue;
        };
        let before_eq = rest[..eq_pos].trim();
        if !before_eq.is_empty() && !before_eq.starts_with(':') {
            continue;
        }
        let rhs = rest[eq_pos + 1..].trim();
        if rhs.starts_with("None") {
            return None;
        }
        let cleaned = rhs
            .trim_matches(|c| c == '\'' || c == '"')
            .split(|c: char| c == '\'' || c == '"' || c.is_whitespace() || c == '#')
            .next()
            .unwrap_or("")
            .trim();
        if !cleaned.is_empty() && cleaned != "None" {
            return Some(cleaned.to_string());
        }
    }
    None
}

fn cuda_version_supports_gpu(cuda_ver: &str, gpu: &NvidiaGpuProbe) -> bool {
    let mut parts = cuda_ver.trim().split('.');
    let Some(maj) = parts.next().and_then(|s| s.parse::<u32>().ok()) else {
        return false;
    };
    let min = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);

    if gpu.is_blackwell_or_newer() {
        (maj, min) >= (12, 8)
    } else {
        maj >= 11
    }
}

fn detect_python_torch_cuda_version(python_exe: &str) -> Option<String> {
    let py_path = Path::new(python_exe);
    if let Some(py_dir) = py_path.parent() {
        let env_root = py_dir.parent().unwrap_or(py_dir);
        let mut version_files = vec![
            py_dir
                .join("Lib")
                .join("site-packages")
                .join("torch")
                .join("version.py"),
            env_root
                .join("Lib")
                .join("site-packages")
                .join("torch")
                .join("version.py"),
        ];
        for py_ver in ["python3.11", "python3.12", "python3.10", "python3.13"] {
            version_files.push(
                env_root
                    .join("lib")
                    .join(py_ver)
                    .join("site-packages")
                    .join("torch")
                    .join("version.py"),
            );
        }
        for vf in version_files {
            if let Ok(txt) = std::fs::read_to_string(&vf) {
                return parse_torch_version_py_cuda(&txt);
            }
        }
    }

    let mut cmd = Command::new(python_exe);
    cmd.args([
        "-c",
        "import importlib.util, pathlib; sp=importlib.util.find_spec('torch'); p=pathlib.Path(sp.origin).with_name('version.py') if sp and sp.origin else None; print(p.read_text(encoding='utf-8', errors='ignore') if p and p.exists() else '')",
    ]);
    augment_python_env_path(&mut cmd, python_exe);
    apply_no_window(&mut cmd);
    if let Ok(out) = run_output_with_timeout(&mut cmd, Duration::from_secs(4)) {
        if out.status.success() {
            let txt = String::from_utf8_lossy(&out.stdout);
            return parse_torch_version_py_cuda(&txt);
        }
    }
    None
}

fn is_python_cuda_ready_for_gpu(python_exe: &str, gpu: &NvidiaGpuProbe) -> bool {
    if gpu.name.is_none() {
        return true;
    }
    match detect_python_torch_cuda_version(python_exe) {
        Some(cuda_ver) => cuda_version_supports_gpu(&cuda_ver, gpu),
        None => false,
    }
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

fn parse_nvidia_smi_csv(stdout: &str) -> NvidiaGpuProbe {
    let mut best: Option<((u32, u32, u64), NvidiaGpuProbe)> = None;
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').collect();
        let name = parts
            .first()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && *s != "[N/A]");
        if name.is_none() {
            continue;
        }
        let vram_mb = parts
            .get(1)
            .and_then(|s| s.trim().parse::<u64>().ok());
        let driver_version = parts
            .get(2)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && *s != "[N/A]");
        let compute_cap = parts
            .get(3)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && *s != "[N/A]");

        let probe = NvidiaGpuProbe {
            name,
            vram_mb,
            driver_version,
            compute_cap,
        };
        let (maj, min) = probe.compute_cap_tuple().unwrap_or((0, 0));
        let score = (maj, min, probe.vram_mb.unwrap_or(0));
        match &best {
            Some((best_score, _)) if *best_score >= score => {}
            _ => best = Some((score, probe)),
        }
    }
    best.map(|(_, p)| p).unwrap_or_default()
}

fn detect_nvidia_gpu() -> NvidiaGpuProbe {
    let mut candidates = vec![PathBuf::from("nvidia-smi")];
    if cfg!(target_os = "windows") {
        candidates.push(PathBuf::from(r"C:\Windows\System32\nvidia-smi.exe"));
        candidates.push(PathBuf::from(
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ));
    }

    let queries = [
        "--query-gpu=name,memory.total,driver_version,compute_cap",
        "--query-gpu=name,memory.total,driver_version",
    ];

    for exe in candidates {
        for query in queries {
            let mut cmd = Command::new(&exe);
            cmd.args([query, "--format=csv,noheader,nounits"]);
            apply_no_window(&mut cmd);
            if let Ok(out) = run_output_with_timeout(&mut cmd, Duration::from_secs(4)) {
                if out.status.success() {
                    let text = String::from_utf8_lossy(&out.stdout);
                    let probe = parse_nvidia_smi_csv(&text);
                    if probe.name.is_some() {
                        return probe;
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
                impact: None,
                remediation: None,
                repair_action: None,
                repair_label: None,
                repair_command: None,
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
                impact: Some(
                    "PyTorch, WhisperX y sus DLLs nativas (c10.dll, fbgemm.dll) no podrán cargarse y el motor de transcripción no arrancará."
                        .to_string(),
                ),
                remediation: Some(
                    "Descarga e instala Microsoft Visual C++ 2015–2022 Redistributable (x64) desde https://aka.ms/vs/17/release/vc_redist.x64.exe o ejecuta en PowerShell el comando winget y pulsa Reevaluar.".to_string(),
                ),
                repair_action: Some("copy_command".to_string()),
                repair_label: Some("Copiar comando winget".to_string()),
                repair_command: Some("winget install Microsoft.VCRedist.2015+.x64".to_string()),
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
                impact: None,
                remediation: None,
                repair_action: None,
                repair_label: None,
                repair_command: None,
            }
        } else {
            DiagnosticCheck {
                id: "os_runtime".to_string(),
                category: "Sistema".to_string(),
                title: "Utilidades base de Linux (tar)".to_string(),
                status: "error".to_string(),
                summary: "No se encontró el comando 'tar' en el sistema.".to_string(),
                impact: Some(
                    "El instalador automático no podrá descomprimir 'uv' ni preparar el entorno Python portátil."
                        .to_string(),
                ),
                remediation: Some(
                    "Instala 'tar' con el gestor de paquetes de tu distribución (ej: sudo apt install tar o sudo dnf install tar) y pulsa Reevaluar.".to_string(),
                ),
                repair_action: Some("copy_command".to_string()),
                repair_label: Some("Copiar comando".to_string()),
                repair_command: Some("sudo dnf install -y tar || sudo apt install -y tar".to_string()),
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
            impact: Some(
                "Este sistema operativo no cuenta con soporte completo probado para la captura de audio del sistema; la importación de archivos puede funcionar igualmente."
                    .to_string(),
            ),
            remediation: Some(
                "Comprueba la captura de audio manualmente en la pestaña Grabar o utiliza la importación directa de archivos de audio/vídeo."
                    .to_string(),
            ),
            repair_action: Some("recheck".to_string()),
            repair_label: Some("Reevaluar".to_string()),
            repair_command: None,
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
                    impact: Some(
                        "No podrás grabar reuniones en directo desde la aplicación, aunque sí podrás importar y transcribir archivos de audio/vídeo existentes."
                            .to_string(),
                    ),
                    remediation: Some(hint.to_string()),
                    repair_action: Some("recheck".to_string()),
                    repair_label: Some("Volver a detectar audio".to_string()),
                    repair_command: None,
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
                    impact: Some(
                        "Podrás grabar el audio del PC (otros participantes) y transcribir archivos importados, pero no se capturará tu propia voz por micrófono."
                            .to_string(),
                    ),
                    remediation: Some(if cfg!(target_os = "windows") {
                        "Conecta un micrófono o habilita el acceso al micrófono en Configuración de Windows -> Privacidad y seguridad -> Micrófono y pulsa Reevaluar.".to_string()
                    } else {
                        "Conecta un micrófono o revisa las entradas en la configuración de sonido de tu escritorio y pulsa Reevaluar.".to_string()
                    }),
                    repair_action: Some("recheck".to_string()),
                    repair_label: Some("Volver a detectar audio".to_string()),
                    repair_command: None,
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
                    impact: None,
                    remediation: None,
                    repair_action: None,
                    repair_label: None,
                    repair_command: None,
                }
            }
        }
        Err(err) => DiagnosticCheck {
            id: "audio".to_string(),
            category: "Audio".to_string(),
            title: "Captura de audio y micrófono".to_string(),
            status: "error".to_string(),
            summary: err,
            impact: Some(
                "La grabación en directo (micrófono y audio del sistema) no funcionará hasta reparar el subsistema de audio; la transcripción de archivos importados seguirá funcionando."
                    .to_string(),
            ),
            remediation: Some(if cfg!(target_os = "linux") {
                "Instala 'pulseaudio-utils' (sudo apt install pulseaudio-utils en Debian/Ubuntu o sudo dnf install pulseaudio-utils en Fedora) y verifica que PipeWire/PulseAudio esté en ejecución.".to_string()
            } else {
                "Verifica que el servicio Windows Audio esté activo, revisa los permisos de micrófono y asegúrate de que ningún programa bloquee el dispositivo en modo exclusivo.".to_string()
            }),
            repair_action: Some(if cfg!(target_os = "linux") {
                "copy_command".to_string()
            } else {
                "recheck".to_string()
            }),
            repair_label: Some(if cfg!(target_os = "linux") {
                "Copiar comando".to_string()
            } else {
                "Volver a detectar audio".to_string()
            }),
            repair_command: if cfg!(target_os = "linux") {
                Some("sudo dnf install -y pulseaudio-utils || sudo apt install -y pulseaudio-utils".to_string())
            } else {
                None
            },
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
                impact: None,
                remediation: None,
                repair_action: None,
                repair_label: None,
                repair_command: None,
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
                impact: Some(
                    "La instalación de PyTorch y WhisperX fallará por falta de espacio libre en disco antes de completarse."
                        .to_string(),
                ),
                remediation: Some(
                    "Libera espacio en el disco principal (al menos 5 GB con GPU NVIDIA o 2 GB en CPU) y vuelve a comprobar.".to_string(),
                ),
                repair_action: Some("recheck".to_string()),
                repair_label: Some("Comprobar espacio".to_string()),
                repair_command: None,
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
                impact: Some(
                    "La descarga de modelos WhisperX (~1–3 GB) o las grabaciones WAV largas podrían quedarse sin espacio durante una reunión."
                        .to_string(),
                ),
                remediation: Some(
                    "Libera espacio para disponer de al menos 5 GB libres para modelos de IA y grabaciones WAV temporales.".to_string(),
                ),
                repair_action: Some("recheck".to_string()),
                repair_label: Some("Comprobar espacio".to_string()),
                repair_command: None,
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
                impact: None,
                remediation: None,
                repair_action: None,
                repair_label: None,
                repair_command: None,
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
        let cap_txt = gpu
            .compute_cap
            .as_deref()
            .map(|c| format!(" · sm_{}", c.replace('.', "")))
            .unwrap_or_default();

        let min_cu12: u32 = if cfg!(target_os = "windows") { 528 } else { 525 };
        let min_blackwell: u32 = if cfg!(target_os = "windows") { 572 } else { 570 };

        if gpu.is_pre_pascal() {
            return DiagnosticCheck {
                id: "gpu".to_string(),
                category: "Hardware".to_string(),
                title: "GPU NVIDIA y controlador".to_string(),
                status: "warning".to_string(),
                summary: format!(
                    "{} ({}{}) detectada. Esta arquitectura es anterior a Pascal (sm_60).",
                    name, vram_txt, cap_txt
                ),
                impact: Some(
                    "CTranslate2 / WhisperX moderno requiere CUDA 12 (arquitectura Pascal sm_60 o superior). En esta GPU se instalará y ejecutará en modo CPU (int8).".to_string(),
                ),
                remediation: Some(
                    "Usa el perfil CPU recomendado ('small' o 'medium' en int8).".to_string(),
                ),
                repair_action: Some("apply_recommended".to_string()),
                repair_label: Some("Aplicar perfil CPU recomendado".to_string()),
                repair_command: None,
            };
        }

        if let Some(major) = parse_driver_major(gpu.driver_version.as_deref()) {
            if gpu.is_blackwell_or_newer() && major < min_blackwell {
                return DiagnosticCheck {
                    id: "gpu".to_string(),
                    category: "Hardware".to_string(),
                    title: "GPU NVIDIA y controlador".to_string(),
                    status: "warning".to_string(),
                    summary: format!(
                        "{} ({}{}) detectada con driver {}. Las gráficas RTX serie 50 / Blackwell requieren driver >= {} para CUDA 12.8+.",
                        name, vram_txt, cap_txt, drv, min_blackwell
                    ),
                    impact: Some(
                        "Tu GPU Blackwell no podrá activar CUDA 12.8+ con este controlador antiguo y las transcripciones se ejecutarán en CPU (mucho más lentas)."
                            .to_string(),
                    ),
                    remediation: Some(
                        "Actualiza el controlador Game Ready o Studio de NVIDIA desde nvidia.com/drivers, reinicia el equipo y pulsa Reevaluar para activar CUDA.".to_string(),
                    ),
                    repair_action: Some("recheck".to_string()),
                    repair_label: Some("Reevaluar GPU".to_string()),
                    repair_command: None,
                };
            }
            if major < min_cu12 {
                return DiagnosticCheck {
                    id: "gpu".to_string(),
                    category: "Hardware".to_string(),
                    title: "GPU NVIDIA y controlador".to_string(),
                    status: "warning".to_string(),
                    summary: format!(
                        "{} ({}{}) detectada con driver antiguo ({}). PyTorch y CTranslate2 con CUDA 12 requieren driver >= {}.",
                        name, vram_txt, cap_txt, drv, min_cu12
                    ),
                    impact: Some(
                        "Con un driver tan antiguo no es compatible CUDA 12; la app instalará dependencias en modo CPU (mucho más lento) hasta actualizar el controlador.".to_string(),
                    ),
                    remediation: Some(
                        "Actualiza el controlador oficial de NVIDIA desde nvidia.com/drivers y luego pulsa 'Reparar entorno Python' para activar aceleración CUDA 12.".to_string(),
                    ),
                    repair_action: Some("recheck".to_string()),
                    repair_label: Some("Reevaluar GPU".to_string()),
                    repair_command: None,
                };
            }
        }

        DiagnosticCheck {
            id: "gpu".to_string(),
            category: "Hardware".to_string(),
            title: "GPU NVIDIA y controlador".to_string(),
            status: "ok".to_string(),
            summary: format!("{} ({}{}) · Driver NVIDIA {}", name, vram_txt, cap_txt, drv),
            impact: None,
            remediation: None,
            repair_action: None,
            repair_label: None,
            repair_command: None,
        }
    } else {
        DiagnosticCheck {
            id: "gpu".to_string(),
            category: "Hardware".to_string(),
            title: "Aceleración por hardware".to_string(),
            status: "warning".to_string(),
            summary: "No se detectó GPU NVIDIA compatible con CUDA. Se utilizará modo CPU (int8).".to_string(),
            impact: Some(
                "La transcripción funcionará 100 % en local usando la CPU, pero tardará más tiempo que con una GPU NVIDIA (especialmente con modelos grandes)."
                    .to_string(),
            ),
            remediation: Some(
                "Aplica el perfil recomendado para CPU (modelo 'small' o 'medium' con precisión int8). Si tienes una GPU NVIDIA instalada, comprueba que los drivers oficiales estén activos.".to_string(),
            ),
            repair_action: Some("apply_recommended".to_string()),
            repair_label: Some("Aplicar perfil CPU recomendado".to_string()),
            repair_command: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RuntimeProbeJson {
    #[serde(default)]
    python_version: String,
    #[serde(default)]
    packages: BTreeMap<String, String>,
    #[serde(default)]
    torch_cuda_version: Option<String>,
    #[serde(default)]
    torch_cuda_available: bool,
    #[serde(default)]
    torch_kernel_ok: bool,
    #[serde(default)]
    ctranslate2_cuda_ok: bool,
    #[serde(default)]
    ctranslate2_compute_types: Vec<String>,
    #[serde(default)]
    cuda_error: Option<String>,
    #[serde(default)]
    ffmpeg_ok: bool,
    #[serde(default)]
    versions_ok: bool,
    #[serde(default)]
    missing_or_outdated: Vec<String>,
}

#[derive(Debug, Clone)]
struct InstalledRuntimeCheck {
    summary: String,
    torch_cuda_version: Option<String>,
    cuda_available: bool,
    cuda_kernel_ok: bool,
    ctranslate2_cuda_ok: bool,
    cuda_error: Option<String>,
    ffmpeg_ok: bool,
    versions_ok: bool,
    missing_or_outdated: Vec<String>,
    packages: BTreeMap<String, String>,
}

const DETAILED_ENV_PROBE_SCRIPT: &str = concat!(
    "import ctypes, importlib.metadata, importlib.util, inspect, json, os, pathlib, site, sys\n",
    "if sys.platform == 'win32':\n",
    "    ctypes.windll.kernel32.SetErrorMode(3)\n",
    "import fastapi, uvicorn, whisperx, faster_whisper, ctranslate2, torch, hardware\n",
    "hardware.configure_native_runtime_paths()\n",
    "if importlib.util.find_spec('torchvision') is not None:\n",
    "    import torchvision\n",
    "if importlib.util.find_spec('torchaudio') is not None:\n",
    "    import torchaudio\n",
    "from transformers import Pipeline\n",
    "def _ver(d):\n",
    "    try:\n",
    "        return importlib.metadata.version(d)\n",
    "    except Exception:\n",
    "        return ''\n",
    "def _vt(v):\n",
    "    out=[]\n",
    "    for s in str(v or '').split('+',1)[0].split('.'):\n",
    "        dg=''.join(c for c in s if c.isdigit())\n",
    "        if not dg:\n",
    "            break\n",
    "        out.append(int(dg))\n",
    "    return tuple(out)\n",
    "pkgs={'torch':getattr(torch,'__version__',_ver('torch')),'torchvision':_ver('torchvision'),'torchaudio':_ver('torchaudio'),'whisperx':_ver('whisperx'),'faster-whisper':_ver('faster-whisper'),'ctranslate2':_ver('ctranslate2'),'fastapi':_ver('fastapi'),'sherpa-onnx':_ver('sherpa-onnx')}\n",
    "issues=[]\n",
    "wx_t=_vt(pkgs['whisperx']); fw_t=_vt(pkgs['faster-whisper']); ct_t=_vt(pkgs['ctranslate2'])\n",
    "has_cb=False\n",
    "try:\n",
    "    has_cb='progress_callback' in inspect.signature(whisperx.asr.FasterWhisperPipeline.transcribe).parameters\n",
    "except Exception:\n",
    "    pass\n",
    "if wx_t and wx_t < (3,8,4) and not has_cb:\n",
    "    issues.append(f'whisperx=={pkgs[\"whisperx\"]} (<3.8.4)')\n",
    "if fw_t and fw_t < (1,1,0):\n",
    "    issues.append(f'faster-whisper=={pkgs[\"faster-whisper\"]} (<1.1.0)')\n",
    "if ct_t and ct_t < (4,5,0):\n",
    "    issues.append(f'ctranslate2=={pkgs[\"ctranslate2\"]} (<4.5.0)')\n",
    "f=hardware.find_ffmpeg()\n",
    "cv=getattr(torch.version,'cuda',None)\n",
    "ca=bool(torch.cuda.is_available())\n",
    "ko=False; cto=False; ctt=[]; ke=[]\n",
    "if ca:\n",
    "    try:\n",
    "        t=torch.zeros(4,device='cuda'); _=(t+1).sum().item(); ko=True\n",
    "    except Exception as e:\n",
    "        ke.append(f'torch: {e}')\n",
    "    try:\n",
    "        if int(ctranslate2.get_cuda_device_count()) > 0:\n",
    "            ctt=sorted(ctranslate2.get_supported_compute_types('cuda'))\n",
    "            cto=bool(ctt)\n",
    "        else:\n",
    "            ke.append('ctranslate2: sin dispositivos CUDA')\n",
    "    except Exception as e:\n",
    "        ke.append(f'ctranslate2: {e}')\n",
    "payload={'python_version':sys.version.split()[0],'packages':pkgs,'torch_cuda_version':cv,'torch_cuda_available':ca,'torch_kernel_ok':ko,'ctranslate2_cuda_ok':cto,'ctranslate2_compute_types':ctt,'cuda_error':(' | '.join(ke)).replace('\\n',' ') or None,'ffmpeg_ok':bool(f),'versions_ok':(len(issues)==0),'missing_or_outdated':issues}\n",
    "print('ENV_JSON:' + json.dumps(payload, ensure_ascii=False))"
);

const INSTALLED_RUNTIME_PROBE_SCRIPT: &str = concat!(
    "import ctypes, importlib.metadata, importlib.util, inspect, json, os, pathlib, site, sys\n",
    "if sys.platform == 'win32':\n",
    "    ctypes.windll.kernel32.SetErrorMode(3)\n",
    "def _prep_dlls():\n",
    "    cands=[]\n",
    "    for sp in ([site.getsitepackages()[0]] if site.getsitepackages() else []) + sys.path:\n",
    "        if not sp:\n",
    "            continue\n",
    "        p=pathlib.Path(sp)\n",
    "        if p.name != 'site-packages':\n",
    "            continue\n",
    "        if (p/'torch'/'lib').is_dir(): cands.append(str(p/'torch'/'lib'))\n",
    "        nv=p/'nvidia'\n",
    "        if nv.is_dir():\n",
    "            sub='bin' if sys.platform=='win32' else 'lib'\n",
    "            for d in nv.iterdir():\n",
    "                if (d/sub).is_dir(): cands.append(str(d/sub))\n",
    "    if cands:\n",
    "        os.environ['PATH']=os.pathsep.join(cands + [os.environ.get('PATH','')])\n",
    "        if sys.platform=='win32' and hasattr(os,'add_dll_directory'):\n",
    "            for d in cands:\n",
    "                try: os.add_dll_directory(d)\n",
    "                except Exception: pass\n",
    "_prep_dlls()\n",
    "import fastapi, uvicorn, whisperx, faster_whisper, ctranslate2, torch\n",
    "if importlib.util.find_spec('torchvision') is not None:\n",
    "    import torchvision\n",
    "if importlib.util.find_spec('torchaudio') is not None:\n",
    "    import torchaudio\n",
    "from transformers import Pipeline\n",
    "def _ver(d):\n",
    "    try:\n",
    "        return importlib.metadata.version(d)\n",
    "    except Exception:\n",
    "        return ''\n",
    "def _vt(v):\n",
    "    out=[]\n",
    "    for s in str(v or '').split('+',1)[0].split('.'):\n",
    "        dg=''.join(c for c in s if c.isdigit())\n",
    "        if not dg:\n",
    "            break\n",
    "        out.append(int(dg))\n",
    "    return tuple(out)\n",
    "pkgs={'torch':getattr(torch,'__version__',_ver('torch')),'torchvision':_ver('torchvision'),'torchaudio':_ver('torchaudio'),'whisperx':_ver('whisperx'),'faster-whisper':_ver('faster-whisper'),'ctranslate2':_ver('ctranslate2'),'fastapi':_ver('fastapi'),'sherpa-onnx':_ver('sherpa-onnx')}\n",
    "issues=[]\n",
    "wx_t=_vt(pkgs['whisperx']); fw_t=_vt(pkgs['faster-whisper']); ct_t=_vt(pkgs['ctranslate2'])\n",
    "has_cb=False\n",
    "try:\n",
    "    has_cb='progress_callback' in inspect.signature(whisperx.asr.FasterWhisperPipeline.transcribe).parameters\n",
    "except Exception:\n",
    "    pass\n",
    "if wx_t and wx_t < (3,8,4) and not has_cb:\n",
    "    issues.append(f'whisperx=={pkgs[\"whisperx\"]} (<3.8.4)')\n",
    "if fw_t and fw_t < (1,1,0):\n",
    "    issues.append(f'faster-whisper=={pkgs[\"faster-whisper\"]} (<1.1.0)')\n",
    "if ct_t and ct_t < (4,5,0):\n",
    "    issues.append(f'ctranslate2=={pkgs[\"ctranslate2\"]} (<4.5.0)')\n",
    "cv=getattr(torch.version,'cuda',None)\n",
    "ca=bool(torch.cuda.is_available())\n",
    "ko=False; cto=False; ctt=[]; ke=[]\n",
    "if ca:\n",
    "    try:\n",
    "        t=torch.zeros(4,device='cuda'); _=(t+1).sum().item(); ko=True\n",
    "    except Exception as e:\n",
    "        ke.append(f'torch: {e}')\n",
    "    try:\n",
    "        if int(ctranslate2.get_cuda_device_count()) > 0:\n",
    "            ctt=sorted(ctranslate2.get_supported_compute_types('cuda'))\n",
    "            cto=bool(ctt)\n",
    "        else:\n",
    "            ke.append('ctranslate2: sin dispositivos CUDA')\n",
    "    except Exception as e:\n",
    "        ke.append(f'ctranslate2: {e}')\n",
    "payload={'python_version':sys.version.split()[0],'packages':pkgs,'torch_cuda_version':cv,'torch_cuda_available':ca,'torch_kernel_ok':ko,'ctranslate2_cuda_ok':cto,'ctranslate2_compute_types':ctt,'cuda_error':(' | '.join(ke)).replace('\\n',' ') or None,'ffmpeg_ok':True,'versions_ok':(len(issues)==0),'missing_or_outdated':issues}\n",
    "print('RUNTIME_JSON:' + json.dumps(payload, ensure_ascii=False))"
);

fn parse_runtime_probe_json(marker_prefix: &str, stdout: &str) -> Option<InstalledRuntimeCheck> {
    let line = stdout.lines().find(|l| l.contains(marker_prefix))?;
    let json_str = line.split_once(marker_prefix)?.1.trim();
    let parsed: RuntimeProbeJson = serde_json::from_str(json_str).ok()?;
    let torch_v = parsed.packages.get("torch").cloned().unwrap_or_default();
    let wx_v = parsed.packages.get("whisperx").cloned().unwrap_or_default();
    let fw_v = parsed
        .packages
        .get("faster-whisper")
        .cloned()
        .unwrap_or_default();
    let ct_v = parsed.packages.get("ctranslate2").cloned().unwrap_or_default();
    let ct_types = if parsed.ctranslate2_compute_types.is_empty() {
        String::new()
    } else {
        format!(" [{}]", parsed.ctranslate2_compute_types.join(","))
    };
    let summary = format!(
        "py={} | torch={} | whisperx={} | faster-whisper={} | ctranslate2={} | cuda={} | ct2_cuda={}{}",
        if parsed.python_version.is_empty() { "?" } else { &parsed.python_version },
        if torch_v.is_empty() { "?" } else { &torch_v },
        if wx_v.is_empty() { "?" } else { &wx_v },
        if fw_v.is_empty() { "?" } else { &fw_v },
        if ct_v.is_empty() { "?" } else { &ct_v },
        parsed.torch_kernel_ok,
        parsed.ctranslate2_cuda_ok,
        ct_types,
    );
    Some(InstalledRuntimeCheck {
        summary,
        torch_cuda_version: parsed.torch_cuda_version.filter(|s| !s.trim().is_empty()),
        cuda_available: parsed.torch_cuda_available && parsed.torch_kernel_ok && parsed.ctranslate2_cuda_ok,
        cuda_kernel_ok: parsed.torch_kernel_ok,
        ctranslate2_cuda_ok: parsed.ctranslate2_cuda_ok,
        cuda_error: parsed.cuda_error.filter(|s| !s.trim().is_empty()),
        ffmpeg_ok: parsed.ffmpeg_ok,
        versions_ok: parsed.versions_ok,
        missing_or_outdated: parsed.missing_or_outdated,
        packages: parsed.packages,
    })
}

fn verify_python_environment_detailed(
    python_exe: &str,
    backend_dir: &Path,
) -> Result<InstalledRuntimeCheck, String> {
    let mut cmd = Command::new(python_exe);
    if backend_dir.is_dir() {
        cmd.current_dir(backend_dir);
    }
    cmd.args(["-c", DETAILED_ENV_PROBE_SCRIPT]);
    augment_python_env_path(&mut cmd, python_exe);
    apply_no_window(&mut cmd);

    let out = run_output_with_timeout(&mut cmd, Duration::from_secs(60))
        .map_err(|e| format!("Error ejecutando verificación de Python ({}): {}", python_exe, e))?;

    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();

    if out.status.success() {
        if let Some(parsed) = parse_runtime_probe_json("ENV_JSON:", &stdout) {
            return Ok(parsed);
        }
    }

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

fn verify_installed_runtime(python_exe: &str) -> Result<InstalledRuntimeCheck, String> {
    let mut cmd = Command::new(python_exe);
    cmd.args(["-c", INSTALLED_RUNTIME_PROBE_SCRIPT]);
    augment_python_env_path(&mut cmd, python_exe);
    apply_no_window(&mut cmd);

    let out = run_output_with_timeout(&mut cmd, Duration::from_secs(60))
        .map_err(|e| format!("No se pudo lanzar {} para verificar módulos: {}", python_exe, e))?;

    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();

    if out.status.success() {
        if let Some(parsed) = parse_runtime_probe_json("RUNTIME_JSON:", &stdout) {
            return Ok(parsed);
        }
    }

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

fn env_manifest_path_for_python(python_exe: &str) -> Option<PathBuf> {
    let py = Path::new(python_exe);
    let parent = py.parent()?;
    let env_root = if parent
        .file_name()
        .and_then(|n| n.to_str())
        .map(|n| n.eq_ignore_ascii_case("Scripts") || n.eq_ignore_ascii_case("bin"))
        .unwrap_or(false)
    {
        parent.parent()?
    } else {
        parent
    };
    Some(env_root.join(ENV_MANIFEST_FILENAME))
}

fn read_env_manifest(manifest_path: &Path) -> Option<EnvManifest> {
    let raw = std::fs::read_to_string(manifest_path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn write_env_manifest(manifest_path: &Path, manifest: &EnvManifest) -> Result<(), String> {
    let txt = serde_json::to_string_pretty(manifest).map_err(|e| e.to_string())?;
    std::fs::write(manifest_path, txt).map_err(|e| e.to_string())
}

fn evaluate_env_manifest_mismatch(
    manifest: &EnvManifest,
    gpu: &NvidiaGpuProbe,
) -> Option<String> {
    if manifest.schema_version != ENV_MANIFEST_SCHEMA_VERSION {
        return Some(format!(
            "El esquema de dependencias del entorno ({}) está desactualizado respecto a esta versión de la app ({}).",
            manifest.schema_version, ENV_MANIFEST_SCHEMA_VERSION
        ));
    }
    let expected_profile = resolve_hardware_profile_id(gpu);
    if manifest.profile_id != expected_profile {
        return Some(format!(
            "El entorno Python instalado corresponde al perfil '{}', pero el hardware/driver actual requiere '{}'.",
            manifest.profile_id, expected_profile
        ));
    }
    None
}

fn classify_install_error(raw: &str) -> String {
    let lower = raw.to_lowercase();
    if lower.contains("audiometadata")
        || lower.contains("list_audio_backends")
        || (lower.contains("torchaudio") && lower.contains("has no attribute"))
    {
        return "\n\nCausa detectada: Versión incompatible de torchaudio (>= 2.9) con pyannote.audio/WhisperX.\nSolución: Pulsa 'Reparar entorno Python' en el Diagnóstico para instalar torch<2.9 y torchaudio<2.9.".to_string();
    }
    if lower.contains("torchvision")
        || lower.contains("messagelogger@c10")
        || lower.contains("could not import module 'pipeline'")
    {
        return "\n\nCausa detectada: Desajuste de versión/ABI entre PyTorch (torch) y torchvision (p. ej. mezcla de builds CPU y CUDA).\nSolución: Pulsa 'Reparar' en el Asistente inicial para reinstalar conjuntamente torch, torchvision y torchaudio desde el mismo canal CUDA.".to_string();
    }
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

fn read_settings_json_from(path: &Path) -> serde_json::Map<String, serde_json::Value> {
    if let Ok(raw) = std::fs::read_to_string(path) {
        if let Ok(serde_json::Value::Object(map)) = serde_json::from_str(&raw) {
            return map;
        }
    }
    serde_json::Map::new()
}

fn read_settings_json() -> serde_json::Map<String, serde_json::Value> {
    read_settings_json_from(&settings_file_path())
}

fn write_settings_json_to(
    path: &Path,
    map: &serde_json::Map<String, serde_json::Value>,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let formatted = serde_json::to_string_pretty(map).map_err(|e| e.to_string())?;
    std::fs::write(path, formatted).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

fn write_settings_json(map: &serde_json::Map<String, serde_json::Value>) -> Result<(), String> {
    write_settings_json_to(&settings_file_path(), map)
}

fn has_hf_token_with_sources(
    settings_map: &serde_json::Map<String, serde_json::Value>,
    env_hf_token: Option<&str>,
    env_hub_token: Option<&str>,
    cache_token_path: &Path,
) -> bool {
    if settings_map
        .get("hf_token")
        .and_then(|v| v.as_str())
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false)
    {
        return true;
    }
    if env_hf_token.map(|s| !s.trim().is_empty()).unwrap_or(false)
        || env_hub_token.map(|s| !s.trim().is_empty()).unwrap_or(false)
    {
        return true;
    }
    if let Ok(txt) = std::fs::read_to_string(cache_token_path) {
        if !txt.trim().is_empty() {
            return true;
        }
    }
    false
}

fn has_hf_token_in_env_or_cache(settings_map: &serde_json::Map<String, serde_json::Value>) -> bool {
    let env_hf = std::env::var("HF_TOKEN").ok();
    let env_hub = std::env::var("HUGGINGFACE_HUB_TOKEN").ok();
    let cached = home_dir().join(".cache").join("huggingface").join("token");
    has_hf_token_with_sources(
        settings_map,
        env_hf.as_deref(),
        env_hub.as_deref(),
        &cached,
    )
}

fn resolve_stt_provider_from_map(
    settings_map: &serde_json::Map<String, serde_json::Value>,
) -> String {
    match settings_map
        .get("stt_provider")
        .and_then(|v| v.as_str())
        .map(str::trim)
    {
        Some("whisperx") => "whisperx".to_string(),
        _ => "whisperx".to_string(),
    }
}

fn resolve_diarization_provider_with_hf(
    settings_map: &serde_json::Map<String, serde_json::Value>,
    hf_token_present: bool,
) -> String {
    if let Some(raw) = settings_map
        .get("diarization_provider")
        .and_then(|v| v.as_str())
        .map(str::trim)
    {
        if matches!(raw, "sherpa_onnx" | "pyannote" | "none") {
            return raw.to_string();
        }
    }
    if hf_token_present {
        "pyannote".to_string()
    } else {
        "sherpa_onnx".to_string()
    }
}

fn check_sherpa_package_installed(python_exe: &str) -> bool {
    let mut cmd = Command::new(python_exe);
    cmd.args([
        "-c",
        "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('sherpa_onnx') is not None else 1)",
    ]);
    augment_python_env_path(&mut cmd, python_exe);
    apply_no_window(&mut cmd);
    run_output_with_timeout(&mut cmd, Duration::from_secs(6))
        .map(|out| out.status.success())
        .unwrap_or(false)
}

fn is_non_empty_file(path: &Path) -> bool {
    std::fs::metadata(path)
        .map(|m| m.is_file() && m.len() > 0)
        .unwrap_or(false)
}

fn sherpa_model_paths_in(data_dir: &Path) -> (PathBuf, PathBuf) {
    let sherpa_dir = data_dir.join("models").join("sherpa-onnx");
    let seg_model = sherpa_dir
        .join("sherpa-onnx-pyannote-segmentation-3-0")
        .join("model.onnx");
    let emb_model = sherpa_dir.join("3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx");
    (seg_model, emb_model)
}

fn are_sherpa_models_ready_in(data_dir: &Path) -> bool {
    let (seg_model, emb_model) = sherpa_model_paths_in(data_dir);
    is_non_empty_file(&seg_model) && is_non_empty_file(&emb_model)
}

fn build_diarization_diagnostic_check(
    stt_provider: &str,
    diarization_provider: &str,
    python_ready: bool,
    sherpa_ready: bool,
    sherpa_models_ready: bool,
    hf_token_present: bool,
) -> DiagnosticCheck {
    let stt_label = match stt_provider {
        "whisperx" => "WhisperX (Local)",
        other => other,
    };

    match diarization_provider {
        "sherpa_onnx" => {
            if !python_ready {
                DiagnosticCheck {
                    id: "providers_diarization".to_string(),
                    category: "Motor IA".to_string(),
                    title: "Proveedores IA activos (STT y Diarización)".to_string(),
                    status: "error".to_string(),
                    summary: format!(
                        "STT: {} · Diarización: Sherpa-ONNX (Local). Falta instalar el entorno Python/WhisperX base.",
                        stt_label
                    ),
                    impact: Some(
                        "Sin el entorno Python/WhisperX base no funcionarán ni la transcripción ni la separación local de hablantes."
                            .to_string(),
                    ),
                    remediation: Some(
                        "Pulsa 'Instalar motor WhisperX' para instalar automáticamente el entorno base junto con Sherpa-ONNX."
                            .to_string(),
                    ),
                    repair_action: Some("repair_python".to_string()),
                    repair_label: Some("Instalar motor WhisperX".to_string()),
                    repair_command: None,
                }
            } else if !sherpa_ready {
                DiagnosticCheck {
                    id: "providers_diarization".to_string(),
                    category: "Motor IA".to_string(),
                    title: "Proveedores IA activos (STT y Diarización)".to_string(),
                    status: "warning".to_string(),
                    summary: format!(
                        "STT: {} · Diarización: Sherpa-ONNX (Local). El paquete Python sherpa-onnx aún no está instalado.",
                        stt_label
                    ),
                    impact: Some(
                        "Podrás transcribir audio con normalidad, pero no se identificarán ni separarán los hablantes en local hasta instalar sherpa-onnx."
                            .to_string(),
                    ),
                    remediation: Some(
                        "Pulsa 'Instalar Sherpa-ONNX' para añadir solo este complemento ligero en tu entorno Python (sin reinstalar PyTorch)."
                            .to_string(),
                    ),
                    repair_action: Some("install_sherpa".to_string()),
                    repair_label: Some("Instalar Sherpa-ONNX".to_string()),
                    repair_command: None,
                }
            } else if !sherpa_models_ready {
                DiagnosticCheck {
                    id: "providers_diarization".to_string(),
                    category: "Motor IA".to_string(),
                    title: "Proveedores IA activos (STT y Diarización)".to_string(),
                    status: "warning".to_string(),
                    summary: format!(
                        "STT: {} · Diarización: Sherpa-ONNX (Local). Paquete listo; los modelos ONNX locales (~34 MB) aún no están descargados.",
                        stt_label
                    ),
                    impact: Some(
                        "La primera transcripción con diarización descargará ~34 MB desde Internet; si trabajas sin conexión, la separación de hablantes no estará disponible."
                            .to_string(),
                    ),
                    remediation: Some(
                        "Pulsa 'Descargar modelos ahora' para guardar los modelos ONNX en local y dejar la diarización lista 100 % offline."
                            .to_string(),
                    ),
                    repair_action: Some("prepare_sherpa_models".to_string()),
                    repair_label: Some("Descargar modelos (~34 MB)".to_string()),
                    repair_command: None,
                }
            } else {
                DiagnosticCheck {
                    id: "providers_diarization".to_string(),
                    category: "Motor IA".to_string(),
                    title: "Proveedores IA activos (STT y Diarización)".to_string(),
                    status: "ok".to_string(),
                    summary: format!(
                        "STT: {} · Diarización: Sherpa-ONNX (Local). Paquete y modelos ONNX listos para uso offline.",
                        stt_label
                    ),
                    impact: None,
                    remediation: None,
                    repair_action: None,
                    repair_label: None,
                    repair_command: None,
                }
            }
        }
        "pyannote" => {
            if hf_token_present {
                DiagnosticCheck {
                    id: "providers_diarization".to_string(),
                    category: "Motor IA".to_string(),
                    title: "Proveedores IA activos (STT y Diarización)".to_string(),
                    status: "ok".to_string(),
                    summary: format!(
                        "STT: {} · Diarización: PyAnnote (Hugging Face). Token de Hugging Face configurado.",
                        stt_label
                    ),
                    impact: None,
                    remediation: None,
                    repair_action: None,
                    repair_label: None,
                    repair_command: None,
                }
            } else {
                DiagnosticCheck {
                    id: "providers_diarization".to_string(),
                    category: "Motor IA".to_string(),
                    title: "Proveedores IA activos (STT y Diarización)".to_string(),
                    status: "warning".to_string(),
                    summary: format!(
                        "STT: {} · Diarización: PyAnnote (Hugging Face). Falta configurar el token HF_TOKEN para identificar hablantes.",
                        stt_label
                    ),
                    impact: Some(
                        "Las transcripciones se completarán con normalidad, pero todos los segmentos aparecerán sin separación automática de hablantes."
                            .to_string(),
                    ),
                    remediation: Some(
                        "Abre Ajustes para introducir tu token de Hugging Face (con acceso a PyAnnote) o cambia a Sherpa-ONNX (Local), que funciona sin token ni cuenta."
                            .to_string(),
                    ),
                    repair_action: Some("open_settings".to_string()),
                    repair_label: Some("Configurar en Ajustes".to_string()),
                    repair_command: None,
                }
            }
        }
        _ => DiagnosticCheck {
            id: "providers_diarization".to_string(),
            category: "Motor IA".to_string(),
            title: "Proveedores IA activos (STT y Diarización)".to_string(),
            status: "ok".to_string(),
            summary: format!(
                "STT: {} · Diarización: Sin diarización (desactivada).",
                stt_label
            ),
            impact: None,
            remediation: None,
            repair_action: None,
            repair_label: None,
            repair_command: None,
        },
    }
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
    let (
        python_ready,
        cuda_ready,
        sherpa_ready,
        sherpa_models_ready,
        python_path,
        gpu_probe,
        uv_available,
        free_disk_mb,
        preflight_issues,
    ) = tokio::task::spawn_blocking(move || {
        let candidate = resolve_python_executable();
        let fast_ready = verify_python_environment_fast(&candidate);
        let gpu = detect_nvidia_gpu();
        let expects_cuda = resolve_hardware_profile_id(&gpu) != "cpu";

        let mut ready = fast_ready;
        let mut cuda_ok = !expects_cuda;
        let mut env_issue: Option<DiagnosticCheck> = None;

        if fast_ready {
            let manifest_mismatch = env_manifest_path_for_python(&candidate)
                .and_then(|p| read_env_manifest(&p))
                .and_then(|m| evaluate_env_manifest_mismatch(&m, &gpu));

            match verify_installed_runtime(&candidate) {
                Ok(rt) => {
                    if !rt.versions_ok {
                        ready = false;
                        cuda_ok = false;
                        env_issue = Some(DiagnosticCheck {
                            id: "python_env_outdated".to_string(),
                            category: "Motor IA".to_string(),
                            title: "Entorno Python desactualizado".to_string(),
                            status: "error".to_string(),
                            summary: format!(
                                "El entorno Python ({}) tiene paquetes incompatibles o antiguos: {}.",
                                candidate,
                                rt.missing_or_outdated.join(", ")
                            ),
                            impact: Some(
                                "La transcripción puede fallar por incompatibilidad de API (p. ej. progress_callback o modelos turbo)."
                                    .to_string(),
                            ),
                            remediation: Some(
                                "Pulsa 'Instalar/Reparar' para crear un entorno limpio con las versiones verificadas.".to_string(),
                            ),
                            repair_action: Some("repair_python".to_string()),
                            repair_label: Some("Reinstalar entorno limpio".to_string()),
                            repair_command: None,
                        });
                    } else if let Some(mismatch_msg) = manifest_mismatch {
                        cuda_ok = if expects_cuda {
                            rt.cuda_available && rt.cuda_kernel_ok && rt.ctranslate2_cuda_ok
                        } else {
                            true
                        };
                        env_issue = Some(DiagnosticCheck {
                            id: "python_env_mismatch".to_string(),
                            category: "Motor IA".to_string(),
                            title: "Cambio de hardware o perfil detectado".to_string(),
                            status: "warning".to_string(),
                            summary: mismatch_msg,
                            impact: Some(
                                "Las dependencias instaladas no coinciden con el hardware/perfil actual de este equipo."
                                    .to_string(),
                            ),
                            remediation: Some(
                                "Pulsa 'Reinstalar entorno limpio' para ajustar PyTorch y WhisperX a tu hardware actual."
                                    .to_string(),
                            ),
                            repair_action: Some("repair_python".to_string()),
                            repair_label: Some("Reinstalar entorno limpio".to_string()),
                            repair_command: None,
                        });
                    } else if expects_cuda {
                        cuda_ok = rt.cuda_available
                            && rt.cuda_kernel_ok
                            && rt.ctranslate2_cuda_ok
                            && is_python_cuda_ready_for_gpu(&candidate, &gpu);
                    } else {
                        cuda_ok = true;
                    }
                }
                Err(err) => {
                    ready = false;
                    cuda_ok = !expects_cuda;
                    env_issue = Some(DiagnosticCheck {
                        id: "python_env_broken".to_string(),
                        category: "Motor IA".to_string(),
                        title: "Entorno Python dañado".to_string(),
                        status: "error".to_string(),
                        summary: format!("Fallo verificando {} -> {}", candidate, err),
                        impact: Some(
                            "El entorno Python actual no supera la comprobación completa de PyTorch/CTranslate2/WhisperX."
                                .to_string(),
                        ),
                        remediation: Some(
                            "Reinstala el entorno limpio desde el asistente inicial o Diagnóstico."
                                .to_string(),
                        ),
                        repair_action: Some("repair_python".to_string()),
                        repair_label: Some("Reinstalar entorno limpio".to_string()),
                        repair_command: None,
                    });
                }
            }
        }

        let sherpa_pkg_ready = if ready {
            check_sherpa_package_installed(&candidate)
        } else {
            false
        };
        let sherpa_models_ok = are_sherpa_models_ready_in(&app_data_dir());
        let uv_ok = find_uv_executable(&app_clone, false).is_some();

        let os_check = check_os_runtime_dependencies();
        let audio_check = check_audio_subsystem();
        let (disk_mb, disk_check) = check_disk_space(expects_cuda, ready && cuda_ok);
        let gpu_check = check_gpu_probe(&gpu);

        let mut issues = Vec::new();
        for chk in [os_check, audio_check, disk_check, gpu_check] {
            if chk.status != "ok" {
                issues.push(chk);
            }
        }
        if let Some(ei) = env_issue {
            issues.push(ei);
        }

        (
            ready,
            cuda_ok,
            sherpa_pkg_ready,
            sherpa_models_ok,
            Some(candidate),
            gpu,
            uv_ok,
            disk_mb,
            issues,
        )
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
    let stt_provider = resolve_stt_provider_from_map(&settings_map);
    let diarization_provider = resolve_diarization_provider_with_hf(&settings_map, hf_token_present);
    let local_speaker_name = default_speaker_name(&settings_map);

    Ok(SetupStatus {
        python_ready: final_ready,
        cuda_ready,
        sherpa_ready,
        sherpa_models_ready,
        stt_provider,
        diarization_provider,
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

    let (checks, python_path, py_fast_ok, backend_dir, disk_logs) = tokio::task::spawn_blocking(move || {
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
                impact: None,
                remediation: None,
                repair_action: None,
                repair_label: None,
                repair_command: None,
            });
        } else {
            checks.push(DiagnosticCheck {
                id: "backend_files".to_string(),
                category: "Aplicación".to_string(),
                title: "Archivos del servidor local (python-backend)".to_string(),
                status: "error".to_string(),
                summary: format!("No se encontró app.py en {}", backend_dir.display()),
                impact: Some(
                    "La aplicación no puede arrancar el servidor local porque faltan archivos internos del instalador."
                        .to_string(),
                ),
                remediation: Some(
                    "Descarga y reinstala el paquete oficial de Meet Transcript (.exe/.msi/.deb/.rpm/.AppImage) para restaurar los archivos internos.".to_string(),
                ),
                repair_action: Some("recheck".to_string()),
                repair_label: Some("Volver a comprobar".to_string()),
                repair_command: None,
            });
        }

        // Detailed Python + FFmpeg + CTranslate2 + Manifest probe
        if py_fast_ok {
            let expects_cuda = resolve_hardware_profile_id(&gpu) != "cpu";
            let manifest_mismatch = env_manifest_path_for_python(&py_candidate)
                .and_then(|p| read_env_manifest(&p))
                .and_then(|m| evaluate_env_manifest_mismatch(&m, &gpu));

            match verify_python_environment_detailed(&py_candidate, &backend_dir) {
                Ok(rt) => {
                    let has_cuda = rt.cuda_available && rt.cuda_kernel_ok && rt.ctranslate2_cuda_ok;
                    let cuda_missing = expects_cuda && !has_cuda;
                    let outdated = !rt.versions_ok;

                    let (status, impact, remediation, repair_action, repair_label) = if outdated {
                        (
                            "error".to_string(),
                            Some(format!(
                                "Versiones obsoletas o incompatibles detectadas ({}). Pueden provocar errores en transcripción como progress_callback o falta de modelos turbo.",
                                rt.missing_or_outdated.join(", ")
                            )),
                            Some("Pulsa 'Reinstalar entorno limpio' para crear un entorno aislado con WhisperX >= 3.8.4, faster-whisper >= 1.1.0 y PyTorch compatible.".to_string()),
                            Some("repair_python".to_string()),
                            Some("Reinstalar entorno limpio".to_string()),
                        )
                    } else if cuda_missing {
                        let detail = rt
                            .cuda_error
                            .clone()
                            .unwrap_or_else(|| "CUDA no activo en PyTorch o CTranslate2".to_string());
                        (
                            "warning".to_string(),
                            Some(format!(
                                "Tienes una GPU NVIDIA compatible con CUDA 12, pero la aceleración CUDA completa no está activa ({}). Las transcripciones irán en CPU.",
                                detail
                            )),
                            Some("Pulsa 'Reparar soporte CUDA' para reinstalar de forma limpia PyTorch, CTranslate2/cuBLAS/cuDNN y WhisperX para tu GPU.".to_string()),
                            Some("repair_python".to_string()),
                            Some("Reparar soporte CUDA".to_string()),
                        )
                    } else if let Some(ref mismatch_msg) = manifest_mismatch {
                        (
                            "warning".to_string(),
                            Some(format!(
                                "{} Es recomendable regenerar el entorno limpio para asegurar coherencia con el equipo.",
                                mismatch_msg
                            )),
                            Some("Pulsa 'Reinstalar entorno limpio' para alinear las dependencias con el perfil actual.".to_string()),
                            Some("repair_python".to_string()),
                            Some("Reinstalar entorno limpio".to_string()),
                        )
                    } else {
                        ("ok".to_string(), None, None, None, None)
                    };

                    checks.push(DiagnosticCheck {
                        id: "python_env".to_string(),
                        category: "Motor IA".to_string(),
                        title: "Entorno Python, PyTorch y WhisperX".to_string(),
                        status,
                        summary: format!("Intérprete válido ({}) -> {}", py_candidate, rt.summary),
                        impact,
                        remediation,
                        repair_action,
                        repair_label,
                        repair_command: None,
                    });
                    checks.push(DiagnosticCheck {
                        id: "ffmpeg".to_string(),
                        category: "Motor IA".to_string(),
                        title: "Decodificador de audio FFmpeg".to_string(),
                        status: if rt.ffmpeg_ok { "ok".to_string() } else { "error".to_string() },
                        summary: if rt.ffmpeg_ok {
                            "FFmpeg disponible en el sistema o embebido vía imageio-ffmpeg.".to_string()
                        } else {
                            "No se encontró FFmpeg en PATH ni en imageio-ffmpeg.".to_string()
                        },
                        impact: if rt.ffmpeg_ok {
                            None
                        } else {
                            Some(
                                "Sin FFmpeg no es posible decodificar archivos de audio/vídeo (.mp3, .m4a, .mp4, .wav) y las transcripciones fallarán."
                                    .to_string(),
                            )
                        },
                        remediation: if rt.ffmpeg_ok {
                            None
                        } else {
                            Some("Pulsa 'Reparar FFmpeg' para instalar imageio-ffmpeg en el entorno Python aislado, o instala ffmpeg en tu sistema.".to_string())
                        },
                        repair_action: if rt.ffmpeg_ok {
                            None
                        } else {
                            Some("repair_python".to_string())
                        },
                        repair_label: if rt.ffmpeg_ok {
                            None
                        } else {
                            Some("Reparar FFmpeg".to_string())
                        },
                        repair_command: None,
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
                        impact: Some(
                            "El motor de transcripción no podrá ejecutar trabajos ni cargar modelos debido a paquetes dañados, DLLs faltantes o incompatibilidad entre PyTorch y torchvision."
                                .to_string(),
                        ),
                        remediation: Some(if !hint.is_empty() {
                            hint.trim().to_string()
                        } else {
                            "Pulsa 'Reparar entorno Python' para reinstalar de forma limpia PyTorch, TorchVision, TorchAudio y WhisperX.".to_string()
                        }),
                        repair_action: Some("repair_python".to_string()),
                        repair_label: Some("Reparar entorno Python".to_string()),
                        repair_command: None,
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
                impact: Some(
                    "No podrás transcribir grabaciones ni archivos importados hasta instalar el entorno Python con WhisperX."
                        .to_string(),
                ),
                remediation: Some(
                    "Pulsa 'Instalar motor WhisperX' para crear automáticamente el entorno Python 3.11 aislado con PyTorch, WhisperX y FFmpeg.".to_string(),
                ),
                repair_action: Some("repair_python".to_string()),
                repair_label: Some("Instalar motor WhisperX".to_string()),
                repair_command: None,
            });
        }

        // 7. Active STT & Diarization providers readiness
        let settings_map = read_settings_json();
        let hf_present = has_hf_token_in_env_or_cache(&settings_map);
        let stt_provider = resolve_stt_provider_from_map(&settings_map);
        let diarization_provider = resolve_diarization_provider_with_hf(&settings_map, hf_present);
        let sherpa_pkg_ok = if py_fast_ok {
            check_sherpa_package_installed(&py_candidate)
        } else {
            false
        };
        let sherpa_models_ok = are_sherpa_models_ready_in(&app_data_dir());
        checks.push(build_diarization_diagnostic_check(
            &stt_provider,
            &diarization_provider,
            py_fast_ok,
            sherpa_pkg_ok,
            sherpa_models_ok,
            hf_present,
        ));

        // Read tail of backend.log on disk if memory logs are empty
        let log_file_lines: Vec<String> = std::fs::read_to_string(backend_log_file_path())
            .map(|txt| {
                let all: Vec<String> = txt.lines().map(|l| l.to_string()).collect();
                let start = all.len().saturating_sub(40);
                all[start..].to_vec()
            })
            .unwrap_or_default();

        (checks, Some(py_candidate), py_fast_ok, backend_dir, log_file_lines)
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
            "error".to_string()
        },
        summary: if backend_reachable {
            format!("Conectado y respondiendo en {}/health", backend_url)
        } else {
            format!("El servidor aún no está respondiendo en {}/health", backend_url)
        },
        impact: if backend_reachable {
            None
        } else {
            Some(
                "La interfaz no puede comunicarse con el motor local, por lo que no se pueden iniciar transcripciones ni consultar sesiones hasta que el servidor arranque."
                    .to_string(),
            )
        },
        remediation: if backend_reachable {
            None
        } else if py_fast_ok {
            Some("Pulsa 'Reiniciar servidor local' para relanzar FastAPI/Uvicorn. Si vuelve a fallar, revisa los logs inferiores o repara el entorno Python.".to_string())
        } else {
            Some("Instala primero el motor Python/WhisperX; el servidor local arrancará automáticamente al terminar.".to_string())
        },
        repair_action: if backend_reachable {
            None
        } else if py_fast_ok {
            Some("restart_backend".to_string())
        } else {
            Some("repair_python".to_string())
        },
        repair_label: if backend_reachable {
            None
        } else if py_fast_ok {
            Some("Reiniciar servidor local".to_string())
        } else {
            Some("Instalar motor WhisperX".to_string())
        },
        repair_command: None,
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
    #[cfg(target_os = "windows")]
    {
        let nvsmi = PathBuf::from(r"C:\Program Files\NVIDIA Corporation\NVSMI");
        if nvsmi.is_dir() {
            let mut paths = vec![nvsmi];
            if let Some(existing) = std::env::var_os("PATH") {
                paths.extend(std::env::split_paths(&existing));
            }
            if let Ok(joined) = std::env::join_paths(paths) {
                cmd.env("PATH", joined);
            }
        }
    }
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

fn venv_python_in_dir(venv_dir: &Path) -> PathBuf {
    if cfg!(target_os = "windows") {
        venv_dir.join("Scripts").join("python.exe")
    } else {
        venv_dir.join("bin").join("python")
    }
}

fn rename_dir_with_retries(src: &Path, dst: &Path) -> std::io::Result<()> {
    let mut last_err = None;
    for attempt in 0..6 {
        match std::fs::rename(src, dst) {
            Ok(()) => return Ok(()),
            Err(e) => {
                last_err = Some(e);
                if attempt < 5 {
                    std::thread::sleep(Duration::from_millis(250));
                }
            }
        }
    }
    Err(last_err.unwrap_or_else(|| std::io::Error::new(std::io::ErrorKind::Other, "rename failed")))
}

fn swap_staging_venv(staging_dir: &Path, venv_dir: &Path) -> Result<(), String> {
    let backup_dir = venv_dir.with_file_name("venv.backup");
    if backup_dir.exists() {
        let _ = std::fs::remove_dir_all(&backup_dir);
    }

    let had_existing = venv_dir.exists();
    if had_existing {
        rename_dir_with_retries(venv_dir, &backup_dir).map_err(|e| {
            format!(
                "No se pudo apartar el entorno Python anterior ({}): {}. Cierra procesos python activos o revisa si el antivirus bloquea la carpeta.",
                venv_dir.display(),
                e
            )
        })?;
    }

    if let Err(e) = rename_dir_with_retries(staging_dir, venv_dir) {
        if had_existing && backup_dir.exists() {
            let _ = rename_dir_with_retries(&backup_dir, venv_dir);
        }
        return Err(format!(
            "No se pudo activar el nuevo entorno Python en {}: {}",
            venv_dir.display(),
            e
        ));
    }

    if backup_dir.exists() {
        let _ = std::fs::remove_dir_all(&backup_dir);
    }
    Ok(())
}

pub async fn install_python_backend(
    app: AppHandle,
    backend_state: Arc<BackendState>,
) -> Result<String, String> {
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
        // Stop any running managed uvicorn process before modifying venv so Windows releases DLL file locks.
        backend_state.shutdown();
        #[cfg(target_os = "windows")]
        std::thread::sleep(Duration::from_millis(350));

        // 1. Hardware & disk space check
        emit_progress(
            &app_clone,
            "hardware",
            15.0,
            "Detectando hardware y espacio disponible",
            "Comprobando GPU NVIDIA, arquitectura CUDA, controlador y almacenamiento libre en disco.",
            None,
        );
        let gpu = detect_nvidia_gpu();
        let profile_id = resolve_hardware_profile_id(&gpu);
        let expects_cuda = profile_id != "cpu";
        let has_nvidia_hw = gpu.name.is_some();

        let (_, disk_chk) = check_disk_space(expects_cuda, false);
        if disk_chk.status == "error" {
            return Err(format!(
                "{}\n{}",
                disk_chk.summary,
                disk_chk.remediation.unwrap_or_default()
            ));
        }

        let backend_candidates = select_cuda_backend_candidates(&gpu);
        let primary_backend = backend_candidates.first().copied().unwrap_or("cpu");

        let hw_log = if let Some(ref g) = gpu.name {
            let cap_label = gpu
                .compute_cap
                .as_deref()
                .map(|c| format!(", sm_{}", c.replace('.', "")))
                .unwrap_or_default();
            format!(
                "GPU NVIDIA detectada: {} ({} MiB VRAM{}, driver {}) -> perfil '{}' (canal PyTorch: {}, alternativas: {})",
                g,
                gpu.vram_mb.unwrap_or(0),
                cap_label,
                gpu.driver_version.as_deref().unwrap_or("N/D"),
                profile_id,
                primary_backend,
                backend_candidates.join(" -> ")
            )
        } else {
            "Sin GPU NVIDIA detectada -> perfil 'cpu' con PyTorch ligero".to_string()
        };
        emit_progress(
            &app_clone,
            "hardware",
            20.0,
            "Hardware verificado",
            &hw_log,
            Some(hw_log.clone()),
        );

        let venv_dir = managed_venv_dir();
        if let Some(parent) = venv_dir.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let staging_dir = venv_dir.with_file_name("venv.staging");
        let staging_str = staging_dir.to_string_lossy().to_string();
        let staging_python = venv_python_in_dir(&staging_dir);
        let staging_py_str = staging_python.to_string_lossy().to_string();

        let venv_python = managed_venv_python();
        let venv_py_str = venv_python.to_string_lossy().to_string();

        // 2 & 3. Build a clean isolated environment per candidate inside venv.staging
        // so stale wheels or mixed CUDA channels never contaminate the resolution.
        let mut last_error: Option<String> = None;
        let mut verified_runtime: Option<(&'static str, InstalledRuntimeCheck)> = None;
        let ai_specs = ai_package_specs();

        for (idx, &torch_backend) in backend_candidates.iter().enumerate() {
            if staging_dir.exists() {
                let _ = std::fs::remove_dir_all(&staging_dir);
            }

            let venv_exp = format!(
                "Preparando entorno Python 3.11 limpio para perfil '{}' ({})...",
                profile_id, torch_backend
            );
            emit_progress(
                &app_clone,
                "venv",
                25.0 + (idx as f32 * 5.0).min(10.0),
                "Creando entorno Python 3.11 limpio",
                &venv_exp,
                Some(format!("uv venv {} --python 3.11 --seed", staging_str)),
            );
            run_streaming_command(
                &app_clone,
                "venv",
                32.0,
                "Creando entorno Python 3.11 limpio",
                &venv_exp,
                &uv_path,
                &[
                    "venv".to_string(),
                    staging_str.clone(),
                    "--python".to_string(),
                    "3.11".to_string(),
                    "--seed".to_string(),
                ],
            )?;

            let install_title = if torch_backend == "cpu" {
                "Instalando PyTorch (CPU) y WhisperX".to_string()
            } else if idx == 0 {
                format!("Instalando PyTorch ({}) y WhisperX", torch_backend)
            } else {
                format!(
                    "Probando canal CUDA alternativo ({}) para PyTorch y WhisperX",
                    torch_backend
                )
            };

            let install_exp = if torch_backend == "cpu" {
                "Instalando PyTorch optimizado para CPU, WhisperX >= 3.8.4, faster-whisper, CTranslate2, Sherpa-ONNX y FFmpeg embebido.".to_string()
            } else {
                format!(
                    "Resolviendo desde cero PyTorch ({}) + WhisperX >= 3.8.4 + CTranslate2/cuBLAS/cuDNN + Sherpa-ONNX + FFmpeg.",
                    torch_backend
                )
            };

            let [torch_spec, torchvision_spec, torchaudio_spec] =
                torch_package_specs(torch_backend);
            let mut pip_args = vec![
                "pip".to_string(),
                "install".to_string(),
                "--python".to_string(),
                staging_py_str.clone(),
                format!("--torch-backend={}", torch_backend),
                torch_spec.to_string(),
                torchvision_spec.to_string(),
                torchaudio_spec.to_string(),
            ];
            for spec in ai_specs {
                pip_args.push(spec.to_string());
            }
            pip_args.extend(["-r".to_string(), req_path.to_string_lossy().to_string()]);

            emit_progress(
                &app_clone,
                "whisperx",
                50.0 + (idx as f32 * 10.0).min(25.0),
                &install_title,
                &install_exp,
                Some(format!(
                    "uv pip install --torch-backend={} {} {} {} {} -r requirements.txt",
                    torch_backend,
                    torch_spec,
                    torchvision_spec,
                    torchaudio_spec,
                    ai_specs.join(" "),
                )),
            );

            if let Err(step_err) = run_streaming_command(
                &app_clone,
                "whisperx",
                75.0,
                &install_title,
                &install_exp,
                &uv_path,
                &pip_args,
            ) {
                emit_progress(
                    &app_clone,
                    "whisperx",
                    78.0,
                    &install_title,
                    &install_exp,
                    Some(format!(
                        "Aviso con canal {}: {}",
                        torch_backend,
                        step_err.lines().next().unwrap_or(&step_err)
                    )),
                );
                last_error = Some(step_err);
                let _ = std::fs::remove_dir_all(&staging_dir);
                continue;
            }

            // 4. Verify core imports, minimum versions, PyTorch CUDA AND CTranslate2 CUDA
            emit_progress(
                &app_clone,
                "verify",
                90.0,
                "Verificando motor, versiones y GPU",
                "Comprobando versiones de WhisperX/faster-whisper/CTranslate2, PyTorch y ejecución real en CUDA.",
                Some(format!("Verificando runtime con backend {}...", torch_backend)),
            );

            match verify_installed_runtime(&staging_py_str) {
                Ok(rt) => {
                    if !rt.versions_ok {
                        let ver_err = format!(
                            "El canal {} resolvió versiones incompatibles o desactualizadas ({}).",
                            torch_backend,
                            rt.missing_or_outdated.join(", ")
                        );
                        emit_progress(
                            &app_clone,
                            "verify",
                            91.0,
                            "Versiones incompatibles detectadas",
                            &ver_err,
                            Some(ver_err.clone()),
                        );
                        last_error = Some(ver_err);
                        let _ = std::fs::remove_dir_all(&staging_dir);
                        continue;
                    }

                    if torch_backend == "cpu"
                        || (rt.cuda_available && rt.cuda_kernel_ok && rt.ctranslate2_cuda_ok)
                    {
                        verified_runtime = Some((torch_backend, rt));
                        break;
                    }

                    let reason = rt.cuda_error.clone().unwrap_or_else(|| {
                        format!(
                            "cuda_ver={:?}, torch_kernel={}, ct2_cuda={}",
                            rt.torch_cuda_version, rt.cuda_kernel_ok, rt.ctranslate2_cuda_ok
                        )
                    });
                    emit_progress(
                        &app_clone,
                        "verify",
                        92.0,
                        "Verificando compatibilidad CUDA",
                        &format!(
                            "El canal {} instaló el entorno ({}), pero CUDA no quedó operativo en PyTorch/CTranslate2 ({}).",
                            torch_backend, rt.summary, reason
                        ),
                        Some(format!(
                            "Canal {} sin CUDA completo ({})",
                            torch_backend, reason
                        )),
                    );
                    last_error = Some(format!(
                        "El canal {} no pudo activar CUDA completo: {}",
                        torch_backend, reason
                    ));
                    if idx + 1 == backend_candidates.len() {
                        // Keep last valid clean installation so driver update/reboot activates CUDA without re-downloading
                        verified_runtime = Some((torch_backend, rt));
                    } else {
                        let _ = std::fs::remove_dir_all(&staging_dir);
                    }
                }
                Err(ver_err) => {
                    last_error = Some(ver_err);
                    let _ = std::fs::remove_dir_all(&staging_dir);
                }
            }
        }

        let Some((chosen_backend, final_rt)) = verified_runtime else {
            let _ = std::fs::remove_dir_all(&staging_dir);
            return Err(last_error.unwrap_or_else(|| {
                "No se pudo completar ni verificar la instalación de PyTorch y WhisperX.".to_string()
            }));
        };

        let manifest = EnvManifest {
            schema_version: ENV_MANIFEST_SCHEMA_VERSION,
            app_version: app_clone.package_info().version.to_string(),
            profile_id: profile_id.to_string(),
            torch_backend: chosen_backend.to_string(),
            gpu_name: gpu.name.clone(),
            compute_cap: gpu.compute_cap.clone(),
            driver_major: parse_driver_major(gpu.driver_version.as_deref()),
            packages: final_rt.packages.clone(),
        };
        if let Err(m_err) = write_env_manifest(&staging_dir.join(ENV_MANIFEST_FILENAME), &manifest) {
            let _ = std::fs::remove_dir_all(&staging_dir);
            return Err(format!("No se pudo guardar el manifiesto del entorno: {}", m_err));
        }

        emit_progress(
            &app_clone,
            "verify",
            96.0,
            "Activando entorno verificado",
            "Sustituyendo de forma atómica el entorno Python por la nueva instalación verificada...",
            None,
        );
        if let Err(swap_err) = swap_staging_venv(&staging_dir, &venv_dir) {
            let _ = std::fs::remove_dir_all(&staging_dir);
            return Err(swap_err);
        }

        let mut settings_map = read_settings_json();
        settings_map.insert(
            "conda_python".to_string(),
            serde_json::Value::String(venv_py_str.clone()),
        );
        write_settings_json(&settings_map)?;

        let done_msg = if expects_cuda
            && final_rt.cuda_available
            && final_rt.cuda_kernel_ok
            && final_rt.ctranslate2_cuda_ok
        {
            format!(
                "El backend local está listo con aceleración GPU CUDA {} verificada (PyTorch + CTranslate2).",
                final_rt.torch_cuda_version.as_deref().unwrap_or("activa")
            )
        } else if expects_cuda {
            "Entorno instalado (aviso: tu controlador NVIDIA actual no activó CUDA en PyTorch/CTranslate2; actualiza el driver de NVIDIA o reinicia Windows si acabas de actualizarlo).".to_string()
        } else if has_nvidia_hw {
            "Entorno instalado en modo CPU (tu GPU o versión actual de driver NVIDIA no es compatible con CUDA 12 moderno).".to_string()
        } else {
            "El backend local está listo para transcribir tus reuniones en modo CPU.".to_string()
        };

        emit_progress(
            &app_clone,
            "done",
            100.0,
            "Motor WhisperX instalado",
            &done_msg,
            Some(format!("Entorno verificado en {} ({})", venv_py_str, final_rt.summary)),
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

fn verify_sherpa_import(python_exe: &str) -> Result<(), String> {
    let mut cmd = Command::new(python_exe);
    cmd.args([
        "-c",
        "import sherpa_onnx; print(getattr(sherpa_onnx, '__version__', 'ok'))",
    ]);
    augment_python_env_path(&mut cmd, python_exe);
    apply_no_window(&mut cmd);

    let out = run_output_with_timeout(&mut cmd, Duration::from_secs(15)).map_err(|e| {
        format!(
            "No se pudo lanzar {} para verificar sherpa-onnx: {}",
            python_exe, e
        )
    })?;

    if out.status.success() {
        return Ok(());
    }

    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let combined = if !stderr.is_empty() {
        stderr
    } else if !stdout.is_empty() {
        stdout
    } else {
        format!("Proceso terminó con estado {:?}", out.status.code())
    };
    let hint = classify_install_error(&combined);
    Err(format!(
        "La verificación nativa de sherpa-onnx falló.{}\n\nDetalle técnico:\n{}",
        hint, combined
    ))
}

pub async fn install_sherpa_dependency(
    app: AppHandle,
    backend_state: Arc<BackendState>,
) -> Result<SetupStatus, String> {
    let python_check = tokio::task::spawn_blocking(|| {
        let candidate = resolve_python_executable();
        let ready = verify_python_environment_fast(&candidate);
        (candidate, ready)
    })
    .await
    .map_err(|e| {
        let msg = e.to_string();
        emit_progress(
            &app,
            "error",
            0.0,
            "Error verificando Python",
            &msg,
            Some(msg.clone()),
        );
        msg
    })?;

    let (python_exe, py_ready) = python_check;
    if !py_ready {
        let msg = format!(
            "No se encontró un entorno Python con WhisperX instalado (candidato probado: {}). Instala primero el motor base desde el asistente inicial.",
            python_exe
        );
        emit_progress(
            &app,
            "error",
            0.0,
            "Entorno Python no encontrado",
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
    let python_for_install = python_exe.clone();
    let state_for_install = Arc::clone(&backend_state);

    let install_result = tokio::task::spawn_blocking(move || -> Result<(), String> {
        state_for_install.shutdown();
        #[cfg(target_os = "windows")]
        std::thread::sleep(Duration::from_millis(350));

        emit_progress(
            &app_clone,
            "sherpa",
            30.0,
            "Instalando motor local Sherpa-ONNX",
            "Instalando sherpa-onnx>=1.10.30 en el entorno Python existente (sin reinstalar PyTorch).",
            Some(format!(
                "uv pip install --python {} sherpa-onnx>=1.10.30",
                python_for_install
            )),
        );

        run_streaming_command(
            &app_clone,
            "sherpa",
            65.0,
            "Instalando Sherpa-ONNX",
            "Descargando e instalando sherpa-onnx>=1.10.30 con uv...",
            &uv_path,
            &[
                "pip".to_string(),
                "install".to_string(),
                "--python".to_string(),
                python_for_install.clone(),
                "sherpa-onnx>=1.10.30".to_string(),
            ],
        )?;

        emit_progress(
            &app_clone,
            "verify",
            85.0,
            "Verificando Sherpa-ONNX",
            "Comprobando la carga nativa de sherpa_onnx en el entorno Python.",
            None,
        );

        verify_sherpa_import(&python_for_install)?;

        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?;

    if let Err(ref err_msg) = install_result {
        // Restore the local backend even if the optional package install failed so the app stays responsive.
        let _ = ensure_backend_running(&app, &backend_state).await;
        emit_progress(
            &app,
            "error",
            0.0,
            "Error instalando Sherpa-ONNX",
            err_msg,
            Some(err_msg.clone()),
        );
        return Err(err_msg.clone());
    }

    emit_progress(
        &app,
        "restart",
        94.0,
        "Reiniciando servidor local Python",
        "Volviendo a iniciar el servidor local con Sherpa-ONNX disponible...",
        None,
    );

    if let Err(restart_err) = ensure_backend_running(&app, &backend_state).await {
        emit_progress(
            &app,
            "error",
            0.0,
            "Error reiniciando servidor local",
            &restart_err,
            Some(restart_err.clone()),
        );
        return Err(restart_err);
    }

    emit_progress(
        &app,
        "done",
        100.0,
        "Sherpa-ONNX instalado",
        "El motor local Sherpa-ONNX está listo en el entorno Python.",
        Some(format!("sherpa-onnx verificado en {}", python_exe)),
    );

    get_setup_status(&app, backend_state.current_port()).await
}

fn apply_onboarding_prefs_to_map(
    map: &mut serde_json::Map<String, serde_json::Value>,
    hf_token: Option<String>,
    local_speaker_name: Option<String>,
    onboarding_completed: bool,
    stt_provider: Option<String>,
    diarization_provider: Option<String>,
) -> Result<(), String> {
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
    if let Some(stt) = stt_provider {
        let trimmed = stt.trim();
        if !trimmed.is_empty() {
            if trimmed != "whisperx" {
                return Err(format!("Proveedor STT no soportado: {}", trimmed));
            }
            map.insert(
                "stt_provider".to_string(),
                serde_json::Value::String(trimmed.to_string()),
            );
        }
    }
    if let Some(diar) = diarization_provider {
        let trimmed = diar.trim();
        if !trimmed.is_empty() {
            if !matches!(trimmed, "sherpa_onnx" | "pyannote" | "none") {
                return Err(format!(
                    "Proveedor de diarización no soportado: {}",
                    trimmed
                ));
            }
            map.insert(
                "diarization_provider".to_string(),
                serde_json::Value::String(trimmed.to_string()),
            );
        }
    }
    map.insert(
        "onboarding_completed".to_string(),
        serde_json::Value::Bool(onboarding_completed),
    );
    Ok(())
}

fn save_onboarding_prefs_to_path(
    path: &Path,
    hf_token: Option<String>,
    local_speaker_name: Option<String>,
    onboarding_completed: bool,
    stt_provider: Option<String>,
    diarization_provider: Option<String>,
) -> Result<(), String> {
    let mut map = read_settings_json_from(path);
    apply_onboarding_prefs_to_map(
        &mut map,
        hf_token,
        local_speaker_name,
        onboarding_completed,
        stt_provider,
        diarization_provider,
    )?;
    write_settings_json_to(path, &map)
}

pub fn save_onboarding_prefs(
    hf_token: Option<String>,
    local_speaker_name: Option<String>,
    onboarding_completed: bool,
    stt_provider: Option<String>,
    diarization_provider: Option<String>,
) -> Result<(), String> {
    save_onboarding_prefs_to_path(
        &settings_file_path(),
        hf_token,
        local_speaker_name,
        onboarding_completed,
        stt_provider,
        diarization_provider,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::time::{SystemTime, UNIX_EPOCH};
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let dir = std::env::temp_dir().join(format!(
                "meet_transcript_test_{}_{}_{}_{}",
                label,
                std::process::id(),
                seq,
                nanos
            ));
            std::fs::create_dir_all(&dir).expect("create temp test dir");
            Self { path: dir }
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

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

    #[test]
    fn rtx_5060_blackwell_prefers_cu128_over_cu130() {
        let rtx5060 = NvidiaGpuProbe {
            name: Some("NVIDIA GeForce RTX 5060".to_string()),
            vram_mb: Some(8192),
            driver_version: Some("581.42".to_string()),
            compute_cap: Some("12.0".to_string()),
        };
        assert!(rtx5060.is_blackwell_or_newer());
        assert_eq!(resolve_hardware_profile_id(&rtx5060), "cuda128");
        let backends = select_cuda_backend_candidates(&rtx5060);
        assert_eq!(backends[0], "cu128");
        assert!(backends.contains(&"cu129"));
        assert!(!backends.contains(&"cu126"));
        assert!(!backends.contains(&"cu130"));
    }

    #[test]
    fn standard_and_legacy_gpu_backend_selection() {
        let rtx4070 = NvidiaGpuProbe {
            name: Some("NVIDIA GeForce RTX 4070".to_string()),
            vram_mb: Some(12288),
            driver_version: Some("552.22".to_string()),
            compute_cap: Some("8.9".to_string()),
        };
        assert!(!rtx4070.is_blackwell_or_newer());
        assert_eq!(resolve_hardware_profile_id(&rtx4070), "cuda126");
        assert_eq!(select_cuda_backend_candidates(&rtx4070)[0], "cu126");

        // Legacy driver (<525/528) cannot run CUDA 12 CTranslate2 >=4.5 -> clean CPU profile instead of broken cu118 downgrade
        let legacy_drv = NvidiaGpuProbe {
            name: Some("NVIDIA GeForce GTX 1060".to_string()),
            vram_mb: Some(6144),
            driver_version: Some("472.12".to_string()),
            compute_cap: Some("6.1".to_string()),
        };
        assert_eq!(resolve_hardware_profile_id(&legacy_drv), "cpu");
        assert_eq!(select_cuda_backend_candidates(&legacy_drv), vec!["cpu"]);

        // Pre-Pascal (Maxwell sm_52) is unsupported by CUDA 12 CTranslate2 -> clean CPU profile
        let maxwell = NvidiaGpuProbe {
            name: Some("NVIDIA GeForce GTX 970".to_string()),
            vram_mb: Some(4096),
            driver_version: Some("560.94".to_string()),
            compute_cap: Some("5.2".to_string()),
        };
        assert!(maxwell.is_pre_pascal());
        assert_eq!(resolve_hardware_profile_id(&maxwell), "cpu");
        assert_eq!(select_cuda_backend_candidates(&maxwell), vec!["cpu"]);
        let maxwell_chk = check_gpu_probe(&maxwell);
        assert_eq!(maxwell_chk.status, "warning");
        assert!(maxwell_chk.summary.contains("Pascal"));

        let no_gpu = NvidiaGpuProbe::default();
        assert_eq!(resolve_hardware_profile_id(&no_gpu), "cpu");
        assert_eq!(select_cuda_backend_candidates(&no_gpu), vec!["cpu"]);
    }

    #[test]
    fn parse_nvidia_smi_csv_picks_best_gpu_and_ignores_na() {
        let csv = "NVIDIA GeForce GT 710, 2048, 470.12, 3.5\nNVIDIA GeForce RTX 4080, 16384, 572.16, 8.9\n";
        let best = parse_nvidia_smi_csv(csv);
        assert_eq!(best.name.as_deref(), Some("NVIDIA GeForce RTX 4080"));
        assert_eq!(best.vram_mb, Some(16384));
        assert_eq!(best.compute_cap.as_deref(), Some("8.9"));
        assert_eq!(resolve_hardware_profile_id(&best), "cuda128");
    }

    #[test]
    fn runtime_probe_json_parses_ctranslate2_and_version_checks() {
        let json_out = r#"RUNTIME_JSON:{"python_version":"3.11.10","packages":{"torch":"2.8.0+cu128","whisperx":"3.8.4","faster-whisper":"1.2.0","ctranslate2":"4.6.0"},"torch_cuda_version":"12.8","torch_cuda_available":true,"torch_kernel_ok":true,"ctranslate2_cuda_ok":false,"ctranslate2_compute_types":[],"cuda_error":"ctranslate2: Library cublas64_12.dll is not found","ffmpeg_ok":true,"versions_ok":true,"missing_or_outdated":[]}"#;
        let parsed = parse_runtime_probe_json("RUNTIME_JSON:", json_out).expect("valid json");
        assert!(parsed.cuda_kernel_ok);
        assert!(!parsed.ctranslate2_cuda_ok);
        assert!(!parsed.cuda_available);
        assert!(parsed.versions_ok);
        assert!(parsed.cuda_error.unwrap().contains("cublas64_12.dll"));

        let outdated_out = r#"ENV_JSON:{"python_version":"3.11.10","packages":{"torch":"2.8.0+cu128","whisperx":"3.3.1","faster-whisper":"1.0.3","ctranslate2":"4.4.0"},"torch_cuda_version":"12.8","torch_cuda_available":true,"torch_kernel_ok":true,"ctranslate2_cuda_ok":true,"ctranslate2_compute_types":["float16"],"cuda_error":null,"ffmpeg_ok":true,"versions_ok":false,"missing_or_outdated":["whisperx==3.3.1 (<3.8.4)"]}"#;
        let outdated = parse_runtime_probe_json("ENV_JSON:", outdated_out).expect("valid outdated json");
        assert!(!outdated.versions_ok);
        assert!(outdated.summary.contains("[float16]"));
        assert_eq!(outdated.missing_or_outdated, vec!["whisperx==3.3.1 (<3.8.4)"]);
    }

    #[test]
    fn env_manifest_detects_hardware_profile_and_schema_mismatch_and_swaps_staging() {
        let tmp = TempDirGuard::new("env_manifest");
        let venv_dir = tmp.path.join("venv");
        let staging_dir = tmp.path.join("venv.staging");
        std::fs::create_dir_all(&venv_dir).unwrap();
        std::fs::write(venv_dir.join("marker.txt"), "old").unwrap();
        std::fs::create_dir_all(&staging_dir).unwrap();
        std::fs::write(staging_dir.join("marker.txt"), "new").unwrap();

        let manifest = EnvManifest {
            schema_version: ENV_MANIFEST_SCHEMA_VERSION,
            app_version: "0.1.0".to_string(),
            profile_id: "cpu".to_string(),
            torch_backend: "cpu".to_string(),
            gpu_name: None,
            compute_cap: None,
            driver_major: None,
            packages: BTreeMap::new(),
        };
        let manifest_path = staging_dir.join(ENV_MANIFEST_FILENAME);
        write_env_manifest(&manifest_path, &manifest).unwrap();

        swap_staging_venv(&staging_dir, &venv_dir).unwrap();
        assert_eq!(std::fs::read_to_string(venv_dir.join("marker.txt")).unwrap(), "new");
        assert!(!staging_dir.exists());

        let loaded = read_env_manifest(&venv_dir.join(ENV_MANIFEST_FILENAME)).unwrap();
        assert_eq!(loaded, manifest);

        // Same CPU host -> no mismatch
        assert!(evaluate_env_manifest_mismatch(&loaded, &NvidiaGpuProbe::default()).is_none());

        // Host now has RTX 4070 -> mismatch detected
        let rtx4070 = NvidiaGpuProbe {
            name: Some("NVIDIA GeForce RTX 4070".to_string()),
            vram_mb: Some(12288),
            driver_version: Some("552.22".to_string()),
            compute_cap: Some("8.9".to_string()),
        };
        let mismatch = evaluate_env_manifest_mismatch(&loaded, &rtx4070).unwrap();
        assert!(mismatch.contains("cpu"));
        assert!(mismatch.contains("cuda126"));
    }

    #[test]
    fn parse_torch_version_detects_cpu_vs_cuda_and_blackwell_requirement() {
        let cpu_ver = "__version__ = '2.8.0+cpu'\ncuda = None\n";
        assert_eq!(parse_torch_version_py_cuda(cpu_ver), None);

        let cu126_ver = "__version__ = '2.8.0+cu126'\ncuda: Optional[str] = '12.6'\n";
        assert_eq!(
            parse_torch_version_py_cuda(cu126_ver).as_deref(),
            Some("12.6")
        );

        let cu128_ver = "__version__ = '2.8.0+cu128'\ncuda = \"12.8\"\n";
        assert_eq!(
            parse_torch_version_py_cuda(cu128_ver).as_deref(),
            Some("12.8")
        );

        let rtx5060 = NvidiaGpuProbe {
            name: Some("NVIDIA GeForce RTX 5060 Laptop GPU".to_string()),
            vram_mb: Some(8192),
            driver_version: Some("576.10".to_string()),
            compute_cap: None,
        };
        assert!(rtx5060.is_blackwell_or_newer());
        assert!(!cuda_version_supports_gpu("12.6", &rtx5060));
        assert!(cuda_version_supports_gpu("12.8", &rtx5060));
    }

    #[test]
    fn sherpa_models_ready_requires_both_non_empty_onnx_files() {
        let tmp = TempDirGuard::new("sherpa_models");
        assert!(!are_sherpa_models_ready_in(&tmp.path));

        let (seg_path, emb_path) = sherpa_model_paths_in(&tmp.path);
        std::fs::create_dir_all(seg_path.parent().unwrap()).unwrap();
        std::fs::write(&seg_path, b"onnx-seg").unwrap();
        // Only segmentation model exists
        assert!(!are_sherpa_models_ready_in(&tmp.path));

        // Zero-byte embedding model must still return false
        std::fs::write(&emb_path, b"").unwrap();
        assert!(!are_sherpa_models_ready_in(&tmp.path));

        // Non-empty embedding model makes both ready
        std::fs::write(&emb_path, b"onnx-emb").unwrap();
        assert!(are_sherpa_models_ready_in(&tmp.path));
    }

    #[test]
    fn diarization_provider_migration_heuristic_respects_decision_4() {
        let empty = serde_json::Map::new();
        assert_eq!(resolve_stt_provider_from_map(&empty), "whisperx");
        assert_eq!(
            resolve_diarization_provider_with_hf(&empty, false),
            "sherpa_onnx"
        );
        assert_eq!(
            resolve_diarization_provider_with_hf(&empty, true),
            "pyannote"
        );

        let mut explicit_sherpa = serde_json::Map::new();
        explicit_sherpa.insert(
            "diarization_provider".to_string(),
            serde_json::Value::String("sherpa_onnx".to_string()),
        );
        assert_eq!(
            resolve_diarization_provider_with_hf(&explicit_sherpa, true),
            "sherpa_onnx"
        );

        let mut explicit_none = serde_json::Map::new();
        explicit_none.insert(
            "diarization_provider".to_string(),
            serde_json::Value::String("none".to_string()),
        );
        assert_eq!(
            resolve_diarization_provider_with_hf(&explicit_none, true),
            "none"
        );

        let mut explicit_pyannote = serde_json::Map::new();
        explicit_pyannote.insert(
            "diarization_provider".to_string(),
            serde_json::Value::String("pyannote".to_string()),
        );
        assert_eq!(
            resolve_diarization_provider_with_hf(&explicit_pyannote, false),
            "pyannote"
        );

        let mut invalid = serde_json::Map::new();
        invalid.insert(
            "diarization_provider".to_string(),
            serde_json::Value::String("unknown".to_string()),
        );
        assert_eq!(
            resolve_diarization_provider_with_hf(&invalid, true),
            "pyannote"
        );
        assert_eq!(
            resolve_diarization_provider_with_hf(&invalid, false),
            "sherpa_onnx"
        );
    }

    #[test]
    fn has_hf_token_with_sources_checks_map_env_and_cache_file() {
        let tmp = TempDirGuard::new("hf_sources");
        let missing_cache = tmp.path.join("missing_token");
        let empty = serde_json::Map::new();

        assert!(!has_hf_token_with_sources(&empty, None, None, &missing_cache));
        assert!(!has_hf_token_with_sources(
            &empty,
            Some("   "),
            Some("\n"),
            &missing_cache
        ));

        assert!(has_hf_token_with_sources(
            &empty,
            Some("hf_env_123"),
            None,
            &missing_cache
        ));
        assert!(has_hf_token_with_sources(
            &empty,
            None,
            Some("hf_hub_456"),
            &missing_cache
        ));

        let mut map_with_ws = serde_json::Map::new();
        map_with_ws.insert(
            "hf_token".to_string(),
            serde_json::Value::String("   ".to_string()),
        );
        assert!(!has_hf_token_with_sources(
            &map_with_ws,
            None,
            None,
            &missing_cache
        ));

        let mut map_with_tok = serde_json::Map::new();
        map_with_tok.insert(
            "hf_token".to_string(),
            serde_json::Value::String("hf_map_789".to_string()),
        );
        assert!(has_hf_token_with_sources(
            &map_with_tok,
            None,
            None,
            &missing_cache
        ));

        let cache_file = tmp.path.join("token");
        std::fs::write(&cache_file, "  \n").unwrap();
        assert!(!has_hf_token_with_sources(&empty, None, None, &cache_file));

        std::fs::write(&cache_file, "hf_cached_abc\n").unwrap();
        assert!(has_hf_token_with_sources(&empty, None, None, &cache_file));
    }

    #[test]
    fn save_onboarding_prefs_to_path_validates_and_persists_providers_with_0o600() {
        let tmp = TempDirGuard::new("onboarding_prefs");
        let settings_path = tmp.path.join("nested").join("settings.json");

        save_onboarding_prefs_to_path(
            &settings_path,
            Some("  hf_test_secret  ".to_string()),
            Some("  Salva  ".to_string()),
            true,
            Some("whisperx".to_string()),
            Some("sherpa_onnx".to_string()),
        )
        .unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&settings_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        let loaded = read_settings_json_from(&settings_path);
        assert_eq!(
            loaded.get("hf_token").and_then(|v| v.as_str()),
            Some("hf_test_secret")
        );
        assert_eq!(
            loaded.get("local_speaker_name").and_then(|v| v.as_str()),
            Some("Salva")
        );
        assert_eq!(
            loaded.get("onboarding_completed").and_then(|v| v.as_bool()),
            Some(true)
        );
        assert_eq!(
            loaded.get("stt_provider").and_then(|v| v.as_str()),
            Some("whisperx")
        );
        assert_eq!(
            loaded.get("diarization_provider").and_then(|v| v.as_str()),
            Some("sherpa_onnx")
        );

        // Passing None / empty preserves existing keys
        save_onboarding_prefs_to_path(
            &settings_path,
            None,
            Some("   ".to_string()),
            false,
            None,
            Some("".to_string()),
        )
        .unwrap();
        let preserved = read_settings_json_from(&settings_path);
        assert_eq!(
            preserved.get("hf_token").and_then(|v| v.as_str()),
            Some("hf_test_secret")
        );
        assert_eq!(
            preserved.get("local_speaker_name").and_then(|v| v.as_str()),
            Some("Salva")
        );
        assert_eq!(
            preserved.get("stt_provider").and_then(|v| v.as_str()),
            Some("whisperx")
        );
        assert_eq!(
            preserved
                .get("diarization_provider")
                .and_then(|v| v.as_str()),
            Some("sherpa_onnx")
        );
        assert_eq!(
            preserved
                .get("onboarding_completed")
                .and_then(|v| v.as_bool()),
            Some(false)
        );

        // Invalid STT / diarization provider returns Err and does not corrupt existing file
        let err_stt = save_onboarding_prefs_to_path(
            &settings_path,
            None,
            None,
            true,
            Some("cloud_xyz".to_string()),
            None,
        );
        assert!(err_stt.is_err());

        let err_diar = save_onboarding_prefs_to_path(
            &settings_path,
            None,
            None,
            true,
            None,
            Some("invalid_diar".to_string()),
        );
        assert!(err_diar.is_err());

        let still_intact = read_settings_json_from(&settings_path);
        assert_eq!(
            still_intact
                .get("diarization_provider")
                .and_then(|v| v.as_str()),
            Some("sherpa_onnx")
        );
        assert_eq!(
            still_intact
                .get("onboarding_completed")
                .and_then(|v| v.as_bool()),
            Some(false)
        );
    }

    #[test]
    fn diarization_diagnostic_check_reports_expected_statuses() {
        let no_py = build_diarization_diagnostic_check(
            "whisperx",
            "sherpa_onnx",
            false,
            false,
            false,
            false,
        );
        assert_eq!(no_py.id, "providers_diarization");
        assert_eq!(no_py.status, "error");
        assert!(no_py.impact.is_some());
        assert!(no_py.remediation.is_some());
        assert_eq!(no_py.repair_action.as_deref(), Some("repair_python"));

        let no_pkg = build_diarization_diagnostic_check(
            "whisperx",
            "sherpa_onnx",
            true,
            false,
            false,
            false,
        );
        assert_eq!(no_pkg.status, "warning");
        assert!(no_pkg.impact.is_some());
        assert_eq!(no_pkg.repair_action.as_deref(), Some("install_sherpa"));
        assert!(no_pkg.summary.contains("sherpa-onnx"));

        let no_models = build_diarization_diagnostic_check(
            "whisperx",
            "sherpa_onnx",
            true,
            true,
            false,
            false,
        );
        assert_eq!(no_models.status, "warning");
        assert!(no_models.impact.is_some());
        assert_eq!(
            no_models.repair_action.as_deref(),
            Some("prepare_sherpa_models")
        );
        assert!(no_models.summary.contains("modelos ONNX"));

        let sherpa_ok = build_diarization_diagnostic_check(
            "whisperx",
            "sherpa_onnx",
            true,
            true,
            true,
            false,
        );
        assert_eq!(sherpa_ok.status, "ok");
        assert!(sherpa_ok.impact.is_none());
        assert!(sherpa_ok.remediation.is_none());
        assert!(sherpa_ok.repair_action.is_none());

        let pyannote_no_tok = build_diarization_diagnostic_check(
            "whisperx",
            "pyannote",
            true,
            false,
            false,
            false,
        );
        assert_eq!(pyannote_no_tok.status, "warning");
        assert!(pyannote_no_tok.impact.is_some());
        assert_eq!(pyannote_no_tok.repair_action.as_deref(), Some("open_settings"));

        let pyannote_ok = build_diarization_diagnostic_check(
            "whisperx",
            "pyannote",
            true,
            false,
            false,
            true,
        );
        assert_eq!(pyannote_ok.status, "ok");
        assert!(pyannote_ok.remediation.is_none());

        let none_ok =
            build_diarization_diagnostic_check("whisperx", "none", true, false, false, false);
        assert_eq!(none_ok.status, "ok");
        assert!(none_ok.summary.contains("Sin diarización"));

        // Non-OK GPU probes also provide impact, remediation, and repair_action
        let no_gpu = check_gpu_probe(&NvidiaGpuProbe::default());
        assert_eq!(no_gpu.status, "warning");
        assert!(no_gpu.impact.is_some());
        assert!(no_gpu.remediation.is_some());
        assert_eq!(no_gpu.repair_action.as_deref(), Some("apply_recommended"));
    }

    #[test]
    fn cuda_kernel_probe_scripts_reduce_tensor_to_scalar_before_item() {
        for script in [DETAILED_ENV_PROBE_SCRIPT, INSTALLED_RUNTIME_PROBE_SCRIPT] {
            assert!(script.contains(".sum().item()"));
            assert!(!script.contains("(t+1).item()"));
            assert!(script.contains("import torchvision"));
            assert!(script.contains("import torchaudio"));
            assert!(script.contains("from transformers import Pipeline"));
            assert!(script.contains("SetErrorMode(3)"));
        }

        let tv_hint = classify_install_error(
            "ModuleNotFoundError: Could not import module 'Pipeline'. Are this object's requirements defined correctly?",
        );
        assert!(tv_hint.contains("torchvision"));

        let ta_hint = classify_install_error(
            "AttributeError: module 'torchaudio' has no attribute 'AudioMetaData'",
        );
        assert!(ta_hint.contains("torchaudio"));

        assert_eq!(
            torch_package_specs("cu128"),
            [
                "torch>=2.8.0,<2.9.0",
                "torchvision>=0.23.0,<0.24.0",
                "torchaudio>=2.8.0,<2.9.0",
            ]
        );
        assert_eq!(
            torch_package_specs("cu130"),
            ["torch", "torchvision", "torchaudio"]
        );
        assert_eq!(
            ai_package_specs(),
            ["whisperx>=3.8.4,<4.0", "faster-whisper>=1.1.0", "ctranslate2>=4.5.0"]
        );
    }
}
