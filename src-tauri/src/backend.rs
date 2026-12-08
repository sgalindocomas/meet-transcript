use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager};

const MAX_LOG_LINES: usize = 250;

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

pub fn apply_no_window(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(target_os = "windows"))]
    let _ = cmd;
}

pub fn run_output_with_timeout(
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

/// Injects Conda / virtualenv / PyTorch native library folders into PATH so DLLs load reliably on Windows & Linux.
pub fn augment_python_env_path(cmd: &mut Command, python_exe: &str) {
    let py_path = Path::new(python_exe);
    let Some(py_dir) = py_path.parent() else {
        return;
    };
    if py_dir.as_os_str().is_empty() {
        return;
    }

    let mut extra_dirs: Vec<PathBuf> = Vec::new();

    #[cfg(target_os = "windows")]
    {
        let env_root = if py_dir
            .file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.eq_ignore_ascii_case("Scripts"))
            .unwrap_or(false)
        {
            py_dir.parent().unwrap_or(py_dir)
        } else {
            py_dir
        };

        extra_dirs.push(env_root.to_path_buf());
        extra_dirs.push(env_root.join("Scripts"));
        extra_dirs.push(env_root.join("Library").join("bin"));
        extra_dirs.push(env_root.join("Library").join("usr").join("bin"));
        extra_dirs.push(env_root.join("Library").join("mingw-w64").join("bin"));
        extra_dirs.push(env_root.join("bin"));
        let site_pkgs = env_root.join("Lib").join("site-packages");
        extra_dirs.push(site_pkgs.join("torch").join("lib"));
        let nvidia_pkgs = site_pkgs.join("nvidia");
        if let Ok(entries) = fs::read_dir(&nvidia_pkgs) {
            for entry in entries.flatten() {
                let bin_dir = entry.path().join("bin");
                if bin_dir.is_dir() {
                    extra_dirs.push(bin_dir);
                }
            }
        }
        extra_dirs.push(PathBuf::from(r"C:\Program Files\NVIDIA Corporation\NVSMI"));
    }

    #[cfg(not(target_os = "windows"))]
    {
        extra_dirs.push(py_dir.to_path_buf());
        if let Some(env_root) = py_dir.parent() {
            let lib_dir = env_root.join("lib");
            if let Ok(entries) = fs::read_dir(&lib_dir) {
                for entry in entries.flatten() {
                    let fname = entry.file_name();
                    let name = fname.to_string_lossy();
                    if name.starts_with("python3") {
                        let site_pkgs = entry.path().join("site-packages");
                        let torch_lib = site_pkgs.join("torch").join("lib");
                        if torch_lib.is_dir() {
                            extra_dirs.push(torch_lib);
                        }
                        let nvidia_pkgs = site_pkgs.join("nvidia");
                        if let Ok(nv_entries) = fs::read_dir(&nvidia_pkgs) {
                            for nv in nv_entries.flatten() {
                                let nv_lib = nv.path().join("lib");
                                if nv_lib.is_dir() {
                                    extra_dirs.push(nv_lib);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    extra_dirs.push(app_data_dir().join("bin"));

    let existing_extra: Vec<PathBuf> = extra_dirs.into_iter().filter(|d| d.is_dir()).collect();
    if existing_extra.is_empty() {
        return;
    }

    let mut combined: Vec<PathBuf> = existing_extra.clone();
    if let Some(current_path) = std::env::var_os("PATH") {
        combined.extend(std::env::split_paths(&current_path));
    }
    if let Ok(joined) = std::env::join_paths(combined) {
        cmd.env("PATH", joined);
    }

    #[cfg(target_os = "linux")]
    {
        let mut ld_paths: Vec<PathBuf> = existing_extra;
        if let Some(current_ld) = std::env::var_os("LD_LIBRARY_PATH") {
            ld_paths.extend(std::env::split_paths(&current_ld));
        }
        if let Ok(joined_ld) = std::env::join_paths(ld_paths) {
            cmd.env("LD_LIBRARY_PATH", joined_ld);
        }
    }
}

pub fn verify_python_environment_fast(python_exe: &str) -> bool {
    let mut cmd = Command::new(python_exe);
    cmd.args([
        "-c",
        "import importlib.util, sys; mods=('fastapi','uvicorn','whisperx','faster_whisper','ctranslate2','torch'); sys.exit(0 if all(importlib.util.find_spec(m) for m in mods) else 1)",
    ]);
    augment_python_env_path(&mut cmd, python_exe);
    apply_no_window(&mut cmd);
    run_output_with_timeout(&mut cmd, Duration::from_secs(6))
        .map(|out| out.status.success())
        .unwrap_or(false)
}

pub struct BackendState {
    child: Mutex<Option<Child>>,
    logs: Arc<Mutex<VecDeque<String>>>,
    pub default_port: u16,
    active_port: AtomicU16,
    pub api_token: String,
}

impl BackendState {
    pub fn new(port: u16) -> Self {
        Self {
            child: Mutex::new(None),
            logs: Arc::new(Mutex::new(VecDeque::with_capacity(MAX_LOG_LINES))),
            default_port: port,
            active_port: AtomicU16::new(port),
            api_token: generate_api_token(),
        }
    }

    pub fn current_port(&self) -> u16 {
        self.active_port.load(Ordering::Relaxed)
    }

    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.current_port())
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

    pub fn append_log(&self, line: String) {
        Self::append_log_to(&self.logs, line);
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
            let port = self.current_port();
            let addr = SocketAddr::from(([127, 0, 0, 1], port));
            if let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(250)) {
                let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
                let req = format!(
                    "POST /shutdown HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nX-API-Token: {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    port, self.api_token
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

pub fn app_data_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| home_dir().join(".local").join("share"))
        .join("meet-transcript")
}

pub fn backend_log_file_path() -> PathBuf {
    app_data_dir().join("backend.log")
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
    app_data_dir().join("venv")
}

pub fn managed_venv_python() -> PathBuf {
    let venv = managed_venv_dir();
    if cfg!(target_os = "windows") {
        venv.join("Scripts").join("python.exe")
    } else {
        venv.join("bin").join("python")
    }
}

pub fn python_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    let home = home_dir();

    if let Ok(explicit) = std::env::var("MEET_TRANSCRIPT_PYTHON") {
        if !explicit.trim().is_empty() {
            candidates.push(PathBuf::from(explicit.trim()));
        }
    }

    // Prioritize our isolated managed uv environment
    candidates.push(managed_venv_python());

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
    }

    candidates
}

pub fn order_python_candidates(
    explicit_env: Option<&str>,
    managed_venv: PathBuf,
    settings_conda_py: Option<&str>,
    extra_candidates: Vec<PathBuf>,
) -> Vec<PathBuf> {
    let mut ordered: Vec<PathBuf> = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !p.as_os_str().is_empty() && !ordered.contains(&p) {
            ordered.push(p);
        }
    };

    if let Some(explicit) = explicit_env {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            push_unique(PathBuf::from(trimmed));
        }
    }

    // Always prioritize the app-managed isolated uv venv over stale external Conda environments
    push_unique(managed_venv);

    if let Some(py) = settings_conda_py {
        let trimmed = py.trim();
        if !trimmed.is_empty() {
            push_unique(PathBuf::from(trimmed));
        }
    }

    for cand in extra_candidates {
        push_unique(cand);
    }

    ordered
}

pub fn resolve_python_executable() -> String {
    let explicit_env = std::env::var("MEET_TRANSCRIPT_PYTHON").ok();
    let settings_path = settings_file_path();
    let settings_conda = std::fs::read_to_string(&settings_path)
        .ok()
        .and_then(|content| serde_json::from_str::<serde_json::Value>(&content).ok())
        .and_then(|val| {
            val.get("conda_python")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        });

    let ordered = order_python_candidates(
        explicit_env.as_deref(),
        managed_venv_python(),
        settings_conda.as_deref(),
        python_candidates(),
    );

    let existing: Vec<String> = ordered
        .into_iter()
        .filter(|p| p.exists())
        .map(|p| p.to_string_lossy().to_string())
        .collect();

    // Prefer an interpreter that actually has fastapi, uvicorn, whisperx, and torch installed
    for exe in &existing {
        if verify_python_environment_fast(exe) {
            return exe.clone();
        }
    }

    if let Some(first_existing) = existing.into_iter().next() {
        return first_existing;
    }

    if cfg!(target_os = "windows") {
        "python".to_string()
    } else {
        "python3".to_string()
    }
}

pub fn resolve_backend_dir(app: &AppHandle) -> PathBuf {
    let check_workspace = || -> Option<PathBuf> {
        if let Ok(cwd) = std::env::current_dir() {
            let direct = cwd.join("python-backend");
            if direct.join("app.py").exists() {
                return Some(direct);
            }
            if let Some(parent) = cwd.parent() {
                let up = parent.join("python-backend");
                if up.join("app.py").exists() {
                    return Some(up);
                }
            }
        }
        None
    };

    let check_bundled = || -> Option<PathBuf> {
        if let Ok(res_dir) = app.path().resource_dir() {
            for sub in ["python-backend", "_up_/python-backend"] {
                let candidate = res_dir.join(sub);
                if candidate.join("app.py").exists() {
                    return Some(candidate);
                }
            }
            if res_dir.join("app.py").exists() {
                return Some(res_dir);
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                for sub in ["python-backend", "resources/python-backend"] {
                    let bundled = dir.join(sub);
                    if bundled.join("app.py").exists() {
                        return bundled.into();
                    }
                }
            }
        }
        None
    };

    if cfg!(debug_assertions) {
        if let Some(dev) = check_workspace().or_else(check_bundled) {
            return dev;
        }
    } else if let Some(prod) = check_bundled().or_else(check_workspace) {
        return prod;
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

/// Checks if a Meet Transcript backend instance is responding on `port`.
/// Returns `Ok(true)` if it is our service, `Ok(false)` if another unrelated service answered, or `Err` if unreachable.
pub async fn probe_meet_transcript_health(client: &reqwest::Client, port: u16) -> Result<bool, ()> {
    let url = format!("http://127.0.0.1:{}/health", port);
    let resp = client.get(&url).send().await.map_err(|_| ())?;
    if !resp.status().is_success() {
        return Ok(false);
    }
    let val: serde_json::Value = resp.json().await.map_err(|_| ())?;
    let is_ok = val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
    let service = val.get("service").and_then(|v| v.as_str()).unwrap_or("");
    // Accept either explicit "meet-transcript" service tag or legacy signature (ok + watcher_active + gpu)
    let looks_like_ours = service == "meet-transcript"
        || (is_ok && val.get("watcher_active").is_some() && val.get("gpu").is_some());
    Ok(is_ok && looks_like_ours)
}

fn select_available_local_port(preferred: u16) -> Result<(u16, Option<String>), String> {
    match TcpListener::bind(("127.0.0.1", preferred)) {
        Ok(listener) => {
            drop(listener);
            Ok((preferred, None))
        }
        Err(pref_err) => {
            let fallback = TcpListener::bind(("127.0.0.1", 0)).map_err(|e| {
                format!(
                    "No se pudo abrir ningún puerto local en 127.0.0.1 (puerto {} falló con '{}'; puerto dinámico falló con '{}'). Revisa tu cortafuegos o antivirus.",
                    preferred, pref_err, e
                )
            })?;
            let assigned = fallback
                .local_addr()
                .map_err(|e| e.to_string())?
                .port();
            drop(fallback);
            let note = format!(
                "Aviso: el puerto local {} no estaba disponible ({}); usando puerto alternativo {}",
                preferred, pref_err, assigned
            );
            Ok((assigned, Some(note)))
        }
    }
}

pub async fn ensure_backend_running(
    app: &AppHandle,
    state: &BackendState,
) -> Result<BackendInfo, String> {
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_millis(1200))
        .build()
        .map_err(|e| e.to_string())?;

    emit_backend_status(app, "Comprobando si el servidor Python ya está activo...");

    let current_port = state.current_port();
    let is_managed_alive = {
        let mut guard = state.child.lock().map_err(|e| e.to_string())?;
        if let Some(ref mut child) = *guard {
            match child.try_wait() {
                Ok(Some(_)) => {
                    *guard = None;
                    false
                }
                Ok(None) => true,
                Err(_) => false,
            }
        } else {
            false
        }
    };

    if let Ok(true) = probe_meet_transcript_health(&client, current_port).await {
        return Ok(BackendInfo {
            url: format!("http://127.0.0.1:{}", current_port),
            port: current_port,
            managed: is_managed_alive,
            api_token: if is_managed_alive {
                Some(state.api_token.clone())
            } else {
                None
            },
        });
    }

    let python = resolve_python_executable();
    let backend_dir = resolve_backend_dir(app);
    if !backend_dir.join("app.py").exists() {
        return Err(format!(
            "No se encontró python-backend/app.py en {}.\nLa instalación de la aplicación parece incompleta; reinstala el paquete oficial.",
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

    let chosen_port = {
        let mut guard = state.child.lock().map_err(|e| e.to_string())?;
        if let Some(ref mut existing) = *guard {
            if let Ok(Some(_)) = existing.try_wait() {
                *guard = None;
            }
        }

        if guard.is_none() {
            state.clear_logs();
            let (port_to_use, port_note) = select_available_local_port(state.default_port)?;
            state.active_port.store(port_to_use, Ordering::Relaxed);

            if let Some(note) = port_note {
                state.append_log(note.clone());
                let _ = app.emit("backend://log", note);
            }

            let start_msg = format!(
                "Lanzando backend: {} -m uvicorn app:app --port {} (dir: {})",
                python,
                port_to_use,
                backend_dir.display()
            );
            emit_backend_status(app, "Iniciando servidor local Python (uvicorn)...");
            state.append_log(start_msg.clone());
            let _ = app.emit("backend://log", start_msg);

            let mut cmd = Command::new(&python);
            cmd.args([
                "-u",
                "-B",
                "-m",
                "uvicorn",
                "app:app",
                "--host",
                "127.0.0.1",
                "--port",
                &port_to_use.to_string(),
            ])
            .current_dir(&backend_dir)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .env("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
            .env("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            .env("MEET_TRANSCRIPT_API_TOKEN", &state.api_token)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

            #[cfg(target_os = "windows")]
            {
                cmd.env("HF_HUB_DISABLE_SYMLINKS", "1");
            }

            augment_python_env_path(&mut cmd, &python);
            apply_no_window(&mut cmd);

            let mut child = cmd.spawn().map_err(|e| {
                format!(
                    "No se pudo ejecutar el intérprete Python ({}) en {}:\n{}\n\nAbre el Asistente de instalación para instalar o reparar el motor WhisperX.",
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
            port_to_use
        } else {
            state.current_port()
        }
    };

    let url = format!("http://127.0.0.1:{}", chosen_port);
    let health_url = format!("{}/health", url);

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
                    port: chosen_port,
                    managed: true,
                    api_token: Some(state.api_token.clone()),
                });
            }
            let status_code = resp.status();
            let body = resp.text().await.unwrap_or_default();
            tokio::time::sleep(Duration::from_millis(100)).await;
            let tail = format_log_tail(&state.recent_logs(), 25);
            let hint = diagnose_backend_crash(&tail);
            return Err(format!(
                "El backend respondió con error HTTP {} en /health: {}{}",
                status_code, body, hint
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
            tokio::time::sleep(Duration::from_millis(150)).await;
            let tail = format_log_tail(&state.recent_logs(), 25);
            let hint = diagnose_backend_crash(&tail);
            return Err(format!(
                "El proceso Python terminó inesperadamente ({}).{}\nIntérprete: {}\nCarpeta: {}\nLog: {}\n\nÚltima salida:\n{}",
                status,
                hint,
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

fn diagnose_backend_crash(log_tail: &str) -> String {
    let lower = log_tail.to_lowercase();
    if lower.contains("winerror 126")
        || lower.contains("vcruntime140")
        || lower.contains("msvcp140")
        || lower.contains("dll load failed")
    {
        return "\n\nCausa probable: Falta Microsoft Visual C++ Redistributable (x64) o una librería DLL en Windows.\nSolución: Instala https://aka.ms/vs/17/release/vc_redist.x64.exe y reinicia la app.".to_string();
    }
    if lower.contains("no module named") || lower.contains("modulenotfounderror") {
        return "\n\nCausa probable: El entorno Python seleccionado no tiene instalados todos los paquetes requeridos (FastAPI / Uvicorn / WhisperX).\nSolución: Pulsa 'Abrir asistente de instalación' para instalar o reparar el entorno aislado.".to_string();
    }
    if lower.contains("fastapi")
        && lower.contains("get_logger")
        && lower.contains("positional argument")
    {
        return "\n\nCausa probable: Incompatibilidad entre una versión anterior de FastAPI y opentelemetry-api >= 1.46.0.\nSolución: Abre el Asistente de instalación para reparar/actualizar dependencias (FastAPI >= 0.165.2) o ejecuta `uv pip install --upgrade \"fastapi>=0.165.2\"` en el entorno Python.".to_string();
    }
    if lower.contains("winerror 10013") || lower.contains("address already in use") || lower.contains("errno 98") {
        return "\n\nCausa probable: Puerto local bloqueado por el sistema o cortafuegos.".to_string();
    }
    String::new()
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
    fn python_candidates_include_managed_venv_and_whisperx() {
        let list = python_candidates();
        assert!(list.iter().any(|p| p.to_string_lossy().contains("venv")));
        assert!(list.iter().any(|p| p.to_string_lossy().contains("whisperx")));
    }

    #[test]
    fn order_python_candidates_prioritizes_managed_venv_over_stale_settings_conda() {
        let managed = PathBuf::from("/app/data/venv/bin/python");
        let stale_conda = "/home/user/miniconda3/envs/whisperx/bin/python";
        let ordered = order_python_candidates(
            None,
            managed.clone(),
            Some(stale_conda),
            vec![managed.clone(), PathBuf::from(stale_conda)],
        );
        assert_eq!(ordered[0], managed);
        assert_eq!(ordered[1], PathBuf::from(stale_conda));

        let explicit = "/custom/dev/python";
        let with_explicit = order_python_candidates(
            Some(explicit),
            managed.clone(),
            Some(stale_conda),
            vec![managed.clone()],
        );
        assert_eq!(with_explicit[0], PathBuf::from(explicit));
        assert_eq!(with_explicit[1], managed);
    }

    #[test]
    fn port_selector_finds_ephemeral_when_needed() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("ephemeral bind");
        let occupied = listener.local_addr().unwrap().port();
        let (chosen, note) = select_available_local_port(occupied).expect("fallback port");
        assert_ne!(chosen, occupied);
        assert!(note.is_some());
    }

    #[test]
    fn diagnose_backend_crash_detects_fastapi_otel_mismatch() {
        let log = r#"File "...\fastapi\telemetry\_asgi.py", line 332, in __call__
TypeError: get_logger() takes 1 positional argument but 3 positional arguments (and 1 keyword-only argument) were given"#;
        let hint = diagnose_backend_crash(log);
        assert!(hint.contains("opentelemetry-api"));
        assert!(hint.contains("0.165.2"));
    }
}
