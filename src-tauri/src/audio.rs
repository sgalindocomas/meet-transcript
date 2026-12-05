use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter};

#[cfg(target_os = "linux")]
use std::io::Read;
#[cfg(target_os = "linux")]
use std::process::{Child, Command, Stdio};

const SAMPLE_RATE: u32 = 16_000;
const TICK_MS: u64 = 20;
const SAMPLES_PER_TICK: usize = (SAMPLE_RATE as usize * TICK_MS as usize) / 1000; // 320 samples
const MAX_BUFFER_SAMPLES: usize = SAMPLE_RATE as usize * 2; // 2s drift cap

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioSourceInfo {
    pub name: String,
    pub description: String,
    pub is_monitor: bool,
    pub is_default: bool,
    pub state: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioDevicesResponse {
    pub mics: Vec<AudioSourceInfo>,
    pub monitors: Vec<AudioSourceInfo>,
    pub default_mic: Option<String>,
    pub default_monitor: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioLevelEvent {
    pub mic_level: f32,
    pub sys_level: f32,
    pub state: String, // idle | preview | recording | paused
    pub elapsed_sec: f64,
    pub bytes_written: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioErrorEvent {
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordingResult {
    pub title: String,
    pub mode: String,
    pub audio_path: String,
    pub mic_audio_path: Option<String>,
    pub system_audio_path: Option<String>,
    pub duration_sec: f64,
}

fn emit_audio_error(app: &AppHandle, message: String) {
    let _ = app.emit("audio://error", AudioErrorEvent { message });
}

/// Streaming channel-downmixer + linear resampler to 16 kHz mono i16.
#[allow(dead_code)]
struct StreamingResampler {
    in_rate: u32,
    out_rate: u32,
    channels: usize,
    pos: f64,
    prev_sample: f32,
    has_prev: bool,
}

#[allow(dead_code)]
impl StreamingResampler {
    fn new(in_rate: u32, out_rate: u32, channels: u16) -> Self {
        Self {
            in_rate: in_rate.max(1),
            out_rate: out_rate.max(1),
            channels: (channels as usize).max(1),
            pos: 0.0,
            prev_sample: 0.0,
            has_prev: false,
        }
    }

    fn process_f32(&mut self, interleaved: &[f32]) -> Vec<i16> {
        let frames = interleaved.len() / self.channels;
        if frames == 0 {
            return Vec::new();
        }

        let mut mono = Vec::with_capacity(frames);
        for chunk in interleaved.chunks_exact(self.channels) {
            let sum: f32 = chunk.iter().copied().sum();
            mono.push((sum / self.channels as f32).clamp(-1.0, 1.0));
        }

        if self.in_rate == self.out_rate {
            return mono
                .into_iter()
                .map(|s| (s * 32767.0).clamp(i16::MIN as f32, i16::MAX as f32) as i16)
                .collect();
        }

        let step = self.in_rate as f64 / self.out_rate as f64;
        let mut out = Vec::with_capacity(((frames as f64 / step) as usize) + 2);

        if !self.has_prev {
            self.prev_sample = mono[0];
            self.has_prev = true;
        }

        // Interpolate with one-sample history across chunk boundaries (pos in [-1.0, frames - 1))
        while self.pos < (frames as f64 - 1.0) {
            let s = if self.pos < 0.0 {
                let frac = (self.pos + 1.0) as f32;
                self.prev_sample * (1.0 - frac) + mono[0] * frac
            } else {
                let idx = self.pos as usize;
                let frac = (self.pos - idx as f64) as f32;
                let a = mono[idx];
                let b = mono[(idx + 1).min(frames - 1)];
                a * (1.0 - frac) + b * frac
            };
            out.push((s * 32767.0).clamp(i16::MIN as f32, i16::MAX as f32) as i16);
            self.pos += step;
        }

        self.prev_sample = mono[frames - 1];
        self.pos -= frames as f64;
        out
    }
}

#[allow(dead_code)]
fn push_samples_and_update_level(
    samples: &[i16],
    buffer: &Arc<Mutex<VecDeque<i16>>>,
    level: &Arc<Mutex<f32>>,
) {
    if samples.is_empty() {
        return;
    }
    let mut sum_sq: f64 = 0.0;
    for &s in samples {
        let norm = (s as f64) / 32768.0;
        sum_sq += norm * norm;
    }
    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    let scaled = (rms * 3.5).min(1.0);
    if let Ok(mut l) = level.lock() {
        *l = (*l * 0.45) + (scaled * 0.55);
    }
    if let Ok(mut b) = buffer.lock() {
        for &s in samples {
            if b.len() >= MAX_BUFFER_SAMPLES {
                b.pop_front();
            }
            b.push_back(s);
        }
    }
}

#[cfg(target_os = "linux")]
struct StreamCapture {
    child: Child,
    buffer: Arc<Mutex<VecDeque<i16>>>,
    level: Arc<Mutex<f32>>,
    stop: Arc<AtomicBool>,
    reader_handle: Option<JoinHandle<()>>,
}

#[cfg(target_os = "linux")]
impl StreamCapture {
    fn spawn(source_name: &str, _is_monitor: bool, app: AppHandle) -> Result<Self, String> {
        let mut child = Command::new("parec")
            .env("LC_ALL", "C")
            .args([
                "-d",
                source_name,
                "--rate=16000",
                "--channels=1",
                "--format=s16le",
                "--raw",
                "--latency-msec=40",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    "No se encontró 'parec' (pulseaudio-utils). Instálalo con 'sudo apt install pulseaudio-utils' (Debian/Ubuntu) o 'sudo dnf install pulseaudio-utils' (Fedora).".to_string()
                } else {
                    format!("No se pudo iniciar parec para '{}': {}", source_name, e)
                }
            })?;

        // Catch immediate failures (e.g., invalid source or PipeWire permission rejected)
        thread::sleep(Duration::from_millis(45));
        if let Ok(Some(exit_status)) = child.try_wait() {
            let mut err_buf = String::new();
            if let Some(mut se) = child.stderr.take() {
                let _ = se.read_to_string(&mut err_buf);
            }
            let detail = err_buf.trim();
            return Err(format!(
                "No se pudo abrir la fuente de audio '{}' (parec salió con {}){}",
                source_name,
                exit_status,
                if detail.is_empty() {
                    String::new()
                } else {
                    format!(": {}", detail)
                }
            ));
        }

        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| "parec sin stdout".to_string())?;
        let mut stderr = child.stderr.take();

        let buffer = Arc::new(Mutex::new(VecDeque::with_capacity(SAMPLE_RATE as usize)));
        let level = Arc::new(Mutex::new(0.0_f32));
        let stop = Arc::new(AtomicBool::new(false));

        let buf_clone = Arc::clone(&buffer);
        let lvl_clone = Arc::clone(&level);
        let stop_clone = Arc::clone(&stop);
        let source_label = source_name.to_string();

        let reader_handle = thread::spawn(move || {
            let mut raw = [0u8; SAMPLES_PER_TICK * 2];
            while !stop_clone.load(Ordering::Relaxed) {
                match stdout.read_exact(&mut raw) {
                    Ok(()) => {
                        let mut samples = Vec::with_capacity(SAMPLES_PER_TICK);
                        for pair in raw.chunks_exact(2) {
                            samples.push(i16::from_le_bytes([pair[0], pair[1]]));
                        }
                        push_samples_and_update_level(&samples, &buf_clone, &lvl_clone);
                    }
                    Err(_) => {
                        if !stop_clone.load(Ordering::Relaxed) {
                            let mut err_txt = String::new();
                            if let Some(ref mut se) = stderr {
                                let _ = se.read_to_string(&mut err_txt);
                            }
                            let extra = err_txt.trim();
                            emit_audio_error(
                                &app,
                                format!(
                                    "Se interrumpió la captura de audio en '{}' {}. Verifica que el dispositivo siga conectado.",
                                    source_label,
                                    if extra.is_empty() {
                                        String::new()
                                    } else {
                                        format!("({})", extra)
                                    }
                                ),
                            );
                        }
                        break;
                    }
                }
            }
        });

        Ok(Self {
            child,
            buffer,
            level,
            stop,
            reader_handle: Some(reader_handle),
        })
    }

    fn drain_samples(&self, count: usize) -> Vec<i16> {
        drain_buffer_samples(&self.buffer, count)
    }

    fn current_level(&self) -> f32 {
        self.level.lock().map(|l| *l).unwrap_or(0.0)
    }

    fn stop_and_wait(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(h) = self.reader_handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(target_os = "windows")]
struct StreamCapture {
    buffer: Arc<Mutex<VecDeque<i16>>>,
    level: Arc<Mutex<f32>>,
    stop: Arc<AtomicBool>,
    worker_handle: Option<JoinHandle<()>>,
}

#[cfg(target_os = "windows")]
impl StreamCapture {
    fn spawn(source_name: &str, is_monitor: bool, app: AppHandle) -> Result<Self, String> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
        use cpal::SampleFormat;

        let buffer = Arc::new(Mutex::new(VecDeque::with_capacity(SAMPLE_RATE as usize)));
        let level = Arc::new(Mutex::new(0.0_f32));
        let stop = Arc::new(AtomicBool::new(false));

        let buf_clone = Arc::clone(&buffer);
        let lvl_clone = Arc::clone(&level);
        let stop_clone = Arc::clone(&stop);
        let target_name = source_name.to_string();

        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);

        let worker_handle = thread::spawn(move || {
            let host = cpal::default_host();
            let device_res = if is_monitor {
                host.output_devices()
                    .map_err(|e| format!("Error listando salidas WASAPI: {}", e))
                    .and_then(|mut devs| {
                        devs.find(|d| d.name().ok().as_deref() == Some(target_name.as_str()))
                            .ok_or_else(|| {
                                format!("No se encontró dispositivo de salida: {}", target_name)
                            })
                    })
            } else {
                host.input_devices()
                    .map_err(|e| format!("Error listando micrófonos WASAPI: {}", e))
                    .and_then(|mut devs| {
                        devs.find(|d| d.name().ok().as_deref() == Some(target_name.as_str()))
                            .ok_or_else(|| format!("No se encontró micrófono: {}", target_name))
                    })
            };

            let device = match device_res {
                Ok(d) => d,
                Err(err) => {
                    let _ = tx.send(Err(err));
                    return;
                }
            };

            let supported_cfg = if is_monitor {
                device
                    .default_output_config()
                    .or_else(|_| device.default_input_config())
            } else {
                device.default_input_config()
            };

            let supported_cfg = match supported_cfg {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(Err(format!(
                        "Sin configuración de audio válida para '{}' ({}). En Windows, revisa Privacidad -> Micrófono y que no esté bloqueado en modo exclusivo.",
                        target_name, e
                    )));
                    return;
                }
            };

            let sample_format = supported_cfg.sample_format();
            let config: cpal::StreamConfig = supported_cfg.into();
            let mut resampler =
                StreamingResampler::new(config.sample_rate.0, SAMPLE_RATE, config.channels);

            let err_reported = Arc::new(AtomicBool::new(false));
            let err_stop = Arc::clone(&stop_clone);
            let err_app = app.clone();
            let err_dev_name = target_name.clone();
            let err_flag = Arc::clone(&err_reported);

            let err_fn = move |err: cpal::StreamError| {
                if !err_stop.load(Ordering::Relaxed) && !err_flag.swap(true, Ordering::Relaxed) {
                    emit_audio_error(
                        &err_app,
                        format!(
                            "Se interrumpió el dispositivo de audio '{}' ({}). Verifica si se desconectó o cambió de perfil Bluetooth.",
                            err_dev_name, err
                        ),
                    );
                }
            };

            let stream_res = match sample_format {
                SampleFormat::F32 => {
                    let b = Arc::clone(&buf_clone);
                    let l = Arc::clone(&lvl_clone);
                    device.build_input_stream(
                        &config,
                        move |data: &[f32], _: &cpal::InputCallbackInfo| {
                            let resampled = resampler.process_f32(data);
                            push_samples_and_update_level(&resampled, &b, &l);
                        },
                        err_fn,
                        None,
                    )
                }
                SampleFormat::I16 => {
                    let b = Arc::clone(&buf_clone);
                    let l = Arc::clone(&lvl_clone);
                    device.build_input_stream(
                        &config,
                        move |data: &[i16], _: &cpal::InputCallbackInfo| {
                            let floats: Vec<f32> =
                                data.iter().map(|&s| s as f32 / 32768.0).collect();
                            let resampled = resampler.process_f32(&floats);
                            push_samples_and_update_level(&resampled, &b, &l);
                        },
                        err_fn,
                        None,
                    )
                }
                SampleFormat::U16 => {
                    let b = Arc::clone(&buf_clone);
                    let l = Arc::clone(&lvl_clone);
                    device.build_input_stream(
                        &config,
                        move |data: &[u16], _: &cpal::InputCallbackInfo| {
                            let floats: Vec<f32> =
                                data.iter().map(|&s| (s as f32 - 32768.0) / 32768.0).collect();
                            let resampled = resampler.process_f32(&floats);
                            push_samples_and_update_level(&resampled, &b, &l);
                        },
                        err_fn,
                        None,
                    )
                }
                other => {
                    let _ = tx.send(Err(format!("Formato de audio no soportado: {:?}", other)));
                    return;
                }
            };

            let stream = match stream_res {
                Ok(s) => s,
                Err(e) => {
                    let _ = tx.send(Err(format!(
                        "Error abriendo stream WASAPI ('{}'): {}. Revisa permisos de micrófono en Windows.",
                        target_name, e
                    )));
                    return;
                }
            };

            if let Err(e) = stream.play() {
                let _ = tx.send(Err(format!("Error iniciando stream WASAPI: {}", e)));
                return;
            }

            let _ = tx.send(Ok(()));

            while !stop_clone.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(25));
            }
            drop(stream);
        });

        match rx.recv() {
            Ok(Ok(())) => Ok(Self {
                buffer,
                level,
                stop,
                worker_handle: Some(worker_handle),
            }),
            Ok(Err(e)) => {
                let _ = worker_handle.join();
                Err(e)
            }
            Err(_) => {
                let _ = worker_handle.join();
                Err("Fallo inesperado iniciando captura WASAPI".to_string())
            }
        }
    }

    fn drain_samples(&self, count: usize) -> Vec<i16> {
        drain_buffer_samples(&self.buffer, count)
    }

    fn current_level(&self) -> f32 {
        self.level.lock().map(|l| *l).unwrap_or(0.0)
    }

    fn stop_and_wait(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.worker_handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
struct StreamCapture {
    buffer: Arc<Mutex<VecDeque<i16>>>,
    level: Arc<Mutex<f32>>,
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
impl StreamCapture {
    fn spawn(_source_name: &str, _is_monitor: bool, _app: AppHandle) -> Result<Self, String> {
        Err("Captura de audio nativa aún no implementada para este sistema operativo".to_string())
    }

    fn drain_samples(&self, count: usize) -> Vec<i16> {
        drain_buffer_samples(&self.buffer, count)
    }

    fn current_level(&self) -> f32 {
        self.level.lock().map(|l| *l).unwrap_or(0.0)
    }

    fn stop_and_wait(self) {}
}

fn drain_buffer_samples(buffer: &Arc<Mutex<VecDeque<i16>>>, count: usize) -> Vec<i16> {
    let mut out = Vec::with_capacity(count);
    if let Ok(mut b) = buffer.lock() {
        while b.len() > count + (SAMPLE_RATE as usize / 2) {
            b.pop_front();
        }
        for _ in 0..count {
            out.push(b.pop_front().unwrap_or(0));
        }
    } else {
        out.resize(count, 0);
    }
    out
}

struct IncrementalWav {
    file: File,
    data_bytes: u32,
}

impl IncrementalWav {
    fn create(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "No se pudo crear la carpeta de grabaciones '{}': {}",
                    parent.display(),
                    e
                )
            })?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .map_err(|e| format!("Error creando '{}': {}", path.display(), e))?;

        let header = build_wav_header(SAMPLE_RATE, 1, 16, 0);
        file.write_all(&header).map_err(|e| e.to_string())?;
        Ok(Self {
            file,
            data_bytes: 0,
        })
    }

    fn write_samples(&mut self, samples: &[i16]) -> Result<u64, String> {
        let mut bytes = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        self.file.write_all(&bytes).map_err(|e| e.to_string())?;
        self.data_bytes = self.data_bytes.saturating_add(bytes.len() as u32);
        Ok(bytes.len() as u64)
    }

    fn sync_header(&mut self) -> Result<(), String> {
        self.file.flush().map_err(|e| e.to_string())?;
        let riff_size = 36u32.saturating_add(self.data_bytes);
        self.file
            .seek(SeekFrom::Start(4))
            .map_err(|e| e.to_string())?;
        self.file
            .write_all(&riff_size.to_le_bytes())
            .map_err(|e| e.to_string())?;
        self.file
            .seek(SeekFrom::Start(40))
            .map_err(|e| e.to_string())?;
        self.file
            .write_all(&self.data_bytes.to_le_bytes())
            .map_err(|e| e.to_string())?;
        self.file
            .seek(SeekFrom::End(0))
            .map_err(|e| e.to_string())?;
        self.file.flush().map_err(|e| e.to_string())?;
        Ok(())
    }
}

fn build_wav_header(
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
    data_size: u32,
) -> [u8; 44] {
    let byte_rate = sample_rate * (channels as u32) * (bits_per_sample as u32 / 8);
    let block_align = channels * (bits_per_sample / 8);
    let riff_size = 36u32.saturating_add(data_size);
    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&riff_size.to_le_bytes());
    h[8..12].copy_from_slice(b"WAVE");
    h[12..16].copy_from_slice(b"fmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    h[22..24].copy_from_slice(&channels.to_le_bytes());
    h[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    h[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    h[32..34].copy_from_slice(&block_align.to_le_bytes());
    h[34..36].copy_from_slice(&bits_per_sample.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&data_size.to_le_bytes());
    h
}

fn mix_sample(a: i16, b: i16) -> i16 {
    let sum = (a as f32) * 0.72 + (b as f32) * 0.72;
    sum.clamp(i16::MIN as f32, i16::MAX as f32) as i16
}

struct ActiveSession {
    title: String,
    mode: String,
    audio_path: PathBuf,
    mic_audio_path: Option<PathBuf>,
    system_audio_path: Option<PathBuf>,
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    samples_written: Arc<AtomicU64>,
    bytes_written: Arc<AtomicU64>,
    writer_handle: Option<JoinHandle<()>>,
}

struct PreviewSession {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

pub struct AudioManager {
    recording: Mutex<Option<ActiveSession>>,
    preview: Mutex<Option<PreviewSession>>,
}

impl AudioManager {
    pub fn new() -> Self {
        Self {
            recording: Mutex::new(None),
            preview: Mutex::new(None),
        }
    }

    pub fn stop_all(&self) {
        self.stop_preview();
        let _ = self.stop_recording_internal();
    }

    pub fn stop_preview(&self) {
        if let Ok(mut guard) = self.preview.lock() {
            if let Some(mut p) = guard.take() {
                p.stop.store(true, Ordering::Relaxed);
                if let Some(h) = p.handle.take() {
                    let _ = h.join();
                }
            }
        }
    }

    pub fn start_preview(
        &self,
        app: AppHandle,
        mic_source: Option<String>,
        sys_source: Option<String>,
    ) -> Result<(), String> {
        if self.recording.lock().map(|g| g.is_some()).unwrap_or(false) {
            return Ok(());
        }
        self.stop_preview();

        let mic_cap = match mic_source {
            Some(ref s) if !s.is_empty() => Some(StreamCapture::spawn(s, false, app.clone())?),
            _ => None,
        };
        let sys_cap = match sys_source {
            Some(ref s) if !s.is_empty() => {
                match StreamCapture::spawn(s, true, app.clone()) {
                    Ok(c) => Some(c),
                    Err(e) => {
                        if let Some(mc) = mic_cap {
                            mc.stop_and_wait();
                        }
                        return Err(e);
                    }
                }
            }
            _ => None,
        };

        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);

        let handle = thread::spawn(move || {
            while !stop_clone.load(Ordering::Relaxed) {
                let mic_level = mic_cap.as_ref().map(|c| c.current_level()).unwrap_or(0.0);
                let sys_level = sys_cap.as_ref().map(|c| c.current_level()).unwrap_or(0.0);
                let _ = app.emit(
                    "audio://levels",
                    AudioLevelEvent {
                        mic_level,
                        sys_level,
                        state: "preview".to_string(),
                        elapsed_sec: 0.0,
                        bytes_written: 0,
                    },
                );
                thread::sleep(Duration::from_millis(80));
            }
            if let Some(c) = mic_cap {
                c.stop_and_wait();
            }
            if let Some(c) = sys_cap {
                c.stop_and_wait();
            }
        });

        if let Ok(mut guard) = self.preview.lock() {
            *guard = Some(PreviewSession {
                stop,
                handle: Some(handle),
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_recording(
        &self,
        app: AppHandle,
        title: String,
        mode: String,
        output_dir: String,
        mic_source: Option<String>,
        sys_source: Option<String>,
    ) -> Result<(), String> {
        self.stop_preview();

        let mut guard = self.recording.lock().map_err(|e| e.to_string())?;
        if guard.is_some() {
            return Err("Ya hay una grabación en curso".to_string());
        }

        let need_mic = matches!(mode.as_str(), "mic_only" | "mixed_single" | "dual_track");
        let need_sys = matches!(mode.as_str(), "mixed_single" | "dual_track");

        let mic_cap = if need_mic {
            let src = mic_source
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "Selecciona un micrófono disponible antes de grabar.".to_string())?;
            Some(StreamCapture::spawn(&src, false, app.clone())?)
        } else {
            None
        };

        let sys_cap = if need_sys {
            let src = match sys_source.filter(|s| !s.is_empty()) {
                Some(s) => s,
                None => {
                    if let Some(mc) = mic_cap {
                        mc.stop_and_wait();
                    }
                    return Err("Selecciona una fuente de audio del sistema antes de grabar.".to_string());
                }
            };
            match StreamCapture::spawn(&src, true, app.clone()) {
                Ok(c) => Some(c),
                Err(e) => {
                    if let Some(mc) = mic_cap {
                        mc.stop_and_wait();
                    }
                    return Err(e);
                }
            }
        } else {
            None
        };

        let slug = sanitize_slug(&title);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let base_dir = PathBuf::from(&output_dir);
        if let Err(e) = std::fs::create_dir_all(&base_dir) {
            if let Some(mc) = mic_cap {
                mc.stop_and_wait();
            }
            if let Some(sc) = sys_cap {
                sc.stop_and_wait();
            }
            return Err(format!(
                "No se pudo crear la carpeta de grabaciones '{}': {}",
                base_dir.display(),
                e
            ));
        }

        let (audio_path, mic_path, sys_path) = if mode == "dual_track" {
            (
                base_dir.join(format!("{}_{}_mix.wav", slug, stamp)),
                Some(base_dir.join(format!("{}_{}_mic.wav", slug, stamp))),
                Some(base_dir.join(format!("{}_{}_sys.wav", slug, stamp))),
            )
        } else {
            (base_dir.join(format!("{}_{}.wav", slug, stamp)), None, None)
        };

        let mut main_wav = match IncrementalWav::create(&audio_path) {
            Ok(w) => w,
            Err(e) => {
                if let Some(mc) = mic_cap {
                    mc.stop_and_wait();
                }
                if let Some(sc) = sys_cap {
                    sc.stop_and_wait();
                }
                return Err(e);
            }
        };
        let mut mic_wav = match &mic_path {
            Some(p) => Some(IncrementalWav::create(p)?),
            None => None,
        };
        let mut sys_wav = match &sys_path {
            Some(p) => Some(IncrementalWav::create(p)?),
            None => None,
        };

        let stop = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let samples_written = Arc::new(AtomicU64::new(0));
        let bytes_written = Arc::new(AtomicU64::new(0));

        let stop_c = Arc::clone(&stop);
        let paused_c = Arc::clone(&paused);
        let samples_c = Arc::clone(&samples_written);
        let bytes_c = Arc::clone(&bytes_written);
        let mode_c = mode.clone();
        let audio_path_display = audio_path.to_string_lossy().to_string();

        let writer_handle = thread::spawn(move || {
            let mut next_tick = Instant::now();
            let mut ticks_since_flush: u32 = 0;
            let disk_err_reported = AtomicBool::new(false);

            let report_write_res = |res: Result<u64, String>| -> u64 {
                match res {
                    Ok(n) => n,
                    Err(err) => {
                        if !disk_err_reported.swap(true, Ordering::Relaxed) {
                            emit_audio_error(
                                &app,
                                format!(
                                    "Error escribiendo audio en disco ({}): {}. Comprueba el espacio libre.",
                                    audio_path_display, err
                                ),
                            );
                        }
                        0
                    }
                }
            };

            while !stop_c.load(Ordering::Relaxed) {
                next_tick += Duration::from_millis(TICK_MS);
                let is_paused = paused_c.load(Ordering::Relaxed);

                let mic_samples = mic_cap
                    .as_ref()
                    .map(|c| c.drain_samples(SAMPLES_PER_TICK))
                    .unwrap_or_else(|| vec![0; SAMPLES_PER_TICK]);
                let sys_samples = sys_cap
                    .as_ref()
                    .map(|c| c.drain_samples(SAMPLES_PER_TICK))
                    .unwrap_or_else(|| vec![0; SAMPLES_PER_TICK]);

                if !is_paused {
                    let mut written_now: u64 = 0;
                    if mode_c == "dual_track" {
                        if let Some(ref mut mw) = mic_wav {
                            written_now += report_write_res(mw.write_samples(&mic_samples));
                        }
                        if let Some(ref mut sw) = sys_wav {
                            written_now += report_write_res(sw.write_samples(&sys_samples));
                        }
                        let mixed: Vec<i16> = mic_samples
                            .iter()
                            .zip(sys_samples.iter())
                            .map(|(&a, &b)| mix_sample(a, b))
                            .collect();
                        written_now += report_write_res(main_wav.write_samples(&mixed));
                    } else if mode_c == "mixed_single" {
                        let mixed: Vec<i16> = mic_samples
                            .iter()
                            .zip(sys_samples.iter())
                            .map(|(&a, &b)| mix_sample(a, b))
                            .collect();
                        written_now += report_write_res(main_wav.write_samples(&mixed));
                    } else {
                        written_now += report_write_res(main_wav.write_samples(&mic_samples));
                    }

                    let total_samples =
                        samples_c.fetch_add(SAMPLES_PER_TICK as u64, Ordering::Relaxed)
                            + SAMPLES_PER_TICK as u64;
                    let total_bytes =
                        bytes_c.fetch_add(written_now, Ordering::Relaxed) + written_now;

                    ticks_since_flush += 1;
                    if ticks_since_flush >= 50 {
                        if let Err(err) = main_wav.sync_header() {
                            if !disk_err_reported.swap(true, Ordering::Relaxed) {
                                emit_audio_error(
                                    &app,
                                    format!(
                                        "Error sincronizando archivo WAV ({}): {}",
                                        audio_path_display, err
                                    ),
                                );
                            }
                        }
                        if let Some(ref mut mw) = mic_wav {
                            let _ = mw.sync_header();
                        }
                        if let Some(ref mut sw) = sys_wav {
                            let _ = sw.sync_header();
                        }
                        ticks_since_flush = 0;
                    }

                    if ticks_since_flush % 4 == 0 {
                        let _ = app.emit(
                            "audio://levels",
                            AudioLevelEvent {
                                mic_level: mic_cap
                                    .as_ref()
                                    .map(|c| c.current_level())
                                    .unwrap_or(0.0),
                                sys_level: sys_cap
                                    .as_ref()
                                    .map(|c| c.current_level())
                                    .unwrap_or(0.0),
                                state: "recording".to_string(),
                                elapsed_sec: total_samples as f64 / SAMPLE_RATE as f64,
                                bytes_written: total_bytes,
                            },
                        );
                    }
                } else {
                    ticks_since_flush += 1;
                    if ticks_since_flush % 4 == 0 {
                        let total_samples = samples_c.load(Ordering::Relaxed);
                        let total_bytes = bytes_c.load(Ordering::Relaxed);
                        let _ = app.emit(
                            "audio://levels",
                            AudioLevelEvent {
                                mic_level: mic_cap
                                    .as_ref()
                                    .map(|c| c.current_level())
                                    .unwrap_or(0.0),
                                sys_level: sys_cap
                                    .as_ref()
                                    .map(|c| c.current_level())
                                    .unwrap_or(0.0),
                                state: "paused".to_string(),
                                elapsed_sec: total_samples as f64 / SAMPLE_RATE as f64,
                                bytes_written: total_bytes,
                            },
                        );
                    }
                }

                let now = Instant::now();
                if next_tick > now {
                    thread::sleep(next_tick - now);
                } else if now.duration_since(next_tick) > Duration::from_millis(200) {
                    next_tick = now;
                }
            }

            let _ = main_wav.sync_header();
            if let Some(ref mut mw) = mic_wav {
                let _ = mw.sync_header();
            }
            if let Some(ref mut sw) = sys_wav {
                let _ = sw.sync_header();
            }
            if let Some(c) = mic_cap {
                c.stop_and_wait();
            }
            if let Some(c) = sys_cap {
                c.stop_and_wait();
            }
        });

        *guard = Some(ActiveSession {
            title,
            mode,
            audio_path,
            mic_audio_path: mic_path,
            system_audio_path: sys_path,
            stop,
            paused,
            samples_written,
            bytes_written,
            writer_handle: Some(writer_handle),
        });

        Ok(())
    }

    pub fn set_paused(&self, pause: bool) -> Result<bool, String> {
        let guard = self.recording.lock().map_err(|e| e.to_string())?;
        if let Some(ref sess) = *guard {
            sess.paused.store(pause, Ordering::Relaxed);
            Ok(pause)
        } else {
            Err("No hay grabación activa".to_string())
        }
    }

    pub fn stop_recording(&self, app: AppHandle) -> Result<RecordingResult, String> {
        let res = self.stop_recording_internal()?;
        let _ = app.emit(
            "audio://levels",
            AudioLevelEvent {
                mic_level: 0.0,
                sys_level: 0.0,
                state: "idle".to_string(),
                elapsed_sec: 0.0,
                bytes_written: 0,
            },
        );
        Ok(res)
    }

    fn stop_recording_internal(&self) -> Result<RecordingResult, String> {
        let mut guard = self.recording.lock().map_err(|e| e.to_string())?;
        let mut sess = guard
            .take()
            .ok_or_else(|| "No hay grabación en curso".to_string())?;

        sess.stop.store(true, Ordering::Relaxed);
        if let Some(h) = sess.writer_handle.take() {
            let _ = h.join();
        }
        let duration_sec =
            sess.samples_written.load(Ordering::Relaxed) as f64 / SAMPLE_RATE as f64;
        let _ = sess.bytes_written.load(Ordering::Relaxed);

        Ok(RecordingResult {
            title: sess.title,
            mode: sess.mode,
            audio_path: sess.audio_path.to_string_lossy().to_string(),
            mic_audio_path: sess.mic_audio_path.map(|p| p.to_string_lossy().to_string()),
            system_audio_path: sess
                .system_audio_path
                .map(|p| p.to_string_lossy().to_string()),
            duration_sec,
        })
    }
}

fn sanitize_slug(input: &str) -> String {
    let s: String = input
        .trim()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = s.trim_matches('_');
    if trimmed.is_empty() {
        "reunion".to_string()
    } else {
        trimmed.to_string()
    }
}

#[cfg(target_os = "linux")]
pub fn list_audio_devices() -> Result<AudioDevicesResponse, String> {
    // Ensure parec is also present so we fail early with a clear diagnostic if pulseaudio-utils is missing
    let parec_check = Command::new("parec").arg("--version").output();
    if let Err(e) = parec_check {
        if e.kind() == std::io::ErrorKind::NotFound {
            return Err(
                "Falta 'parec' (paquete pulseaudio-utils). Instálalo con 'sudo apt install pulseaudio-utils' (Debian/Ubuntu) o 'sudo dnf install pulseaudio-utils' (Fedora).".to_string(),
            );
        }
    }

    let info_out = Command::new("pactl")
        .env("LC_ALL", "C")
        .arg("info")
        .output()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                "Falta 'pactl' (paquete pulseaudio-utils). Instálalo con 'sudo apt install pulseaudio-utils' (Debian/Ubuntu) o 'sudo dnf install pulseaudio-utils' (Fedora).".to_string()
            } else {
                format!("Error ejecutando pactl info: {}", e)
            }
        })?;

    if !info_out.status.success() {
        let stderr = String::from_utf8_lossy(&info_out.stderr);
        return Err(format!(
            "No se pudo conectar con el servidor de audio PipeWire / PulseAudio (pactl info devolvió {:?}: {}).",
            info_out.status.code(),
            stderr.trim()
        ));
    }

    let info_text = String::from_utf8_lossy(&info_out.stdout);
    let mut default_source: Option<String> = None;
    let mut default_sink: Option<String> = None;
    for line in info_text.lines() {
        if let Some(rest) = line.strip_prefix("Default Source:") {
            default_source = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("Default Sink:") {
            default_sink = Some(rest.trim().to_string());
        }
    }
    let default_monitor_name = default_sink.map(|s| format!("{}.monitor", s));

    let mut mics = Vec::new();
    let mut monitors = Vec::new();

    let sources_out = Command::new("pactl")
        .env("LC_ALL", "C")
        .args(["--format=json", "list", "sources"])
        .output()
        .map_err(|e| format!("Error ejecutando pactl list sources: {}", e))?;

    let raw_json = String::from_utf8_lossy(&sources_out.stdout);
    if sources_out.status.success() {
        if let Ok(parsed) = serde_json::from_str::<Vec<serde_json::Value>>(&raw_json) {
            for item in parsed {
                let name = item
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if name.is_empty() {
                    continue;
                }
                let description = item
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&name)
                    .to_string();
                let state = item
                    .get("state")
                    .and_then(|v| v.as_str())
                    .unwrap_or("UNKNOWN")
                    .to_string();
                let is_monitor = name.ends_with(".monitor")
                    || item
                        .get("monitor_source")
                        .and_then(|v| v.as_str())
                        .map(|s| !s.is_empty())
                        .unwrap_or(false);

                if is_monitor {
                    let is_default = default_monitor_name.as_deref() == Some(name.as_str());
                    monitors.push(AudioSourceInfo {
                        name,
                        description,
                        is_monitor: true,
                        is_default,
                        state,
                    });
                } else {
                    let is_default = default_source.as_deref() == Some(name.as_str());
                    mics.push(AudioSourceInfo {
                        name,
                        description,
                        is_monitor: false,
                        is_default,
                        state,
                    });
                }
            }
        }
    }

    // Fallback for older PulseAudio (< 16.0) without `--format=json`
    if mics.is_empty() && monitors.is_empty() {
        let short_out = Command::new("pactl")
            .env("LC_ALL", "C")
            .args(["list", "short", "sources"])
            .output()
            .map_err(|e| format!("Error ejecutando pactl list short sources: {}", e))?;
        if !short_out.status.success() {
            let err_txt = String::from_utf8_lossy(&short_out.stderr);
            return Err(format!(
                "Error listando fuentes de audio de PulseAudio/PipeWire: {}",
                err_txt.trim()
            ));
        }
        let short_txt = String::from_utf8_lossy(&short_out.stdout);
        for line in short_txt.lines() {
            let cols: Vec<&str> = line.split('\t').collect();
            let Some(&name_raw) = cols.get(1) else {
                continue;
            };
            let name = name_raw.trim().to_string();
            if name.is_empty() {
                continue;
            }
            let state = cols.get(4).copied().unwrap_or("AVAILABLE").trim().to_string();
            let is_monitor = name.ends_with(".monitor");
            if is_monitor {
                let is_default = default_monitor_name.as_deref() == Some(name.as_str());
                monitors.push(AudioSourceInfo {
                    description: format!("{} (Monitor)", name),
                    name,
                    is_monitor: true,
                    is_default,
                    state,
                });
            } else {
                let is_default = default_source.as_deref() == Some(name.as_str());
                mics.push(AudioSourceInfo {
                    description: name.clone(),
                    name,
                    is_monitor: false,
                    is_default,
                    state,
                });
            }
        }
    }

    let default_mic = mics
        .iter()
        .find(|m| m.is_default)
        .or_else(|| mics.first())
        .map(|m| m.name.clone());
    let default_monitor = monitors
        .iter()
        .find(|m| m.is_default)
        .or_else(|| monitors.first())
        .map(|m| m.name.clone());

    Ok(AudioDevicesResponse {
        mics,
        monitors,
        default_mic,
        default_monitor,
    })
}

#[cfg(target_os = "windows")]
pub fn list_audio_devices() -> Result<AudioDevicesResponse, String> {
    use cpal::traits::{DeviceTrait, HostTrait};

    let host = cpal::default_host();
    let default_in_name = host.default_input_device().and_then(|d| d.name().ok());
    let default_out_name = host.default_output_device().and_then(|d| d.name().ok());

    let mut mics = Vec::new();
    let inputs = host
        .input_devices()
        .map_err(|e| format!("Error accediendo a micrófonos WASAPI en Windows: {}", e))?;
    for dev in inputs {
        if let Ok(name) = dev.name() {
            let is_default = default_in_name.as_deref() == Some(name.as_str());
            mics.push(AudioSourceInfo {
                name: name.clone(),
                description: name,
                is_monitor: false,
                is_default,
                state: "AVAILABLE".to_string(),
            });
        }
    }

    let mut monitors = Vec::new();
    let outputs = host
        .output_devices()
        .map_err(|e| format!("Error accediendo a salidas de audio WASAPI en Windows: {}", e))?;
    for dev in outputs {
        if let Ok(name) = dev.name() {
            let is_default = default_out_name.as_deref() == Some(name.as_str());
            monitors.push(AudioSourceInfo {
                name: name.clone(),
                description: format!("{} (Loopback)", name),
                is_monitor: true,
                is_default,
                state: "AVAILABLE".to_string(),
            });
        }
    }

    let default_mic = mics
        .iter()
        .find(|m| m.is_default)
        .or_else(|| mics.first())
        .map(|m| m.name.clone());
    let default_monitor = monitors
        .iter()
        .find(|m| m.is_default)
        .or_else(|| monitors.first())
        .map(|m| m.name.clone());

    Ok(AudioDevicesResponse {
        mics,
        monitors,
        default_mic,
        default_monitor,
    })
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub fn list_audio_devices() -> Result<AudioDevicesResponse, String> {
    Ok(AudioDevicesResponse {
        mics: Vec::new(),
        monitors: Vec::new(),
        default_mic: None,
        default_monitor: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_header_is_valid_riff() {
        let hdr = build_wav_header(16_000, 1, 16, 32_000);
        assert_eq!(&hdr[0..4], b"RIFF");
        assert_eq!(&hdr[8..12], b"WAVE");
        assert_eq!(&hdr[36..40], b"data");
        assert_eq!(u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]), 32_036);
        assert_eq!(
            u32::from_le_bytes([hdr[40], hdr[41], hdr[42], hdr[43]]),
            32_000
        );
    }

    #[test]
    fn slug_sanitizes_spaces() {
        assert_eq!(sanitize_slug("Comité 26/11"), "Comité_26_11");
        assert_eq!(sanitize_slug("   "), "reunion");
    }

    #[test]
    fn resampler_downmixes_and_resamples_48k_to_16k() {
        let mut r = StreamingResampler::new(48_000, 16_000, 2);
        let input = vec![0.5_f32; 480 * 2];
        let out = r.process_f32(&input);
        assert!(
            (158..=161).contains(&out.len()),
            "got {} samples",
            out.len()
        );
        assert!((out[10] - 16383).abs() <= 2);
    }
}
