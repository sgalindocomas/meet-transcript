export type RecordingMode = 'mixed_single' | 'mic_only' | 'dual_track';

export interface BackendInfo {
  url: string;
  port: number;
  managed: boolean;
  api_token?: string | null;
}

export interface HardwareRecommendation {
  device: 'cuda' | 'cpu';
  model: string;
  compute_type: string;
  batch_size: number;
  cpu_threads: number;
  reason: string;
}

export interface GpuStats {
  available: boolean;
  nvml_available?: boolean;
  cuda_available?: boolean;
  backend?: 'cuda' | 'cpu';
  name: string;
  driver_version: string;
  compute_capability?: string | null;
  memory_used_mb: number;
  memory_total_mb: number;
  memory_pct: number;
  gpu_util_pct: number;
  memory_util_pct: number;
  temperature_c: number;
  power_w: number;
  power_limit_w: number;
  os?: string;
  arch?: string;
  cpu_name?: string;
  cpu_cores?: number;
  cpu_threads?: number;
  ram_used_mb?: number;
  ram_total_mb?: number;
  ram_pct?: number;
  ffmpeg_available?: boolean;
  gpu_warning?: string | null;
  recommended?: HardwareRecommendation;
}

export interface AudioSourceInfo {
  name: string;
  description: string;
  is_monitor: boolean;
  is_default: boolean;
  state: string;
}

export interface AudioDevicesResponse {
  mics: AudioSourceInfo[];
  monitors: AudioSourceInfo[];
  default_mic: string | null;
  default_monitor: string | null;
}

export interface AudioLevelEvent {
  mic_level: number;
  sys_level: number;
  state: 'idle' | 'preview' | 'recording' | 'paused';
  elapsed_sec: number;
  bytes_written: number;
}

export interface AudioErrorEvent {
  message: string;
}

export interface RecordingResult {
  title: string;
  mode: RecordingMode;
  audio_path: string;
  mic_audio_path: string | null;
  system_audio_path: string | null;
  duration_sec: number;
}

export interface Speaker {
  speaker_id: string;
  display_name: string;
  color_idx: number;
}

export interface Segment {
  id: number;
  idx: number;
  start_sec: number;
  end_sec: number;
  speaker_id: string;
  text: string;
  source_track: 'mic' | 'system' | 'single';
}

export interface SessionSummary {
  id: string;
  title: string;
  created_at: string;
  duration_sec: number;
  mode: string;
  audio_path: string;
  language: string;
  model: string;
  status: 'queued' | 'processing' | 'done' | 'error' | 'cancelled';
  phase: string;
  progress: number;
  offset_ms: number;
  error_message: string | null;
  warning_message?: string | null;
  segment_count?: number;
  speaker_count?: number;
}

export interface SessionDetail extends SessionSummary {
  mic_audio_path: string | null;
  system_audio_path: string | null;
  segments: Segment[];
  speakers: Speaker[];
}

export type SttProviderId = 'whisperx';
export type DiarizationProviderId = 'sherpa_onnx' | 'pyannote' | 'none';
export type ProviderKind = 'local' | 'cloud' | 'none';

export interface ProviderInfo<TId extends string = string> {
  id: TId;
  name: string;
  kind: ProviderKind;
  ready: boolean;
  requires_token: boolean;
  package_installed?: boolean;
  models_downloaded?: boolean;
  token_configured?: boolean;
}

export interface ProvidersResponse {
  stt_providers: ProviderInfo<SttProviderId>[];
  diarization_providers: ProviderInfo<DiarizationProviderId>[];
  active: {
    stt_provider: SttProviderId;
    diarization_provider: DiarizationProviderId;
    sherpa_clustering_threshold: number;
  };
}

export interface SherpaPrepareResponse {
  ok: boolean;
  sherpa_ready: boolean;
  sherpa_models_ready: boolean;
  segmentation_model: string;
  embedding_model: string;
}

export interface HealthResponse {
  ok: boolean;
  service?: string;
  pid?: number;
  watcher_active: boolean;
  hf_token_configured: boolean;
  gpu: GpuStats;
  stt_provider?: SttProviderId;
  diarization_provider?: DiarizationProviderId;
  sherpa_ready?: boolean;
  sherpa_models_ready?: boolean;
}

export interface OnboardingPrefs {
  hfToken: string;
  localSpeakerName: string;
  dontShowAgain: boolean;
  sttProvider: SttProviderId;
  diarizationProvider: DiarizationProviderId;
}

export interface AppSettings {
  conda_python: string;
  input_dir: string;
  processed_dir: string;
  output_dir: string;
  recordings_dir: string;
  model: string;
  language: string;
  batch_size: number;
  compute_type: string;
  hf_token: string;
  local_speaker_name: string;
  watch_folder: boolean;
  auto_export_txt: boolean;
  txt_include_timestamps: boolean;
  min_speakers: number | null;
  max_speakers: number | null;
  stt_provider: SttProviderId;
  diarization_provider: DiarizationProviderId;
  sherpa_clustering_threshold: number;
  hf_token_configured?: boolean;
  hf_token_detected?: boolean;
  clear_hf_token?: boolean;
  onboarding_completed?: boolean;
}

export type DiagnosticRepairAction =
  | 'repair_python'
  | 'install_sherpa'
  | 'prepare_sherpa_models'
  | 'restart_backend'
  | 'apply_recommended'
  | 'open_settings'
  | 'open_onboarding'
  | 'copy_command'
  | 'recheck';

export interface DiagnosticCheck {
  id: string;
  category: string;
  title: string;
  status: 'ok' | 'warning' | 'error';
  summary: string;
  impact?: string | null;
  remediation: string | null;
  repair_action?: DiagnosticRepairAction | null;
  repair_label?: string | null;
  repair_command?: string | null;
}

export interface SystemDiagnosticsReport {
  generated_at: string;
  os: string;
  arch: string;
  app_version: string;
  backend_url: string;
  backend_reachable: boolean;
  settings_path: string;
  data_dir: string;
  backend_dir: string;
  backend_log_path: string;
  python_path: string | null;
  checks: DiagnosticCheck[];
  recent_logs: string[];
}

export interface SetupStatus {
  python_ready: boolean;
  cuda_ready?: boolean;
  python_path: string | null;
  nvidia_gpu: string | null;
  nvidia_driver?: string | null;
  vram_mb: number | null;
  free_disk_mb?: number | null;
  uv_available: boolean;
  onboarding_completed: boolean;
  hf_token_present: boolean;
  local_speaker_name: string;
  os: string;
  sherpa_ready: boolean;
  sherpa_models_ready: boolean;
  stt_provider: SttProviderId;
  diarization_provider: DiarizationProviderId;
  preflight_issues?: DiagnosticCheck[];
}

export interface SetupProgressEvent {
  stage: string;
  progress: number;
  title: string;
  explanation: string;
  log?: string | null;
}

export interface JobProgressEvent {
  type: 'job_progress';
  session_id: string;
  status: SessionSummary['status'];
  phase: string;
  progress: number;
  message: string;
  log?: string;
  warning?: string;
}
