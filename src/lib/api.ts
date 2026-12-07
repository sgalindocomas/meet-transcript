import { invoke } from '@tauri-apps/api/core';
import type {
  AppSettings,
  AudioDevicesResponse,
  BackendInfo,
  DiarizationProviderId,
  GpuStats,
  HealthResponse,
  ProvidersResponse,
  RecordingMode,
  RecordingResult,
  SessionDetail,
  SessionSummary,
  SetupStatus,
  SherpaPrepareResponse,
  SttProviderId,
  SystemDiagnosticsReport,
} from './types';

let baseUrl = 'http://127.0.0.1:8765';
let apiToken: string | null = null;

export function getBaseUrl(): string {
  return baseUrl;
}

export function getApiToken(): string | null {
  return apiToken;
}

export function withApiToken(url: string): string {
  if (!apiToken) return url;
  const sep = url.includes('?') ? '&' : '?';
  return `${url}${sep}token=${encodeURIComponent(apiToken)}`;
}

export async function initBackend(): Promise<BackendInfo> {
  const info = await invoke<BackendInfo>('get_backend_info');
  baseUrl = info.url;
  apiToken = info.api_token ?? null;
  return info;
}

export async function restartBackend(): Promise<BackendInfo> {
  const info = await invoke<BackendInfo>('restart_backend');
  baseUrl = info.url;
  apiToken = info.api_token ?? null;
  return info;
}

export function getBackendLogs(): Promise<string[]> {
  return invoke<string[]>('get_backend_logs');
}

export const tauriSetup = {
  getStatus: () => invoke<SetupStatus>('get_setup_status'),
  runDiagnostics: () => invoke<SystemDiagnosticsReport>('run_system_diagnostics'),
  installPythonBackend: () => invoke<string>('install_python_backend'),
  installSherpaDependency: () => invoke<SetupStatus>('install_sherpa_dependency'),
  saveOnboardingPrefs: (params: {
    hfToken: string | null;
    localSpeakerName: string | null;
    onboardingCompleted: boolean;
    sttProvider?: SttProviderId | null;
    diarizationProvider?: DiarizationProviderId | null;
  }) => invoke<SetupStatus>('save_onboarding_prefs', params),
};

type ReqInit = RequestInit & { timeoutMs?: number };

async function req<T>(path: string, init?: ReqInit): Promise<T> {
  const { timeoutMs = 15000, ...fetchInit } = init ?? {};
  const controller = new AbortController();
  const timeoutId = timeoutMs > 0 ? setTimeout(() => controller.abort(), timeoutMs) : undefined;
  try {
    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (apiToken) {
      headers['X-API-Token'] = apiToken;
    }
    const res = await fetch(`${baseUrl}${path}`, {
      ...fetchInit,
      headers: {
        ...headers,
        ...(fetchInit.headers as Record<string, string> | undefined),
      },
      signal: fetchInit.signal ?? controller.signal,
    });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(text || `HTTP ${res.status}`);
    }
    return (await res.json()) as T;
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error(`Tiempo de espera agotado llamando a ${baseUrl}${path}`);
    }
    throw err;
  } finally {
    if (timeoutId !== undefined) clearTimeout(timeoutId);
  }
}

export const tauriAudio = {
  listDevices: () => invoke<AudioDevicesResponse>('list_audio_devices'),
  startPreview: (micSource: string | null, sysSource: string | null) =>
    invoke<void>('start_audio_preview', { micSource, sysSource }),
  stopPreview: () => invoke<void>('stop_audio_preview'),
  startRecording: (params: {
    title: string;
    mode: RecordingMode;
    outputDir: string;
    micSource: string | null;
    sysSource: string | null;
  }) => invoke<void>('start_recording', params),
  pauseRecording: (paused: boolean) => invoke<boolean>('pause_recording', { paused }),
  stopRecording: () => invoke<RecordingResult>('stop_recording'),
};

export const backendApi = {
  health: () => req<HealthResponse>('/health'),
  getProviders: () => req<ProvidersResponse>('/providers'),
  prepareSherpaModels: () =>
    req<SherpaPrepareResponse>('/providers/sherpa-onnx/prepare', {
      method: 'POST',
      timeoutMs: 120_000,
    }),
  hardware: () => req<GpuStats>('/hardware'),
  applyRecommendedHardware: () =>
    req<{ settings: AppSettings; hardware: GpuStats }>('/hardware/apply-recommended', { method: 'POST' }),
  getSettings: () => req<AppSettings>('/settings'),
  saveSettings: (settings: AppSettings) =>
    req<AppSettings>('/settings', { method: 'PUT', body: JSON.stringify(settings) }),
  listSessions: () => req<SessionSummary[]>('/sessions'),
  getSession: (id: string) => req<SessionDetail>(`/sessions/${id}`),
  createJob: (payload: {
    title: string;
    mode: string;
    audio_path: string;
    mic_audio_path?: string | null;
    system_audio_path?: string | null;
    language?: string;
    model?: string;
    batch_size?: number;
    diarize?: boolean;
    min_speakers?: number | null;
    max_speakers?: number | null;
    stt_provider?: SttProviderId | null;
    diarization_provider?: DiarizationProviderId | null;
  }) => req<SessionSummary>('/jobs', { method: 'POST', body: JSON.stringify(payload) }),
  cancelJob: (id: string) => req<{ ok: boolean }>(`/jobs/${id}/cancel`, { method: 'POST' }),
  renameSession: (id: string, title: string) =>
    req<SessionDetail>(`/sessions/${id}/title`, { method: 'PATCH', body: JSON.stringify({ title }) }),
  renameSpeaker: (id: string, speaker_id: string, display_name: string) =>
    req<SessionDetail>(`/sessions/${id}/speakers/rename`, {
      method: 'POST',
      body: JSON.stringify({ speaker_id, display_name }),
    }),
  mergeSpeakers: (id: string, source_speaker_id: string, target_speaker_id: string) =>
    req<SessionDetail>(`/sessions/${id}/speakers/merge`, {
      method: 'POST',
      body: JSON.stringify({ source_speaker_id, target_speaker_id }),
    }),
  reassignSegmentSpeaker: (id: string, segmentId: number, speaker_id: string) =>
    req<SessionDetail>(`/sessions/${id}/segments/${segmentId}/speaker`, {
      method: 'PATCH',
      body: JSON.stringify({ speaker_id }),
    }),
  updateSegmentText: (id: string, segmentId: number, text: string) =>
    req<SessionDetail>(`/sessions/${id}/segments/${segmentId}/text`, {
      method: 'PATCH',
      body: JSON.stringify({ text }),
    }),
  applyOffset: (id: string, offset_ms: number) =>
    req<SessionDetail>(`/sessions/${id}/offset`, {
      method: 'POST',
      body: JSON.stringify({ offset_ms }),
    }),
  exportSession: (id: string, fmt: 'txt' | 'md' | 'srt', include_timestamps: boolean, output_dir?: string) =>
    req<{ ok: boolean; path: string }>(`/sessions/${id}/export`, {
      method: 'POST',
      body: JSON.stringify({ fmt, include_timestamps, output_dir }),
    }),
  deleteSession: (id: string) => req<{ ok: boolean }>(`/sessions/${id}`, { method: 'DELETE' }),
};
