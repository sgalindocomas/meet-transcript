<script lang="ts">
  import { listen } from '@tauri-apps/api/event';
  import {
    Activity,
    AlertCircle,
    AlertTriangle,
    FileAudio,
    Loader2,
    Mic,
    Settings,
    X,
  } from '@lucide/svelte';
  import {
    backendApi,
    getBackendLogs,
    getBaseUrl,
    initBackend,
    restartBackend,
    tauriSetup,
    withApiToken,
  } from './lib/api';
  import { formatDateShort, formatDuration } from './lib/format';
  import type {
    AppSettings,
    AudioErrorEvent,
    AudioLevelEvent,
    GpuStats,
    JobProgressEvent,
    OnboardingPrefs,
    SessionDetail,
    SessionSummary,
    SetupStatus,
  } from './lib/types';
  import DiagnosticsModal from './lib/components/DiagnosticsModal.svelte';
  import GpuMonitor from './lib/components/GpuMonitor.svelte';
  import OnboardingWizard from './lib/components/OnboardingWizard.svelte';
  import QueueView from './lib/components/QueueView.svelte';
  import RecorderView from './lib/components/RecorderView.svelte';
  import SettingsDialog from './lib/components/SettingsDialog.svelte';
  import TranscriptView from './lib/components/TranscriptView.svelte';

  type Tab = 'record' | 'queue' | 'transcript';

  let activeTab = $state<Tab>('record');
  let backendReady = $state(false);
  let backendError = $state<string | null>(null);
  let startupStatus = $state('Iniciando backend Python y detectando hardware...');
  let startupLogs = $state<string[]>([]);
  let showStartupLogs = $state(false);
  let settings = $state<AppSettings | null>(null);
  let sessions = $state<SessionSummary[]>([]);
  let selectedSession = $state<SessionDetail | null>(null);
  let gpu = $state<GpuStats | null>(null);
  let hfTokenConfigured = $state(true);
  let gpuWarningDismissed = $state(false);
  let audioErrorBanner = $state<string | null>(null);
  let settingsOpen = $state(false);
  let diagnosticsOpen = $state(false);
  let setupStatus = $state<SetupStatus | null>(null);
  let onboardingOpen = $state(false);
  let pendingOnboardingPrefs = $state<OnboardingPrefs | null>(null);
  let progressMap = $state<Record<string, JobProgressEvent>>({});
  let logs = $state<string[]>([]);
  let toast = $state<{ msg: string; isError: boolean } | null>(null);

  let levels = $state<AudioLevelEvent>({
    mic_level: 0,
    sys_level: 0,
    state: 'idle',
    elapsed_sec: 0,
    bytes_written: 0,
  });

  function notify(msg: string, isError = false) {
    toast = { msg, isError };
    setTimeout(() => {
      if (toast?.msg === msg) toast = null;
    }, 5500);
  }

  async function refreshAll() {
    const [sList, cfg, h] = await Promise.all([
      backendApi.listSessions(),
      backendApi.getSettings(),
      backendApi.health(),
    ]);
    sessions = sList;
    settings = cfg;
    gpu = h.gpu;
    hfTokenConfigured = h.hf_token_configured;
  }

  async function openSession(id: string) {
    try {
      const detail = await backendApi.getSession(id);
      selectedSession = detail;
      activeTab = 'transcript';
    } catch (err) {
      notify(`No se pudo cargar la sesión: ${err}`, true);
    }
  }

  let activeWs: WebSocket | null = null;
  let wsDisposed = false;

  async function startBackendAndWs() {
    if (backendReady) return;
    backendError = null;
    startupStatus = 'Iniciando servidor local Python...';
    await initBackend();
    startupStatus = 'Cargando configuración y detectando hardware...';
    await refreshAll();

    if (pendingOnboardingPrefs && settings) {
      const prefs = pendingOnboardingPrefs;
      pendingOnboardingPrefs = null;
      settings = await backendApi.saveSettings({
        ...settings,
        hf_token: prefs.hfToken || settings.hf_token,
        local_speaker_name: prefs.localSpeakerName || settings.local_speaker_name,
        onboarding_completed: prefs.dontShowAgain,
        stt_provider: prefs.sttProvider,
        diarization_provider: prefs.diarizationProvider,
      });
      await refreshAll();
    }

    backendReady = true;

    const wsUrl = withApiToken(getBaseUrl().replace('http://', 'ws://') + '/ws');
    const connectWs = () => {
      if (wsDisposed) return;
      activeWs = new WebSocket(wsUrl);
      activeWs.onmessage = async (ev) => {
        try {
          const payload = JSON.parse(ev.data);
          if (payload.type === 'gpu_stats') {
            gpu = payload.data;
          } else if (payload.type === 'session_created') {
            sessions = await backendApi.listSessions();
          } else if (payload.type === 'job_progress') {
            const jp = payload as JobProgressEvent;
            progressMap = { ...progressMap, [jp.session_id]: jp };
            if (jp.log) {
              logs = [...logs.slice(-80), `[${new Date().toLocaleTimeString()}] ${jp.log}`];
            }
            if (jp.status === 'done' || jp.status === 'error' || jp.status === 'cancelled') {
              sessions = await backendApi.listSessions();
              if (selectedSession?.id === jp.session_id) {
                selectedSession = await backendApi.getSession(jp.session_id);
              }
              if (jp.status === 'done' && jp.warning) {
                notify(
                  'Transcripción completada sin diarización (revisa el aviso en la sesión)',
                  true,
                );
              } else if (jp.status === 'error') {
                notify(`Error en transcripción: ${jp.message}`, true);
              }
            }
          }
        } catch {
          // ignore malformed frame
        }
      };
      activeWs.onclose = () => {
        if (!wsDisposed) setTimeout(connectWs, 2000);
      };
    };
    connectWs();
  }

  async function reconnectBackend() {
    activeWs?.close();
    activeWs = null;
    backendReady = false;
    await startBackendAndWs();
  }

  async function restartBackendAndReconnect() {
    activeWs?.close();
    activeWs = null;
    backendReady = false;
    backendError = null;
    startupStatus = 'Reiniciando servidor local Python...';
    await restartBackend();
    await startBackendAndWs();
  }

  async function runBootSequence() {
    backendError = null;
    backendReady = false;
    try {
      startupStatus = 'Comprobando entorno Python, audio y GPU...';
      const status = await tauriSetup.getStatus();
      setupStatus = status;
      if (!status.python_ready || !status.onboarding_completed) {
        onboardingOpen = true;
      }
      if (status.python_ready) {
        await startBackendAndWs();
      }
    } catch (err) {
      backendError = String(err);
      try {
        startupLogs = await getBackendLogs();
      } catch {
        // ignore log fetch failure
      }
    }
  }

  $effect(() => {
    let unlistenAudio: (() => void) | null = null;
    let unlistenAudioErr: (() => void) | null = null;
    let unlistenBackendStatus: (() => void) | null = null;
    let unlistenBackendLog: (() => void) | null = null;
    wsDisposed = false;

    listen<AudioLevelEvent>('audio://levels', (event) => {
      levels = event.payload;
    }).then((fn) => {
      unlistenAudio = fn;
    });

    listen<AudioErrorEvent>('audio://error', (event) => {
      audioErrorBanner = event.payload.message;
      notify(event.payload.message, true);
    }).then((fn) => {
      unlistenAudioErr = fn;
    });

    listen<string>('backend://status', (event) => {
      startupStatus = event.payload;
    }).then((fn) => {
      unlistenBackendStatus = fn;
    });

    listen<string>('backend://log', (event) => {
      startupLogs = [...startupLogs.slice(-150), event.payload];
    }).then((fn) => {
      unlistenBackendLog = fn;
    });

    runBootSequence();

    return () => {
      wsDisposed = true;
      activeWs?.close();
      unlistenAudio?.();
      unlistenAudioErr?.();
      unlistenBackendStatus?.();
      unlistenBackendLog?.();
    };
  });

  const activeJobCount = $derived(
    sessions.filter((s) => s.status === 'queued' || s.status === 'processing').length,
  );
</script>

<div class="flex h-screen w-screen overflow-hidden bg-slate-950 text-slate-100">
  <!-- Left Sidebar -->
  <aside class="flex w-72 shrink-0 flex-col border-r border-slate-800/90 bg-slate-900/60 p-3.5">
    <div class="mb-4 flex items-center justify-between px-1">
      <div class="flex items-center gap-2.5">
        <div class="flex h-8 w-8 items-center justify-center rounded-xl bg-sky-500/20 text-sky-400">
          <Mic class="h-4 w-4" />
        </div>
        <div>
          <h1 class="text-sm font-bold tracking-tight text-slate-100">Meet Transcript</h1>
          <p class="text-[10px] text-slate-400">WhisperX Studio</p>
        </div>
      </div>
      <div class="flex items-center gap-1">
        <button
          type="button"
          onclick={() => (diagnosticsOpen = true)}
          title="Diagnóstico del sistema"
          aria-label="Abrir diagnóstico del sistema"
          class="rounded-lg p-2 text-slate-400 hover:bg-slate-800 hover:text-sky-300"
        >
          <Activity class="h-4 w-4" />
        </button>
        <button
          type="button"
          onclick={() => (settingsOpen = true)}
          title="Ajustes"
          aria-label="Abrir ajustes"
          class="rounded-lg p-2 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
        >
          <Settings class="h-4 w-4" />
        </button>
      </div>
    </div>

    <!-- Primary Nav -->
    <nav class="mb-4 space-y-1">
      <button
        type="button"
        onclick={() => (activeTab = 'record')}
        class="flex w-full items-center justify-between rounded-xl px-3 py-2 text-xs font-medium transition {activeTab === 'record'
          ? 'bg-sky-500/15 text-sky-300'
          : 'text-slate-300 hover:bg-slate-800/80'}"
      >
        <span class="flex items-center gap-2">
          <Mic class="h-4 w-4" />
          Grabar / Importar
        </span>
        {#if levels.state === 'recording' || levels.state === 'paused'}
          <span class="h-2 w-2 animate-pulse rounded-full bg-rose-500"></span>
        {/if}
      </button>

      <button
        type="button"
        onclick={() => (activeTab = 'queue')}
        class="flex w-full items-center justify-between rounded-xl px-3 py-2 text-xs font-medium transition {activeTab === 'queue'
          ? 'bg-sky-500/15 text-sky-300'
          : 'text-slate-300 hover:bg-slate-800/80'}"
      >
        <span class="flex items-center gap-2">
          <Activity class="h-4 w-4" />
          Cola y GPU
        </span>
        {#if activeJobCount > 0}
          <span class="rounded-full bg-sky-500 px-1.5 py-0.5 text-[10px] font-bold text-slate-950">
            {activeJobCount}
          </span>
        {/if}
      </button>
    </nav>

    <!-- Sessions History -->
    <div class="mb-2 px-1 text-[11px] font-semibold tracking-wider text-slate-500 uppercase">
      Reuniones ({sessions.length})
    </div>
    <div class="min-h-0 flex-1 space-y-1 overflow-y-auto pr-1">
      {#if sessions.length === 0}
        <p class="px-2 py-4 text-xs text-slate-500">Todavía no hay transcripciones.</p>
      {:else}
        {#each sessions as s}
          <button
            type="button"
            onclick={() => openSession(s.id)}
            class="flex w-full flex-col rounded-xl border px-3 py-2 text-left transition {selectedSession?.id === s.id && activeTab === 'transcript'
              ? 'border-sky-500/50 bg-sky-500/10'
              : 'border-transparent hover:bg-slate-800/70'}"
          >
            <div class="flex items-center justify-between gap-1.5">
              <span class="truncate text-xs font-medium text-slate-200">{s.title}</span>
              {#if s.status === 'processing' || s.status === 'queued'}
                <Loader2 class="h-3 w-3 shrink-0 animate-spin text-sky-400" />
              {:else if s.status === 'error'}
                <AlertCircle class="h-3 w-3 shrink-0 text-rose-400" />
              {:else if s.warning_message}
                <AlertTriangle class="h-3 w-3 shrink-0 text-amber-400" />
              {:else}
                <FileAudio class="h-3 w-3 shrink-0 text-slate-500" />
              {/if}
            </div>
            <div class="mt-0.5 flex items-center justify-between text-[10px] text-slate-400">
              <span>{formatDateShort(s.created_at)}</span>
              <span>{s.duration_sec > 0 ? formatDuration(s.duration_sec) : s.status}</span>
            </div>
          </button>
        {/each}
      {/if}
    </div>

    <!-- GPU Telemetry Card -->
    <div class="mt-3">
      <GpuMonitor {gpu} />
    </div>
  </aside>

  <!-- Main Workspace -->
  <main class="flex min-w-0 flex-1 flex-col overflow-hidden">
    {#if audioErrorBanner}
      <div class="flex items-center justify-between gap-3 border-b border-rose-500/40 bg-rose-500/15 px-5 py-2.5 text-xs text-rose-100">
        <span class="flex items-center gap-2">
          <AlertCircle class="h-4 w-4 shrink-0 text-rose-400" />
          <span>{audioErrorBanner}</span>
        </span>
        <div class="flex shrink-0 items-center gap-2">
          <button
            type="button"
            onclick={() => (diagnosticsOpen = true)}
            class="rounded bg-rose-700 px-2.5 py-1 font-medium text-white hover:bg-rose-600"
          >
            Diagnóstico
          </button>
          <button
            type="button"
            onclick={() => (audioErrorBanner = null)}
            aria-label="Cerrar alerta de audio"
            class="rounded p-1 text-rose-200 hover:bg-rose-500/20"
          >
            <X class="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    {/if}

    {#if backendReady && gpu?.gpu_warning && !gpuWarningDismissed}
      <div class="flex items-center justify-between gap-3 border-b border-amber-500/30 bg-amber-500/10 px-5 py-2 text-xs text-amber-200">
        <span class="flex items-center gap-2">
          <AlertTriangle class="h-4 w-4 shrink-0 text-amber-400" />
          <span>{gpu.gpu_warning}</span>
        </span>
        <div class="flex shrink-0 items-center gap-2">
          {#if gpu.nvml_available && gpu.cuda_available === false}
            <button
              type="button"
              onclick={async () => {
                try {
                  setupStatus = await tauriSetup.getStatus();
                  onboardingOpen = true;
                } catch (err) {
                  notify(`Error abriendo asistente: ${err}`, true);
                }
              }}
              class="rounded bg-sky-600 px-2.5 py-1 font-semibold text-white hover:bg-sky-500"
            >
              Activar CUDA
            </button>
          {/if}
          <button
            type="button"
            onclick={async () => {
              try {
                const res = await backendApi.applyRecommendedHardware();
                settings = res.settings;
                gpu = res.hardware;
                notify(`Perfil recomendado aplicado: ${res.settings.model} (${res.settings.compute_type})`);
              } catch (err) {
                notify(`Error aplicando perfil: ${err}`, true);
              }
            }}
            class="rounded bg-amber-600 px-2.5 py-1 font-medium text-white hover:bg-amber-500"
          >
            Usar perfil recomendado
          </button>
          <button
            type="button"
            onclick={() => (gpuWarningDismissed = true)}
            aria-label="Ocultar aviso de GPU"
            class="rounded p-1 text-amber-300 hover:bg-amber-500/20"
          >
            <X class="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    {/if}

    {#if backendReady && settings?.diarization_provider === 'pyannote' && !hfTokenConfigured}
      <div class="flex items-center justify-between border-b border-sky-500/30 bg-sky-500/10 px-5 py-2 text-xs text-sky-200">
        <span>
          Falta configurar tu token de Hugging Face para la diarización PyAnnote (puedes transcribir igualmente sin separación de hablantes).
        </span>
        <button
          type="button"
          onclick={() => (settingsOpen = true)}
          class="rounded bg-sky-600 px-2.5 py-1 font-medium text-white hover:bg-sky-500"
        >
          Configurar token
        </button>
      </div>
    {/if}

    <div class="min-h-0 flex-1 overflow-y-auto p-6">
      {#if backendError}
        <div class="mx-auto max-w-2xl space-y-4 rounded-2xl border border-rose-500/40 bg-rose-500/10 p-6 text-sm text-rose-200">
          <div>
            <h2 class="mb-2 font-semibold text-rose-100">No se pudo conectar con el backend Python</h2>
            <pre class="max-h-64 overflow-y-auto rounded-xl border border-rose-500/30 bg-slate-950/80 p-3 font-mono text-[11px] leading-relaxed whitespace-pre-wrap text-rose-200">{backendError}</pre>
          </div>

          {#if startupLogs.length > 0}
            <details class="rounded-xl border border-rose-500/30 bg-slate-950/70 p-3 text-xs">
              <summary class="cursor-pointer font-medium text-rose-200">
                Ver registro completo del arranque ({startupLogs.length} líneas)
              </summary>
              <div class="mt-2 max-h-48 overflow-y-auto font-mono text-[11px] leading-relaxed text-slate-300">
                {#each startupLogs as line}
                  <div class="break-words whitespace-pre-wrap">{line}</div>
                {/each}
              </div>
            </details>
          {/if}

          <div class="flex flex-wrap gap-2">
            <button
              type="button"
              onclick={runBootSequence}
              class="rounded-xl bg-rose-600 px-4 py-2 text-xs font-semibold text-white hover:bg-rose-500"
            >
              Reintentar inicio
            </button>
            <button
              type="button"
              onclick={() => (onboardingOpen = true)}
              class="rounded-xl border border-slate-700 bg-slate-800 px-4 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
            >
              Abrir asistente de instalación
            </button>
            <button
              type="button"
              onclick={() => (diagnosticsOpen = true)}
              class="inline-flex items-center gap-1.5 rounded-xl border border-sky-500/40 bg-sky-500/15 px-4 py-2 text-xs font-medium text-sky-200 hover:bg-sky-500/25"
            >
              <Activity class="h-3.5 w-3.5" />
              Diagnóstico del sistema
            </button>
          </div>
        </div>
      {:else if !backendReady || !settings}
        <div class="mx-auto flex h-full max-w-2xl flex-col items-center justify-center gap-4 text-sm text-slate-400">
          <div class="flex items-center gap-3">
            <Loader2 class="h-5 w-5 animate-spin text-sky-400" />
            <span>{startupStatus}</span>
          </div>
          {#if startupLogs.length > 0}
            <div class="w-full">
              <button
                type="button"
                onclick={() => (showStartupLogs = !showStartupLogs)}
                class="mx-auto block text-xs text-sky-400 hover:text-sky-300"
              >
                {showStartupLogs ? 'Ocultar logs de arranque' : `Ver logs de arranque (${startupLogs.length})`}
              </button>
              {#if showStartupLogs}
                <div class="mt-2 max-h-48 overflow-y-auto rounded-xl border border-slate-800 bg-slate-950/80 p-3 font-mono text-[11px] text-slate-300">
                  {#each startupLogs as line}
                    <div class="break-words whitespace-pre-wrap">{line}</div>
                  {/each}
                </div>
              {/if}
            </div>
          {/if}
        </div>
      {:else if activeTab === 'record'}
        <RecorderView
          {settings}
          {levels}
          onJobCreated={(id) => {
            refreshAll();
            activeTab = 'queue';
            progressMap = {
              ...progressMap,
              [id]: {
                type: 'job_progress',
                session_id: id,
                status: 'queued',
                phase: 'queued',
                progress: 0,
                message: 'En cola para transcribir',
              },
            };
          }}
          onSettingsUpdated={(s) => (settings = s)}
          onNotify={notify}
        />
      {:else if activeTab === 'queue'}
        <QueueView
          {sessions}
          {progressMap}
          {logs}
          onOpenSession={openSession}
          onRefresh={refreshAll}
        />
      {:else if activeTab === 'transcript' && selectedSession}
        <TranscriptView
          session={selectedSession}
          {settings}
          onSessionUpdated={(detail) => {
            selectedSession = detail;
            refreshAll();
          }}
          onSessionDeleted={() => {
            selectedSession = null;
            activeTab = 'record';
            refreshAll();
          }}
          onOpenSettings={() => (settingsOpen = true)}
          onOpenDiagnostics={() => (diagnosticsOpen = true)}
          onNotify={notify}
        />
      {/if}
    </div>
  </main>

  {#if settings}
    <SettingsDialog
      {settings}
      {setupStatus}
      openModal={settingsOpen}
      onClose={() => (settingsOpen = false)}
      onSaved={(s) => {
        settings = s;
        refreshAll();
      }}
      onSetupStatusUpdated={(st) => (setupStatus = st)}
      onBackendRestarted={reconnectBackend}
      onOpenOnboarding={async () => {
        try {
          setupStatus = await tauriSetup.getStatus();
          onboardingOpen = true;
        } catch (err) {
          notify(`Error abriendo asistente: ${err}`, true);
        }
      }}
      onOpenDiagnostics={() => (diagnosticsOpen = true)}
      onNotify={notify}
    />
  {/if}

  {#if setupStatus}
    <OnboardingWizard
      status={setupStatus}
      open={onboardingOpen}
      {backendReady}
      onStatusUpdated={(st) => (setupStatus = st)}
      onBackendRestarted={reconnectBackend}
      onPythonReady={async () => {
        activeWs?.close();
        activeWs = null;
        backendReady = false;
        gpuWarningDismissed = false;
        setupStatus = await tauriSetup.getStatus();
        await startBackendAndWs();
      }}
      onComplete={async (prefs) => {
        const updatedStatus = await tauriSetup.saveOnboardingPrefs({
          hfToken: prefs.hfToken || null,
          localSpeakerName: prefs.localSpeakerName || null,
          onboardingCompleted: prefs.dontShowAgain,
          sttProvider: prefs.sttProvider,
          diarizationProvider: prefs.diarizationProvider,
        });
        setupStatus = updatedStatus;
        if (backendReady && settings) {
          const updated = await backendApi.saveSettings({
            ...settings,
            hf_token: prefs.hfToken || settings.hf_token,
            local_speaker_name: prefs.localSpeakerName || settings.local_speaker_name,
            onboarding_completed: prefs.dontShowAgain,
            stt_provider: prefs.sttProvider,
            diarization_provider: prefs.diarizationProvider,
          });
          settings = updated;
          await refreshAll();
        } else {
          pendingOnboardingPrefs = prefs;
        }
        onboardingOpen = false;
      }}
      onOpenDiagnostics={() => (diagnosticsOpen = true)}
      onClose={() => {
        if (setupStatus?.python_ready) onboardingOpen = false;
      }}
      onNotify={notify}
    />
  {/if}

  <DiagnosticsModal
    open={diagnosticsOpen}
    onClose={() => (diagnosticsOpen = false)}
    onNotify={notify}
    onOpenSettings={() => {
      if (settings) {
        settingsOpen = true;
      } else {
        notify('Los ajustes estarán disponibles cuando el servidor local arranque', true);
      }
    }}
    onOpenOnboarding={async () => {
      try {
        setupStatus = await tauriSetup.getStatus();
        onboardingOpen = true;
      } catch (err) {
        notify(`Error abriendo asistente: ${err}`, true);
      }
    }}
    onBackendRebuilt={async () => {
      gpuWarningDismissed = false;
      setupStatus = await tauriSetup.getStatus();
      await restartBackendAndReconnect();
    }}
    onRestartBackend={restartBackendAndReconnect}
    onApplyRecommendedHardware={async () => {
      const res = await backendApi.applyRecommendedHardware();
      settings = res.settings;
      gpu = res.hardware;
      notify(
        `Perfil recomendado aplicado: ${res.settings.model} (${res.settings.compute_type})`,
      );
    }}
  />

  {#if toast}
    <div
      role="region"
      aria-label="Notificaciones"
      class="fixed right-5 bottom-5 z-50 flex max-w-md items-center gap-3 rounded-xl border px-4 py-3 text-xs font-medium shadow-xl {toast.isError
        ? 'border-rose-500/40 bg-rose-950 text-rose-200'
        : 'border-sky-500/40 bg-slate-900 text-slate-100'}"
    >
      <span class="leading-snug">{toast.msg}</span>
      <button
        type="button"
        onclick={() => (toast = null)}
        aria-label="Cerrar notificación"
        class="shrink-0 rounded p-0.5 text-slate-400 hover:text-white"
      >
        <X class="h-3.5 w-3.5" />
      </button>
    </div>
  {/if}
</div>
