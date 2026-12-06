<script lang="ts">
  import { open } from '@tauri-apps/plugin-dialog';
  import {
    FolderOpen,
    Headphones,
    Mic,
    Pause,
    Play,
    Radio,
    RefreshCw,
    Square,
    Upload,
    Volume2,
  } from '@lucide/svelte';
  import { backendApi, tauriAudio } from '../api';
  import { defaultMeetingTitle, formatBytes, formatDuration } from '../format';
  import type {
    AppSettings,
    AudioDevicesResponse,
    AudioLevelEvent,
    RecordingMode,
    RecordingResult,
  } from '../types';

  interface Props {
    settings: AppSettings;
    levels: AudioLevelEvent;
    onJobCreated: (sessionId: string) => void;
    onSettingsUpdated: (s: AppSettings) => void;
    onNotify: (msg: string, isError?: boolean) => void;
  }

  let { settings, levels, onJobCreated, onSettingsUpdated, onNotify }: Props = $props();

  let title = $state(defaultMeetingTitle());
  let mode = $state<RecordingMode>('mixed_single');
  let devices = $state<AudioDevicesResponse | null>(null);
  let selectedMic = $state<string>('');
  let selectedMonitor = $state<string>('');
  let previewing = $state(false);
  let loadingDevices = $state(false);
  let busy = $state(false);
  let autoTranscribe = $state(true);
  let lastRecorded = $state<RecordingResult | null>(null);

  const isRecording = $derived(levels.state === 'recording' || levels.state === 'paused');
  const isPaused = $derived(levels.state === 'paused');
  const needsMic = $derived(mode === 'mic_only' || mode === 'mixed_single' || mode === 'dual_track');
  const needsSys = $derived(mode === 'mixed_single' || mode === 'dual_track');

  interface ModeOption {
    id: RecordingMode;
    title: string;
    badge: string;
    captures: string;
    description: string;
  }

  const modeOptions = $derived<ModeOption[]>([
    {
      id: 'mixed_single',
      title: 'Llamada sin auriculares',
      badge: '1 pista',
      captures: 'Micrófono + Audio del PC',
      description:
        'Para videollamadas por altavoces. Mezcla tu voz y la llamada sin eco; WhisperX identifica a cada participante por voz.',
    },
    {
      id: 'dual_track',
      title: 'Llamada con auriculares',
      badge: '2 pistas',
      captures: 'Micrófono + Audio del PC',
      description: `Para videollamadas con cascos. Tu mic se etiqueta como "${settings.local_speaker_name}" y el audio del PC se diariza aparte.`,
    },
    {
      id: 'mic_only',
      title: 'Solo micrófono',
      badge: 'Presencial / Dictado',
      captures: 'Solo micrófono (sin audio del PC)',
      description:
        'No graba audio de videollamadas. Ideal para reuniones presenciales (separa varias voces en la sala) o dictado individual.',
    },
  ]);

  async function refreshDevices() {
    loadingDevices = true;
    try {
      const res = await tauriAudio.listDevices();
      devices = res;
      if (!selectedMic && res.default_mic) selectedMic = res.default_mic;
      if (!selectedMonitor && res.default_monitor) selectedMonitor = res.default_monitor;
    } catch (err) {
      onNotify(`Error listando dispositivos de audio: ${err}`, true);
    } finally {
      loadingDevices = false;
    }
  }

  $effect(() => {
    refreshDevices();
    return () => {
      if (previewing) {
        tauriAudio.stopPreview().catch(() => {});
      }
    };
  });

  async function restartPreviewFor(targetMode: RecordingMode) {
    const useMic = targetMode === 'mic_only' || targetMode === 'mixed_single' || targetMode === 'dual_track';
    const useSys = targetMode === 'mixed_single' || targetMode === 'dual_track';
    await tauriAudio.startPreview(
      useMic ? selectedMic || null : null,
      useSys ? selectedMonitor || null : null,
    );
  }

  async function selectMode(nextMode: RecordingMode) {
    if (isRecording || mode === nextMode) return;
    mode = nextMode;
    if (previewing) {
      try {
        await restartPreviewFor(nextMode);
      } catch (err) {
        previewing = false;
        onNotify(`No se pudo actualizar el monitor de nivel: ${err}`, true);
      }
    }
  }

  async function handleDeviceChange() {
    if (!previewing || isRecording) return;
    try {
      await restartPreviewFor(mode);
    } catch (err) {
      previewing = false;
      onNotify(`No se pudo actualizar el monitor de nivel: ${err}`, true);
    }
  }

  async function togglePreview() {
    try {
      if (previewing) {
        await tauriAudio.stopPreview();
        previewing = false;
      } else {
        await restartPreviewFor(mode);
        previewing = true;
      }
    } catch (err) {
      onNotify(`No se pudo iniciar monitor de nivel: ${err}`, true);
    }
  }

  async function enqueueRecording(res: RecordingResult) {
    const job = await backendApi.createJob({
      title: res.title,
      mode: res.mode,
      audio_path: res.audio_path,
      mic_audio_path: res.mic_audio_path,
      system_audio_path: res.system_audio_path,
      language: settings.language,
      model: settings.model,
      batch_size: settings.batch_size,
      diarize: settings.diarization_provider !== 'none',
      min_speakers: settings.min_speakers,
      max_speakers: settings.max_speakers,
      stt_provider: settings.stt_provider,
      diarization_provider: settings.diarization_provider,
    });
    onNotify(`Grabación guardada y enviada a WhisperX (${formatDuration(res.duration_sec)})`);
    onJobCreated(job.id);
  }

  async function handleStartRecording() {
    busy = true;
    try {
      previewing = false;
      if (!title.trim()) title = defaultMeetingTitle();
      await tauriAudio.startRecording({
        title: title.trim(),
        mode,
        outputDir: settings.recordings_dir,
        micSource: needsMic ? selectedMic || null : null,
        sysSource: needsSys ? selectedMonitor || null : null,
      });
    } catch (err) {
      onNotify(`Error iniciando grabación: ${err}`, true);
    } finally {
      busy = false;
    }
  }

  async function handlePauseResume() {
    try {
      await tauriAudio.pauseRecording(!isPaused);
    } catch (err) {
      onNotify(`Error al pausar/reanudar: ${err}`, true);
    }
  }

  async function handleStopRecording() {
    busy = true;
    try {
      const res = await tauriAudio.stopRecording();
      lastRecorded = res;
      title = defaultMeetingTitle();

      if (autoTranscribe) {
        await enqueueRecording(res);
      } else {
        onNotify(`Grabación guardada en ${res.audio_path}`);
      }
    } catch (err) {
      onNotify(`Error al detener grabación: ${err}`, true);
    } finally {
      busy = false;
    }
  }

  async function handleImportAudio() {
    try {
      const selected = await open({
        multiple: false,
        title: 'Seleccionar archivo de audio de reunión',
        filters: [
          {
            name: 'Audio / Video',
            extensions: ['wav', 'mp3', 'm4a', 'ogg', 'flac', 'mp4', 'webm'],
          },
        ],
      });
      if (!selected || typeof selected !== 'string') return;
      const baseName = selected.split(/[/\\]/).pop()?.replace(/\.[^.]+$/, '') || 'Reunión importada';
      const job = await backendApi.createJob({
        title: baseName,
        mode: 'imported',
        audio_path: selected,
        language: settings.language,
        model: settings.model,
        batch_size: settings.batch_size,
        diarize: settings.diarization_provider !== 'none',
        min_speakers: settings.min_speakers,
        max_speakers: settings.max_speakers,
        stt_provider: settings.stt_provider,
        diarization_provider: settings.diarization_provider,
      });
      onNotify(`Archivo "${baseName}" añadido a la cola de WhisperX`);
      onJobCreated(job.id);
    } catch (err) {
      onNotify(`Error importando audio: ${err}`, true);
    }
  }

  async function toggleWatchFolder() {
    try {
      const updated = await backendApi.saveSettings({
        ...settings,
        watch_folder: !settings.watch_folder,
      });
      onSettingsUpdated(updated);
      onNotify(
        updated.watch_folder
          ? `Vigilancia activa sobre ${updated.input_dir}`
          : 'Vigilancia de carpeta desactivada',
      );
    } catch (err) {
      onNotify(`Error actualizando vigilancia: ${err}`, true);
    }
  }
</script>

<div class="mx-auto flex w-full max-w-4xl flex-col gap-5">
  <!-- Header Card -->
  <section class="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 shadow-sm">
    <div class="mb-4 flex flex-wrap items-center justify-between gap-3">
      <div>
        <h2 class="text-lg font-semibold text-slate-100">Grabadora de Reuniones</h2>
        <p class="text-xs text-slate-400">
          Escritura incremental segura en disco (16 kHz WAV) para grabaciones de varias horas.
        </p>
      </div>
      <div class="flex items-center gap-2">
        <button
          type="button"
          onclick={handleImportAudio}
          class="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
        >
          <Upload class="h-3.5 w-3.5 text-sky-400" />
          Importar audio
        </button>
        <button
          type="button"
          onclick={toggleWatchFolder}
          class="inline-flex items-center gap-2 rounded-lg border px-3 py-2 text-xs font-medium transition {settings.watch_folder
            ? 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300'
            : 'border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700'}"
          title="Vigilar {settings.input_dir}"
        >
          <FolderOpen class="h-3.5 w-3.5" />
          {settings.watch_folder ? 'Vigilando carpeta' : 'Vigilar carpeta: OFF'}
        </button>
      </div>
    </div>

    <!-- Title & Mode Selector -->
    <div class="mb-5">
      <label for="meeting-title" class="mb-1.5 block text-xs font-medium text-slate-300">
        Nombre de la reunión
      </label>
      <input
        id="meeting-title"
        type="text"
        bind:value={title}
        disabled={isRecording}
        placeholder="Ej: Comité semanal producto"
        class="w-full rounded-xl border border-slate-700 bg-slate-950/70 px-3.5 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none disabled:opacity-60"
      />
    </div>

    <div class="mb-5">
      <div class="mb-2 flex items-center justify-between gap-2">
        <span id="capture-mode-label" class="text-xs font-medium text-slate-300">Modo de grabación</span>
        <span class="text-[11px] text-slate-400">
          Para videollamadas usa <strong class="text-slate-200">Llamada sin auriculares</strong> o <strong class="text-slate-200">Llamada con auriculares</strong>
        </span>
      </div>
      <div
        role="radiogroup"
        aria-labelledby="capture-mode-label"
        class="grid gap-3 md:grid-cols-3"
      >
        {#each modeOptions as opt}
          {@const selected = mode === opt.id}
          <button
            type="button"
            role="radio"
            aria-checked={selected}
            disabled={isRecording}
            onclick={() => selectMode(opt.id)}
            class="flex flex-col items-start rounded-xl border p-3.5 text-left transition disabled:opacity-60 {selected
              ? 'border-sky-500 bg-sky-500/10 text-slate-100'
              : 'border-slate-800 bg-slate-950/40 text-slate-400 hover:border-slate-700'}"
          >
            <div class="mb-1.5 flex w-full items-center justify-between gap-2">
              <div class="flex items-center gap-2 text-xs font-semibold text-slate-100">
                {#if opt.id === 'mixed_single'}
                  <Volume2 class="h-4 w-4 shrink-0 text-sky-400" />
                {:else if opt.id === 'dual_track'}
                  <Headphones class="h-4 w-4 shrink-0 text-violet-400" />
                {:else}
                  <Mic class="h-4 w-4 shrink-0 text-emerald-400" />
                {/if}
                <span>{opt.title}</span>
              </div>
              <span class="rounded bg-slate-800/90 px-1.5 py-0.5 text-[10px] font-medium text-slate-300">
                {opt.badge}
              </span>
            </div>
            <div class="mb-1.5 text-[10px] font-medium {opt.id === 'mic_only' ? 'text-amber-300/90' : 'text-sky-300/90'}">
              Captura: {opt.captures}
            </div>
            <p class="text-[11px] leading-relaxed text-slate-400">
              {opt.description}
            </p>
          </button>
        {/each}
      </div>
    </div>

    <!-- Device Selectors + VU Meters -->
    <div class="mb-6">
      <div class="mb-2 flex items-center justify-between gap-2">
        <span class="text-xs font-medium text-slate-300">Fuentes de audio</span>
        <div class="flex items-center gap-3">
          <button
            type="button"
            onclick={refreshDevices}
            disabled={loadingDevices || isRecording}
            class="inline-flex items-center gap-1 text-[11px] text-sky-400 hover:text-sky-300 disabled:opacity-40"
          >
            <RefreshCw class="h-3 w-3 {loadingDevices ? 'animate-spin' : ''}" />
            Actualizar dispositivos
          </button>
          <button
            type="button"
            onclick={togglePreview}
            disabled={isRecording}
            class="text-[11px] font-medium {previewing ? 'text-amber-400' : 'text-sky-400 hover:text-sky-300'} disabled:opacity-40"
          >
            {previewing ? 'Detener prueba' : 'Probar niveles'}
          </button>
        </div>
      </div>

      <div class="grid gap-4 md:grid-cols-2">
        <div class="rounded-xl border border-slate-800 bg-slate-950/50 p-3.5">
          <div class="mb-2 flex items-center justify-between gap-2">
            <label for="mic-select" class="text-xs font-medium text-slate-300">Micrófono (Entrada)</label>
            <span class="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-medium text-emerald-300">
              Activo
            </span>
          </div>
          <select
            id="mic-select"
            bind:value={selectedMic}
            onchange={handleDeviceChange}
            disabled={!needsMic || isRecording}
            class="mb-2.5 w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-slate-100 disabled:opacity-50"
          >
            {#if devices?.mics.length}
              {#each devices.mics as m}
                <option value={m.name}>{m.description}</option>
              {/each}
            {:else}
              <option value="">Sin micrófonos detectados</option>
            {/if}
          </select>
          <div class="flex items-center gap-2">
            <span class="w-10 text-[10px] text-slate-400 uppercase">Nivel</span>
            <div class="h-2 flex-1 overflow-hidden rounded-full bg-slate-800">
              <div
                class="h-full bg-emerald-400 transition-all duration-75"
                style="width: {Math.round(levels.mic_level * 100)}%"
              ></div>
            </div>
          </div>
        </div>

        <div class="rounded-xl border border-slate-800 bg-slate-950/50 p-3.5 {needsSys ? '' : 'opacity-65'}">
          <div class="mb-2 flex items-center justify-between gap-2">
            <label for="sys-select" class="text-xs font-medium text-slate-300">Audio del sistema / llamada (Monitor)</label>
            {#if needsSys}
              <span class="rounded bg-sky-500/15 px-1.5 py-0.5 text-[10px] font-medium text-sky-300">
                Activo
              </span>
            {:else}
              <span class="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-300">
                Desactivado
              </span>
            {/if}
          </div>
          <select
            id="sys-select"
            bind:value={selectedMonitor}
            onchange={handleDeviceChange}
            disabled={!needsSys || isRecording}
            class="mb-2.5 w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-slate-100 disabled:opacity-50"
          >
            {#if devices?.monitors.length}
              {#each devices.monitors as mon}
                <option value={mon.name}>{mon.description}</option>
              {/each}
            {:else}
              <option value="">Sin monitores detectados</option>
            {/if}
          </select>
          {#if needsSys}
            <div class="flex items-center gap-2">
              <span class="w-10 text-[10px] text-slate-400 uppercase">Nivel</span>
              <div class="h-2 flex-1 overflow-hidden rounded-full bg-slate-800">
                <div
                  class="h-full bg-sky-400 transition-all duration-75"
                  style="width: {Math.round(levels.sys_level * 100)}%"
                ></div>
              </div>
            </div>
          {:else}
            <p class="text-[11px] text-amber-300/90">
              En modo <strong>Solo micrófono</strong> no se graba el audio del ordenador ni de videollamadas.
            </p>
          {/if}
        </div>
      </div>
    </div>

    <!-- Recording Transport -->
    <div class="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-800 bg-slate-950/80 px-5 py-4">
      <div class="flex items-center gap-4">
        <div class="flex items-center gap-2.5">
          <span
            class="h-3 w-3 rounded-full {levels.state === 'recording'
              ? 'animate-pulse bg-rose-500'
              : levels.state === 'paused'
                ? 'bg-amber-400'
                : 'bg-slate-600'}"
          ></span>
          <span class="font-mono text-2xl font-semibold tracking-tight text-slate-100">
            {formatDuration(levels.elapsed_sec)}
          </span>
        </div>
        {#if isRecording}
          <span class="rounded-md bg-slate-800 px-2.5 py-1 text-xs text-slate-300">
            {formatBytes(levels.bytes_written)} en disco
          </span>
        {/if}
      </div>

      <div class="flex flex-wrap items-center gap-3">
        <label class="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
          <input type="checkbox" bind:checked={autoTranscribe} class="rounded" />
          Transcribir al detener
        </label>

        {#if !isRecording}
          <button
            type="button"
            disabled={busy}
            onclick={handleStartRecording}
            class="inline-flex items-center gap-2 rounded-xl bg-rose-600 px-5 py-2.5 text-sm font-semibold text-white shadow transition hover:bg-rose-500 disabled:opacity-50"
          >
            <Radio class="h-4 w-4" />
            Grabar reunión
          </button>
        {:else}
          <button
            type="button"
            onclick={handlePauseResume}
            class="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-800 px-4 py-2.5 text-sm font-medium text-slate-100 hover:bg-slate-700"
          >
            {#if isPaused}
              <Play class="h-4 w-4 text-emerald-400" />
              Reanudar
            {:else}
              <Pause class="h-4 w-4 text-amber-400" />
              Pausar
            {/if}
          </button>
          <button
            type="button"
            disabled={busy}
            onclick={handleStopRecording}
            class="inline-flex items-center gap-2 rounded-xl bg-sky-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-sky-500 disabled:opacity-50"
          >
            <Square class="h-4 w-4 fill-current" />
            {autoTranscribe ? 'Detener y transcribir' : 'Detener'}
          </button>
        {/if}
      </div>
    </div>

    {#if lastRecorded && !autoTranscribe}
      <div class="mt-3 flex items-center justify-between rounded-xl border border-slate-800 bg-slate-950/60 px-4 py-2.5 text-xs text-slate-300">
        <span>Último audio guardado: <strong>{lastRecorded.audio_path}</strong></span>
        <button
          type="button"
          onclick={async () => {
            if (!lastRecorded) return;
            try {
              await enqueueRecording(lastRecorded);
            } catch (err) {
              onNotify(`Error enviando grabación a WhisperX: ${err}`, true);
            }
          }}
          class="rounded-lg bg-sky-600 px-3 py-1 font-medium text-white hover:bg-sky-500"
        >
          Transcribir ahora
        </button>
      </div>
    {/if}
  </section>
</div>
