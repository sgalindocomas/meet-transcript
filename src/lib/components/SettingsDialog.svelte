<script lang="ts">
  import { open } from '@tauri-apps/plugin-dialog';
  import {
    Activity,
    AlertTriangle,
    CheckCircle2,
    Cpu,
    Download,
    Folder,
    Loader2,
    RotateCcw,
    Save,
    ShieldCheck,
    X,
  } from '@lucide/svelte';
  import { backendApi, initBackend, tauriSetup } from '../api';
  import type {
    AppSettings,
    GpuStats,
    ProvidersResponse,
    SetupStatus,
    SttProviderId,
  } from '../types';

  interface Props {
    settings: AppSettings;
    openModal: boolean;
    setupStatus?: SetupStatus | null;
    onClose: () => void;
    onSaved: (updated: AppSettings) => void;
    onSetupStatusUpdated?: (status: SetupStatus) => void;
    onBackendRestarted?: () => Promise<void>;
    onOpenOnboarding?: () => void;
    onOpenDiagnostics?: () => void;
    onNotify: (msg: string, isError?: boolean) => void;
  }

  let {
    settings,
    openModal,
    setupStatus = null,
    onClose,
    onSaved,
    onSetupStatusUpdated,
    onBackendRestarted,
    onOpenOnboarding,
    onOpenDiagnostics,
    onNotify,
  }: Props = $props();

  let dialogEl: HTMLDialogElement | null = $state(null);
  let firstInputEl: HTMLInputElement | null = $state(null);
  let draft = $state<AppSettings>({
    conda_python: '',
    input_dir: '',
    processed_dir: '',
    output_dir: '',
    recordings_dir: '',
    model: 'auto',
    language: 'es',
    batch_size: 0,
    compute_type: 'auto',
    hf_token: '',
    local_speaker_name: '',
    watch_folder: false,
    auto_export_txt: true,
    txt_include_timestamps: false,
    min_speakers: null,
    max_speakers: null,
    stt_provider: 'whisperx',
    diarization_provider: 'sherpa_onnx',
    sherpa_clustering_threshold: 0.5,
  });
  let saving = $state(false);
  let detecting = $state(false);
  let hardwareInfo = $state<GpuStats | null>(null);
  let clearStoredToken = $state(false);

  let providersInfo = $state<ProvidersResponse | null>(null);
  let loadingProviders = $state(false);
  let installingSherpa = $state(false);
  let preparingModels = $state(false);
  let minSpeakersInput = $state('');
  let maxSpeakersInput = $state('');
  let speakerValidationError = $state<string | null>(null);

  const sttSelectOptions = $derived.by(() => {
    const fromApi = (providersInfo?.stt_providers ?? []).filter((p) => p.id === 'whisperx');
    if (fromApi.length > 0) return fromApi;
    return [{ id: 'whisperx' as SttProviderId, name: 'WhisperX (Local)' }];
  });

  const sherpaProvider = $derived(
    providersInfo?.diarization_providers.find((p) => p.id === 'sherpa_onnx'),
  );
  const sherpaPackageInstalled = $derived(
    sherpaProvider?.package_installed ?? setupStatus?.sherpa_ready ?? false,
  );
  const sherpaModelsDownloaded = $derived(
    sherpaProvider?.models_downloaded ?? setupStatus?.sherpa_models_ready ?? false,
  );

  async function loadProviders() {
    loadingProviders = true;
    try {
      providersInfo = await backendApi.getProviders();
    } catch {
      // Non-blocking fallback when backend endpoint is unavailable
    } finally {
      loadingProviders = false;
    }
  }

  $effect(() => {
    if (openModal && dialogEl && !dialogEl.open) {
      draft = {
        ...settings,
        hf_token: '',
        stt_provider: settings.stt_provider ?? 'whisperx',
        diarization_provider:
          settings.diarization_provider ??
          (settings.hf_token_configured || settings.hf_token_detected ? 'pyannote' : 'sherpa_onnx'),
        sherpa_clustering_threshold: settings.sherpa_clustering_threshold ?? 0.5,
      };
      minSpeakersInput = settings.min_speakers != null ? String(settings.min_speakers) : '';
      maxSpeakersInput = settings.max_speakers != null ? String(settings.max_speakers) : '';
      speakerValidationError = null;
      clearStoredToken = false;
      hardwareInfo = null;
      dialogEl.showModal();
      loadProviders();
      queueMicrotask(() => firstInputEl?.focus());
    } else if (!openModal && dialogEl && dialogEl.open) {
      dialogEl.close();
    }
  });

  function handleDialogClose() {
    if (dialogEl) dialogEl.returnValue = '';
    onClose();
  }

  function normalizeOptionalPositiveInt(raw: string): { valid: boolean; value: number | null } {
    const trimmed = String(raw ?? '').trim();
    if (!trimmed) return { valid: true, value: null };
    const parsed = Number(trimmed);
    if (!Number.isInteger(parsed) || parsed < 1) {
      return { valid: false, value: null };
    }
    return { valid: true, value: parsed };
  }

  async function handleInstallSherpa() {
    installingSherpa = true;
    try {
      const updatedStatus = await tauriSetup.installSherpaDependency();
      providersInfo = null;
      onSetupStatusUpdated?.(updatedStatus);
      if (onBackendRestarted) {
        await onBackendRestarted();
      } else {
        await initBackend();
      }
      await loadProviders();
      onNotify('Dependencia Sherpa-ONNX instalada correctamente');
    } catch (err) {
      onNotify(`Error instalando Sherpa-ONNX: ${err}`, true);
    } finally {
      installingSherpa = false;
    }
  }

  async function handlePrepareSherpaModels() {
    preparingModels = true;
    try {
      const res = await backendApi.prepareSherpaModels();
      await loadProviders();
      try {
        const st = await tauriSetup.getStatus();
        onSetupStatusUpdated?.(st);
      } catch {
        // ignore setup status refresh error
      }
      if (res.sherpa_models_ready) {
        onNotify('Modelos locales de Sherpa-ONNX listos (~34 MB)');
      } else {
        onNotify('No se pudieron verificar todos los modelos de Sherpa-ONNX', true);
      }
    } catch (err) {
      onNotify(`Error preparando modelos Sherpa-ONNX: ${err}`, true);
    } finally {
      preparingModels = false;
    }
  }

  async function pickFolder(field: 'input_dir' | 'processed_dir' | 'output_dir' | 'recordings_dir') {
    const picked = await open({ directory: true, defaultPath: draft[field] });
    if (typeof picked === 'string') {
      draft[field] = picked;
    }
  }

  async function pickPython() {
    const picked = await open({
      multiple: false,
      directory: false,
      title: 'Seleccionar intérprete Python (python / python.exe)',
    });
    if (typeof picked === 'string') {
      draft.conda_python = picked;
    }
  }

  async function detectHardware() {
    detecting = true;
    try {
      const hw = await backendApi.hardware();
      hardwareInfo = hw;
      if (hw.recommended) {
        draft.model = hw.recommended.model;
        draft.compute_type = hw.recommended.compute_type;
        draft.batch_size = hw.recommended.batch_size;
        onNotify(`Perfil recomendado aplicado: ${hw.recommended.model} (${hw.recommended.compute_type})`);
      }
    } catch (err) {
      onNotify(`Error detectando hardware: ${err}`, true);
    } finally {
      detecting = false;
    }
  }

  async function handleSave(e: SubmitEvent) {
    e.preventDefault();
    speakerValidationError = null;

    const minParsed = normalizeOptionalPositiveInt(minSpeakersInput);
    const maxParsed = normalizeOptionalPositiveInt(maxSpeakersInput);
    if (!minParsed.valid || !maxParsed.valid) {
      speakerValidationError =
        'El mínimo y máximo de hablantes deben ser enteros positivos (≥ 1) o quedar vacíos.';
      return;
    }
    if (minParsed.value !== null && maxParsed.value !== null && minParsed.value > maxParsed.value) {
      speakerValidationError = 'El mínimo de hablantes no puede ser mayor que el máximo.';
      return;
    }

    const rawThreshold = Number(draft.sherpa_clustering_threshold);
    const normalizedThreshold = Number.isFinite(rawThreshold)
      ? Math.min(1.5, Math.max(0.1, Number(rawThreshold.toFixed(2))))
      : 0.5;

    saving = true;
    try {
      const updated = await backendApi.saveSettings({
        ...draft,
        min_speakers: minParsed.value,
        max_speakers: maxParsed.value,
        sherpa_clustering_threshold: normalizedThreshold,
        clear_hf_token: clearStoredToken && !draft.hf_token.trim(),
      });
      onSaved(updated);
      onNotify('Configuración guardada');
      onClose();
    } catch (err) {
      onNotify(`Error guardando ajustes: ${err}`, true);
    } finally {
      saving = false;
    }
  }
</script>

<dialog
  bind:this={dialogEl}
  onclose={handleDialogClose}
  oncancel={(e) => {
    if (saving) e.preventDefault();
  }}
  aria-labelledby="settings-dialog-title"
  class="m-auto w-full max-w-2xl rounded-2xl border border-slate-700/80 bg-slate-900 p-0 text-slate-100 shadow-2xl"
>
  <form onsubmit={handleSave} class="flex max-h-[85vh] flex-col bg-slate-900 text-slate-100">
    <div class="flex items-center justify-between border-b border-slate-800 px-6 py-4">
      <h1 id="settings-dialog-title" class="text-base font-semibold text-slate-100">
        Configuración de WhisperX Studio
      </h1>
      <button
        type="button"
        disabled={saving}
        onclick={onClose}
        aria-label="Cerrar configuración"
        class="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100 disabled:opacity-50"
      >
        <X class="h-4 w-4" />
      </button>
    </div>

    <div class="space-y-5 overflow-y-auto p-6 text-xs">
      <!-- Hardware auto-detect bar -->
      <div class="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
        <div class="min-w-0 flex-1">
          <div class="font-medium text-slate-200">Perfilado automático de hardware</div>
          {#if hardwareInfo?.recommended}
            <p class="mt-0.5 text-[11px] text-sky-300">{hardwareInfo.recommended.reason}</p>
          {:else}
            <p class="mt-0.5 text-[11px] text-slate-400">
              Detecta GPU NVIDIA CUDA, memoria RAM y núcleos CPU para recomendar modelo y batch size.
            </p>
          {/if}
          {#if hardwareInfo?.gpu_warning}
            <p class="mt-1 inline-flex items-center gap-1 text-[11px] text-amber-300">
              <AlertTriangle class="h-3.5 w-3.5 shrink-0 text-amber-400" />
              {hardwareInfo.gpu_warning}
            </p>
          {/if}
        </div>
        <button
          type="button"
          disabled={detecting}
          onclick={detectHardware}
          class="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-2 font-medium text-sky-300 hover:bg-sky-500/25 disabled:opacity-50"
        >
          <Cpu class="h-3.5 w-3.5" />
          {detecting ? 'Detectando...' : 'Autodetectar hardware'}
        </button>
      </div>

      <!-- AI Providers Section -->
      <section class="space-y-4 rounded-xl border border-slate-800 bg-slate-950/50 p-4">
        <div class="flex items-center justify-between gap-2">
          <div>
            <h2 class="text-xs font-semibold tracking-wide text-slate-100 uppercase">
              Proveedores de IA (Transcripción y Diarización)
            </h2>
            <p class="mt-0.5 text-[11px] text-slate-400">
              Elige el motor de voz a texto y cómo identificar automáticamente a los hablantes.
            </p>
          </div>
          {#if loadingProviders}
            <Loader2 class="h-3.5 w-3.5 animate-spin text-sky-400" />
          {/if}
        </div>

        <div class="grid gap-4 sm:grid-cols-2">
          <div>
            <label for="cfg-stt-provider" class="mb-1 block font-medium text-slate-300">
              Proveedor STT (Transcripción)
            </label>
            <select
              id="cfg-stt-provider"
              bind:value={draft.stt_provider}
              class="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
            >
              {#each sttSelectOptions as opt}
                <option value={opt.id}>{opt.name}</option>
              {/each}
            </select>
          </div>

          <div>
            <label for="cfg-diar-provider" class="mb-1 block font-medium text-slate-300">
              Motor de Diarización
            </label>
            <select
              id="cfg-diar-provider"
              bind:value={draft.diarization_provider}
              class="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
            >
              <option value="sherpa_onnx">Sherpa-ONNX (100 % Local · Sin token)</option>
              <option value="pyannote">PyAnnote (Hugging Face · Requiere token)</option>
              <option value="none">Sin diarización (Solo transcripción)</option>
            </select>
          </div>
        </div>

        {#if draft.diarization_provider !== 'none'}
          <div class="space-y-2 border-t border-slate-800/80 pt-3">
            <div class="grid gap-4 sm:grid-cols-2">
              <div>
                <label for="cfg-min-speakers" class="mb-1 block font-medium text-slate-300">
                  Mínimo de hablantes (opcional)
                </label>
                <input
                  id="cfg-min-speakers"
                  type="number"
                  min="1"
                  max="20"
                  step="1"
                  placeholder="Auto"
                  aria-describedby="cfg-speakers-help"
                  bind:value={minSpeakersInput}
                  oninput={() => (speakerValidationError = null)}
                  class="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
                />
              </div>
              <div>
                <label for="cfg-max-speakers" class="mb-1 block font-medium text-slate-300">
                  Máximo de hablantes (opcional)
                </label>
                <input
                  id="cfg-max-speakers"
                  type="number"
                  min="1"
                  max="20"
                  step="1"
                  placeholder="Auto"
                  aria-describedby="cfg-speakers-help"
                  bind:value={maxSpeakersInput}
                  oninput={() => (speakerValidationError = null)}
                  class="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
                />
              </div>
            </div>
            <p id="cfg-speakers-help" class="text-[11px] leading-relaxed text-slate-400">
              Déjalo vacío para detección automática. Si Mínimo y Máximo son iguales (ej. 2 y 2), se forzará ese número exacto de participantes.
            </p>
            {#if speakerValidationError}
              <p role="alert" class="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-[11px] text-rose-200">
                {speakerValidationError}
              </p>
            {/if}
          </div>
        {/if}

        {#if draft.diarization_provider === 'sherpa_onnx'}
          <div class="space-y-3 rounded-xl border border-emerald-500/25 bg-slate-900/80 p-3.5">
            <div class="flex flex-wrap items-center justify-between gap-2">
              <div class="flex items-center gap-2">
                <ShieldCheck class="h-4 w-4 text-emerald-400" />
                <span class="font-medium text-slate-100">Estado de Sherpa-ONNX (Local)</span>
              </div>
              <div class="flex flex-wrap items-center gap-2 text-[11px]">
                <span
                  class="inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-medium {sherpaPackageInstalled
                    ? 'bg-emerald-500/15 text-emerald-300'
                    : 'bg-amber-500/15 text-amber-300'}"
                >
                  {#if sherpaPackageInstalled}
                    <CheckCircle2 class="h-3 w-3" />
                    Paquete instalado
                  {:else}
                    Paquete pendiente
                  {/if}
                </span>
                <span
                  class="inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-medium {sherpaModelsDownloaded
                    ? 'bg-emerald-500/15 text-emerald-300'
                    : 'bg-slate-800 text-slate-300'}"
                >
                  {#if sherpaModelsDownloaded}
                    <CheckCircle2 class="h-3 w-3" />
                    Modelos (~34 MB) listos
                  {:else}
                    Modelos (~34 MB) sin descargar
                  {/if}
                </span>
              </div>
            </div>

            <div class="flex flex-wrap items-center gap-2">
              {#if !sherpaPackageInstalled}
                <button
                  type="button"
                  disabled={installingSherpa}
                  onclick={handleInstallSherpa}
                  class="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
                >
                  {#if installingSherpa}
                    <Loader2 class="h-3.5 w-3.5 animate-spin" />
                    Instalando Sherpa-ONNX...
                  {:else}
                    <Download class="h-3.5 w-3.5" />
                    Instalar dependencia Sherpa-ONNX
                  {/if}
                </button>
              {/if}
              <button
                type="button"
                disabled={preparingModels || !sherpaPackageInstalled}
                onclick={handlePrepareSherpaModels}
                class="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-[11px] font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
              >
                {#if preparingModels}
                  <Loader2 class="h-3.5 w-3.5 animate-spin" />
                  Preparando modelos...
                {:else}
                  <Download class="h-3.5 w-3.5 text-sky-400" />
                  {sherpaModelsDownloaded ? 'Verificar modelos (~34 MB)' : 'Descargar modelos (~34 MB)'}
                {/if}
              </button>
            </div>

            <div class="space-y-1.5 border-t border-slate-800 pt-3">
              <div class="flex items-center justify-between gap-2">
                <label for="cfg-sherpa-threshold" class="font-medium text-slate-300">
                  Umbral de agrupación automática (Sherpa-ONNX)
                </label>
                {#if Math.abs(draft.sherpa_clustering_threshold - 0.5) > 0.001}
                  <button
                    type="button"
                    onclick={() => (draft.sherpa_clustering_threshold = 0.5)}
                    class="inline-flex items-center gap-1 text-[11px] text-sky-400 hover:text-sky-300"
                  >
                    <RotateCcw class="h-3 w-3" />
                    Restablecer (0.50)
                  </button>
                {/if}
              </div>
              <div class="flex items-center gap-3">
                <input
                  id="cfg-sherpa-threshold"
                  type="range"
                  min="0.1"
                  max="1.5"
                  step="0.05"
                  aria-describedby="cfg-threshold-help"
                  bind:value={draft.sherpa_clustering_threshold}
                  class="flex-1"
                />
                <input
                  type="number"
                  min="0.1"
                  max="1.5"
                  step="0.05"
                  aria-label="Valor numérico del umbral de agrupación"
                  aria-describedby="cfg-threshold-help"
                  bind:value={draft.sherpa_clustering_threshold}
                  class="w-20 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-center font-mono text-slate-100"
                />
              </div>
              <p id="cfg-threshold-help" class="text-[11px] leading-relaxed text-slate-400">
                Por defecto <code>0.50</code> (rango <code>0.10</code>–<code>1.50</code>). Si Mínimo = Máximo se usa el número exacto de hablantes; en el resto de casos se detectan automáticamente con este umbral (valores más bajos separan más voces).
              </p>
            </div>
          </div>
        {:else if draft.diarization_provider === 'pyannote'}
          <div class="space-y-2 rounded-xl border border-violet-500/25 bg-slate-900/80 p-3.5">
            <label for="cfg-hf" class="block font-medium text-slate-300">
              Hugging Face Token (PyAnnote)
            </label>
            <input
              id="cfg-hf"
              type="password"
              bind:value={draft.hf_token}
              placeholder={draft.hf_token_configured
                ? 'Guardado (dejar vacío para conservar)'
                : draft.hf_token_detected
                  ? 'Detectado en entorno/caché'
                  : 'hf_...'}
              class="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
            />
            {#if draft.hf_token_configured}
              <label class="flex cursor-pointer items-center gap-1.5 text-[11px] text-slate-400">
                <input type="checkbox" bind:checked={clearStoredToken} class="rounded" />
                Eliminar token guardado al guardar
              </label>
            {/if}
            <p class="text-[11px] leading-relaxed text-slate-400">
              Requiere aceptar condiciones en <code>pyannote/speaker-diarization-community-1</code>, <code>3.1</code> y <code>segmentation-3.0</code> (con permiso <em>Read / gated repos</em>).
            </p>
          </div>
        {:else}
          <div class="rounded-xl border border-slate-800 bg-slate-900/70 p-3 text-[11px] text-slate-400">
            No se ejecutará separación automática de hablantes. En grabaciones de 2 pistas, tu micrófono seguirá etiquetándose con tu nombre local.
          </div>
        {/if}
      </section>

      <!-- Local speaker & WhisperX -->
      <div class="grid gap-4 sm:grid-cols-2">
        <div>
          <label for="cfg-local-spk" class="mb-1 block font-medium text-slate-300">
            Tu nombre (pista de micrófono)
          </label>
          <input
            id="cfg-local-spk"
            bind:this={firstInputEl}
            type="text"
            bind:value={draft.local_speaker_name}
            class="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
          />
        </div>
        <div>
          <label for="cfg-model" class="mb-1 block font-medium text-slate-300">Modelo WhisperX</label>
          <select
            id="cfg-model"
            bind:value={draft.model}
            class="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
          >
            <option value="auto">Auto (según hardware detectado)</option>
            <option value="large-v3-turbo">large-v3-turbo (recomendado GPU ≥ 6 GB)</option>
            <option value="large-v3">large-v3 (GPU ≥ 10 GB)</option>
            <option value="medium">medium</option>
            <option value="small">small (recomendado CPU / poca VRAM)</option>
          </select>
        </div>
        <div>
          <label for="cfg-lang" class="mb-1 block font-medium text-slate-300">Idioma</label>
          <input
            id="cfg-lang"
            type="text"
            bind:value={draft.language}
            class="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
          />
        </div>
        <div class="grid grid-cols-2 gap-2">
          <div>
            <label for="cfg-batch" class="mb-1 block font-medium text-slate-300">Batch size (0=Auto)</label>
            <input
              id="cfg-batch"
              type="number"
              min="0"
              max="32"
              bind:value={draft.batch_size}
              class="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
            />
          </div>
          <div>
            <label for="cfg-compute" class="mb-1 block font-medium text-slate-300">Compute type</label>
            <select
              id="cfg-compute"
              bind:value={draft.compute_type}
              class="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
            >
              <option value="auto">Auto</option>
              <option value="float16">float16</option>
              <option value="int8_float16">int8_float16</option>
              <option value="int8">int8</option>
            </select>
          </div>
        </div>
      </div>

      <!-- Python interpreter -->
      <div>
        <label for="cfg-python" class="mb-1 block font-medium text-slate-300">
          Intérprete Python (Auto / Conda / venv)
        </label>
        <div class="flex gap-2">
          <input
            id="cfg-python"
            type="text"
            bind:value={draft.conda_python}
            class="min-w-0 flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-[11px] text-slate-100"
          />
          <button
            type="button"
            onclick={pickPython}
            aria-label="Seleccionar intérprete Python"
            class="inline-flex shrink-0 items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-3 text-slate-200 hover:bg-slate-700"
          >
            <Folder class="h-3.5 w-3.5" />
            Elegir
          </button>
        </div>
      </div>

      <!-- Directories -->
      <div class="space-y-3">
        {#each [
          ['recordings_dir', 'Carpeta de grabaciones'],
          ['output_dir', 'Carpeta de transcripciones (.txt / .md / .srt)'],
          ['input_dir', 'Carpeta vigilada de entrada'],
          ['processed_dir', 'Carpeta de audios procesados'],
        ] as [key, label]}
          <div>
            <label for={`cfg-${key}`} class="mb-1 block font-medium text-slate-300">{label}</label>
            <div class="flex gap-2">
              <input
                id={`cfg-${key}`}
                type="text"
                bind:value={draft[key as 'recordings_dir' | 'output_dir' | 'input_dir' | 'processed_dir']}
                class="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-[11px] text-slate-100"
              />
              <button
                type="button"
                onclick={() => pickFolder(key as 'recordings_dir' | 'output_dir' | 'input_dir' | 'processed_dir')}
                class="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-3 text-slate-200 hover:bg-slate-700"
              >
                <Folder class="h-3.5 w-3.5" />
                Elegir
              </button>
            </div>
          </div>
        {/each}
      </div>

      <!-- Checkboxes -->
      <div class="space-y-2 rounded-xl border border-slate-800 bg-slate-950/50 p-3.5">
        <label class="flex cursor-pointer items-center gap-2 text-slate-200">
          <input type="checkbox" bind:checked={draft.auto_export_txt} class="rounded" />
          Exportar automáticamente `.txt` al finalizar cada transcripción
        </label>
        <label class="flex cursor-pointer items-center gap-2 text-slate-200">
          <input type="checkbox" bind:checked={draft.txt_include_timestamps} class="rounded" />
          Incluir timestamps `[HH:MM:SS]` en las exportaciones `.txt`
        </label>
        <label class="flex cursor-pointer items-center gap-2 text-slate-200">
          <input type="checkbox" bind:checked={draft.watch_folder} class="rounded" />
          Vigilar carpeta de entrada automáticamente desde la app
        </label>
      </div>
    </div>

    <div class="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 px-6 py-4">
      <div class="flex flex-wrap items-center gap-2">
        {#if onOpenOnboarding}
          <button
            type="button"
            onclick={() => {
              onClose();
              onOpenOnboarding?.();
            }}
            class="rounded-xl border border-slate-700 bg-slate-800/70 px-3 py-2 text-xs text-slate-300 hover:bg-slate-700"
          >
            Abrir asistente inicial
          </button>
        {/if}
        {#if onOpenDiagnostics}
          <button
            type="button"
            onclick={() => {
              onClose();
              onOpenDiagnostics?.();
            }}
            class="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800/70 px-3 py-2 text-xs text-sky-300 hover:bg-slate-700"
          >
            <Activity class="h-3.5 w-3.5" />
            Diagnóstico del sistema
          </button>
        {/if}
      </div>
      <div class="flex items-center gap-2">
        <button
          type="button"
          disabled={saving}
          onclick={onClose}
          class="rounded-xl border border-slate-700 bg-slate-800 px-4 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
        >
          Cancelar
        </button>
        <button
          type="submit"
          disabled={saving}
          class="inline-flex items-center gap-1.5 rounded-xl bg-sky-600 px-4 py-2 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
        >
          <Save class="h-3.5 w-3.5" />
          {saving ? 'Guardando...' : 'Guardar ajustes'}
        </button>
      </div>
    </div>
  </form>
</dialog>
