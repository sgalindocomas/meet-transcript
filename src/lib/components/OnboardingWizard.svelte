<script lang="ts">
  import { listen } from '@tauri-apps/api/event';
  import {
    Activity,
    AlertCircle,
    AlertTriangle,
    ArrowLeft,
    ArrowRight,
    Ban,
    Check,
    CheckCircle2,
    Copy,
    Cpu,
    Download,
    FileText,
    Headphones,
    KeyRound,
    Loader2,
    Mic,
    ShieldCheck,
    Sparkles,
    Terminal,
    Users,
    Volume2,
    X,
  } from '@lucide/svelte';
  import { backendApi, initBackend, tauriSetup } from '../api';
  import type {
    DiarizationProviderId,
    OnboardingPrefs,
    SetupProgressEvent,
    SetupStatus,
    SttProviderId,
  } from '../types';

  interface Props {
    status: SetupStatus;
    open: boolean;
    backendReady?: boolean;
    onPythonReady: () => Promise<void>;
    onStatusUpdated?: (status: SetupStatus) => void;
    onBackendRestarted?: () => Promise<void>;
    onComplete: (prefs: OnboardingPrefs) => Promise<void>;
    onOpenDiagnostics?: () => void;
    onClose: () => void;
    onNotify: (msg: string, isError?: boolean) => void;
  }

  let {
    status,
    open,
    backendReady = false,
    onPythonReady,
    onStatusUpdated,
    onBackendRestarted,
    onComplete,
    onOpenDiagnostics,
    onClose,
    onNotify,
  }: Props = $props();

  let step = $state<1 | 2 | 3>(1);
  let sttProvider = $state<SttProviderId>('whisperx');
  let diarizationProvider = $state<DiarizationProviderId>('sherpa_onnx');
  let installing = $state(false);
  let installingSherpa = $state(false);
  let preparingModels = $state(false);
  let modelPrepError = $state<string | null>(null);
  let pythonInstalled = $state(false);
  let sherpaPackageReady = $state(false);
  let sherpaModelsReady = $state(false);
  let installError = $state<string | null>(null);
  let progressEvent = $state<SetupProgressEvent | null>(null);
  let installLogs = $state<string[]>([]);
  let showLogs = $state(false);

  let hfToken = $state('');
  let localSpeakerName = $state('');
  let dontShowAgain = $state(true);
  let copiedUrl = $state<string | null>(null);
  let finishing = $state(false);

  let wasOpen = false;
  let dialogContainerEl: HTMLDivElement | null = $state(null);
  const sttButtonEls: Partial<Record<SttProviderId, HTMLButtonElement | null>> = {};
  const diarButtonEls: Partial<Record<DiarizationProviderId, HTMLButtonElement | null>> = {};

  interface SttOption {
    id: SttProviderId;
    title: string;
    badge: string;
    description: string;
  }

  interface DiarizationOption {
    id: DiarizationProviderId;
    title: string;
    badge: string;
    description: string;
  }

  const sttOptions: SttOption[] = [
    {
      id: 'whisperx',
      title: 'WhisperX (Local)',
      badge: '100 % Local · Privado',
      description:
        'Motor de transcripción ejecutado íntegramente en tu equipo (NVIDIA CUDA o CPU). Ningún audio sale de tu ordenador.',
    },
  ];

  const diarizationOptions: DiarizationOption[] = [
    {
      id: 'sherpa_onnx',
      title: 'Sherpa-ONNX (100 % Local)',
      badge: 'Sin cuenta ni tokens · Recomendado',
      description:
        'Separa voces automáticamente en local (~34 MB de modelos ONNX) sin crear cuentas ni usar tokens de Hugging Face.',
    },
    {
      id: 'pyannote',
      title: 'PyAnnote / Hugging Face (Local)',
      badge: 'Requiere token gratuito',
      description:
        'Diarización clásica con PyAnnote ejecutada en local. Requiere un token gratuito de Hugging Face y aceptar sus repositorios.',
    },
    {
      id: 'none',
      title: 'Sin diarización',
      badge: 'Solo transcripción',
      description:
        'Genera la transcripción sin separar hablantes automáticamente. Ideal para dictados individuales o máxima rapidez.',
    },
  ];

  const visiblePreflightIssues = $derived(
    (status.preflight_issues ?? []).filter(
      (chk) => chk.id !== 'gpu' || (chk.status === 'warning' && Boolean(status.nvidia_gpu)),
    ),
  );

  const hasBlockingOsIssue = $derived(
    visiblePreflightIssues.some((chk) => chk.id === 'os_runtime' && chk.status === 'error'),
  );

  const needsCudaRepair = $derived(Boolean(status.nvidia_gpu) && status.cuda_ready === false);
  const busy = $derived(installing || installingSherpa || preparingModels || finishing);

  $effect(() => {
    pythonInstalled = Boolean(status.python_ready);
    sherpaPackageReady = Boolean(status.sherpa_ready ?? false);
    sherpaModelsReady = Boolean(status.sherpa_models_ready ?? false);

    if (open && !wasOpen) {
      wasOpen = true;
      sttProvider = status.stt_provider ?? 'whisperx';
      diarizationProvider =
        status.diarization_provider ?? (status.hf_token_present ? 'pyannote' : 'sherpa_onnx');
      localSpeakerName = status.local_speaker_name || 'Local';
      hfToken = '';
      installError = null;
      modelPrepError = null;
      dontShowAgain = true;
      const needsRepair = Boolean(status.nvidia_gpu) && status.cuda_ready === false;
      step = status.python_ready && needsRepair ? 2 : 1;
      queueMicrotask(() => dialogContainerEl?.focus());
    } else if (!open) {
      wasOpen = false;
    }
  });

  $effect(() => {
    if (!open) return;
    let unlisten: (() => void) | null = null;
    listen<SetupProgressEvent>('setup://progress', (ev) => {
      progressEvent = ev.payload;
      if (ev.payload.log) {
        installLogs = [...installLogs.slice(-150), ev.payload.log];
      }
    }).then((fn) => {
      unlisten = fn;
    });

    return () => {
      unlisten?.();
    };
  });

  function handleRadioKeydown<T extends string>(
    e: KeyboardEvent,
    options: readonly { id: T }[],
    current: T,
    onSelect: (id: T) => void,
    refs: Partial<Record<T, HTMLButtonElement | null>>,
  ) {
    const idx = options.findIndex((o) => o.id === current);
    if (idx === -1) return;
    let nextIdx: number | null = null;
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
      nextIdx = (idx + 1) % options.length;
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
      nextIdx = (idx - 1 + options.length) % options.length;
    } else if (e.key === 'Home') {
      nextIdx = 0;
    } else if (e.key === 'End') {
      nextIdx = options.length - 1;
    }
    if (nextIdx !== null) {
      e.preventDefault();
      const nextId = options[nextIdx].id;
      onSelect(nextId);
      queueMicrotask(() => refs[nextId]?.focus());
    }
  }

  async function runPrepareSherpaModels(autoFlow = false): Promise<boolean> {
    preparingModels = true;
    modelPrepError = null;
    try {
      const res = await backendApi.prepareSherpaModels();
      sherpaPackageReady = res.sherpa_ready;
      sherpaModelsReady = res.sherpa_models_ready;
      if (!autoFlow) {
        onNotify('Modelos locales de Sherpa-ONNX descargados y listos (~34 MB)');
      }
      return res.sherpa_models_ready;
    } catch (err) {
      modelPrepError = String(err);
      if (!autoFlow) {
        onNotify(`No se pudieron descargar los modelos ahora: ${err}`, true);
      }
      return false;
    } finally {
      preparingModels = false;
    }
  }

  async function startInstall() {
    installing = true;
    installError = null;
    modelPrepError = null;
    installLogs = [];
    progressEvent = {
      stage: 'uv',
      progress: 3,
      title: 'Iniciando instalación',
      explanation: 'Preparando entorno aislado para WhisperX...',
      log: null,
    };

    try {
      await tauriSetup.installPythonBackend();
      await onPythonReady();
      pythonInstalled = true;
      onNotify('Entorno de transcripción instalado y verificado correctamente');
      if (diarizationProvider === 'sherpa_onnx' && !sherpaModelsReady) {
        const modelsOk = await runPrepareSherpaModels(true);
        if (modelsOk) {
          step = 3;
        }
      } else {
        step = 3;
      }
    } catch (err) {
      installError = String(err);
      showLogs = true;
      onNotify(`Error instalando o iniciando el entorno Python: ${err}`, true);
    } finally {
      installing = false;
    }
  }

  async function installSherpaOnly() {
    installingSherpa = true;
    installError = null;
    modelPrepError = null;
    try {
      const nextStatus = await tauriSetup.installSherpaDependency();
      sherpaPackageReady = Boolean(nextStatus.sherpa_ready ?? true);
      sherpaModelsReady = Boolean(nextStatus.sherpa_models_ready ?? sherpaModelsReady);
      onStatusUpdated?.(nextStatus);
      if (onBackendRestarted) {
        await onBackendRestarted();
      } else {
        await initBackend();
      }
      onNotify('Dependencia Sherpa-ONNX instalada correctamente');
      if (!sherpaModelsReady) {
        await runPrepareSherpaModels(true);
      }
    } catch (err) {
      installError = String(err);
      onNotify(`Error instalando Sherpa-ONNX: ${err}`, true);
    } finally {
      installingSherpa = false;
    }
  }

  async function copyInstallError() {
    if (!installError) return;
    const text = [
      `Sistema: ${status.os} | GPU: ${status.nvidia_gpu ?? 'CPU'} (${status.nvidia_driver ?? 'N/D'})`,
      `Error:\n${installError}`,
      installLogs.length ? `\nLogs de instalación:\n${installLogs.join('\n')}` : '',
    ].join('\n');
    try {
      await navigator.clipboard.writeText(text);
      onNotify('Detalle del error copiado al portapapeles');
    } catch {
      onNotify('No se pudo copiar automáticamente al portapapeles', true);
    }
  }

  async function copyLink(url: string) {
    try {
      await navigator.clipboard.writeText(url);
      copiedUrl = url;
      setTimeout(() => {
        if (copiedUrl === url) copiedUrl = null;
      }, 2000);
    } catch {
      onNotify(`Copia este enlace manualmente: ${url}`);
    }
  }

  async function finishWizard() {
    finishing = true;
    try {
      await onComplete({
        hfToken: diarizationProvider === 'pyannote' ? hfToken.trim() : '',
        localSpeakerName: localSpeakerName.trim() || 'Local',
        dontShowAgain,
        sttProvider,
        diarizationProvider,
      });
    } catch (err) {
      onNotify(`Error guardando configuración inicial: ${err}`, true);
    } finally {
      finishing = false;
    }
  }

  const stepMeta = [
    { id: 1 as const, label: '1. Proveedores IA' },
    { id: 2 as const, label: '2. Instalación' },
    { id: 3 as const, label: '3. Configuración y guía' },
  ];
</script>

<svelte:window
  onkeydown={(e) => {
    if (open && e.key === 'Escape' && pythonInstalled && !busy) {
      e.preventDefault();
      onClose();
    }
  }}
/>

{#if open}
  <div
    class="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/85 p-4 backdrop-blur-sm"
    role="dialog"
    aria-modal="true"
    aria-labelledby="onboarding-title"
  >
    <div
      bind:this={dialogContainerEl}
      tabindex="-1"
      class="flex max-h-[90vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-slate-700/80 bg-slate-900 text-slate-100 shadow-2xl focus:outline-none"
    >
      <!-- Header -->
      <div class="flex items-center justify-between border-b border-slate-800 px-6 py-4">
        <div class="flex items-center gap-3">
          <div class="flex h-9 w-9 items-center justify-center rounded-xl bg-sky-500/20 text-sky-400">
            <Sparkles class="h-4 w-4" />
          </div>
          <div>
            <h1 id="onboarding-title" class="text-base font-semibold text-slate-100">
              Configuración inicial de Meet Transcript
            </h1>
            <p class="text-xs text-slate-400">
              Asistente guiado paso a paso para dejar todo listo
            </p>
          </div>
        </div>
        <div class="flex items-center gap-2">
          {#if onOpenDiagnostics}
            <button
              type="button"
              onclick={onOpenDiagnostics}
              class="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs text-slate-200 hover:bg-slate-700"
            >
              <Activity class="h-3.5 w-3.5 text-sky-400" />
              Diagnóstico
            </button>
          {/if}
          {#if pythonInstalled}
            <button
              type="button"
              disabled={busy}
              onclick={onClose}
              aria-label="Cerrar asistente"
              class="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100 disabled:opacity-40"
            >
              <X class="h-4 w-4" />
            </button>
          {/if}
        </div>
      </div>

      <!-- Stepper Tabs -->
      <div class="grid grid-cols-3 border-b border-slate-800 bg-slate-950/50 text-xs">
        {#each stepMeta as item}
          {@const disabled = busy || (item.id > 2 && !pythonInstalled)}
          <button
            type="button"
            {disabled}
            onclick={() => (step = item.id)}
            class="flex items-center justify-center gap-2 border-b-2 px-4 py-3 font-medium transition disabled:cursor-not-allowed disabled:opacity-40 {step === item.id
              ? 'border-sky-500 bg-sky-500/10 text-sky-300'
              : 'border-transparent text-slate-400 hover:text-slate-200'}"
          >
            {#if (item.id === 1 && step > 1) || (item.id === 2 && pythonInstalled && !needsCudaRepair)}
              <CheckCircle2 class="h-3.5 w-3.5 text-emerald-400" />
            {/if}
            <span>{item.label}</span>
          </button>
        {/each}
      </div>

      <!-- Body -->
      <div class="min-h-0 flex-1 overflow-y-auto p-6 text-xs">
        {#if step === 1}
          <div class="space-y-5">
            <div>
              <h2 class="text-sm font-semibold text-slate-100">
                Elige los motores de transcripción y diarización
              </h2>
              <p class="mt-1 leading-relaxed text-slate-300">
                Meet Transcript procesa tus reuniones en tu equipo para proteger tu privacidad. Selecciona cómo quieres transcribir e identificar a los hablantes; podrás cambiarlo cuando quieras en <strong>Ajustes</strong>.
              </p>
            </div>

            <!-- STT Provider Radiogroup (Decision 2: WhisperX Local only) -->
            <div class="space-y-2">
              <div class="flex items-center justify-between gap-2">
                <span id="onb-stt-label" class="font-semibold text-slate-200">
                  1. Servicio de transcripción (Voz a texto)
                </span>
              </div>
              <div
                role="radiogroup"
                aria-labelledby="onb-stt-label"
                class="grid gap-3"
              >
                {#each sttOptions as opt}
                  {@const selected = sttProvider === opt.id}
                  <button
                    bind:this={sttButtonEls[opt.id]}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    tabindex={selected ? 0 : -1}
                    onclick={() => (sttProvider = opt.id)}
                    onkeydown={(e) =>
                      handleRadioKeydown(
                        e,
                        sttOptions,
                        sttProvider,
                        (id) => (sttProvider = id),
                        sttButtonEls,
                      )}
                    class="flex flex-col items-start rounded-xl border p-3.5 text-left transition focus:ring-2 focus:ring-sky-500 focus:outline-none {selected
                      ? 'border-sky-500 bg-sky-500/10 text-slate-100'
                      : 'border-slate-800 bg-slate-950/50 text-slate-300 hover:border-slate-700'}"
                  >
                    <div class="mb-1 flex w-full items-center justify-between gap-2">
                      <span class="inline-flex items-center gap-2 font-semibold text-slate-100">
                        <Mic class="h-4 w-4 text-sky-400" />
                        {opt.title}
                      </span>
                      <span class="rounded bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                        {opt.badge}
                      </span>
                    </div>
                    <p class="text-[11px] leading-relaxed text-slate-300">{opt.description}</p>
                  </button>
                {/each}
              </div>
            </div>

            <!-- Diarization Provider Radiogroup -->
            <div class="space-y-2">
              <div class="flex items-center justify-between gap-2">
                <span id="onb-diar-label" class="font-semibold text-slate-200">
                  2. Separación de hablantes (Diarización)
                </span>
              </div>
              <div
                role="radiogroup"
                aria-labelledby="onb-diar-label"
                class="grid gap-3 md:grid-cols-3"
              >
                {#each diarizationOptions as opt}
                  {@const selected = diarizationProvider === opt.id}
                  <button
                    bind:this={diarButtonEls[opt.id]}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    tabindex={selected ? 0 : -1}
                    onclick={() => (diarizationProvider = opt.id)}
                    onkeydown={(e) =>
                      handleRadioKeydown(
                        e,
                        diarizationOptions,
                        diarizationProvider,
                        (id) => (diarizationProvider = id),
                        diarButtonEls,
                      )}
                    class="flex flex-col items-start rounded-xl border p-3.5 text-left transition focus:ring-2 focus:ring-sky-500 focus:outline-none {selected
                      ? 'border-sky-500 bg-sky-500/10 text-slate-100'
                      : 'border-slate-800 bg-slate-950/50 text-slate-300 hover:border-slate-700'}"
                  >
                    <div class="mb-1.5 flex w-full items-start justify-between gap-2">
                      <span class="inline-flex items-center gap-1.5 font-semibold text-slate-100">
                        {#if opt.id === 'sherpa_onnx'}
                          <ShieldCheck class="h-4 w-4 shrink-0 text-emerald-400" />
                        {:else if opt.id === 'pyannote'}
                          <Users class="h-4 w-4 shrink-0 text-violet-400" />
                        {:else}
                          <Ban class="h-4 w-4 shrink-0 text-slate-400" />
                        {/if}
                        <span>{opt.title}</span>
                      </span>
                    </div>
                    <span
                      class="mb-2 rounded px-1.5 py-0.5 text-[10px] font-medium {opt.id === 'sherpa_onnx'
                        ? 'bg-emerald-500/15 text-emerald-300'
                        : opt.id === 'pyannote'
                          ? 'bg-violet-500/15 text-violet-300'
                          : 'bg-slate-800 text-slate-300'}"
                    >
                      {opt.badge}
                    </span>
                    <p class="text-[11px] leading-relaxed text-slate-400">{opt.description}</p>
                  </button>
                {/each}
              </div>
            </div>

            <!-- Preflight warnings / errors -->
            {#if visiblePreflightIssues.length > 0}
              <div class="space-y-2">
                {#each visiblePreflightIssues as issue}
                  <div
                    class="flex items-start gap-2.5 rounded-xl border p-3.5 {issue.status === 'error'
                      ? 'border-rose-500/40 bg-rose-500/10 text-rose-200'
                      : 'border-amber-500/35 bg-amber-500/10 text-amber-200'}"
                  >
                    {#if issue.status === 'error'}
                      <AlertCircle class="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
                    {:else}
                      <AlertTriangle class="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                    {/if}
                    <div class="space-y-1">
                      <div class="font-semibold">{issue.title}</div>
                      <p class="text-[11px] leading-relaxed">{issue.summary}</p>
                      {#if issue.impact}
                        <p class="text-[11px] leading-relaxed text-slate-300">
                          <strong>Qué implica:</strong> {issue.impact}
                        </p>
                      {/if}
                      {#if issue.remediation}
                        <p class="rounded-lg bg-slate-950/60 p-2 text-[11px] leading-relaxed text-slate-200">
                          <strong>Solución:</strong> {issue.remediation}
                        </p>
                      {/if}
                    </div>
                  </div>
                {/each}
              </div>
            {/if}

            <!-- Hardware detection summary -->
            {#if status.nvidia_gpu}
              <div class="flex items-start gap-3 rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3.5 text-emerald-200">
                <Cpu class="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
                <div>
                  <div class="font-semibold">
                    GPU NVIDIA detectada: {status.nvidia_gpu}
                    {#if status.vram_mb}({Math.round(status.vram_mb / 1024)} GB VRAM){/if}
                    {#if status.nvidia_driver}· Driver {status.nvidia_driver}{/if}
                  </div>
                  <p class="mt-0.5 text-[11px] text-emerald-300/90">
                    El instalador configurará automáticamente PyTorch con aceleración <strong>CUDA</strong> compatible con tu controlador.
                  </p>
                </div>
              </div>
            {:else}
              <div class="flex items-start gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-3.5 text-amber-200">
                <AlertTriangle class="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                <div>
                  <div class="font-semibold">No se detectó GPU NVIDIA compatible con CUDA</div>
                  <p class="mt-0.5 text-[11px] text-amber-300/90">
                    Se instalará la versión ligera para <strong>CPU</strong>. Funcionará sin tarjeta gráfica, pero las transcripciones pueden ir <strong>más lentas</strong> (se recomendará automáticamente el modelo <code>small</code> o <code>medium</code>).
                  </p>
                </div>
              </div>
            {/if}
          </div>
        {:else if step === 2}
          <div class="space-y-4">
            <div>
              <h2 class="text-sm font-semibold text-slate-100">
                Instalación del entorno de IA
              </h2>
              <p class="mt-1 leading-relaxed text-slate-300">
                Meet Transcript utiliza un entorno Python privado y aislado con <strong>PyTorch</strong>, <strong>WhisperX</strong> y <strong>FFmpeg</strong> sin modificar otros programas de tu sistema.
              </p>
            </div>

            <!-- What the installer will do -->
            <div class="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
              <div class="mb-2 font-semibold text-slate-200">Qué prepara este paso automáticamente:</div>
              <ol class="list-inside list-decimal space-y-1.5 text-[11px] text-slate-300">
                <li>Prepara el gestor rápido <code>uv</code> y descarga Python 3.11 en una carpeta local privada de la app.</li>
                <li>Instala PyTorch ({status.nvidia_gpu ? 'con soporte CUDA compatible con tu driver' : 'modo CPU ligero'}).</li>
                <li>Instala WhisperX, Sherpa-ONNX, PyAnnote, FastAPI y FFmpeg embebido.</li>
                {#if diarizationProvider === 'sherpa_onnx'}
                  <li>Prepara los modelos locales de Sherpa-ONNX (~34 MB) para diarizar sin tokens.</li>
                {/if}
              </ol>
            </div>

            {#if pythonInstalled && !installing && !installError && !needsCudaRepair}
              <div class="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-4 text-emerald-200">
                <div class="flex items-center gap-2.5">
                  <CheckCircle2 class="h-5 w-5 shrink-0 text-emerald-400" />
                  <div>
                    <div class="font-semibold">
                      Motor WhisperX listo para usar{status.nvidia_gpu ? ' (aceleración CUDA activa)' : ''}
                    </div>
                    {#if status.python_path}
                      <div class="mt-0.5 font-mono text-[11px] break-all text-emerald-300/80">{status.python_path}</div>
                    {/if}
                  </div>
                </div>
                <button
                  type="button"
                  disabled={hasBlockingOsIssue || busy}
                  onclick={startInstall}
                  class="rounded-lg border border-emerald-400/35 bg-emerald-950/60 px-2.5 py-1.5 text-[11px] font-medium text-emerald-100 hover:bg-emerald-900/60 disabled:opacity-50"
                >
                  Reinstalar / Reparar entorno
                </button>
              </div>

              {#if diarizationProvider === 'sherpa_onnx'}
                <div class="space-y-3 rounded-xl border border-slate-800 bg-slate-950/60 p-4">
                  <div class="flex flex-wrap items-center justify-between gap-3">
                    <div class="flex items-center gap-2.5">
                      <ShieldCheck class="h-5 w-5 shrink-0 {sherpaPackageReady && sherpaModelsReady ? 'text-emerald-400' : 'text-sky-400'}" />
                      <div>
                        <div class="font-semibold text-slate-100">
                          Diarización local Sherpa-ONNX
                        </div>
                        <p class="mt-0.5 text-[11px] text-slate-400">
                          {#if sherpaPackageReady && sherpaModelsReady}
                            Dependencia y modelos locales (~34 MB) listos.
                          {:else if !sherpaPackageReady}
                            Falta instalar el paquete <code>sherpa-onnx</code> en tu entorno actual.
                          {:else}
                            Paquete instalado. Puedes descargar ahora los modelos ONNX (~34 MB).
                          {/if}
                        </p>
                      </div>
                    </div>

                    <div class="flex flex-wrap items-center gap-2">
                      {#if !sherpaPackageReady}
                        <button
                          type="button"
                          disabled={busy}
                          onclick={installSherpaOnly}
                          class="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
                        >
                          {#if installingSherpa}
                            <Loader2 class="h-3.5 w-3.5 animate-spin" />
                            Instalando Sherpa-ONNX...
                          {:else}
                            <Download class="h-3.5 w-3.5" />
                            Instalar Sherpa-ONNX
                          {/if}
                        </button>
                      {:else if !sherpaModelsReady}
                        <button
                          type="button"
                          disabled={!backendReady || busy}
                          onclick={() => runPrepareSherpaModels(false)}
                          class="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
                        >
                          {#if preparingModels}
                            <Loader2 class="h-3.5 w-3.5 animate-spin" />
                            Descargando modelos (~34 MB)...
                          {:else}
                            <Download class="h-3.5 w-3.5" />
                            Descargar modelos (~34 MB)
                          {/if}
                        </button>
                      {:else}
                        <span class="inline-flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 text-[11px] font-medium text-emerald-300">
                          <CheckCircle2 class="h-3.5 w-3.5" />
                          Modelos listos
                        </span>
                      {/if}
                    </div>
                  </div>

                  {#if !sherpaModelsReady && sherpaPackageReady}
                    <p class="text-[11px] text-slate-400">
                      {#if !backendReady}
                        El servidor local está arrancando. También se descargarán automáticamente en tu primera transcripción.
                      {:else}
                        Opcional: si no los descargas ahora, se descargarán automáticamente en tu primera transcripción.
                      {/if}
                    </p>
                  {/if}
                </div>
              {/if}
            {:else}
              {#if pythonInstalled && needsCudaRepair && !installing}
                <div class="flex items-start gap-2.5 rounded-xl border border-amber-500/40 bg-amber-500/10 p-3.5 text-amber-200">
                  <AlertTriangle class="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                  <div>
                    <div class="font-semibold">
                      PyTorch actual sin aceleración CUDA compatible para {status.nvidia_gpu}
                    </div>
                    <p class="mt-0.5 text-[11px] leading-relaxed text-amber-200/90">
                      Se detectó un entorno Python en modo CPU o con una versión de CUDA anterior a la arquitectura de tu gráfica. Pulsa <strong>Reparar e instalar soporte CUDA</strong> para actualizar automáticamente los paquetes de PyTorch adecuados.
                    </p>
                  </div>
                </div>
              {/if}

              {#if progressEvent}
                <div class="space-y-2 rounded-xl border border-sky-500/30 bg-slate-950/80 p-4">
                  <div class="flex items-center justify-between">
                    <span class="font-semibold text-sky-300">{progressEvent.title}</span>
                    <span class="font-mono text-slate-300">{progressEvent.progress.toFixed(0)}%</span>
                  </div>
                  <p class="text-[11px] break-words whitespace-pre-wrap text-slate-300">{progressEvent.explanation}</p>
                  <div class="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      class="h-full bg-sky-500 transition-all duration-300"
                      style="width: {Math.min(100, Math.max(4, progressEvent.progress))}%"
                    ></div>
                  </div>
                </div>
              {/if}

              {#if installError}
                <div class="space-y-2.5 rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-[11px] text-rose-200">
                  <div class="font-semibold text-rose-100">No se pudo completar la instalación:</div>
                  <div class="max-h-44 overflow-y-auto rounded-lg bg-slate-950/70 p-2.5 font-mono leading-relaxed break-words whitespace-pre-wrap">
                    {installError}
                  </div>
                  <div class="flex flex-wrap gap-2 pt-1">
                    <button
                      type="button"
                      onclick={copyInstallError}
                      class="inline-flex items-center gap-1.5 rounded-lg border border-rose-400/40 bg-rose-950/60 px-2.5 py-1.5 font-medium text-rose-100 hover:bg-rose-900/60"
                    >
                      <Copy class="h-3.5 w-3.5" />
                      Copiar informe del error
                    </button>
                    {#if onOpenDiagnostics}
                      <button
                        type="button"
                        onclick={onOpenDiagnostics}
                        class="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 font-medium text-slate-200 hover:bg-slate-700"
                      >
                        <Activity class="h-3.5 w-3.5 text-sky-400" />
                        Ver diagnóstico del sistema
                      </button>
                    {/if}
                  </div>
                </div>
              {/if}

              {#if installLogs.length > 0}
                <div class="rounded-xl border border-slate-800 bg-slate-950/70">
                  <button
                    type="button"
                    onclick={() => (showLogs = !showLogs)}
                    class="flex w-full items-center justify-between px-3 py-2 text-[11px] font-medium text-slate-300 hover:text-slate-100"
                  >
                    <span class="inline-flex items-center gap-1.5">
                      <Terminal class="h-3.5 w-3.5 text-sky-400" />
                      <span>Detalles técnicos de instalación ({installLogs.length})</span>
                    </span>
                    <span class="text-sky-400">{showLogs ? 'Ocultar' : 'Mostrar'}</span>
                  </button>
                  {#if showLogs}
                    <div class="max-h-40 overflow-y-auto border-t border-slate-800 p-3 font-mono text-[10px] leading-relaxed text-slate-300">
                      {#each installLogs as line}
                        <div class="py-0.5 break-words whitespace-pre-wrap">{line}</div>
                      {/each}
                    </div>
                  {/if}
                </div>
              {/if}
            {/if}

            {#if modelPrepError}
              <div class="space-y-2 rounded-xl border border-amber-500/40 bg-amber-500/10 p-3.5 text-[11px] text-amber-200">
                <div class="flex items-start gap-2">
                  <AlertTriangle class="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                  <div>
                    <div class="font-semibold text-amber-100">
                      No se pudieron predescargar los modelos de Sherpa-ONNX ahora
                    </div>
                    <p class="mt-0.5 break-words whitespace-pre-wrap">{modelPrepError}</p>
                    <p class="mt-1 text-amber-200/90">
                      Puedes continuar igualmente; los modelos se descargarán automáticamente en tu primera transcripción o desde <strong>Ajustes</strong>.
                    </p>
                  </div>
                </div>
                {#if backendReady && sherpaPackageReady}
                  <button
                    type="button"
                    disabled={busy}
                    onclick={() => runPrepareSherpaModels(false)}
                    class="inline-flex items-center gap-1.5 rounded-lg border border-amber-400/40 bg-amber-950/60 px-2.5 py-1 font-medium text-amber-100 hover:bg-amber-900/60 disabled:opacity-50"
                  >
                    <Download class="h-3.5 w-3.5" />
                    Reintentar descarga
                  </button>
                {/if}
              </div>
            {/if}
          </div>
        {:else}
          <div class="space-y-4">
            <!-- Local Speaker Name -->
            <div class="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
              <label for="onb-speaker" class="mb-1.5 block font-semibold text-slate-200">
                Tu nombre (para identificar tu micrófono en grabaciones de 2 pistas)
              </label>
              <input
                id="onb-speaker"
                type="text"
                bind:value={localSpeakerName}
                placeholder="Ej: Ana"
                class="w-full max-w-sm rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
              />
            </div>

            <!-- Conditional Provider Configuration -->
            {#if diarizationProvider === 'pyannote'}
              <div class="space-y-4 rounded-xl border border-violet-500/30 bg-violet-500/5 p-4">
                <div class="flex items-start gap-3">
                  <div class="rounded-xl bg-violet-500/15 p-2 text-violet-400">
                    <KeyRound class="h-5 w-5" />
                  </div>
                  <div>
                    <h2 class="text-sm font-semibold text-slate-100">
                      API Key de Hugging Face para PyAnnote
                    </h2>
                    <p class="mt-1 leading-relaxed text-slate-300">
                      Para distinguir automáticamente quién habla en cada intervención (<code>SPEAKER_00</code>, <code>SPEAKER_01</code>...) con <strong>PyAnnote</strong>, necesitas un token gratuito de Hugging Face. Si no lo configuras ahora o falla, la transcripción se guardará igualmente sin diarización.
                    </p>
                  </div>
                </div>

                {#if status.hf_token_present}
                  <div class="flex items-center gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3 text-emerald-200">
                    <CheckCircle2 class="h-4 w-4 shrink-0 text-emerald-400" />
                    <span>Ya hemos detectado un token de Hugging Face configurado en tu equipo. Puedes dejar el campo vacío para mantenerlo o pegar uno nuevo.</span>
                  </div>
                {/if}

                <div class="space-y-3 rounded-xl border border-slate-800 bg-slate-950/60 p-4">
                  <div class="font-semibold text-slate-200">Cómo obtener tu token gratis en 3 pasos:</div>
                  <ol class="space-y-2.5 text-[11px] text-slate-300">
                    <li>
                      <strong>1.</strong> Inicia sesión (o regístrate gratis) en <code class="text-sky-300">https://huggingface.co</code>.
                    </li>
                    <li class="space-y-1.5">
                      <div><strong>2.</strong> Abre estos modelos y pulsa <strong>"Agree and access repository"</strong> para aceptar sus condiciones gratuitas:</div>
                      <div class="flex flex-wrap gap-2 pl-3">
                        {#each [
                          'https://huggingface.co/pyannote/speaker-diarization-community-1',
                          'https://huggingface.co/pyannote/speaker-diarization-3.1',
                          'https://huggingface.co/pyannote/segmentation-3.0',
                        ] as modelUrl}
                          <button
                            type="button"
                            onclick={() => copyLink(modelUrl)}
                            class="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 font-mono text-[10px] text-sky-300 hover:border-sky-500"
                          >
                            {#if copiedUrl === modelUrl}
                              <Check class="h-3 w-3 text-emerald-400" />
                              <span>Copiado</span>
                            {:else}
                              <Copy class="h-3 w-3" />
                              <span>{modelUrl.replace('https://huggingface.co/', '')}</span>
                            {/if}
                          </button>
                        {/each}
                      </div>
                    </li>
                    <li class="space-y-1">
                      <div class="flex flex-wrap items-center gap-2">
                        <span><strong>3.</strong> Crea un token tipo <strong>Read</strong> en:</span>
                        <button
                          type="button"
                          onclick={() => copyLink('https://huggingface.co/settings/tokens')}
                          class="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 font-mono text-[10px] text-sky-300 hover:border-sky-500"
                        >
                          {#if copiedUrl === 'https://huggingface.co/settings/tokens'}
                            <Check class="h-3 w-3 text-emerald-400" />
                            <span>URL copiada</span>
                          {:else}
                            <Copy class="h-3 w-3" />
                            <span>huggingface.co/settings/tokens</span>
                          {/if}
                        </button>
                      </div>
                      <p class="pl-3 text-[10px] text-slate-400">
                        Si eliges tipo <em>Fine-grained</em> en vez de <em>Read</em>, activa la casilla <code>Read access to contents of all public gated repos you can access</code>.
                      </p>
                    </li>
                  </ol>
                </div>

                <div>
                  <label for="onb-hf" class="mb-1 block font-medium text-slate-300">
                    Hugging Face Token (opcional ahora)
                  </label>
                  <input
                    id="onb-hf"
                    type="password"
                    bind:value={hfToken}
                    placeholder={status.hf_token_present ? 'Ya configurado (dejar vacío para conservar)' : 'hf_...'}
                    class="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
                  />
                </div>
              </div>
            {:else if diarizationProvider === 'sherpa_onnx'}
              <div class="flex items-start gap-3 rounded-xl border border-emerald-500/35 bg-emerald-500/10 p-4 text-emerald-200">
                <ShieldCheck class="mt-0.5 h-5 w-5 shrink-0 text-emerald-400" />
                <div class="space-y-1">
                  <div class="font-semibold text-emerald-100">
                    Diarización 100 % local con Sherpa-ONNX activada
                  </div>
                  <p class="text-[11px] leading-relaxed text-emerald-200/90">
                    No necesitas cuentas ni tokens externos. {sherpaModelsReady
                      ? 'Los modelos locales (~34 MB) ya están listos en tu equipo.'
                      : 'Si aún no descargaste los modelos (~34 MB), se descargarán automáticamente en tu primera transcripción.'}
                  </p>
                </div>
              </div>
            {:else}
              <div class="flex items-start gap-3 rounded-xl border border-slate-700 bg-slate-950/60 p-4 text-slate-300">
                <Ban class="mt-0.5 h-5 w-5 shrink-0 text-slate-400" />
                <div class="space-y-1">
                  <div class="font-semibold text-slate-100">
                    Diarización automática desactivada
                  </div>
                  <p class="text-[11px] leading-relaxed text-slate-400">
                    Las transcripciones se generarán sin separación automática de hablantes. Puedes activar Sherpa-ONNX o PyAnnote en cualquier momento desde <strong>Ajustes</strong>.
                  </p>
                </div>
              </div>
            {/if}

            <!-- Quick Tutorial Cards -->
            <div>
              <h2 class="text-sm font-semibold text-slate-100">
                Cómo usar Meet Transcript en 30 segundos
              </h2>
              <p class="mt-1 text-slate-400">
                Elige el modo según cómo participes en la reunión y edita o exporta el resultado al terminar.
              </p>
            </div>

            <div class="grid gap-3 sm:grid-cols-2">
              <div class="rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
                <div class="mb-1.5 flex items-center gap-2 font-semibold text-sky-300">
                  <Volume2 class="h-4 w-4" />
                  Altavoces (1 pista)
                </div>
                <p class="text-[11px] leading-relaxed text-slate-300">
                  Mezcla tu micrófono y el audio de la videollamada (Meet, Teams, Zoom) sin duplicar eco. Ideal si no usas auriculares.
                </p>
              </div>

              <div class="rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
                <div class="mb-1.5 flex items-center gap-2 font-semibold text-violet-300">
                  <Headphones class="h-4 w-4" />
                  Auriculares (2 pistas)
                </div>
                <p class="text-[11px] leading-relaxed text-slate-300">
                  Graba tu voz por separado con tu nombre automático (<strong>{localSpeakerName || 'Local'}</strong>) y separa por hablantes a las personas remotas.
                </p>
              </div>

              <div class="rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
                <div class="mb-1.5 flex items-center gap-2 font-semibold text-emerald-300">
                  <Mic class="h-4 w-4" />
                  Solo Micrófono / Importar
                </div>
                <p class="text-[11px] leading-relaxed text-slate-300">
                  Graba reuniones presenciales o importa archivos <code>.wav</code>, <code>.mp3</code> o <code>.mp4</code> ya grabados desde tu carpeta de reuniones.
                </p>
              </div>

              <div class="rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
                <div class="mb-1.5 flex items-center gap-2 font-semibold text-amber-300">
                  <FileText class="h-4 w-4" />
                  Editar y Exportar
                </div>
                <p class="text-[11px] leading-relaxed text-slate-300">
                  Haz clic en cualquier frase para escuchar ese segundo exacto, renombra los speakers y exporta a <code>.txt</code>, <code>.md</code> o <code>.srt</code>.
                </p>
              </div>
            </div>

            <label class="flex cursor-pointer items-center gap-2.5 rounded-xl border border-slate-800 bg-slate-950/70 p-3.5 text-slate-200">
              <input type="checkbox" bind:checked={dontShowAgain} class="rounded" />
              <span>No volver a mostrar este configurador al iniciar la aplicación</span>
            </label>
          </div>
        {/if}
      </div>

      <!-- Footer -->
      <div class="flex items-center justify-between border-t border-slate-800 bg-slate-900/95 px-6 py-4">
        <div>
          {#if step > 1}
            <button
              type="button"
              disabled={busy}
              onclick={() => (step = (step - 1) as 1 | 2)}
              class="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
            >
              <ArrowLeft class="h-3.5 w-3.5" />
              Atrás
            </button>
          {/if}
        </div>

        <div class="flex items-center gap-2.5">
          {#if step === 1}
            <button
              type="button"
              onclick={() => (step = 2)}
              class="inline-flex items-center gap-1.5 rounded-xl bg-sky-600 px-4 py-2 text-xs font-semibold text-white hover:bg-sky-500"
            >
              Siguiente
              <ArrowRight class="h-3.5 w-3.5" />
            </button>
          {:else if step === 2}
            {#if !pythonInstalled || needsCudaRepair || installing}
              {#if pythonInstalled && !installing}
                <button
                  type="button"
                  disabled={busy}
                  onclick={() => (step = 3)}
                  class="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
                >
                  Continuar en CPU
                  <ArrowRight class="h-3.5 w-3.5" />
                </button>
              {/if}
              <button
                type="button"
                disabled={busy || hasBlockingOsIssue}
                onclick={startInstall}
                class="inline-flex items-center gap-2 rounded-xl bg-sky-600 px-4 py-2 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
              >
                {#if installing}
                  <Loader2 class="h-3.5 w-3.5 animate-spin" />
                  Instalando entorno de IA...
                {:else}
                  <Download class="h-3.5 w-3.5" />
                  {installError
                    ? 'Reintentar instalación'
                    : needsCudaRepair && pythonInstalled
                      ? 'Reparar e instalar soporte CUDA'
                      : 'Instalar entorno de IA'}
                {/if}
              </button>
            {:else}
              <button
                type="button"
                disabled={busy}
                onclick={() => (step = 3)}
                class="inline-flex items-center gap-1.5 rounded-xl bg-sky-600 px-4 py-2 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
              >
                Siguiente
                <ArrowRight class="h-3.5 w-3.5" />
              </button>
            {/if}
          {:else}
            <button
              type="button"
              disabled={finishing}
              onclick={finishWizard}
              class="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              {#if finishing}
                <Loader2 class="h-3.5 w-3.5 animate-spin" />
                Guardando...
              {:else}
                <CheckCircle2 class="h-3.5 w-3.5" />
                Empezar a usar Meet Transcript
              {/if}
            </button>
          {/if}
        </div>
      </div>
    </div>
  </div>
{/if}
