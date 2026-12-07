<script lang="ts">
  import { listen } from '@tauri-apps/api/event';
  import {
    Activity,
    AlertCircle,
    AlertTriangle,
    Check,
    CheckCircle2,
    Copy,
    Download,
    Info,
    Loader2,
    RefreshCw,
    RotateCw,
    Settings,
    SlidersHorizontal,
    Terminal,
    Wrench,
    X,
  } from '@lucide/svelte';
  import { backendApi, tauriSetup } from '../api';
  import type {
    DiagnosticCheck,
    SetupProgressEvent,
    SystemDiagnosticsReport,
  } from '../types';

  interface Props {
    open: boolean;
    onClose: () => void;
    onNotify: (msg: string, isError?: boolean) => void;
    onOpenSettings?: () => void;
    onOpenOnboarding?: () => void;
    onBackendRebuilt?: () => Promise<void>;
    onRestartBackend?: () => Promise<void>;
    onApplyRecommendedHardware?: () => Promise<void>;
  }

  let {
    open,
    onClose,
    onNotify,
    onOpenSettings,
    onOpenOnboarding,
    onBackendRebuilt,
    onRestartBackend,
    onApplyRecommendedHardware,
  }: Props = $props();

  let loading = $state(false);
  let report = $state<SystemDiagnosticsReport | null>(null);
  let loadError = $state<string | null>(null);
  let copied = $state(false);
  let copiedCommandId = $state<string | null>(null);
  let showLogs = $state(false);

  let repairingCheckId = $state<string | null>(null);
  let repairProgress = $state<SetupProgressEvent | null>(null);
  let repairLogs = $state<string[]>([]);
  let repairError = $state<string | null>(null);

  async function runCheck() {
    loading = true;
    loadError = null;
    try {
      report = await tauriSetup.runDiagnostics();
    } catch (err) {
      loadError = String(err);
    } finally {
      loading = false;
    }
  }

  $effect(() => {
    if (!open) return;
    runCheck();

    let unlisten: (() => void) | null = null;
    listen<SetupProgressEvent>('setup://progress', (ev) => {
      if (!repairingCheckId) return;
      repairProgress = ev.payload;
      if (ev.payload.log) {
        repairLogs = [...repairLogs.slice(-80), ev.payload.log];
      }
    }).then((fn) => {
      unlisten = fn;
    });

    return () => {
      unlisten?.();
    };
  });

  const errorCount = $derived(
    report?.checks.filter((c) => c.status === 'error').length ?? 0,
  );
  const warningCount = $derived(
    report?.checks.filter((c) => c.status === 'warning').length ?? 0,
  );
  const isBusy = $derived(loading || repairingCheckId !== null);

  function buildPlainReport(r: SystemDiagnosticsReport): string {
    const lines: string[] = [
      `# Informe de Diagnóstico — Meet Transcript v${r.app_version}`,
      `- Sistema operativo: ${r.os} (${r.arch})`,
      `- Servidor local: ${r.backend_url} (${r.backend_reachable ? 'conectado' : 'no conectado'})`,
      `- Intérprete Python: ${r.python_path ?? 'no detectado'}`,
      `- Carpeta backend: ${r.backend_dir}`,
      `- Carpeta datos: ${r.data_dir}`,
      `- Archivo ajustes: ${r.settings_path}`,
      `- Archivo log: ${r.backend_log_path}`,
      '',
      '## Comprobaciones',
    ];
    for (const chk of r.checks) {
      lines.push(`- [${chk.status.toUpperCase()}] ${chk.category} — ${chk.title}: ${chk.summary}`);
      if (chk.impact) {
        lines.push(`  Qué implica: ${chk.impact}`);
      }
      if (chk.remediation) {
        lines.push(`  Cómo resolverlo: ${chk.remediation}`);
      }
    }
    if (r.recent_logs.length > 0) {
      lines.push('', '## Últimas líneas de log', ...r.recent_logs);
    }
    return lines.join('\n');
  }

  async function copyReport() {
    if (!report) return;
    try {
      await navigator.clipboard.writeText(buildPlainReport(report));
      copied = true;
      onNotify('Informe de diagnóstico copiado al portapapeles');
      setTimeout(() => {
        copied = false;
      }, 2200);
    } catch (err) {
      onNotify(`No se pudo copiar al portapapeles: ${err}`, true);
    }
  }

  async function copyCommand(chk: DiagnosticCheck) {
    if (!chk.repair_command) return;
    try {
      await navigator.clipboard.writeText(chk.repair_command);
      copiedCommandId = chk.id;
      onNotify('Comando copiado al portapapeles');
      setTimeout(() => {
        if (copiedCommandId === chk.id) copiedCommandId = null;
      }, 2200);
    } catch (err) {
      onNotify(`No se pudo copiar el comando: ${err}`, true);
    }
  }

  async function handleRepairAction(chk: DiagnosticCheck) {
    const action = chk.repair_action;
    if (!action || repairingCheckId) return;

    if (action === 'copy_command') {
      await copyCommand(chk);
      return;
    }
    if (action === 'recheck') {
      await runCheck();
      return;
    }
    if (action === 'open_settings') {
      onClose();
      onOpenSettings?.();
      return;
    }
    if (action === 'open_onboarding') {
      onClose();
      onOpenOnboarding?.();
      return;
    }

    repairingCheckId = chk.id;
    repairError = null;
    repairProgress = null;
    repairLogs = [];

    try {
      if (action === 'repair_python') {
        repairProgress = {
          stage: 'start',
          progress: 5,
          title: chk.repair_label ?? 'Reparando entorno Python / PyTorch',
          explanation:
            'Reinstalando de forma limpia PyTorch, TorchVision, TorchAudio y WhisperX en el entorno aislado...',
        };
        await tauriSetup.installPythonBackend();
        if (onBackendRebuilt) {
          await onBackendRebuilt();
        }
        onNotify('Entorno Python/WhisperX reparado y verificado correctamente');
      } else if (action === 'install_sherpa') {
        repairProgress = {
          stage: 'sherpa',
          progress: 15,
          title: 'Instalando Sherpa-ONNX',
          explanation:
            'Instalando el paquete sherpa-onnx en el entorno Python existente (sin reinstalar PyTorch)...',
        };
        await tauriSetup.installSherpaDependency();
        if (onBackendRebuilt) {
          await onBackendRebuilt();
        }
        onNotify('Sherpa-ONNX instalado y servidor reiniciado correctamente');
      } else if (action === 'prepare_sherpa_models') {
        repairProgress = {
          stage: 'sherpa',
          progress: 40,
          title: 'Descargando modelos locales Sherpa-ONNX',
          explanation: 'Descargando modelos ONNX locales (~34 MB) para uso 100 % offline...',
        };
        await backendApi.prepareSherpaModels();
        onNotify('Modelos locales Sherpa-ONNX descargados correctamente');
      } else if (action === 'restart_backend') {
        repairProgress = {
          stage: 'restart',
          progress: 50,
          title: 'Reiniciando servidor local Python',
          explanation: 'Deteniendo cualquier instancia anterior y relanzando FastAPI/Uvicorn...',
        };
        if (onRestartBackend) {
          await onRestartBackend();
        }
        onNotify('Servidor local Python reiniciado correctamente');
      } else if (action === 'apply_recommended') {
        if (!report?.backend_reachable) {
          throw new Error(
            'El servidor local debe estar activo para aplicar el perfil recomendado. Reinicia el servidor primero.',
          );
        }
        if (onApplyRecommendedHardware) {
          await onApplyRecommendedHardware();
        } else {
          await backendApi.applyRecommendedHardware();
          onNotify('Perfil de hardware recomendado aplicado correctamente');
        }
      }
      await runCheck();
    } catch (err) {
      const msg = String(err);
      repairError = msg;
      onNotify(`No se pudo completar la reparación: ${msg}`, true);
      await runCheck();
    } finally {
      repairingCheckId = null;
    }
  }

  function isActionDisabled(chk: DiagnosticCheck): boolean {
    if (isBusy) return true;
    if (chk.repair_action === 'apply_recommended' && !report?.backend_reachable) return true;
    return false;
  }

  function getButtonTone(chk: DiagnosticCheck): string {
    const action = chk.repair_action;
    if (
      action === 'repair_python' ||
      action === 'install_sherpa' ||
      action === 'prepare_sherpa_models' ||
      action === 'restart_backend'
    ) {
      return chk.status === 'error'
        ? 'bg-rose-600 text-white hover:bg-rose-500 border-rose-500/50'
        : 'bg-sky-600 text-white hover:bg-sky-500 border-sky-500/50';
    }
    return 'border-slate-700 bg-slate-800 text-slate-100 hover:bg-slate-700';
  }
</script>

{#if open}
  <div
    class="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/85 p-4 backdrop-blur-sm"
    role="dialog"
    aria-modal="true"
    aria-labelledby="diag-modal-title"
  >
    <div class="flex max-h-[90vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-slate-700/80 bg-slate-900 text-slate-100 shadow-2xl">
      <!-- Header -->
      <div class="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-6 py-4">
        <div class="flex items-center gap-3">
          <div class="flex h-9 w-9 items-center justify-center rounded-xl bg-sky-500/20 text-sky-400">
            <Activity class="h-4 w-4" />
          </div>
          <div>
            <h1 id="diag-modal-title" class="text-base font-semibold text-slate-100">
              Diagnóstico del sistema
            </h1>
            <p class="text-xs text-slate-400">
              Verificación, explicación de impacto y reparación directa en Windows y Linux
            </p>
          </div>
        </div>
        <div class="flex items-center gap-2">
          <button
            type="button"
            disabled={isBusy}
            onclick={runCheck}
            class="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
          >
            <RefreshCw class="h-3.5 w-3.5 {loading ? 'animate-spin' : ''}" />
            Reevaluar
          </button>
          {#if report}
            <button
              type="button"
              onclick={copyReport}
              class="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-500"
            >
              {#if copied}
                <Check class="h-3.5 w-3.5" />
                Copiado
              {:else}
                <Copy class="h-3.5 w-3.5" />
                Copiar informe
              {/if}
            </button>
          {/if}
          <button
            type="button"
            disabled={repairingCheckId !== null}
            onclick={onClose}
            aria-label="Cerrar diagnóstico"
            class="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100 disabled:opacity-40"
          >
            <X class="h-4 w-4" />
          </button>
        </div>
      </div>

      <!-- Body -->
      <div class="min-h-0 flex-1 space-y-4 overflow-y-auto p-6 text-xs">
        {#if repairingCheckId && repairProgress}
          <div class="space-y-2.5 rounded-xl border border-sky-500/40 bg-sky-950/35 p-4">
            <div class="flex items-center justify-between gap-2">
              <div class="flex items-center gap-2 font-semibold text-sky-200">
                <Loader2 class="h-4 w-4 shrink-0 animate-spin text-sky-400" />
                <span>{repairProgress.title}</span>
              </div>
              <span class="font-mono text-[11px] text-sky-300">
                {Math.round(repairProgress.progress)}%
              </span>
            </div>
            <p class="text-[11px] leading-relaxed text-slate-300">{repairProgress.explanation}</p>
            <div class="h-2 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                class="h-full rounded-full bg-sky-500 transition-all duration-300"
                style="width: {Math.max(4, Math.min(100, repairProgress.progress))}%"
              ></div>
            </div>
            {#if repairLogs.length > 0}
              <div class="max-h-28 overflow-y-auto rounded-lg border border-slate-800 bg-slate-950/80 p-2.5 font-mono text-[10px] leading-relaxed text-slate-300">
                {#each repairLogs.slice(-8) as line}
                  <div class="break-words whitespace-pre-wrap">{line}</div>
                {/each}
              </div>
            {/if}
          </div>
        {/if}

        {#if repairError && !repairingCheckId}
          <div class="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3.5 text-rose-200">
            <div class="flex items-start justify-between gap-2">
              <div class="space-y-1">
                <div class="font-semibold text-rose-100">La reparación automática devolvió un error</div>
                <p class="break-words whitespace-pre-wrap text-[11px] leading-relaxed text-rose-200/90">
                  {repairError}
                </p>
              </div>
              <button
                type="button"
                onclick={() => (repairError = null)}
                aria-label="Ocultar error de reparación"
                class="rounded p-1 text-rose-300 hover:bg-rose-500/20"
              >
                <X class="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        {/if}

        {#if loading && !report}
          <div class="flex flex-col items-center justify-center gap-3 py-12 text-slate-400">
            <Loader2 class="h-6 w-6 animate-spin text-sky-400" />
            <span>Analizando audio, librerías del sistema, GPU, Python y FFmpeg...</span>
          </div>
        {:else if loadError}
          <div class="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-rose-200">
            <strong>Error ejecutando el diagnóstico:</strong> {loadError}
          </div>
        {:else if report}
          <!-- Summary Banner -->
          <div
            class="flex flex-wrap items-center justify-between gap-2 rounded-xl border p-3.5 {errorCount > 0
              ? 'border-rose-500/40 bg-rose-500/10 text-rose-200'
              : warningCount > 0
                ? 'border-amber-500/40 bg-amber-500/10 text-amber-200'
                : 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200'}"
          >
            <div class="flex items-center gap-2 font-semibold">
              {#if errorCount > 0}
                <AlertCircle class="h-4 w-4 shrink-0 text-rose-400" />
                <span>Se detectaron {errorCount} problema(s) que requieren atención</span>
              {:else if warningCount > 0}
                <AlertTriangle class="h-4 w-4 shrink-0 text-amber-400" />
                <span>Sistema operativo con {warningCount} aviso(s) informativo(s)</span>
              {:else}
                <CheckCircle2 class="h-4 w-4 shrink-0 text-emerald-400" />
                <span>Todos los subsistemas funcionan correctamente</span>
              {/if}
            </div>
            <span class="font-mono text-[11px] opacity-85">
              {report.os}/{report.arch} · v{report.app_version}
            </span>
          </div>

          <!-- Checks List -->
          <div class="space-y-2.5">
            {#each report.checks as chk}
              <div
                class="rounded-xl border p-3.5 {chk.status === 'error'
                  ? 'border-rose-500/40 bg-rose-950/25'
                  : chk.status === 'warning'
                    ? 'border-amber-500/35 bg-amber-950/20'
                    : 'border-slate-800 bg-slate-950/50'}"
              >
                <div class="flex items-start justify-between gap-3">
                  <div class="flex min-w-0 flex-1 items-start gap-2.5">
                    {#if chk.status === 'ok'}
                      <CheckCircle2 class="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
                    {:else if chk.status === 'warning'}
                      <AlertTriangle class="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                    {:else}
                      <AlertCircle class="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
                    {/if}
                    <div class="min-w-0 flex-1 space-y-1.5">
                      <div class="flex flex-wrap items-center gap-2">
                        <span class="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-medium text-slate-300">
                          {chk.category}
                        </span>
                        <span class="font-semibold text-slate-100">{chk.title}</span>
                      </div>
                      <p class="leading-relaxed break-words whitespace-pre-wrap text-slate-300">
                        {chk.summary}
                      </p>

                      {#if chk.impact}
                        <div class="flex items-start gap-2 rounded-lg border border-slate-700/60 bg-slate-950/75 p-2.5 text-[11px] leading-relaxed text-slate-200">
                          <Info
                            class="mt-0.5 h-3.5 w-3.5 shrink-0 {chk.status === 'error'
                              ? 'text-rose-400'
                              : 'text-amber-400'}"
                          />
                          <div class="break-words whitespace-pre-wrap">
                            <strong
                              class={chk.status === 'error' ? 'text-rose-300' : 'text-amber-300'}
                            >
                              Qué implica:
                            </strong>
                            {chk.impact}
                          </div>
                        </div>
                      {/if}

                      {#if chk.remediation}
                        <div class="rounded-lg border border-slate-700/70 bg-slate-900/90 p-2.5 text-[11px] leading-relaxed break-words whitespace-pre-wrap text-sky-200">
                          <strong class="text-sky-300">Cómo resolverlo:</strong> {chk.remediation}
                        </div>
                      {/if}

                      {#if chk.repair_command}
                        <div class="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950/90 px-2.5 py-1.5 font-mono text-[11px] text-slate-200">
                          <code class="break-all">{chk.repair_command}</code>
                        </div>
                      {/if}

                      {#if chk.repair_action && chk.status !== 'ok'}
                        <div class="flex flex-wrap items-center gap-2 pt-1">
                          <button
                            type="button"
                            disabled={isActionDisabled(chk)}
                            onclick={() => handleRepairAction(chk)}
                            title={chk.repair_action === 'apply_recommended' && !report.backend_reachable
                              ? 'Requiere que el servidor local esté activo'
                              : undefined}
                            class="inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[11px] font-semibold transition disabled:cursor-not-allowed disabled:opacity-50 {getButtonTone(chk)}"
                          >
                            {#if repairingCheckId === chk.id}
                              <Loader2 class="h-3.5 w-3.5 animate-spin" />
                              Reparando...
                            {:else if chk.repair_action === 'copy_command'}
                              {#if copiedCommandId === chk.id}
                                <Check class="h-3.5 w-3.5" />
                                Comando copiado
                              {:else}
                                <Copy class="h-3.5 w-3.5" />
                                {chk.repair_label ?? 'Copiar comando'}
                              {/if}
                            {:else if chk.repair_action === 'recheck'}
                              <RefreshCw class="h-3.5 w-3.5" />
                              {chk.repair_label ?? 'Reevaluar'}
                            {:else if chk.repair_action === 'restart_backend'}
                              <RotateCw class="h-3.5 w-3.5" />
                              {chk.repair_label ?? 'Reiniciar servidor'}
                            {:else if chk.repair_action === 'open_settings'}
                              <Settings class="h-3.5 w-3.5" />
                              {chk.repair_label ?? 'Abrir Ajustes'}
                            {:else if chk.repair_action === 'prepare_sherpa_models'}
                              <Download class="h-3.5 w-3.5" />
                              {chk.repair_label ?? 'Descargar modelos'}
                            {:else if chk.repair_action === 'apply_recommended'}
                              <SlidersHorizontal class="h-3.5 w-3.5" />
                              {chk.repair_label ?? 'Aplicar perfil recomendado'}
                            {:else}
                              <Wrench class="h-3.5 w-3.5" />
                              {chk.repair_label ?? 'Reparar'}
                            {/if}
                          </button>

                          {#if chk.repair_action === 'copy_command'}
                            <button
                              type="button"
                              disabled={isBusy}
                              onclick={runCheck}
                              class="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800/80 px-2.5 py-1.5 text-[11px] font-medium text-slate-300 hover:bg-slate-700 disabled:opacity-50"
                            >
                              <RefreshCw class="h-3 w-3" />
                              Reevaluar tras instalar
                            </button>
                          {/if}
                        </div>
                      {/if}
                    </div>
                  </div>
                </div>
              </div>
            {/each}
          </div>

          <!-- Technical Paths -->
          <div class="rounded-xl border border-slate-800 bg-slate-950/60 p-3.5 font-mono text-[11px] text-slate-400">
            <div class="mb-1.5 font-sans text-xs font-semibold text-slate-300">Rutas del entorno</div>
            <div class="space-y-1 break-all">
              <div><span class="text-slate-500">Servidor:</span> {report.backend_url}</div>
              <div><span class="text-slate-500">Python:</span> {report.python_path ?? 'N/D'}</div>
              <div><span class="text-slate-500">Backend:</span> {report.backend_dir}</div>
              <div><span class="text-slate-500">Datos:</span> {report.data_dir}</div>
              <div><span class="text-slate-500">Log:</span> {report.backend_log_path}</div>
            </div>
          </div>

          <!-- Recent Logs -->
          {#if report.recent_logs.length > 0}
            <div class="rounded-xl border border-slate-800 bg-slate-950/70">
              <button
                type="button"
                onclick={() => (showLogs = !showLogs)}
                class="flex w-full items-center justify-between px-3.5 py-2.5 text-xs font-medium text-slate-300 hover:text-slate-100"
              >
                <span class="inline-flex items-center gap-2">
                  <Terminal class="h-3.5 w-3.5 text-sky-400" />
                  <span>Últimas líneas de backend.log ({report.recent_logs.length})</span>
                </span>
                <span class="text-sky-400">{showLogs ? 'Ocultar' : 'Mostrar'}</span>
              </button>
              {#if showLogs}
                <div class="max-h-44 overflow-y-auto border-t border-slate-800 p-3 font-mono text-[11px] leading-relaxed text-slate-300">
                  {#each report.recent_logs as line}
                    <div class="py-0.5 break-words whitespace-pre-wrap">{line}</div>
                  {/each}
                </div>
              {/if}
            </div>
          {/if}
        {/if}
      </div>
    </div>
  </div>
{/if}
