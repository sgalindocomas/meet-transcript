<script lang="ts">
  import {
    Activity,
    AlertCircle,
    AlertTriangle,
    Check,
    CheckCircle2,
    Copy,
    Loader2,
    RefreshCw,
    Terminal,
    X,
  } from '@lucide/svelte';
  import { tauriSetup } from '../api';
  import type { SystemDiagnosticsReport } from '../types';

  interface Props {
    open: boolean;
    onClose: () => void;
    onNotify: (msg: string, isError?: boolean) => void;
  }

  let { open, onClose, onNotify }: Props = $props();

  let loading = $state(false);
  let report = $state<SystemDiagnosticsReport | null>(null);
  let loadError = $state<string | null>(null);
  let copied = $state(false);
  let showLogs = $state(false);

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
    if (open) {
      runCheck();
    }
  });

  const errorCount = $derived(
    report?.checks.filter((c) => c.status === 'error').length ?? 0,
  );
  const warningCount = $derived(
    report?.checks.filter((c) => c.status === 'warning').length ?? 0,
  );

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
      if (chk.remediation) {
        lines.push(`  Solución sugerida: ${chk.remediation}`);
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
              Verificación de requisitos e instalación en Windows y Linux (sin exponer credenciales)
            </p>
          </div>
        </div>
        <div class="flex items-center gap-2">
          <button
            type="button"
            disabled={loading}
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
            onclick={onClose}
            aria-label="Cerrar diagnóstico"
            class="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
          >
            <X class="h-4 w-4" />
          </button>
        </div>
      </div>

      <!-- Body -->
      <div class="min-h-0 flex-1 space-y-4 overflow-y-auto p-6 text-xs">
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
                  <div class="flex items-start gap-2.5">
                    {#if chk.status === 'ok'}
                      <CheckCircle2 class="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
                    {:else if chk.status === 'warning'}
                      <AlertTriangle class="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                    {:else}
                      <AlertCircle class="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
                    {/if}
                    <div class="space-y-1">
                      <div class="flex flex-wrap items-center gap-2">
                        <span class="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-medium text-slate-300">
                          {chk.category}
                        </span>
                        <span class="font-semibold text-slate-100">{chk.title}</span>
                      </div>
                      <p class="leading-relaxed break-words whitespace-pre-wrap text-slate-300">
                        {chk.summary}
                      </p>
                      {#if chk.remediation}
                        <div class="mt-1.5 rounded-lg border border-slate-700/70 bg-slate-900/90 p-2.5 text-[11px] leading-relaxed break-words whitespace-pre-wrap text-sky-200">
                          <strong class="text-sky-300">Cómo resolverlo:</strong> {chk.remediation}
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
