<script lang="ts">
  import { AlertCircle, AlertTriangle, CheckCircle2, Loader2, Terminal, XCircle } from '@lucide/svelte';
  import { backendApi } from '../api';
  import { formatDateShort, formatDuration } from '../format';
  import type { JobProgressEvent, SessionSummary } from '../types';

  interface Props {
    sessions: SessionSummary[];
    progressMap: Record<string, JobProgressEvent>;
    logs: string[];
    onOpenSession: (id: string) => void;
    onRefresh: () => void;
  }

  let { sessions, progressMap, logs, onOpenSession, onRefresh }: Props = $props();

  let showLogs = $state(false);

  const PHASE_LABELS: Record<string, string> = {
    queued: 'En cola',
    loading_asr: 'Cargando WhisperX',
    transcribing: 'Transcribiendo',
    aligning: 'Alineando palabras',
    diarizing: 'Diarizando speakers',
    merging: 'Fusionando pistas',
    done: 'Completado',
    error: 'Error',
    cancelled: 'Cancelado',
  };

  const activeJobs = $derived(
    sessions.filter((s) => s.status === 'queued' || s.status === 'processing'),
  );
  const recentJobs = $derived(
    sessions.filter((s) => s.status === 'done' || s.status === 'error' || s.status === 'cancelled').slice(0, 8),
  );

  async function cancelJob(id: string) {
    await backendApi.cancelJob(id);
    onRefresh();
  }
</script>

<div class="mx-auto flex w-full max-w-4xl flex-col gap-5">
  <section class="rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
    <h2 class="mb-1 text-lg font-semibold text-slate-100">Cola y Progreso de WhisperX</h2>
    <p class="mb-5 text-xs text-slate-400">
      Procesamiento secuencial optimizado según el hardware detectado en tu equipo.
    </p>

    {#if activeJobs.length === 0}
      <div class="rounded-xl border border-dashed border-slate-800 bg-slate-950/40 p-8 text-center text-sm text-slate-400">
        No hay transcripciones activas en este momento. Graba una reunión o importa un archivo de audio.
      </div>
    {:else}
      <div class="space-y-4">
        {#each activeJobs as job}
          {@const ev = progressMap[job.id]}
          {@const phase = ev?.phase ?? job.phase}
          {@const progress = ev?.progress ?? job.progress}
          {@const message = ev?.message ?? PHASE_LABELS[phase] ?? phase}
          <div class="rounded-xl border border-sky-500/30 bg-slate-950/70 p-4">
            <div class="mb-2 flex items-center justify-between gap-2">
              <div class="flex items-center gap-2.5">
                <Loader2 class="h-4 w-4 animate-spin text-sky-400" />
                <span class="font-medium text-slate-100">{job.title}</span>
                <span class="rounded-md bg-slate-800 px-2 py-0.5 text-[11px] text-slate-300">
                  {job.model} · {job.language}
                </span>
              </div>
              <button
                type="button"
                onclick={() => cancelJob(job.id)}
                class="rounded-lg border border-rose-500/40 bg-rose-500/10 px-2.5 py-1 text-xs text-rose-300 hover:bg-rose-500/20"
              >
                Cancelar
              </button>
            </div>

            <div class="mb-1.5 flex items-center justify-between text-xs">
              <span class="text-sky-300">{message}</span>
              <span class="font-mono text-slate-300">{progress.toFixed(0)}%</span>
            </div>

            <div class="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                class="h-full bg-sky-500 transition-all duration-300"
                style="width: {Math.min(100, Math.max(2, progress))}%"
              ></div>
            </div>

            <div class="mt-3 grid grid-cols-5 gap-1.5 text-center text-[10px]">
              {#each ['loading_asr', 'transcribing', 'aligning', 'diarizing', 'done'] as step}
                <div
                  class="rounded py-1 {phase === step
                    ? 'bg-sky-500/20 font-semibold text-sky-300'
                    : 'bg-slate-900 text-slate-500'}"
                >
                  {PHASE_LABELS[step]}
                </div>
              {/each}
            </div>
          </div>
        {/each}
      </div>
    {/if}
  </section>

  <!-- Live Logs (collapsed by default) -->
  <section class="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
    <div class="flex items-center justify-between gap-2">
      <div class="flex items-center gap-2 text-xs font-semibold tracking-wide text-slate-300 uppercase">
        <Terminal class="h-3.5 w-3.5 text-sky-400" />
        <span>Registro del pipeline ({logs.length})</span>
      </div>
      <button
        type="button"
        onclick={() => (showLogs = !showLogs)}
        class="rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:bg-slate-700"
      >
        {showLogs ? 'Ocultar logs' : 'Mostrar logs'}
      </button>
    </div>
    {#if showLogs}
      <div class="mt-3 max-h-44 overflow-y-auto rounded-xl border border-slate-800 bg-slate-950 p-3 font-mono text-[11px] text-slate-300">
        {#if logs.length === 0}
          <span class="text-slate-500">Sin eventos recientes...</span>
        {:else}
          {#each logs as line}
            <div class="py-0.5">{line}</div>
          {/each}
        {/if}
      </div>
    {/if}
  </section>

  <!-- Recent Completed / Failed -->
  {#if recentJobs.length > 0}
    <section class="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
      <h3 class="mb-3 text-sm font-semibold text-slate-200">Historial reciente de trabajos</h3>
      <div class="divide-y divide-slate-800/80">
        {#each recentJobs as job}
          <div class="flex items-center justify-between gap-3 py-2.5 text-xs">
            <div class="flex min-w-0 items-start gap-2.5">
              {#if job.status === 'done' && job.warning_message}
                <AlertTriangle class="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
              {:else if job.status === 'done'}
                <CheckCircle2 class="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
              {:else if job.status === 'error'}
                <AlertCircle class="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
              {:else}
                <XCircle class="mt-0.5 h-4 w-4 shrink-0 text-slate-400" />
              {/if}
              <div class="min-w-0">
                <div class="truncate font-medium text-slate-200">{job.title}</div>
                <div class="text-[11px] text-slate-400">
                  {formatDateShort(job.created_at)} · {formatDuration(job.duration_sec)}
                </div>
                {#if job.error_message}
                  <div class="mt-1 line-clamp-2 text-[11px] text-rose-400">{job.error_message}</div>
                {:else if job.warning_message}
                  <div class="mt-1 line-clamp-2 text-[11px] text-amber-300">{job.warning_message}</div>
                {/if}
              </div>
            </div>
            {#if job.status === 'done' || job.status === 'error'}
              <button
                type="button"
                onclick={() => onOpenSession(job.id)}
                class="shrink-0 rounded-lg bg-slate-800 px-3 py-1.5 font-medium {job.status === 'error'
                  ? 'text-rose-300'
                  : 'text-sky-300'} hover:bg-slate-700"
              >
                {job.status === 'error' ? 'Ver error' : 'Abrir'}
              </button>
            {/if}
          </div>
        {/each}
      </div>
    </section>
  {/if}
</div>
