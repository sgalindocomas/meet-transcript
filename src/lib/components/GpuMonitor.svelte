<script lang="ts">
  import { AlertTriangle, Cpu, Thermometer, Zap } from '@lucide/svelte';
  import type { GpuStats } from '../types';

  interface Props {
    gpu: GpuStats | null;
  }

  let { gpu }: Props = $props();

  const vramBarColor = $derived.by(() => {
    const pct = gpu?.memory_pct ?? 0;
    if (pct >= 88) return 'bg-rose-500';
    if (pct >= 68) return 'bg-amber-500';
    return 'bg-emerald-500';
  });

  const ramBarColor = $derived.by(() => {
    const pct = gpu?.ram_pct ?? 0;
    if (pct >= 88) return 'bg-rose-500';
    if (pct >= 72) return 'bg-amber-500';
    return 'bg-sky-500';
  });
</script>

<div class="rounded-xl border border-slate-700/60 bg-slate-900/60 p-3.5 text-slate-100">
  <div class="mb-2 flex items-center justify-between gap-2">
    <div class="flex items-center gap-2 text-xs font-semibold tracking-wide text-slate-300 uppercase">
      <Cpu class="h-3.5 w-3.5 text-sky-400" />
      <span>Hardware</span>
    </div>
    {#if gpu?.available && gpu.cuda_available === false}
      <span class="rounded-full bg-amber-500/15 px-2 py-0.5 text-[11px] font-medium text-amber-300">
        Sin CUDA (CPU)
      </span>
    {:else if gpu?.available}
      <span class="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
        {gpu.nvml_available === false ? 'CUDA' : `${gpu.gpu_util_pct}% GPU`}
      </span>
    {:else if gpu}
      <span class="rounded-full bg-amber-500/15 px-2 py-0.5 text-[11px] font-medium text-amber-300">
        Solo CPU
      </span>
    {:else}
      <span class="rounded-full bg-slate-700 px-2 py-0.5 text-[11px] text-slate-300">Detectando</span>
    {/if}
  </div>

  {#if gpu?.available}
    <div class="mb-2 truncate text-xs font-medium text-slate-200" title={gpu.name}>
      {gpu.name}
    </div>

    <div class="space-y-1.5">
      <div class="flex items-center justify-between text-xs text-slate-300">
        <span>VRAM</span>
        <span class="font-mono text-[11px]">
          {gpu.memory_used_mb} / {gpu.memory_total_mb} MiB ({gpu.memory_pct}%)
        </span>
      </div>
      <div class="h-2 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          class="h-full transition-all duration-300 {vramBarColor}"
          style="width: {Math.min(100, Math.max(0, gpu.memory_pct))}%"
        ></div>
      </div>

      {#if gpu.nvml_available !== false}
        <div class="flex items-center justify-between pt-1 text-[11px] text-slate-400">
          <span class="inline-flex items-center gap-1">
            <Thermometer class="h-3 w-3 text-amber-400" />
            {gpu.temperature_c}°C
          </span>
          <span class="inline-flex items-center gap-1">
            <Zap class="h-3 w-3 text-sky-400" />
            {gpu.power_w}W / {gpu.power_limit_w}W
          </span>
        </div>
      {/if}

      {#if gpu.cuda_available === false}
        <div class="mt-2 flex items-start gap-1.5 rounded-lg border border-amber-500/30 bg-amber-500/10 p-2 text-[11px] leading-snug text-amber-200">
          <AlertTriangle class="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
          <span>Gráfica detectada, pero PyTorch usa CPU (falta CUDA).</span>
        </div>
      {/if}
    </div>
  {:else if gpu}
    <div class="mb-2 truncate text-xs font-medium text-slate-200" title={gpu.cpu_name || gpu.name}>
      {gpu.cpu_name || gpu.name}
    </div>

    {#if (gpu.ram_total_mb ?? 0) > 0}
      <div class="mb-2 space-y-1">
        <div class="flex items-center justify-between text-[11px] text-slate-300">
          <span>RAM ({gpu.cpu_cores ?? '?'} núcleos)</span>
          <span class="font-mono">
            {gpu.ram_used_mb} / {gpu.ram_total_mb} MiB
          </span>
        </div>
        <div class="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
          <div
            class="h-full transition-all duration-300 {ramBarColor}"
            style="width: {Math.min(100, Math.max(0, gpu.ram_pct ?? 0))}%"
          ></div>
        </div>
      </div>
    {/if}

    <div class="flex items-start gap-1.5 rounded-lg border border-amber-500/30 bg-amber-500/10 p-2 text-[11px] leading-snug text-amber-200">
      <AlertTriangle class="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
      <span>Sin GPU CUDA: la transcripción en CPU puede ir muy lenta.</span>
    </div>
  {:else}
    <p class="text-xs text-slate-400">Detectando hardware del equipo...</p>
  {/if}

  {#if gpu && gpu.ffmpeg_available === false}
    <div class="mt-2 flex items-start gap-1.5 rounded-lg border border-rose-500/30 bg-rose-500/10 p-2 text-[11px] leading-snug text-rose-200">
      <AlertTriangle class="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-400" />
      <span><code>ffmpeg</code> no encontrado en el sistema.</span>
    </div>
  {/if}
</div>
