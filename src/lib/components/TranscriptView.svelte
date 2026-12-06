<script lang="ts">
  import {
    Activity,
    AlertCircle,
    AlertTriangle,
    Check,
    Copy,
    Download,
    GitMerge,
    KeyRound,
    Pencil,
    Play,
    Search,
    SlidersHorizontal,
    Trash2,
    Users,
  } from '@lucide/svelte';
  import { backendApi, getBaseUrl, withApiToken } from '../api';
  import { formatDateShort, formatDuration, formatRecordingMode, speakerPalette } from '../format';
  import type { AppSettings, SessionDetail, Speaker } from '../types';

  interface Props {
    session: SessionDetail;
    settings: AppSettings;
    onSessionUpdated: (detail: SessionDetail) => void;
    onSessionDeleted: (id: string) => void;
    onOpenSettings?: () => void;
    onOpenDiagnostics?: () => void;
    onNotify: (msg: string, isError?: boolean) => void;
  }

  let {
    session,
    settings,
    onSessionUpdated,
    onSessionDeleted,
    onOpenSettings,
    onOpenDiagnostics,
    onNotify,
  }: Props = $props();

  let audioEl: HTMLAudioElement | null = $state(null);
  let currentTime = $state(0);
  let audioTrack = $state<'primary' | 'mic' | 'system'>('primary');
  let searchQuery = $state('');
  let speakerDrafts = $state<Record<string, string>>({});
  let mergeTargets = $state<Record<string, string>>({});
  let editingSegmentId = $state<number | null>(null);
  let editingSegmentText = $state('');
  let editingTitle = $state(false);
  let titleDraft = $state('');
  let offsetDraft = $state(0);
  let includeTimestamps = $state(false);

  $effect(() => {
    const drafts: Record<string, string> = {};
    for (const spk of session.speakers) {
      drafts[spk.speaker_id] = spk.display_name;
    }
    speakerDrafts = drafts;
    titleDraft = session.title;
    offsetDraft = session.offset_ms || 0;
    includeTimestamps = settings.txt_include_timestamps;
    audioTrack = 'primary';
  });

  const speakerMap = $derived.by(() => {
    const map: Record<string, Speaker> = {};
    for (const s of session.speakers) {
      map[s.speaker_id] = s;
    }
    return map;
  });

  const audioUrl = $derived(withApiToken(`${getBaseUrl()}/sessions/${session.id}/audio?track=${audioTrack}`));

  const isHfWarning = $derived(
    Boolean(
      session.warning_message && /hugging\s*face|pyannote|token/i.test(session.warning_message),
    ),
  );

  const filteredSegments = $derived.by(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return session.segments;
    return session.segments.filter((seg) => {
      const spkName = (speakerMap[seg.speaker_id]?.display_name || seg.speaker_id).toLowerCase();
      return seg.text.toLowerCase().includes(q) || spkName.includes(q);
    });
  });

  function segmentCountFor(speakerId: string): number {
    return session.segments.filter((s) => s.speaker_id === speakerId).length;
  }

  function jumpTo(seconds: number) {
    if (!audioEl) return;
    audioEl.currentTime = Math.max(0, seconds);
    audioEl.play().catch(() => {});
  }

  function playSpeakerSample(speakerId: string) {
    const candidates = session.segments.filter((s) => s.speaker_id === speakerId);
    if (candidates.length === 0) return;
    const clearSeg = candidates.find((s) => s.end_sec - s.start_sec >= 1.5) || candidates[0];
    jumpTo(clearSeg.start_sec);
  }

  async function saveTitle() {
    editingTitle = false;
    const next = titleDraft.trim();
    if (!next || next === session.title) return;
    try {
      const updated = await backendApi.renameSession(session.id, next);
      onSessionUpdated(updated);
      onNotify('Título actualizado');
    } catch (err) {
      onNotify(`Error renombrando sesión: ${err}`, true);
    }
  }

  async function saveSpeakerName(speakerId: string) {
    const draft = (speakerDrafts[speakerId] || '').trim();
    const current = speakerMap[speakerId]?.display_name || speakerId;
    if (!draft || draft === current) return;
    try {
      const updated = await backendApi.renameSpeaker(session.id, speakerId, draft);
      onSessionUpdated(updated);
      onNotify(`${speakerId} → ${draft}`);
    } catch (err) {
      onNotify(`Error renombrando speaker: ${err}`, true);
    }
  }

  async function handleMerge(sourceId: string) {
    const targetId = mergeTargets[sourceId];
    if (!targetId || targetId === sourceId) return;
    try {
      const updated = await backendApi.mergeSpeakers(session.id, sourceId, targetId);
      onSessionUpdated(updated);
      onNotify(`Unificado ${sourceId} en ${speakerMap[targetId]?.display_name || targetId}`);
    } catch (err) {
      onNotify(`Error fusionando speakers: ${err}`, true);
    }
  }

  async function handleReassignSegment(segmentId: number, speakerId: string) {
    try {
      const updated = await backendApi.reassignSegmentSpeaker(session.id, segmentId, speakerId);
      onSessionUpdated(updated);
    } catch (err) {
      onNotify(`Error reasignando segmento: ${err}`, true);
    }
  }

  async function saveSegmentText(segmentId: number) {
    const text = editingSegmentText.trim();
    editingSegmentId = null;
    if (!text) return;
    try {
      const updated = await backendApi.updateSegmentText(session.id, segmentId, text);
      onSessionUpdated(updated);
    } catch (err) {
      onNotify(`Error actualizando texto: ${err}`, true);
    }
  }

  async function handleApplyOffset() {
    try {
      const updated = await backendApi.applyOffset(session.id, offsetDraft);
      onSessionUpdated(updated);
      onNotify(`Desfase aplicado (${offsetDraft} ms)`);
    } catch (err) {
      onNotify(`Error aplicando offset: ${err}`, true);
    }
  }

  async function handleExport(fmt: 'txt' | 'md' | 'srt') {
    try {
      const res = await backendApi.exportSession(session.id, fmt, includeTimestamps);
      onNotify(`Exportado en ${res.path}`);
    } catch (err) {
      onNotify(`Error exportando ${fmt}: ${err}`, true);
    }
  }

  async function handleCopyText() {
    const lines = session.segments.map((seg) => {
      const name = speakerMap[seg.speaker_id]?.display_name || seg.speaker_id;
      return includeTimestamps
        ? `[${formatDuration(seg.start_sec)}] [${name}]: ${seg.text}`
        : `[${name}]: ${seg.text}`;
    });
    await navigator.clipboard.writeText(lines.join('\n'));
    onNotify('Transcripción copiada al portapapeles');
  }

  async function handleDelete() {
    try {
      await backendApi.deleteSession(session.id);
      onSessionDeleted(session.id);
      onNotify('Sesión eliminada de la biblioteca');
    } catch (err) {
      onNotify(`Error eliminando sesión: ${err}`, true);
    }
  }
</script>

<div class="flex h-full flex-col gap-4">
  <!-- Session Top Header -->
  <header class="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
    <div class="flex flex-wrap items-start justify-between gap-3">
      <div class="min-w-0 flex-1">
        {#if editingTitle}
          <div class="flex items-center gap-2">
            <input
              type="text"
              bind:value={titleDraft}
              onkeydown={(e) => e.key === 'Enter' && saveTitle()}
              onblur={saveTitle}
              class="w-full max-w-md rounded-lg border border-sky-500 bg-slate-950 px-2.5 py-1 text-base font-semibold text-slate-100"
            />
          </div>
        {:else}
          <div class="flex items-center gap-2">
            <h2 class="truncate text-lg font-semibold text-slate-100">{session.title}</h2>
            <button
              type="button"
              onclick={() => (editingTitle = true)}
              title="Renombrar reunión"
              class="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
            >
              <Pencil class="h-3.5 w-3.5" />
            </button>
          </div>
        {/if}
        <div class="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-400">
          <span>{formatDateShort(session.created_at)}</span>
          <span>·</span>
          <span>{formatDuration(session.duration_sec)}</span>
          <span>·</span>
          <span class="rounded bg-slate-800 px-1.5 py-0.5 text-[11px] text-slate-300">
            {session.model} ({session.language})
          </span>
          <span class="rounded bg-slate-800 px-1.5 py-0.5 text-[11px] text-slate-300">
            {formatRecordingMode(session.mode)}
          </span>
        </div>
      </div>

      <!-- Export Toolbar -->
      <div class="flex flex-wrap items-center gap-2">
        <label class="mr-1 flex cursor-pointer items-center gap-1.5 text-xs text-slate-300">
          <input type="checkbox" bind:checked={includeTimestamps} class="rounded" />
          Timestamps en .txt
        </label>
        <button
          type="button"
          onclick={handleCopyText}
          class="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
        >
          <Copy class="h-3.5 w-3.5" />
          Copiar
        </button>
        <button
          type="button"
          onclick={() => handleExport('txt')}
          class="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-500"
        >
          <Download class="h-3.5 w-3.5" />
          .TXT
        </button>
        <button
          type="button"
          onclick={() => handleExport('md')}
          class="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
        >
          .MD
        </button>
        <button
          type="button"
          onclick={() => handleExport('srt')}
          class="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
        >
          .SRT
        </button>
        <button
          type="button"
          onclick={handleDelete}
          title="Eliminar sesión"
          class="rounded-lg border border-rose-500/30 bg-rose-500/10 p-1.5 text-rose-300 hover:bg-rose-500/20"
        >
          <Trash2 class="h-3.5 w-3.5" />
        </button>
      </div>
    </div>

    <!-- Synced Audio Player -->
    <div class="mt-3 flex flex-wrap items-center gap-3 rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2">
      <audio
        bind:this={audioEl}
        src={audioUrl}
        controls
        ontimeupdate={() => {
          if (audioEl) currentTime = audioEl.currentTime;
        }}
        class="h-9 flex-1"
      ></audio>
      {#if session.mode === 'dual_track'}
        <div class="flex items-center gap-1 text-[11px]">
          <button
            type="button"
            onclick={() => (audioTrack = 'primary')}
            class="rounded px-2 py-1 {audioTrack === 'primary' ? 'bg-sky-600 text-white' : 'bg-slate-800 text-slate-300'}"
          >
            Mezcla
          </button>
          <button
            type="button"
            onclick={() => (audioTrack = 'mic')}
            class="rounded px-2 py-1 {audioTrack === 'mic' ? 'bg-sky-600 text-white' : 'bg-slate-800 text-slate-300'}"
          >
            Mic
          </button>
          <button
            type="button"
            onclick={() => (audioTrack = 'system')}
            class="rounded px-2 py-1 {audioTrack === 'system' ? 'bg-sky-600 text-white' : 'bg-slate-800 text-slate-300'}"
          >
            Sistema
          </button>
        </div>
      {/if}
    </div>
  </header>

  {#if session.status === 'error' || session.error_message}
    <div class="rounded-2xl border border-rose-500/40 bg-rose-500/10 p-4 text-xs text-rose-200">
      <div class="flex flex-wrap items-start justify-between gap-3">
        <div class="flex items-start gap-2.5">
          <AlertCircle class="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <div class="space-y-1">
            <div class="font-semibold text-rose-100">La transcripción no pudo completarse</div>
            <p class="leading-relaxed break-words whitespace-pre-wrap text-rose-200/95">
              {session.error_message || 'Error inesperado durante el procesamiento del audio.'}
            </p>
          </div>
        </div>
        <div class="flex shrink-0 items-center gap-2">
          <button
            type="button"
            onclick={async () => {
              await navigator.clipboard.writeText(session.error_message || '');
              onNotify('Error copiado al portapapeles');
            }}
            class="inline-flex items-center gap-1.5 rounded-lg border border-rose-400/40 bg-rose-950/60 px-2.5 py-1.5 font-medium text-rose-100 hover:bg-rose-900/60"
          >
            <Copy class="h-3.5 w-3.5" />
            Copiar error
          </button>
          {#if onOpenDiagnostics}
            <button
              type="button"
              onclick={onOpenDiagnostics}
              class="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 font-medium text-slate-200 hover:bg-slate-700"
            >
              <Activity class="h-3.5 w-3.5 text-sky-400" />
              Diagnóstico del sistema
            </button>
          {/if}
        </div>
      </div>
    </div>
  {:else if session.warning_message}
    <div class="rounded-2xl border border-amber-500/40 bg-amber-500/10 p-3.5 text-xs text-amber-200">
      <div class="flex flex-wrap items-start justify-between gap-3">
        <div class="flex items-start gap-2.5">
          <AlertTriangle class="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <div class="space-y-0.5">
            <div class="font-semibold text-amber-100">
              Transcripción guardada sin separación automática de hablantes
            </div>
            <p class="leading-relaxed break-words whitespace-pre-wrap text-amber-200/95">
              {session.warning_message}
            </p>
          </div>
        </div>
        {#if onOpenSettings}
          <button
            type="button"
            onclick={onOpenSettings}
            class="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-amber-600 px-3 py-1.5 font-semibold text-white hover:bg-amber-500"
          >
            {#if isHfWarning}
              <KeyRound class="h-3.5 w-3.5" />
              Revisar token HF
            {:else}
              <SlidersHorizontal class="h-3.5 w-3.5" />
              Ajustes de diarización
            {/if}
          </button>
        {/if}
      </div>
    </div>
  {/if}

  <!-- Main Split: Segments + Speaker Customization Sidebar -->
  <div class="grid min-h-0 flex-1 gap-4 lg:grid-cols-[1fr_320px]">
    <!-- Transcript Segments -->
    <div class="flex min-h-0 flex-col rounded-2xl border border-slate-800 bg-slate-900/70">
      <div class="flex items-center gap-2 border-b border-slate-800 px-4 py-2.5">
        <Search class="h-4 w-4 text-slate-400" />
        <input
          type="search"
          bind:value={searchQuery}
          placeholder="Buscar texto o participante..."
          class="w-full bg-transparent text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none"
        />
        <span class="text-xs text-slate-500">{filteredSegments.length} frases</span>
      </div>

      <div class="flex-1 space-y-2 overflow-y-auto p-4">
        {#if filteredSegments.length === 0}
          <p class="py-8 text-center text-sm text-slate-500">No hay segmentos que coincidan.</p>
        {:else}
          {#each filteredSegments as seg}
            {@const spk = speakerMap[seg.speaker_id]}
            {@const palette = speakerPalette(spk?.color_idx ?? 0)}
            {@const isPlaying = currentTime >= seg.start_sec && currentTime <= seg.end_sec}
            <div
              class="group rounded-xl border px-3.5 py-2.5 transition {isPlaying
                ? 'border-sky-500/60 bg-sky-500/10'
                : 'border-slate-800/80 bg-slate-950/40 hover:border-slate-700'}"
            >
              <div class="mb-1 flex flex-wrap items-center justify-between gap-2">
                <div class="flex items-center gap-2">
                  <button
                    type="button"
                    onclick={() => jumpTo(seg.start_sec)}
                    class="inline-flex items-center gap-1 rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-slate-300 hover:bg-sky-600 hover:text-white"
                    title="Reproducir desde aquí"
                  >
                    <Play class="h-2.5 w-2.5 fill-current" />
                    {formatDuration(seg.start_sec)}
                  </button>

                  <select
                    aria-label="Cambiar speaker de este segmento"
                    value={seg.speaker_id}
                    onchange={(e) => handleReassignSegment(seg.id, e.currentTarget.value)}
                    class="rounded-full border px-2 py-0.5 text-xs font-semibold {palette.bg} {palette.text} {palette.border}"
                  >
                    {#each session.speakers as opt}
                      <option value={opt.speaker_id} class="bg-slate-900 text-slate-100">
                        {opt.display_name}
                      </option>
                    {/each}
                  </select>
                </div>

                <button
                  type="button"
                  onclick={() => {
                    editingSegmentId = seg.id;
                    editingSegmentText = seg.text;
                  }}
                  class="opacity-0 transition group-hover:opacity-100 text-slate-400 hover:text-slate-200"
                  title="Editar texto"
                >
                  <Pencil class="h-3.5 w-3.5" />
                </button>
              </div>

              {#if editingSegmentId === seg.id}
                <div class="mt-1 flex gap-2">
                  <input
                    type="text"
                    bind:value={editingSegmentText}
                    onkeydown={(e) => e.key === 'Enter' && saveSegmentText(seg.id)}
                    class="flex-1 rounded-lg border border-sky-500 bg-slate-900 px-2.5 py-1 text-sm text-slate-100"
                  />
                  <button
                    type="button"
                    onclick={() => saveSegmentText(seg.id)}
                    class="rounded-lg bg-sky-600 px-2.5 py-1 text-xs font-medium text-white"
                  >
                    Guardar
                  </button>
                </div>
              {:else}
                <p class="text-sm leading-relaxed text-slate-200">{seg.text}</p>
              {/if}
            </div>
          {/each}
        {/if}
      </div>
    </div>

    <!-- Speaker Renaming & Offset Panel -->
    <aside class="flex min-h-0 flex-col gap-4 overflow-y-auto">
      <div class="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
        <div class="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-100">
          <Users class="h-4 w-4 text-sky-400" />
          <h3>Personalizar Speakers</h3>
        </div>
        <p class="mb-3 text-[11px] text-slate-400">
          Pulsa <strong>Escuchar</strong> para oír una frase de cada speaker y sustituye su identificador por el nombre real.
        </p>

        <div class="space-y-3">
          {#each session.speakers as spk}
            {@const palette = speakerPalette(spk.color_idx)}
            <div class="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
              <div class="mb-2 flex items-center justify-between gap-2">
                <div class="flex items-center gap-2">
                  <span class="h-2.5 w-2.5 rounded-full {palette.dot}"></span>
                  <span class="font-mono text-[11px] text-slate-400">{spk.speaker_id}</span>
                  <span class="text-[11px] text-slate-500">({segmentCountFor(spk.speaker_id)})</span>
                </div>
                <button
                  type="button"
                  onclick={() => playSpeakerSample(spk.speaker_id)}
                  class="inline-flex items-center gap-1 rounded-md bg-slate-800 px-2 py-1 text-[11px] font-medium text-sky-300 hover:bg-slate-700"
                >
                  <Play class="h-2.5 w-2.5 fill-current" />
                  Escuchar
                </button>
              </div>

              <div class="flex gap-1.5">
                <input
                  type="text"
                  bind:value={speakerDrafts[spk.speaker_id]}
                  onkeydown={(e) => e.key === 'Enter' && saveSpeakerName(spk.speaker_id)}
                  placeholder="Ej: Salva"
                  class="min-w-0 flex-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
                />
                <button
                  type="button"
                  onclick={() => saveSpeakerName(spk.speaker_id)}
                  title="Guardar nombre"
                  class="rounded-lg bg-sky-600 px-2.5 py-1.5 text-white hover:bg-sky-500"
                >
                  <Check class="h-3.5 w-3.5" />
                </button>
              </div>

              {#if session.speakers.length > 1}
                <div class="mt-2 flex items-center gap-1.5">
                  <GitMerge class="h-3 w-3 text-slate-500" />
                  <select
                    bind:value={mergeTargets[spk.speaker_id]}
                    class="min-w-0 flex-1 rounded border border-slate-800 bg-slate-900 px-1.5 py-1 text-[11px] text-slate-300"
                  >
                    <option value="">Fusionar con...</option>
                    {#each session.speakers.filter((o) => o.speaker_id !== spk.speaker_id) as other}
                      <option value={other.speaker_id}>{other.display_name}</option>
                    {/each}
                  </select>
                  <button
                    type="button"
                    disabled={!mergeTargets[spk.speaker_id]}
                    onclick={() => handleMerge(spk.speaker_id)}
                    class="rounded bg-slate-800 px-2 py-1 text-[11px] text-slate-300 hover:bg-slate-700 disabled:opacity-40"
                  >
                    Unir
                  </button>
                </div>
              {/if}
            </div>
          {/each}
        </div>
      </div>

      {#if session.mode === 'dual_track'}
        <div class="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <div class="mb-2 flex items-center gap-2 text-xs font-semibold text-slate-200">
            <SlidersHorizontal class="h-3.5 w-3.5 text-violet-400" />
            <span>Offset pista remota</span>
          </div>
          <p class="mb-2.5 text-[11px] text-slate-400">
            Ajusta el desfase entre tu micrófono y la pista del sistema si notas que alguna intervención aparece adelantada o atrasada.
          </p>
          <input
            type="range"
            min="-3000"
            max="3000"
            step="100"
            bind:value={offsetDraft}
            class="mb-2 w-full"
          />
          <div class="flex items-center justify-between gap-2">
            <span class="font-mono text-xs text-slate-300">{offsetDraft} ms</span>
            <button
              type="button"
              onclick={handleApplyOffset}
              class="rounded-lg bg-violet-600 px-3 py-1 text-xs font-medium text-white hover:bg-violet-500"
            >
              Aplicar desfase
            </button>
          </div>
        </div>
      {/if}
    </aside>
  </div>
</div>
