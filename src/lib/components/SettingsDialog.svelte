<script lang="ts">
  import { open } from '@tauri-apps/plugin-dialog';
  import { Activity, AlertTriangle, Cpu, Folder, Save, X } from '@lucide/svelte';
  import { backendApi } from '../api';
  import type { AppSettings, GpuStats } from '../types';

  interface Props {
    settings: AppSettings;
    openModal: boolean;
    onClose: () => void;
    onSaved: (updated: AppSettings) => void;
    onOpenOnboarding?: () => void;
    onOpenDiagnostics?: () => void;
    onNotify: (msg: string, isError?: boolean) => void;
  }

  let { settings, openModal, onClose, onSaved, onOpenOnboarding, onOpenDiagnostics, onNotify }: Props = $props();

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
  });
  let saving = $state(false);
  let detecting = $state(false);
  let hardwareInfo = $state<GpuStats | null>(null);

  let clearStoredToken = $state(false);

  $effect(() => {
    if (openModal && dialogEl && !dialogEl.open) {
      draft = { ...settings, hf_token: '' };
      clearStoredToken = false;
      hardwareInfo = null;
      dialogEl.showModal();
      queueMicrotask(() => firstInputEl?.focus());
    } else if (!openModal && dialogEl && dialogEl.open) {
      dialogEl.close();
    }
  });

  function handleDialogClose() {
    if (dialogEl) dialogEl.returnValue = '';
    onClose();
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
    saving = true;
    try {
      const updated = await backendApi.saveSettings({
        ...draft,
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
  aria-labelledby="settings-dialog-title"
  class="m-auto w-full max-w-2xl rounded-2xl p-0 shadow-2xl"
>
  <form onsubmit={handleSave} class="flex max-h-[85vh] flex-col">
    <div class="flex items-center justify-between border-b border-slate-800 px-6 py-4">
      <h1 id="settings-dialog-title" class="text-base font-semibold">Configuración de WhisperX Studio</h1>
      <button
        type="button"
        onclick={onClose}
        aria-label="Cerrar configuración"
        class="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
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

      <!-- HF Token & Python -->
      <div class="grid gap-4 sm:grid-cols-2">
        <div>
          <label for="cfg-hf" class="mb-1 block font-medium text-slate-300">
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
            <label class="mt-1.5 flex cursor-pointer items-center gap-1.5 text-[11px] text-slate-400">
              <input type="checkbox" bind:checked={clearStoredToken} class="rounded" />
              Eliminar token guardado al guardar
            </label>
          {/if}
          <p class="mt-1 text-[10px] text-slate-400">
            Requiere aceptar acceso en <code>pyannote/speaker-diarization-community-1</code> (y permiso <em>Read / gated repos</em>).
          </p>
        </div>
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
              class="inline-flex shrink-0 items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 text-slate-200 hover:bg-slate-700"
            >
              <Folder class="h-3.5 w-3.5" />
            </button>
          </div>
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
          onclick={onClose}
          class="rounded-xl border border-slate-700 bg-slate-800 px-4 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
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
