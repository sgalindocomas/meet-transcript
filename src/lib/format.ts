export function formatDuration(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds || 0));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) {
    return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  }
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

export function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return '0 MB';
  const mb = bytes / (1024 * 1024);
  if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
  return `${mb.toFixed(1)} MB`;
}

export function formatDateShort(iso: string): string {
  try {
    const d = new Date(iso);
    return d.toLocaleString('es-ES', {
      day: '2-digit',
      month: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return iso.slice(0, 16);
  }
}

export function defaultMeetingTitle(): string {
  const now = new Date();
  const dd = String(now.getDate()).padStart(2, '0');
  const mm = String(now.getMonth() + 1).padStart(2, '0');
  const hh = String(now.getHours()).padStart(2, '0');
  const min = String(now.getMinutes()).padStart(2, '0');
  return `Reunion_${dd}-${mm}_${hh}-${min}`;
}

const SPEAKER_COLORS = [
  { bg: 'bg-sky-500/15', text: 'text-sky-400', border: 'border-sky-500/40', dot: 'bg-sky-400' },
  { bg: 'bg-emerald-500/15', text: 'text-emerald-400', border: 'border-emerald-500/40', dot: 'bg-emerald-400' },
  { bg: 'bg-amber-500/15', text: 'text-amber-400', border: 'border-amber-500/40', dot: 'bg-amber-400' },
  { bg: 'bg-violet-500/15', text: 'text-violet-400', border: 'border-violet-500/40', dot: 'bg-violet-400' },
  { bg: 'bg-rose-500/15', text: 'text-rose-400', border: 'border-rose-500/40', dot: 'bg-rose-400' },
  { bg: 'bg-cyan-500/15', text: 'text-cyan-400', border: 'border-cyan-500/40', dot: 'bg-cyan-400' },
  { bg: 'bg-orange-500/15', text: 'text-orange-400', border: 'border-orange-500/40', dot: 'bg-orange-400' },
  { bg: 'bg-fuchsia-500/15', text: 'text-fuchsia-400', border: 'border-fuchsia-500/40', dot: 'bg-fuchsia-400' },
];

export function speakerPalette(colorIdx: number) {
  return SPEAKER_COLORS[Math.abs(colorIdx) % SPEAKER_COLORS.length];
}

const RECORDING_MODE_LABELS: Record<string, string> = {
  mixed_single: 'Llamada sin auriculares (1 pista)',
  dual_track: 'Llamada con auriculares (2 pistas)',
  mic_only: 'Solo micrófono',
  imported: 'Audio importado',
};

export function formatRecordingMode(mode: string): string {
  return RECORDING_MODE_LABELS[mode] ?? mode;
}
