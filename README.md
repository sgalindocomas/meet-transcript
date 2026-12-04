# Meet Transcript — WhisperX Studio

Aplicación de escritorio (Tauri + Svelte 5 + FastAPI + WhisperX) para **grabar, transcribir y diarizar reuniones 100 % en local**, con captura simultánea de micrófono y audio del sistema, autodetección de hardware y exportación a `.txt`, `.md` y `.srt`.

---

## Características principales

- **Grabación segura en disco (16 kHz WAV incremental)** diseñada para reuniones largas sin pérdida de datos:
  - **Altavoces (1 pista)**: mezcla tu micrófono y el audio del sistema sin duplicar eco.
  - **Solo Micrófono**: ideal para reuniones presenciales o dictado.
  - **Auriculares (2 pistas)**: graba tu micrófono y el audio remoto en pistas separadas, etiqueta automáticamente tu voz con tu nombre, diariza únicamente a los participantes remotos y permite ajustar el desfase (`offset_ms`) tras transcribir.
- **Captura de audio nativa por plataforma**:
  - **Linux**: PipeWire / PulseAudio (`pactl` y `parec`).
  - **Windows 10/11**: WASAPI entrada + **WASAPI Loopback** nativo (sin drivers virtuales adicionales).
- **Autodetección de hardware**:
  - Detecta GPU NVIDIA compatible con CUDA (con telemetría en vivo de VRAM, temperatura y consumo vía NVML) y ajusta automáticamente el modelo, `compute_type` y `batch_size`.
  - En equipos sin GPU NVIDIA, cambia automáticamente a modo **CPU (`int8`)**, recomienda un modelo ligero y muestra una advertencia visible de rendimiento.
- **Instalador integrado de primer arranque (`uv`)**:
  - En el primer inicio, si no hay un entorno Python con WhisperX configurado, un asistente paso a paso descarga `uv`, crea un entorno Python 3.11 aislado, instala PyTorch (CUDA o CPU según tu hardware) y WhisperX + FFmpeg embebido sin afectar a tu sistema.
- **Editor interactivo y gestión de hablantes**:
  - Reproducción sincronizada palabra/segmento, renombrado y fusión de speakers, edición de texto, importación de archivos de audio/vídeo y vigilancia opcional de carpeta.

---

## Instalación (Releases)

Descarga el instalador para tu sistema desde la sección **Releases** del repositorio:

| Plataforma | Paquete | Notas |
| :--- | :--- | :--- |
| **Windows 10/11 (x64)** | `*.exe` (NSIS) o `*.msi` | No requiere instalar Python ni FFmpeg previamente. |
| **Linux Fedora (x86_64)** | `*.rpm` | Instalar con `sudo dnf install ./meet-transcript-*.rpm`. Requiere `pulseaudio-utils` (`pactl`/`parec`). |
| **Linux Debian / Ubuntu (amd64)** | `*.deb` | Instalar con `sudo apt install ./meet-transcript_*.deb`. Requiere `pulseaudio-utils` (`pactl`/`parec`). |

### Primer arranque y token de Hugging Face (separación de hablantes)

Al abrir la app por primera vez aparecerá el **asistente de configuración paso a paso**:

1. **Motor WhisperX**: instala automáticamente el entorno local (o detecta un entorno Conda `whisperx` existente).
2. **Token de Hugging Face (PyAnnote)**: necesario para separar automáticamente a varios hablantes (`SPEAKER_00`, `SPEAKER_01`, ...):
   - Crea una cuenta gratuita en [huggingface.co](https://huggingface.co).
   - Acepta las condiciones de uso de estos dos modelos:
     - [`pyannote/speaker-diarization-3.1`](https://huggingface.co/pyannote/speaker-diarization-3.1)
     - [`pyannote/segmentation-3.0`](https://huggingface.co/pyannote/segmentation-3.0)
   - Genera un token tipo **Read** en [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) y pégalo en el asistente (o más adelante en **Ajustes**).
3. **Tutorial rápido**: puedes marcar **"No volver a mostrar"** al finalizar (siempre accesible desde **Ajustes → Abrir asistente inicial**).

---

## Desarrollo local

### Requisitos
- **Node.js** 20+ y `npm`
- **Rust** (toolchain estable vía `rustup`)
- Dependencias de Tauri v2 para tu SO:
  - **Fedora**: `sudo dnf install gcc gcc-c++ webkit2gtk4.1-devel gtk3-devel openssl-devel libappindicator-gtk3-devel librsvg2-devel pulseaudio-utils rpm-build`
  - **Debian / Ubuntu**: `sudo apt install libwebkit2gtk-4.1-dev build-essential curl wget file libxdo-dev libssl-dev libayatana-appindicator3-dev librsvg2-dev pulseaudio-utils`
  - **Windows**: Visual Studio Build Tools (C++), WebView2 y `x86_64-pc-windows-msvc`
- **Python 3.10–3.12** con `whisperx`, `torch` y `python-backend/requirements.txt` (opcional en desarrollo si usas el asistente integrado de primer arranque).

### Comandos

```bash
# Instalar dependencias JS
npm install

# Ejecutar en modo desarrollo (Vite + Tauri)
npm run tauri dev

# Compilar instalador nativo para tu SO actual
npm run tauri build
```

### Verificación y tests

```bash
# Frontend (Svelte / TypeScript)
npm run check && npm run build

# Backend Rust
cd src-tauri && cargo check --all-targets && cargo test

# Backend Python
python3 -m py_compile python-backend/*.py
python3 -m unittest discover -s python-backend/tests -v
```

---

## Publicar una Release automática

El workflow [`.github/workflows/release.yml`](.github/workflows/release.yml) compila en paralelo **Windows (`.exe` y `.msi`)**, **Linux Debian/Ubuntu (`.deb`)** y **Linux Fedora (`.rpm`)**:

- **Cada `push` a `main`**: ejecuta automáticamente los tres builds y actualiza la pre-release `latest` en GitHub Releases con los últimos instaladores.
- **Build manual de prueba**: desde la pestaña **Actions → Build & Release → Run workflow** (genera los instaladores como artefactos descargables).
- **Publicar Release oficial**: crea y sube un tag `v*` (debe coincidir con la versión en `package.json` y `src-tauri/tauri.conf.json`):

```bash
git tag v0.1.0
git push origin v0.1.0
```

Al finalizar los tres builds, GitHub Actions creará automáticamente la Release adjuntando todos los instaladores.

---

## Estructura del proyecto

```text
meet-transcript/
├── .github/workflows/release.yml   # CI/CD: Windows (.exe/.msi), Debian (.deb), Fedora (.rpm) -> Releases
├── python-backend/
│   ├── app.py                      # API FastAPI + WebSocket (/ws) + /hardware
│   ├── config.py                   # Rutas y ajustes multiplataforma (Linux XDG / Windows AppData)
│   ├── db.py                       # SQLite (sesiones, segmentos, speakers, mezcla 2 pistas)
│   ├── exporter.py                 # Exportación a .txt, .md y .srt
│   ├── gpu.py                      # Telemetría NVML / CUDA / CPU-RAM
│   ├── hardware.py                 # Sonda de hardware, FFmpeg y perfilado automático
│   ├── pipeline.py                 # Cola secuencial WhisperX (ASR + align + PyAnnote)
│   └── watcher.py                  # Vigilancia automática de carpeta de entrada
├── src/                            # Frontend Svelte 5 + Tailwind CSS v4
│   ├── App.svelte
│   └── lib/components/
│       ├── GpuMonitor.svelte
│       ├── OnboardingWizard.svelte # Asistente paso a paso + instalador uv
│       ├── QueueView.svelte
│       ├── RecorderView.svelte
│       ├── SettingsDialog.svelte
│       └── TranscriptView.svelte
└── src-tauri/                      # Shell nativo Rust (Tauri v2)
    ├── src/audio.rs                # PipeWire/PulseAudio (Linux) + WASAPI/Loopback (Windows)
    ├── src/backend.rs              # Descubrimiento de Python y ciclo de vida del servidor
    ├── src/setup.rs                # Instalador aislado con uv y verificación previa
    └── tauri.conf.json
```
