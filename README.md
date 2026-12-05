# Meet Transcript — WhisperX Studio

Aplicación de escritorio (Tauri + Svelte 5 + FastAPI + WhisperX) para **grabar, transcribir y diarizar reuniones 100 % en local**, con captura simultánea de micrófono y audio del sistema, autodetección de hardware, autodiagnóstico de problemas y exportación a `.txt`, `.md` y `.srt`.

---

## Características principales

- **Grabación segura en disco (16 kHz WAV incremental)** diseñada para reuniones largas sin pérdida de datos:
  - **Altavoces (1 pista)**: mezcla tu micrófono y el audio del sistema sin duplicar eco.
  - **Solo Micrófono**: ideal para reuniones presenciales o dictado.
  - **Auriculares (2 pistas)**: graba tu micrófono y el audio remoto en pistas separadas, etiqueta automáticamente tu voz con tu nombre, diariza únicamente a los participantes remotos y permite ajustar el desfase (`offset_ms`) tras transcribir.
- **Captura de audio nativa por plataforma (con detección de cortes en vivo)**:
  - **Linux**: PipeWire / PulseAudio (`pactl` y `parec`).
  - **Windows 10/11**: WASAPI entrada + **WASAPI Loopback** nativo (sin drivers virtuales adicionales).
- **Autodetección de hardware**:
  - Detecta GPU NVIDIA compatible con CUDA (con telemetría en vivo de VRAM, temperatura y consumo vía NVML) y ajusta automáticamente el modelo, `compute_type` y `batch_size`.
  - En equipos sin GPU NVIDIA, cambia automáticamente a modo **CPU (`int8`)**, recomienda un modelo ligero y muestra una advertencia visible de rendimiento.
- **Instalador integrado de primer arranque (`uv`)**:
  - En el primer inicio, si no hay un entorno Python con WhisperX configurado, un asistente paso a paso descarga `uv`, crea un entorno Python 3.11 aislado, instala PyTorch (CUDA o CPU según tu hardware mediante `--torch-backend`) y WhisperX + FFmpeg embebido sin afectar a tu sistema.
- **Autodiagnóstico del sistema y degradación resiliente**:
  - Panel integrado **Diagnóstico del sistema** que verifica librerías del SO (VC++ Redistributable en Windows, `pulseaudio-utils` en Linux), dispositivos de audio, espacio en disco, GPU/drivers, entorno Python/WhisperX y FFmpeg, con un botón para **copiar un informe completo** sin exponer credenciales.
  - Si falla únicamente la diarización de hablantes (por ejemplo, un token de Hugging Face inválido o sin permisos aceptados), **conserva la transcripción completada** e informa claramente del problema para no perder nunca una reunión.

---

## Instalación (Releases)

Descarga el instalador para tu sistema desde la sección **Releases** del repositorio:

| Plataforma | Paquete | Notas de instalación |
| :--- | :--- | :--- |
| **Windows 10/11 (x64)** | `meet-transcript_*_x64-setup.exe` (NSIS) o `.msi` | No requiere instalar Python ni FFmpeg previamente. Requiere **Microsoft Visual C++ 2015–2022 Redistributable (x64)** (preinstalado en la mayoría de PCs; si falta, el asistente te avisará con el enlace directo). |
| **Linux Debian / Ubuntu (amd64)** | `meet-transcript_*_amd64.deb` | Instalar con `sudo apt install ./meet-transcript_*_amd64.deb` (instala automáticamente `pulseaudio-utils`, `tar` y `ca-certificates`). |
| **Linux Fedora (x86_64)** | `meet-transcript-*-1.x86_64.rpm` | Instalar con `sudo dnf install ./meet-transcript-*.rpm` (instala automáticamente `pulseaudio-utils`, `tar` y `ca-certificates`). |
| **Linux Universal (AppImage)** | `meet-transcript_*_amd64.AppImage` | Dar permisos (`chmod +x meet-transcript_*.AppImage`) y ejecutar. Asegúrate de tener `pulseaudio-utils` (`pactl`/`parec`) y `libfuse2` en tu distribución. |

### Primer arranque y token de Hugging Face (separación de hablantes)

Al abrir la app por primera vez aparecerá el **asistente de configuración paso a paso**:

1. **Motor WhisperX**: comprueba los requisitos del sistema e instala automáticamente el entorno local (o detecta un entorno Conda `whisperx` funcional existente).
2. **Token de Hugging Face (PyAnnote)**: necesario para separar automáticamente a varios hablantes (`SPEAKER_00`, `SPEAKER_01`, ...):
   - Crea una cuenta gratuita en [huggingface.co](https://huggingface.co).
   - Acepta las condiciones de uso de estos modelos:
     - [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1) *(modelo principal en WhisperX / PyAnnote 4.x)*
     - [`pyannote/speaker-diarization-3.1`](https://huggingface.co/pyannote/speaker-diarization-3.1) y [`pyannote/segmentation-3.0`](https://huggingface.co/pyannote/segmentation-3.0) *(respaldo automático)*
   - Genera un token tipo **Read** en [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) (si eliges un token *Fine-grained*, marca *Read access to contents of all public gated repos you can access*) y pégalo en el asistente o en **Ajustes**.
   - *Nota*: si omites el token o este falla, la app seguirá transcribiendo con normalidad sin separación multi-hablante y te mostrará un aviso explicativo.
3. **Tutorial rápido**: puedes marcar **"No volver a mostrar"** al finalizar (siempre accesible desde **Ajustes → Abrir asistente inicial**).

### Solución de problemas y Diagnóstico

Si encuentras cualquier incidencia al instalar, grabar o transcribir:
- Abre **Ajustes → Diagnóstico del sistema** (también accesible desde la pantalla de inicio si el servidor no arranca o desde el asistente de instalación).
- Revisa los indicadores de cada componente (**SO/Librerías**, **Audio**, **Disco**, **GPU/CUDA**, **Python/WhisperX**, **FFmpeg**) y sigue el comando o enlace sugerido.
- Pulsa **Copiar informe de diagnóstico** para obtener un resumen técnico completo listo para compartir (los tokens privados nunca se incluyen).

---

## Desarrollo local

### Requisitos
- **Node.js** 20+ y `npm`
- **Rust** (toolchain estable vía `rustup`)
- Dependencias de Tauri v2 para tu SO:
  - **Fedora**: `sudo dnf install gcc gcc-c++ webkit2gtk4.1-devel gtk3-devel openssl-devel libappindicator-gtk3-devel librsvg2-devel pulseaudio-utils rpm-build`
  - **Debian / Ubuntu**: `sudo apt install libwebkit2gtk-4.1-dev build-essential curl wget file libxdo-dev libssl-dev libayatana-appindicator3-dev librsvg2-dev libfuse2 patchelf xdg-utils pulseaudio-utils`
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

El workflow [`.github/workflows/release.yml`](.github/workflows/release.yml) ejecuta los tests y compila en paralelo **Windows (`.exe` y `.msi`)**, **Linux Debian/Ubuntu (`.deb` y `.AppImage`)** y **Linux Fedora (`.rpm`)**:

- **Cada `push` a `main`**: ejecuta automáticamente los builds y actualiza la pre-release `latest` en GitHub Releases con los últimos instaladores.
- **Build manual de prueba**: desde la pestaña **Actions → Build & Release → Run workflow** (genera los instaladores como artefactos descargables).
- **Publicar Release oficial**: crea y sube un tag `v*` (debe coincidir con la versión en `package.json`, `src-tauri/Cargo.toml` y `src-tauri/tauri.conf.json`):

```bash
git tag v0.1.0
git push origin v0.1.0
```

---

## Estructura del proyecto

```text
meet-transcript/
├── .github/workflows/release.yml   # CI/CD: Windows (.exe/.msi), Linux (.deb/.AppImage/.rpm) -> Releases
├── python-backend/
│   ├── app.py                      # API FastAPI + WebSocket (/ws) + /hardware
│   ├── config.py                   # Rutas y ajustes multiplataforma (Linux XDG / Windows AppData)
│   ├── db.py                       # SQLite (sesiones, segmentos, speakers, avisos, mezcla 2 pistas)
│   ├── exporter.py                 # Exportación a .txt, .md y .srt
│   ├── gpu.py                      # Telemetría NVML / CUDA / CPU-RAM
│   ├── hardware.py                 # Sonda de hardware, rutas nativas DLL/FFmpeg y perfilado
│   ├── pipeline.py                 # Cola secuencial WhisperX con diarización resiliente
│   └── watcher.py                  # Vigilancia automática de carpeta de entrada
├── src/                            # Frontend Svelte 5 + Tailwind CSS v4
│   ├── App.svelte
│   └── lib/components/
│       ├── DiagnosticsModal.svelte # Panel de autodiagnóstico e informe copiable
│       ├── GpuMonitor.svelte
│       ├── OnboardingWizard.svelte # Asistente paso a paso + instalador uv
│       ├── QueueView.svelte
│       ├── RecorderView.svelte
│       ├── SettingsDialog.svelte
│       └── TranscriptView.svelte
└── src-tauri/                      # Shell nativo Rust (Tauri v2)
    ├── src/audio.rs                # PipeWire/PulseAudio (Linux) + WASAPI/Loopback (Windows)
    ├── src/backend.rs              # Descubrimiento de Python, puerto dinámico y servidor
    ├── src/setup.rs                # Diagnóstico del sistema e instalador aislado con uv
    └── tauri.conf.json
```
