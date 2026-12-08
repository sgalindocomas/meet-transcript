from __future__ import annotations

import ctypes
import os
import platform
import shutil
import site
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import pynvml  # provided by nvidia-ml-py
except Exception:
    pynvml = None

try:
    import psutil
except Exception:
    psutil = None


_TORCH_PROBE_LOCK = threading.Lock()
_TORCH_PROBE_CACHE: Optional[Dict[str, Any]] = None
_RUNTIME_CONFIGURED = False
_DLL_DIR_HANDLES: List[Any] = []


def _candidate_site_packages() -> List[Path]:
    dirs: List[Path] = []
    try:
        for p in site.getsitepackages():
            path = Path(p)
            if path.is_dir() and path not in dirs:
                dirs.append(path)
    except Exception:
        pass

    for entry in sys.path:
        if not entry:
            continue
        p = Path(entry)
        if p.name == "site-packages" and p.is_dir() and p not in dirs:
            dirs.append(p)

    exe_dir = Path(sys.executable).resolve().parent
    for rel in (
        exe_dir / "Lib" / "site-packages",
        exe_dir.parent / "Lib" / "site-packages",
    ):
        if rel.is_dir() and rel not in dirs:
            dirs.append(rel)

    return dirs


def _install_windows_no_window_popen() -> None:
    """Prevent child console tools (such as ffmpeg invoked by whisperx) from flashing black windows on Windows."""
    if sys.platform != "win32":
        return
    if getattr(subprocess.Popen, "_meet_transcript_patched", False):
        return

    orig_popen = subprocess.Popen
    create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

    class _QuietPopen(orig_popen):  # type: ignore[misc, valid-type]
        _meet_transcript_patched = True

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            if "creationflags" not in kwargs or kwargs["creationflags"] == 0:
                kwargs["creationflags"] = create_no_window
            super().__init__(*args, **kwargs)

    subprocess.Popen = _QuietPopen  # type: ignore[misc]


def configure_native_runtime_paths() -> List[str]:
    """Expose PyTorch/NVIDIA/Conda native DLL directories on PATH so ctranslate2 and torchaudio load cleanly."""
    global _RUNTIME_CONFIGURED
    added: List[str] = []

    if sys.platform == "win32":
        _install_windows_no_window_popen()
        try:
            # Suppress blocking Windows modal dialogs (e.g. missing DLL entry point popups)
            # so Python raises OSError/ImportError cleanly instead of hanging background workers.
            ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)
        except Exception:
            pass

    candidate_bins: List[Path] = []
    exe_dir = Path(sys.executable).resolve().parent
    env_root = exe_dir.parent if exe_dir.name.lower() in ("scripts", "bin") else exe_dir

    if sys.platform == "win32":
        for conda_sub in (
            env_root / "Library" / "bin",
            env_root / "Library" / "usr" / "bin",
            env_root / "Scripts",
            env_root / "bin",
            Path(r"C:\Program Files\NVIDIA Corporation\NVSMI"),
        ):
            if conda_sub.is_dir():
                candidate_bins.append(conda_sub)

    for sp in _candidate_site_packages():
        torch_lib = sp / "torch" / "lib"
        if torch_lib.is_dir():
            candidate_bins.append(torch_lib)
        nvidia_root = sp / "nvidia"
        if nvidia_root.is_dir():
            sub_name = "bin" if sys.platform == "win32" else "lib"
            for pkg_dir in nvidia_root.iterdir():
                target = pkg_dir / sub_name
                if target.is_dir():
                    candidate_bins.append(target)

    current_path = os.environ.get("PATH", "")
    path_parts = [p for p in current_path.split(os.pathsep) if p]
    norm_existing = {os.path.normcase(os.path.normpath(p)) for p in path_parts}

    prepend: List[str] = []
    add_dll_dir = getattr(os, "add_dll_directory", None)

    for folder in candidate_bins:
        folder_str = str(folder)
        norm = os.path.normcase(os.path.normpath(folder_str))
        if norm not in norm_existing:
            prepend.append(folder_str)
            norm_existing.add(norm)
            added.append(folder_str)
        if sys.platform == "win32" and callable(add_dll_dir) and not _RUNTIME_CONFIGURED:
            try:
                _DLL_DIR_HANDLES.append(add_dll_dir(folder_str))
            except Exception:
                pass

    if prepend:
        os.environ["PATH"] = os.pathsep.join(prepend + path_parts)

    _RUNTIME_CONFIGURED = True
    return added


def _read_linux_cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                _, val = line.split(":", 1)
                if val.strip():
                    return val.strip()
    except Exception:
        pass
    return ""


def _read_windows_cpu_name() -> str:
    if sys.platform != "win32":
        return ""
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(val).strip()
    except Exception:
        return ""


def get_cpu_name() -> str:
    if sys.platform.startswith("linux"):
        name = _read_linux_cpu_name()
        if name:
            return name
    elif sys.platform == "win32":
        name = _read_windows_cpu_name()
        if name:
            return name
    return platform.processor() or platform.machine() or "CPU"


def get_cpu_counts() -> Tuple[int, int]:
    logical = os.cpu_count() or 2
    physical = None
    if psutil is not None:
        try:
            physical = psutil.cpu_count(logical=False)
        except Exception:
            physical = None
    if not physical or physical < 1:
        physical = max(1, logical // 2) if logical > 1 else 1
    return int(physical), int(logical)


def get_memory_info_mb() -> Tuple[int, int, float]:
    """Return (used_mb, total_mb, pct) using psutil with stdlib OS fallbacks."""
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            total_mb = round(vm.total / (1024 * 1024))
            used_mb = round((vm.total - vm.available) / (1024 * 1024))
            pct = round(float(vm.percent), 1)
            return used_mb, total_mb, pct
        except Exception:
            pass

    if sys.platform.startswith("linux"):
        try:
            info: Dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split(":")
                if len(parts) == 2:
                    num_str = parts[1].strip().split()[0]
                    info[parts[0]] = int(num_str)
            total_kb = info.get("MemTotal", 0)
            avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
            if total_kb > 0:
                used_kb = max(0, total_kb - avail_kb)
                return (
                    round(used_kb / 1024),
                    round(total_kb / 1024),
                    round((used_kb / total_kb) * 100.0, 1),
                )
        except Exception:
            pass

    if sys.platform == "win32":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_mb = round(stat.ullTotalPhys / (1024 * 1024))
                used_mb = round((stat.ullTotalPhys - stat.ullAvailPhys) / (1024 * 1024))
                pct = round((used_mb / total_mb) * 100.0, 1) if total_mb else 0.0
                return used_mb, total_mb, pct
        except Exception:
            pass

    return 0, 0, 0.0


def find_ffmpeg() -> Optional[str]:
    """Locate ffmpeg executable on PATH, bundled next to backend, or via imageio-ffmpeg."""
    exe_name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path

    here = Path(__file__).resolve().parent
    exe_parent = Path(sys.executable).resolve().parent
    for candidate in (
        here / exe_name,
        here / "bin" / exe_name,
        here.parent / exe_name,
        exe_parent / exe_name,
        exe_parent / "Library" / "bin" / exe_name,
    ):
        if candidate.exists():
            return str(candidate)

    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass

    return None


def ensure_ffmpeg_in_path() -> Optional[str]:
    """Ensure an executable literally named ffmpeg / ffmpeg.exe is reachable on PATH."""
    existing = shutil.which("ffmpeg")
    if existing:
        return existing

    exe = find_ffmpeg()
    if not exe:
        return None

    exe_path = Path(exe).resolve()
    expected_name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"

    if exe_path.name.lower() == expected_name:
        parent = str(exe_path.parent)
    else:
        # imageio-ffmpeg names binaries like ffmpeg-win-x86_64-v7.1.exe; expose as ffmpeg(.exe)
        base_cache = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
        shim_dir = base_cache / "meet-transcript" / "bin"
        shim_dir.mkdir(parents=True, exist_ok=True)
        shim_exe = shim_dir / expected_name
        try:
            needs_copy = not shim_exe.exists() or shim_exe.stat().st_size != exe_path.stat().st_size
            if needs_copy:
                tmp_shim = shim_dir / f".{expected_name}.{os.getpid()}.tmp"
                shutil.copy2(exe_path, tmp_shim)
                if sys.platform != "win32":
                    tmp_shim.chmod(0o755)
                os.replace(tmp_shim, shim_exe)
        except PermissionError:
            # On Windows, if another ffmpeg shim instance is currently executing, keep using existing shim_exe
            if not shim_exe.exists():
                raise
        parent = str(shim_dir)
        exe = str(shim_exe)

    current_path = os.environ.get("PATH", "")
    parts = current_path.split(os.pathsep) if current_path else []
    if parent not in parts:
        os.environ["PATH"] = parent + (os.pathsep + current_path if current_path else "")
    return exe


def _parse_version_tuple(raw: Optional[str]) -> Optional[Tuple[int, ...]]:
    if not raw:
        return None
    parts: List[int] = []
    for seg in str(raw).split("+", 1)[0].split("."):
        digits = "".join(ch for ch in seg if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) if parts else None


def _pick_supported_compute_type(preferred: str, supported: Optional[Sequence[str]]) -> str:
    if not supported:
        return preferred
    avail = {str(x).strip().lower() for x in supported if str(x).strip()}
    if not avail or preferred in avail:
        return preferred
    for cand in ("float16", "int8_float16", "int8", "float32"):
        if cand in avail:
            return cand
    return preferred


def probe_torch_cuda(force_refresh: bool = False) -> Dict[str, Any]:
    """Probe PyTorch + CTranslate2 CUDA capabilities once and cache to keep telemetry fast."""
    global _TORCH_PROBE_CACHE
    with _TORCH_PROBE_LOCK:
        if _TORCH_PROBE_CACHE is not None and not force_refresh:
            return dict(_TORCH_PROBE_CACHE)

        configure_native_runtime_paths()
        info: Dict[str, Any] = {
            "torch_installed": False,
            "cuda_available": False,
            "torch_cuda_version": None,
            "cuda_error": None,
            "device_name": "",
            "vram_total_mb": 0,
            "compute_capability": None,
            "rocm": False,
            "ctranslate2_cuda_ok": False,
            "ctranslate2_compute_types": [],
            "faster_whisper_version": None,
            "whisperx_version": None,
        }
        try:
            import importlib.metadata as _ilm

            for key, dist_name in (
                ("faster_whisper_version", "faster-whisper"),
                ("whisperx_version", "whisperx"),
            ):
                try:
                    info[key] = _ilm.version(dist_name)
                except Exception:
                    pass
        except Exception:
            pass

        try:
            import torch

            info["torch_installed"] = True
            info["torch_cuda_version"] = getattr(torch.version, "cuda", None)
            info["rocm"] = bool(getattr(torch.version, "hip", None))
            if torch.cuda.is_available():
                info["device_name"] = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                info["vram_total_mb"] = round(props.total_memory / (1024 * 1024))
                cap = torch.cuda.get_device_capability(0)
                info["compute_capability"] = f"{cap[0]}.{cap[1]}"
                try:
                    _probe_tensor = torch.zeros(1, device="cuda")
                    _ = (_probe_tensor + 1).item()
                    info["cuda_available"] = True
                except Exception as kernel_exc:
                    info["cuda_available"] = False
                    info["cuda_error"] = str(kernel_exc)
        except Exception:
            pass

        if info["cuda_available"]:
            try:
                import ctranslate2

                ct_count = int(ctranslate2.get_cuda_device_count())
                if ct_count <= 0:
                    info["ctranslate2_cuda_ok"] = False
                    info["cuda_available"] = False
                    info["cuda_error"] = (
                        info["cuda_error"]
                        or "CTranslate2 no detectó dispositivos CUDA activos."
                    )
                else:
                    ctypes_cuda = sorted(ctranslate2.get_supported_compute_types("cuda"))
                    info["ctranslate2_compute_types"] = ctypes_cuda
                    info["ctranslate2_cuda_ok"] = bool(ctypes_cuda)
                    if not ctypes_cuda:
                        info["cuda_available"] = False
                        info["cuda_error"] = (
                            info["cuda_error"]
                            or "CTranslate2 no reportó tipos de cómputo CUDA compatibles."
                        )
            except ModuleNotFoundError:
                info["ctranslate2_cuda_ok"] = True
            except Exception as ct_exc:
                info["ctranslate2_cuda_ok"] = False
                info["cuda_available"] = False
                info["cuda_error"] = str(ct_exc)

        _TORCH_PROBE_CACHE = info
        return dict(info)


def compute_recommended_profile(
    *,
    cuda_available: bool,
    vram_total_mb: int,
    compute_capability: Optional[str],
    ram_total_mb: int,
    cpu_cores: int,
    supported_compute_types: Optional[Sequence[str]] = None,
    faster_whisper_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute recommended WhisperX parameters based on detected hardware and runtime capabilities."""
    cpu_threads = max(1, min(cpu_cores, 16))
    ram_gb = ram_total_mb / 1024.0 if ram_total_mb else 0.0

    fw_ver = _parse_version_tuple(faster_whisper_version)
    supports_turbo = fw_ver is None or fw_ver >= (1, 1, 0)

    if cuda_available:
        vram_gb = vram_total_mb / 1024.0 if vram_total_mb else 0.0
        sm_major = 8
        if compute_capability and "." in compute_capability:
            try:
                sm_major = int(compute_capability.split(".", 1)[0])
            except ValueError:
                sm_major = 8

        supports_fp16 = sm_major >= 7
        is_blackwell_or_newer = sm_major >= 10
        if vram_gb >= 10.0 and supports_fp16:
            ct = _pick_supported_compute_type("float16", supported_compute_types)
            return {
                "device": "cuda",
                "model": "large-v3",
                "compute_type": ct,
                "batch_size": 16,
                "cpu_threads": cpu_threads,
                "reason": f"GPU CUDA con {vram_gb:.1f} GB VRAM -> large-v3 en {ct} (batch 16)",
            }
        if vram_gb >= 6.0 and supports_fp16:
            ct = _pick_supported_compute_type("float16", supported_compute_types)
            model_name = "large-v3-turbo" if supports_turbo else "medium"
            return {
                "device": "cuda",
                "model": model_name,
                "compute_type": ct,
                "batch_size": 8,
                "cpu_threads": cpu_threads,
                "reason": f"GPU CUDA con {vram_gb:.1f} GB VRAM -> {model_name} en {ct} (batch 8)",
            }
        if vram_gb >= 4.0:
            # Avoid int8 / int8_float16 on Blackwell (sm_100/sm_120) where older CTranslate2 cublas paths may reject int8
            preferred_ct = "float16" if is_blackwell_or_newer else ("int8_float16" if supports_fp16 else "int8")
            ct = _pick_supported_compute_type(preferred_ct, supported_compute_types)
            return {
                "device": "cuda",
                "model": "medium",
                "compute_type": ct,
                "batch_size": 4,
                "cpu_threads": cpu_threads,
                "reason": f"GPU CUDA con {vram_gb:.1f} GB VRAM -> medium en {ct} (batch 4)",
            }
        small_pref = "float16" if is_blackwell_or_newer else "int8"
        small_ct = _pick_supported_compute_type(small_pref, supported_compute_types)
        return {
            "device": "cuda",
            "model": "small",
            "compute_type": small_ct,
            "batch_size": 2,
            "cpu_threads": cpu_threads,
            "reason": f"GPU CUDA limitada ({vram_gb:.1f} GB VRAM) -> small en {small_ct} (batch 2)",
        }

    # CPU-only fallback
    if ram_gb >= 16.0 and cpu_cores >= 6:
        return {
            "device": "cpu",
            "model": "medium",
            "compute_type": "int8",
            "batch_size": 4,
            "cpu_threads": cpu_threads,
            "reason": f"Sin GPU CUDA ({cpu_cores} núcleos, {ram_gb:.0f} GB RAM) -> medium en CPU int8",
        }
    return {
        "device": "cpu",
        "model": "small",
        "compute_type": "int8",
        "batch_size": 2,
        "cpu_threads": cpu_threads,
        "reason": f"Sin GPU CUDA ({cpu_cores} núcleos) -> small en CPU int8",
    }


def build_no_gpu_warning(backend: str, vram_total_mb: int, ffmpeg_available: bool) -> Optional[str]:
    if not ffmpeg_available:
        return "No se encontró ffmpeg en el sistema. Es necesario para decodificar audios."
    if backend == "cpu":
        return (
            "No se ha detectado una GPU NVIDIA con CUDA. La transcripción se ejecutará en CPU "
            "y puede ir muy lenta (se recomienda usar el modelo 'small' o 'medium')."
        )
    if vram_total_mb and vram_total_mb < 3500:
        return (
            f"GPU con poca VRAM ({round(vram_total_mb / 1024.0, 1)} GB). "
            "Se recomienda el modelo 'small' en int8 para evitar falta de memoria."
        )
    return None
