from __future__ import annotations

import ctypes
import os
import platform
import shutil
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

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
    for candidate in (
        here / exe_name,
        here / "bin" / exe_name,
        here.parent / exe_name,
        Path(sys.executable).resolve().parent / exe_name,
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
    if shutil.which("ffmpeg"):
        return shutil.which("ffmpeg")

    exe = find_ffmpeg()
    if not exe:
        return None

    exe_path = Path(exe).resolve()
    expected_name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"

    if exe_path.name.lower() == expected_name:
        parent = str(exe_path.parent)
    else:
        # imageio-ffmpeg names binaries like ffmpeg-win-x86_64-v7.1.exe; expose as ffmpeg(.exe)
        shim_dir = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "meet-transcript" / "bin"
        shim_dir.mkdir(parents=True, exist_ok=True)
        shim_exe = shim_dir / expected_name
        if not shim_exe.exists() or shim_exe.stat().st_size != exe_path.stat().st_size:
            shutil.copy2(exe_path, shim_exe)
            if sys.platform != "win32":
                shim_exe.chmod(0o755)
        parent = str(shim_dir)
        exe = str(shim_exe)

    current_path = os.environ.get("PATH", "")
    parts = current_path.split(os.pathsep) if current_path else []
    if parent not in parts:
        os.environ["PATH"] = parent + (os.pathsep + current_path if current_path else "")
    return exe


def probe_torch_cuda(force_refresh: bool = False) -> Dict[str, Any]:
    """Probe PyTorch CUDA capabilities once and cache to keep telemetry fast."""
    global _TORCH_PROBE_CACHE
    with _TORCH_PROBE_LOCK:
        if _TORCH_PROBE_CACHE is not None and not force_refresh:
            return dict(_TORCH_PROBE_CACHE)

        info: Dict[str, Any] = {
            "torch_installed": False,
            "cuda_available": False,
            "device_name": "",
            "vram_total_mb": 0,
            "compute_capability": None,
            "rocm": False,
        }
        try:
            import torch

            info["torch_installed"] = True
            info["rocm"] = bool(getattr(torch.version, "hip", None))
            if torch.cuda.is_available():
                info["cuda_available"] = True
                info["device_name"] = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                info["vram_total_mb"] = round(props.total_memory / (1024 * 1024))
                cap = torch.cuda.get_device_capability(0)
                info["compute_capability"] = f"{cap[0]}.{cap[1]}"
        except Exception:
            pass

        _TORCH_PROBE_CACHE = info
        return dict(info)


def compute_recommended_profile(
    *,
    cuda_available: bool,
    vram_total_mb: int,
    compute_capability: Optional[str],
    ram_total_mb: int,
    cpu_cores: int,
) -> Dict[str, Any]:
    """Compute recommended WhisperX parameters based on detected hardware."""
    cpu_threads = max(1, min(cpu_cores, 16))
    ram_gb = ram_total_mb / 1024.0 if ram_total_mb else 0.0

    if cuda_available:
        vram_gb = vram_total_mb / 1024.0 if vram_total_mb else 0.0
        sm_major = 8
        if compute_capability and "." in compute_capability:
            try:
                sm_major = int(compute_capability.split(".", 1)[0])
            except ValueError:
                sm_major = 8

        supports_fp16 = sm_major >= 7
        if vram_gb >= 10.0 and supports_fp16:
            return {
                "device": "cuda",
                "model": "large-v3",
                "compute_type": "float16",
                "batch_size": 16,
                "cpu_threads": cpu_threads,
                "reason": f"GPU CUDA con {vram_gb:.1f} GB VRAM -> large-v3 en float16 (batch 16)",
            }
        if vram_gb >= 6.0 and supports_fp16:
            return {
                "device": "cuda",
                "model": "large-v3-turbo",
                "compute_type": "float16",
                "batch_size": 8,
                "cpu_threads": cpu_threads,
                "reason": f"GPU CUDA con {vram_gb:.1f} GB VRAM -> large-v3-turbo en float16 (batch 8)",
            }
        if vram_gb >= 4.0:
            ct = "int8_float16" if supports_fp16 else "int8"
            return {
                "device": "cuda",
                "model": "medium",
                "compute_type": ct,
                "batch_size": 4,
                "cpu_threads": cpu_threads,
                "reason": f"GPU CUDA con {vram_gb:.1f} GB VRAM -> medium en {ct} (batch 4)",
            }
        return {
            "device": "cuda",
            "model": "small",
            "compute_type": "int8",
            "batch_size": 2,
            "cpu_threads": cpu_threads,
            "reason": f"GPU CUDA limitada ({vram_gb:.1f} GB VRAM) -> small en int8 (batch 2)",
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
    if not ffmpeg_available:
        return "No se encontró ffmpeg en el sistema. Es necesario para decodificar audios."
    return None
