from __future__ import annotations

import platform
from typing import Any, Dict, Optional

from hardware import (
    build_no_gpu_warning,
    compute_recommended_profile,
    find_ffmpeg,
    get_cpu_counts,
    get_cpu_name,
    get_memory_info_mb,
    probe_torch_cuda,
)

try:
    import pynvml  # provided by nvidia-ml-py
except Exception:
    pynvml = None


class GpuMonitor:
    """Reads live NVIDIA GPU metrics via NVML (with torch.cuda + CPU/RAM hardware detection)."""

    def __init__(self) -> None:
        self._initialized = False
        self._handle = None
        self._driver_version = ""
        self._cpu_name = get_cpu_name()
        self._cpu_cores, self._cpu_threads = get_cpu_counts()
        self._ffmpeg_path: Optional[str] = find_ffmpeg()
        self._try_init()

    def _try_init(self) -> None:
        if pynvml is None:
            return
        try:
            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
            if count > 0:
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                drv = pynvml.nvmlSystemGetDriverVersion()
                self._driver_version = drv.decode("utf-8") if isinstance(drv, bytes) else str(drv)
                self._initialized = True
        except Exception:
            self._initialized = False
            self._handle = None

    def snapshot(self) -> Dict[str, Any]:
        if not self._initialized or self._handle is None:
            self._try_init()

        ram_used_mb, ram_total_mb, ram_pct = get_memory_info_mb()
        torch_info = probe_torch_cuda()
        if not self._ffmpeg_path:
            self._ffmpeg_path = find_ffmpeg()
        ffmpeg_available = bool(self._ffmpeg_path)

        # 1. Primary path: Live NVML telemetry (NVIDIA GPU on Linux/Windows)
        if self._initialized and self._handle is not None:
            try:
                name_raw = pynvml.nvmlDeviceGetName(self._handle)
                name = name_raw.decode("utf-8") if isinstance(name_raw, bytes) else str(name_raw)
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                temp = pynvml.nvmlDeviceGetTemperature(self._handle, pynvml.NVML_TEMPERATURE_GPU)

                power_w = 0.0
                power_limit_w = 0.0
                try:
                    power_w = round(pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0, 1)
                    power_limit_w = round(pynvml.nvmlDeviceGetEnforcedPowerLimit(self._handle) / 1000.0, 1)
                except Exception:
                    pass

                used_mb = round(mem.used / (1024 * 1024))
                total_mb = round(mem.total / (1024 * 1024))
                mem_pct = round((mem.used / mem.total) * 100.0, 1) if mem.total else 0.0

                cuda_ok = torch_info["cuda_available"] if torch_info["torch_installed"] else True
                backend = "cuda" if cuda_ok else "cpu"
                compute_cap = torch_info["compute_capability"]
                if not compute_cap and hasattr(pynvml, "nvmlDeviceGetCudaComputeCapability"):
                    try:
                        maj, min_v = pynvml.nvmlDeviceGetCudaComputeCapability(self._handle)
                        compute_cap = f"{maj}.{min_v}"
                    except Exception:
                        pass

                recommended = compute_recommended_profile(
                    cuda_available=cuda_ok,
                    vram_total_mb=total_mb,
                    compute_capability=compute_cap,
                    ram_total_mb=ram_total_mb,
                    cpu_cores=self._cpu_cores,
                    supported_compute_types=torch_info.get("ctranslate2_compute_types"),
                    faster_whisper_version=torch_info.get("faster_whisper_version"),
                )
                warning = build_no_gpu_warning(backend, total_mb, ffmpeg_available)
                if torch_info["torch_installed"] and not torch_info["cuda_available"]:
                    cuda_err = str(torch_info.get("cuda_error") or "").lower()
                    if "no kernel image" in cuda_err or "not compatible" in cuda_err:
                        warning = (
                            f"GPU {name} detectada, pero la versión actual de PyTorch no incluye kernels para su arquitectura "
                            f"(sm_{compute_cap.replace('.', '') if compute_cap else 'nueva'}). "
                            "Se usará CPU temporalmente; pulsa 'Activar CUDA' para actualizar PyTorch a CUDA 12.8+."
                        )
                    else:
                        warning = (
                            f"GPU {name} detectada en el sistema, pero PyTorch está instalado sin soporte CUDA activo. "
                            "La transcripción se ejecutará lenta en CPU hasta pulsar 'Activar CUDA'."
                        )

                return {
                    "available": True,
                    "nvml_available": True,
                    "cuda_available": cuda_ok,
                    "backend": backend,
                    "name": name,
                    "driver_version": self._driver_version,
                    "compute_capability": compute_cap,
                    "memory_used_mb": used_mb,
                    "memory_total_mb": total_mb,
                    "memory_pct": mem_pct,
                    "gpu_util_pct": int(util.gpu),
                    "memory_util_pct": int(util.memory),
                    "temperature_c": int(temp),
                    "power_w": power_w,
                    "power_limit_w": power_limit_w,
                    "os": platform.system(),
                    "arch": platform.machine(),
                    "cpu_name": self._cpu_name,
                    "cpu_cores": self._cpu_cores,
                    "cpu_threads": self._cpu_threads,
                    "ram_used_mb": ram_used_mb,
                    "ram_total_mb": ram_total_mb,
                    "ram_pct": ram_pct,
                    "ffmpeg_available": ffmpeg_available,
                    "gpu_warning": warning,
                    "recommended": recommended,
                }
            except Exception:
                self._initialized = False

        # 2. Fallback: torch.cuda available without NVML
        if torch_info["cuda_available"]:
            total_mb = torch_info["vram_total_mb"]
            used_mb = 0
            try:
                import torch

                used_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024))
            except Exception:
                pass
            mem_pct = round((used_mb / total_mb) * 100.0, 1) if total_mb else 0.0
            recommended = compute_recommended_profile(
                cuda_available=True,
                vram_total_mb=total_mb,
                compute_capability=torch_info["compute_capability"],
                ram_total_mb=ram_total_mb,
                cpu_cores=self._cpu_cores,
                supported_compute_types=torch_info.get("ctranslate2_compute_types"),
                faster_whisper_version=torch_info.get("faster_whisper_version"),
            )
            return {
                "available": True,
                "nvml_available": False,
                "cuda_available": True,
                "backend": "cuda",
                "name": torch_info["device_name"] or "CUDA GPU",
                "driver_version": "",
                "compute_capability": torch_info["compute_capability"],
                "memory_used_mb": used_mb,
                "memory_total_mb": total_mb,
                "memory_pct": mem_pct,
                "gpu_util_pct": 0,
                "memory_util_pct": 0,
                "temperature_c": 0,
                "power_w": 0.0,
                "power_limit_w": 0.0,
                "os": platform.system(),
                "arch": platform.machine(),
                "cpu_name": self._cpu_name,
                "cpu_cores": self._cpu_cores,
                "cpu_threads": self._cpu_threads,
                "ram_used_mb": ram_used_mb,
                "ram_total_mb": ram_total_mb,
                "ram_pct": ram_pct,
                "ffmpeg_available": ffmpeg_available,
                "gpu_warning": build_no_gpu_warning("cuda", total_mb, ffmpeg_available),
                "recommended": recommended,
            }

        # 3. CPU-only fallback (no NVIDIA GPU / no CUDA)
        recommended = compute_recommended_profile(
            cuda_available=False,
            vram_total_mb=0,
            compute_capability=None,
            ram_total_mb=ram_total_mb,
            cpu_cores=self._cpu_cores,
        )
        return {
            "available": False,
            "nvml_available": False,
            "cuda_available": False,
            "backend": "cpu",
            "name": self._cpu_name,
            "driver_version": "",
            "compute_capability": None,
            "memory_used_mb": 0,
            "memory_total_mb": 0,
            "memory_pct": 0.0,
            "gpu_util_pct": 0,
            "memory_util_pct": 0,
            "temperature_c": 0,
            "power_w": 0.0,
            "power_limit_w": 0.0,
            "os": platform.system(),
            "arch": platform.machine(),
            "cpu_name": self._cpu_name,
            "cpu_cores": self._cpu_cores,
            "cpu_threads": self._cpu_threads,
            "ram_used_mb": ram_used_mb,
            "ram_total_mb": ram_total_mb,
            "ram_pct": ram_pct,
            "ffmpeg_available": ffmpeg_available,
            "gpu_warning": build_no_gpu_warning("cpu", 0, ffmpeg_available),
            "recommended": recommended,
        }

    def shutdown(self) -> None:
        if self._initialized and pynvml is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._initialized = False
