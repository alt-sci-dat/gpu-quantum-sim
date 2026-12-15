"""Detect the machine a run happens on (ADR-7, ADR-11).

Every published number is tied to the hardware that produced it, so this module
answers two questions without importing CUDA-Q: is there an NVIDIA GPU, and how
much RAM/VRAM is free right now. Whether CUDA-Q can *use* the GPU is a separate
question, answered by ``cudaq_compat.available_targets()``.

Run ``python -m gpu_quantum_sim.common.hardware`` to print the result as JSON.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass

import psutil

GIB = 1024**3
_NVIDIA_SMI_QUERY = [
    "nvidia-smi",
    "--query-gpu=name,driver_version,memory.total,memory.free",
    "--format=csv,noheader,nounits",
]

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


@dataclass(frozen=True)
class GpuInfo:
    """One NVIDIA GPU as ``nvidia-smi`` reports it."""

    name: str
    driver: str
    vram_total_gb: float
    vram_free_gb: float


@dataclass(frozen=True)
class HardwareInfo:
    """Everything a benchmark row needs to say where it ran."""

    has_gpu: bool
    gpus: tuple[GpuInfo, ...]
    cpu_model: str
    cpu_count_logical: int
    ram_total_gb: float
    ram_free_gb: float
    python: str
    platform: str

    @property
    def gpu_name(self) -> str | None:
        """Name of the first GPU, or ``None`` without one."""
        return self.gpus[0].name if self.gpus else None

    @property
    def vram_free_gb(self) -> float:
        """Free memory on the first GPU in GiB (0.0 without one)."""
        return self.gpus[0].vram_free_gb if self.gpus else 0.0

    def to_dict(self) -> dict[str, object]:
        """Plain dict for JSON metadata."""
        return asdict(self)


def parse_nvidia_smi(csv_text: str) -> tuple[GpuInfo, ...]:
    """Parse ``nvidia-smi --format=csv,noheader,nounits`` output (memory in MiB).

    Lines that do not have four fields, or whose memory fields are not numbers,
    are skipped rather than guessed at.
    """
    gpus: list[GpuInfo] = []
    for line in csv_text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        name, driver, total_mib, free_mib = parts
        try:
            total, free = float(total_mib), float(free_mib)
        except ValueError:
            continue
        gpus.append(GpuInfo(name, driver, round(total / 1024, 3), round(free / 1024, 3)))
    return tuple(gpus)


def _query_gpus(run: Runner) -> tuple[GpuInfo, ...]:
    try:
        proc = run(_NVIDIA_SMI_QUERY, capture_output=True, text=True, timeout=30, check=False)
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired):
        return ()
    if proc.returncode != 0:
        return ()
    return parse_nvidia_smi(proc.stdout)


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def detect_hardware(run: Runner = subprocess.run) -> HardwareInfo:
    """Return the current machine's GPUs, CPU and free memory.

    ``run`` is injectable so tests can fake ``nvidia-smi`` without a GPU.
    """
    gpus = _query_gpus(run)
    vm = psutil.virtual_memory()
    return HardwareInfo(
        has_gpu=bool(gpus),
        gpus=gpus,
        cpu_model=_cpu_model(),
        cpu_count_logical=os.cpu_count() or 1,
        ram_total_gb=round(vm.total / GIB, 3),
        ram_free_gb=round(vm.available / GIB, 3),
        python=sys.version.split()[0],
        platform=platform.platform(),
    )


if __name__ == "__main__":
    print(json.dumps(detect_hardware().to_dict(), indent=2))
