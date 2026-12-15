"""Hardware detection works with and without a GPU, using a faked nvidia-smi."""

from __future__ import annotations

import subprocess
from typing import Any

from gpu_quantum_sim.common import hardware

T4_LINE = "Tesla T4, 580.82.07, 15360, 14913\n"  # as seen on Colab, 2026-12-15


def _fake_run(stdout: str = "", returncode: int = 0, exc: Exception | None = None) -> Any:
    def run(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if exc is not None:
            raise exc
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr="")

    return run


def test_parse_t4_line() -> None:
    (gpu,) = hardware.parse_nvidia_smi(T4_LINE)
    assert gpu.name == "Tesla T4"
    assert gpu.driver == "580.82.07"
    assert gpu.vram_total_gb == 15.0
    assert abs(gpu.vram_free_gb - 14913 / 1024) < 1e-3


def test_parse_skips_malformed_lines() -> None:
    text = "garbage\nTesla T4, 580.82.07, n/a, 1\n" + T4_LINE
    assert len(hardware.parse_nvidia_smi(text)) == 1


def test_detect_with_fake_gpu() -> None:
    info = hardware.detect_hardware(run=_fake_run(T4_LINE))
    assert info.has_gpu
    assert info.gpu_name == "Tesla T4"
    assert info.vram_free_gb > 14


def test_detect_without_nvidia_smi() -> None:
    info = hardware.detect_hardware(run=_fake_run(exc=FileNotFoundError("nvidia-smi")))
    assert not info.has_gpu
    assert info.gpu_name is None
    assert info.vram_free_gb == 0.0


def test_detect_when_nvidia_smi_fails() -> None:
    info = hardware.detect_hardware(run=_fake_run(returncode=9))
    assert not info.has_gpu


def test_real_detection_reports_ram_and_cpu() -> None:
    info = hardware.detect_hardware()
    assert info.ram_total_gb > 0
    assert 0 < info.ram_free_gb <= info.ram_total_gb
    assert info.cpu_count_logical >= 1
    assert info.to_dict()["python"] == info.python
