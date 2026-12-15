"""Shared fixtures and the hardware-aware skip for ``@pytest.mark.gpu`` (ADR-7)."""

from __future__ import annotations

import pytest

from gpu_quantum_sim.common import cudaq_compat


def _nvidia_available() -> bool:
    try:
        return "nvidia" in cudaq_compat.available_targets()
    except Exception:  # CUDA-Q missing or broken: GPU tests must skip, not crash
        return False


HAS_NVIDIA = _nvidia_available()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if HAS_NVIDIA:
        return
    skip_gpu = pytest.mark.skip(reason="no NVIDIA GPU / CUDA-Q nvidia target on this machine")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)


@pytest.fixture(autouse=True)
def _restore_cpu_target() -> object:
    """Every test starts and ends on qpp-cpu, so target state never leaks between tests."""
    cudaq_compat.set_target(cudaq_compat.QPP_CPU)
    yield
    cudaq_compat.set_target(cudaq_compat.QPP_CPU)
