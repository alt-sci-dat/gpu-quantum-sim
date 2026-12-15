"""Memory estimator (T1.2, ADR-4): exact arithmetic and fit boundaries."""

from __future__ import annotations

import pytest

from gpu_quantum_sim.ghz import memory

T4_FREE_GIB = 14913 / 1024  # free VRAM on the Colab T4, 2026-12-15


def test_n30_fp32_is_8_gib() -> None:
    assert memory.estimate_mem_gb(30, "fp32") == 8.0


def test_n30_fp64_is_16_gib() -> None:
    assert memory.estimate_mem_gb(30, "fp64") == 16.0


def test_each_qubit_doubles_memory() -> None:
    assert memory.estimate_mem_gb(21, "fp64") == 2 * memory.estimate_mem_gb(20, "fp64")


def test_fits_respects_safety_factor() -> None:
    need = memory.estimate_mem_gb(28, "fp64")  # 4 GiB
    assert memory.fits(28, "fp64", need * 1.25)
    assert not memory.fits(28, "fp64", need * 1.25 - 1e-9)


def test_t4_ceilings_match_adr4() -> None:
    assert memory.max_qubits("fp32", T4_FREE_GIB) == 30
    assert memory.max_qubits("fp64", T4_FREE_GIB) == 29


def test_rejects_zero_qubits() -> None:
    with pytest.raises(ValueError):
        memory.estimate_mem_gb(0, "fp32")
