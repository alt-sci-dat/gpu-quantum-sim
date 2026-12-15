"""The CUDA-Q adapter: target selection, precision checks and thin call wrappers."""

from __future__ import annotations

import cudaq
import pytest

from gpu_quantum_sim.common import cudaq_compat as cq
from tests.conftest import HAS_NVIDIA


@cudaq.kernel
def bell() -> None:
    q = cudaq.qvector(2)
    h(q[0])  # noqa: F821  (CUDA-Q kernel builtins)
    x.ctrl(q[0], q[1])  # noqa: F821
    mz(q)  # noqa: F821


@cudaq.kernel
def flip_one() -> None:
    q = cudaq.qvector(1)
    x(q[0])  # noqa: F821


def test_version_is_pinned() -> None:
    assert cq.version() == "0.17.0"


def test_cpu_target_always_available() -> None:
    assert "qpp-cpu" in cq.available_targets()


def test_qpp_cpu_is_fp64() -> None:
    assert cq.set_target(cq.QPP_CPU) == "fp64"
    cq.require_fp64()  # must not raise


def test_labels_keep_precision_apart() -> None:
    assert cq.QPP_CPU.label == "qpp-cpu"
    assert cq.NVIDIA_FP32.label == "nvidia-fp32"
    assert cq.NVIDIA_FP64.label == "nvidia-fp64"


@pytest.mark.skipif(HAS_NVIDIA, reason="checks the no-GPU path")
def test_nvidia_without_gpu_raises_cleanly() -> None:
    with pytest.raises(cq.TargetUnavailableError):
        cq.set_target(cq.NVIDIA_FP64)


def test_sample_counts_bell() -> None:
    counts = cq.sample_counts(bell, shots=2000)
    assert set(counts) <= {"00", "11"}
    assert sum(counts.values()) == 2000


def test_expectation_of_z_after_x_is_minus_one() -> None:
    assert cq.expectation(flip_one, cudaq.spin.z(0)) == pytest.approx(-1.0)


def test_term_count_reads_current_api() -> None:
    op = cudaq.spin.z(0) + cudaq.spin.x(1) + 0.5 * cudaq.spin.z(0) * cudaq.spin.z(1)
    assert cq.term_count(op) == 3


def test_term_count_falls_back_to_old_api() -> None:
    class OldOp:  # stands in for CUDA-Q < 0.17, which had get_term_count()
        def get_term_count(self) -> int:
            return 15

    assert cq.term_count(OldOp()) == 15


@pytest.mark.gpu
@pytest.mark.parametrize("spec", [cq.NVIDIA_FP32, cq.NVIDIA_FP64])
def test_gpu_precision_is_what_was_asked(spec: cq.TargetSpec) -> None:
    assert cq.set_target(spec) == spec.precision


@pytest.mark.gpu
def test_fp32_is_refused_for_chemistry() -> None:
    cq.set_target(cq.NVIDIA_FP32)
    with pytest.raises(cq.PrecisionError, match="ADR-8"):
        cq.require_fp64()
