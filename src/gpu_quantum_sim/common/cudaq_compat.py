"""The one module that talks to CUDA-Q directly (ADR-1).

CUDA-Q renames things between releases (``get_term_count`` became
``term_count`` by 0.17) and 0.17 already announces changes to ``sample`` and
``observe``. Everything else in the package goes through these functions, so
the next breaking release touches this file only.

It also enforces two plan decisions:

* ADR-8: chemistry runs only in fp64. ``require_fp64`` checks the precision the
  *runtime reports*, not the one we asked for.
* ADR-9: a target is identified by name and precision together, so fp32 and
  fp64 results can never be mixed up in a CSV.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

import cudaq

Precision = Literal["fp32", "fp64"]
VERSION_RE = re.compile(r"(\d+\.\d+\.\d+)")


class TargetUnavailableError(RuntimeError):
    """The requested CUDA-Q target is not available on this machine."""


class PrecisionError(RuntimeError):
    """The active simulation precision is not the one required."""


@dataclass(frozen=True)
class TargetSpec:
    """A CUDA-Q target plus, for the GPU target, the precision option."""

    name: str
    precision: Precision | None = None

    @property
    def label(self) -> str:
        """Stable label for CSV rows and plots, e.g. ``nvidia-fp64``."""
        return self.name if self.precision is None else f"{self.name}-{self.precision}"


QPP_CPU = TargetSpec("qpp-cpu")
NVIDIA_FP32 = TargetSpec("nvidia", "fp32")
NVIDIA_FP64 = TargetSpec("nvidia", "fp64")


def version() -> str:
    """CUDA-Q version as ``X.Y.Z`` (the raw string also carries a URL and hash)."""
    match = VERSION_RE.search(str(cudaq.__version__))
    return match.group(1) if match else str(cudaq.__version__)


def available_targets() -> list[str]:
    """Names of the targets CUDA-Q can use here; ``nvidia`` appears only with a GPU."""
    return sorted(t.name for t in cudaq.get_targets())


def current_precision() -> Precision:
    """Precision the active target reports at runtime."""
    reported = str(cudaq.get_target().get_precision()).rsplit(".", 1)[-1]
    if reported not in ("fp32", "fp64"):
        raise PrecisionError(f"unexpected precision reported by CUDA-Q: {reported!r}")
    return reported  # type: ignore[return-value]


def set_target(spec: TargetSpec) -> Precision:
    """Activate ``spec`` and return the precision the runtime then reports.

    Raises ``TargetUnavailableError`` if the target is missing (for example
    ``nvidia`` without a GPU) and ``PrecisionError`` if the runtime reports a
    precision other than the one requested.
    """
    if spec.name not in available_targets():
        raise TargetUnavailableError(f"CUDA-Q target {spec.name!r} is not available here")
    if spec.precision is None:
        cudaq.set_target(spec.name)
    else:
        cudaq.set_target(spec.name, option=spec.precision)
    got = current_precision()
    if spec.precision is not None and got != spec.precision:
        raise PrecisionError(f"asked {spec.label} but the runtime reports {got}")
    return got


def require_fp64() -> None:
    """Refuse to continue unless the active target simulates in fp64 (ADR-8)."""
    got = current_precision()
    if got != "fp64":
        raise PrecisionError(
            f"chemistry requires fp64 (ADR-8) but the active target {cudaq.get_target().name!r}"
            f" runs in {got}; use qpp-cpu or nvidia with option='fp64'"
        )


def sample_counts(kernel: Any, *args: Any, shots: int) -> dict[str, int]:
    """Sample ``kernel(*args)`` ``shots`` times and return ``{bitstring: count}``."""
    result = cudaq.sample(kernel, *args, shots_count=shots)
    return {str(bits): int(count) for bits, count in result.items()}


def expectation(kernel: Any, hamiltonian: Any, *args: Any) -> float:
    """Exact (statevector) expectation value of ``hamiltonian`` for ``kernel(*args)``."""
    return float(cudaq.observe(kernel, hamiltonian, *args).expectation())


def term_count(operator: Any) -> int:
    """Number of Pauli terms in a spin operator, across CUDA-Q API generations."""
    count = getattr(operator, "term_count", None)
    if count is None:  # releases before 0.17 exposed a method instead
        count = operator.get_term_count()
    return int(count() if callable(count) else count)
