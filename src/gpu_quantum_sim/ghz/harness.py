"""Timing harness (T1.3): memory skips, time budget, warm-up and timed runs.

Implements ADR-3 (time budget sets the ceiling), ADR-4 (memory skips),
ADR-5 (1 warm-up + 10 timed runs, median with 95% interval) and ADR-9
(every row carries its target *and* precision). Timing and the work being
timed are injectable, so the control flow is tested without a GPU or a clock.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from gpu_quantum_sim.common.cudaq_compat import TargetSpec
from gpu_quantum_sim.ghz.memory import Precision, estimate_mem_gb, fits
from gpu_quantum_sim.ghz.stats import summarize

FIELDS = (
    "target",
    "precision",
    "n",
    "median_s",
    "std_s",
    "ci_low_s",
    "ci_high_s",
    "runs",
    "shots",
    "est_mem_gb",
    "status",
)
STATUS_OK = "ok"
STATUS_MEMORY = "skipped: memory"
STATUS_BUDGET = "skipped: time budget"
# Statevector time roughly doubles per qubit; 2.3 is a slightly pessimistic prior
# used until two measured points give the real growth rate.
DEFAULT_GROWTH_PER_QUBIT = 2.3


@dataclass(frozen=True)
class BenchConfig:
    """Knobs for one target's sweep (defaults follow ADR-3 and ADR-5)."""

    runs: int = 10
    warmup: int = 1
    shots: int = 1000
    budget_s: float = 900.0


def precision_of(spec: TargetSpec) -> Precision:
    """``qpp-cpu`` simulates in fp64; ``nvidia`` in whatever the spec asks."""
    return spec.precision if spec.precision is not None else "fp64"


def projected_seconds(history: Sequence[tuple[int, float]], n: int, calls: int) -> float | None:
    """Projected time for ``calls`` runs at ``n`` from earlier (n, median) points.

    ``None`` when there is no history yet. Growth per qubit comes from the last
    two points (clamped to 1..8) or ``DEFAULT_GROWTH_PER_QUBIT``.
    """
    if not history:
        return None
    last_n, last_med = history[-1]
    growth = DEFAULT_GROWTH_PER_QUBIT
    if len(history) >= 2:
        prev_n, prev_med = history[-2]
        if prev_med > 0 and last_n > prev_n:
            growth = (last_med / prev_med) ** (1 / (last_n - prev_n))
    growth = min(max(growth, 1.0), 8.0)
    return last_med * growth ** max(n - last_n, 0) * calls


def _row(spec: TargetSpec, n: int, cfg: BenchConfig, status: str, **timing: Any) -> dict[str, Any]:
    precision = precision_of(spec)
    row: dict[str, Any] = dict.fromkeys(FIELDS, "")
    row.update(
        target=spec.label,
        precision=precision,
        n=n,
        shots=cfg.shots,
        est_mem_gb=round(estimate_mem_gb(n, precision), 6),
        status=status,
    )
    row.update(timing)
    return row


def benchmark_target(
    spec: TargetSpec,
    ns: Iterable[int],
    run_once: Callable[[int], object],
    available_gb: float,
    cfg: BenchConfig = BenchConfig(),
    clock: Callable[[], float] = time.perf_counter,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Time ``run_once(n)`` for each n on the already-active target ``spec``.

    Returns one row per n. An n that does not fit in ``available_gb`` is
    skipped and logged; once the projected time for the next n would exceed
    the budget, it and every larger n are skipped as ``skipped: time budget``.
    """
    precision = precision_of(spec)
    start = clock()
    history: list[tuple[int, float]] = []
    over_budget = False
    rows: list[dict[str, Any]] = []
    for n in ns:
        if over_budget:
            rows.append(_row(spec, n, cfg, STATUS_BUDGET))
            continue
        if not fits(n, precision, available_gb):
            log(
                f"{spec.label} n={n}: skipped, needs {estimate_mem_gb(n, precision):.2f} GiB"
                f" x1.25 > {available_gb:.2f} GiB free"
            )
            rows.append(_row(spec, n, cfg, STATUS_MEMORY))
            continue
        projected = projected_seconds(history, n, cfg.runs + cfg.warmup)
        elapsed = clock() - start
        if projected is not None and elapsed + projected > cfg.budget_s:
            log(
                f"{spec.label} n={n}: skipped, projected {projected:.0f}s would pass the"
                f" {cfg.budget_s:.0f}s budget ({elapsed:.0f}s used)"
            )
            over_budget = True
            rows.append(_row(spec, n, cfg, STATUS_BUDGET))
            continue
        for _ in range(cfg.warmup):
            run_once(n)
        times = []
        for _ in range(cfg.runs):
            t0 = clock()
            run_once(n)
            times.append(clock() - t0)
        s = summarize(times)
        history.append((n, s.median_s))
        log(
            f"{spec.label} n={n}: median {s.median_s:.4g}s"
            f" (95% CI {s.ci_low_s:.4g}-{s.ci_high_s:.4g}s, {s.runs} runs)"
        )
        rows.append(
            _row(
                spec,
                n,
                cfg,
                STATUS_OK,
                median_s=s.median_s,
                std_s=s.std_s,
                ci_low_s=s.ci_low_s,
                ci_high_s=s.ci_high_s,
                runs=s.runs,
            )
        )
    return rows


@dataclass(frozen=True)
class Speedup:
    """GPU speedup over qpp-cpu at one n, with both absolute medians (ADR-9)."""

    n: int
    cpu_s: float
    gpu_s: float
    speedup: float
    gpu_target: str


def speedups(rows: Iterable[Mapping[str, Any]], gpu_target: str) -> list[Speedup]:
    """qpp-cpu median / ``gpu_target`` median at every n where both ran."""
    ok = [r for r in rows if r["status"] == STATUS_OK]
    cpu = {int(r["n"]): float(r["median_s"]) for r in ok if r["target"] == "qpp-cpu"}
    gpu = {int(r["n"]): float(r["median_s"]) for r in ok if r["target"] == gpu_target}
    return [
        Speedup(n, cpu[n], gpu[n], cpu[n] / gpu[n], gpu_target)
        for n in sorted(cpu.keys() & gpu.keys())
        if gpu[n] > 0
    ]


def headline(rows: Iterable[Mapping[str, Any]]) -> Speedup | None:
    """The README's headline: fp64 vs fp64 at the largest n both reached (ADR-9)."""
    points = speedups(rows, "nvidia-fp64")
    return points[-1] if points else None
