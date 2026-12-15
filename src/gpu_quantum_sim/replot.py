"""Regenerate every plot from the CSVs in a results folder (ADR-6).

Plots are pure functions of the data, so ``make plots`` can rebuild all of
them without rerunning any experiment, for example after a style fix or on a
machine with no GPU. Missing CSVs are skipped with a note.

    python -m gpu_quantum_sim.replot --results results
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path

from gpu_quantum_sim.chem.hamiltonian import dissociation_limit
from gpu_quantum_sim.ghz.plots import plot_runtime, plot_speedup
from gpu_quantum_sim.vqe.plots import plot_convergence, plot_error, plot_pes
from gpu_quantum_sim.vqe.precision_plots import plot_precision


def _limit(results: Path) -> float:
    meta = results / "h2_run_metadata.json"
    if meta.exists():
        value = json.loads(meta.read_text(encoding="utf-8")).get("dissociation_limit_Ha")
        if value is not None:
            return float(value)
    return dissociation_limit()


def replot(results: Path) -> list[Path]:
    """Rebuild each plot whose CSV exists in ``results``; return the files written."""
    written: list[Path] = []
    jobs: list[tuple[str, Callable[[Path], list[Path]]]] = [
        (
            "ghz_benchmark.csv",
            lambda c: [
                plot_runtime(c, results / "ghz_benchmark.png"),
                plot_speedup(c, results / "ghz_speedup.png"),
            ],
        ),
        ("h2_convergence.csv", lambda c: [plot_convergence(c, results / "vqe_convergence.png")]),
        (
            "h2_pes.csv",
            lambda c: [
                plot_pes(c, results / "h2_pes.png", _limit(results)),
                plot_error(c, results / "h2_error.png"),
            ],
        ),
        ("h2_precision.csv", lambda c: [plot_precision(c, results / "h2_precision_error.png")]),
    ]
    for name, draw in jobs:
        csv_path = results / name
        if csv_path.exists():
            written += draw(csv_path)
        else:
            print(f"skipped: {csv_path} not found")
    return written


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args(argv)
    for path in replot(args.results):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
