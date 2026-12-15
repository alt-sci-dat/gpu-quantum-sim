"""T2.5: does fp32 break VQE, or does the optimiser? (ADR-8, ADR-11)

A 2026 preprint (arXiv:2611.18676) reports fp32 VQE with L-BFGS-B stalling
near 3 mHa, above chemical accuracy, at one geometry. Our Colab smoke test
found fp32 with COBYLA at 0.0047 mHa. This study runs all four combinations
of precision (fp64, fp32) and optimiser (COBYLA, L-BFGS-B) on the GPU over
the same 45 bond lengths.

Each point is one cold optimisation from Hartree-Fock: no warm start and no
retries, so the numbers show each combination as it is. ADR-8's fp64 guard
is bypassed here, and only here.

Needs the CUDA-Q ``nvidia`` target; without a GPU it prints why and exits 0.

    python -m gpu_quantum_sim.precision_study           # 45 points x 4 runs
    python -m gpu_quantum_sim.precision_study --quick   # 5 points x 4 runs
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from gpu_quantum_sim.common import cudaq_compat as cq
from gpu_quantum_sim.common.io import ensure_dir, write_csv, write_metadata
from gpu_quantum_sim.vqe.optimize import Method
from gpu_quantum_sim.vqe.precision_plots import plot_precision, summarize_precision
from gpu_quantum_sim.vqe.sweep import FIELDS as SWEEP_FIELDS
from gpu_quantum_sim.vqe.sweep import bond_grid, sweep

FIELDS = ("target", "precision", *SWEEP_FIELDS)
CONFIGS: tuple[tuple[cq.TargetSpec, Method], ...] = (
    (cq.NVIDIA_FP64, "COBYLA"),
    (cq.NVIDIA_FP64, "L-BFGS-B"),
    (cq.NVIDIA_FP32, "COBYLA"),
    (cq.NVIDIA_FP32, "L-BFGS-B"),
)


def run_study(bond_lengths: Sequence[float]) -> list[dict[str, Any]]:
    """All four precision x optimiser sweeps; one CSV row per (config, R)."""
    rows: list[dict[str, Any]] = []
    for spec, method in CONFIGS:
        precision = cq.set_target(spec)
        print(f"== {spec.label} / {method}")
        sweep_rows, _ = sweep(
            bond_lengths,
            method,
            allow_fp32=True,
            warm_start=False,
            retry=False,
            log=lambda line: print("   " + line),
        )
        rows += [{"target": spec.label, "precision": precision, **r} for r in sweep_rows]
    cq.set_target(cq.QPP_CPU)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--quick", action="store_true", help="5 bond lengths instead of 45")
    p.add_argument(
        "--out", type=Path, default=None, help="default results/ (quick: results/_scratch/quick)"
    )
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args(argv)
    if "nvidia" not in cq.available_targets():
        print("precision study skipped: needs the CUDA-Q nvidia target (a GPU), e.g. a Colab T4")
        return 0
    out = ensure_dir(args.out or Path("results/_scratch/quick" if args.quick else "results"))
    grid = bond_grid(step=0.55) if args.quick else bond_grid()
    rows = run_study(grid)
    csv_path = write_csv(out / "h2_precision.csv", rows, FIELDS)
    write_metadata(
        out / "h2_precision_metadata.json",
        {
            "experiment": "precision_study",
            "configs": [f"{s.label}/{m}" for s, m in CONFIGS],
            "cold_start": True,
            "retries": False,
        },
    )
    print(f"wrote {csv_path}")
    if not args.no_plots:
        print(f"wrote {plot_precision(csv_path, out / 'h2_precision_error.png')}")
    for line in summarize_precision(rows):
        print("RESULT:", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
