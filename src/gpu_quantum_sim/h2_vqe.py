"""Part 2 CLI: H2 VQE with a UCCSD ansatz, validated against FCI (T2.1-T2.4).

Examples::

    python -m gpu_quantum_sim.h2_vqe --quick   # 5 bond lengths, ~10 s on CPU
    python -m gpu_quantum_sim.h2_vqe           # 45 bond lengths, 0.30-2.50 A

Outputs (in ``--out``): h2_pes.csv, h2_convergence.csv, h2_pes.png,
h2_error.png, vqe_convergence.png and h2_run_metadata.json.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from gpu_quantum_sim.chem.hamiltonian import build_h2, dissociation_limit
from gpu_quantum_sim.common import cudaq_compat as cq
from gpu_quantum_sim.common.io import ensure_dir, write_csv, write_metadata
from gpu_quantum_sim.vqe.optimize import run_vqe
from gpu_quantum_sim.vqe.plots import history_rows, plot_convergence, plot_error, plot_pes
from gpu_quantum_sim.vqe.sweep import (
    CHEMICAL_ACCURACY_MHA,
    FIELDS,
    bond_grid,
    can_fit_equilibrium,
    equilibrium,
    fitted_equilibrium,
    sweep,
)

TARGETS = {"qpp-cpu": cq.QPP_CPU, "nvidia-fp64": cq.NVIDIA_FP64, "nvidia-fp32": cq.NVIDIA_FP32}
CONVERGENCE_R = 0.735
HISTORY_FIELDS = ("eval", "energy", "R", "E_fci", "E_hf", "method")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--start", type=float, default=0.30, help="first bond length (A)")
    p.add_argument("--stop", type=float, default=2.50, help="last bond length (A)")
    p.add_argument("--step", type=float, default=0.05)
    p.add_argument("--method", choices=("COBYLA", "L-BFGS-B"), default="COBYLA")
    p.add_argument("--backend", choices=("cudaq", "openfermion"), default="cudaq")
    p.add_argument("--target", choices=sorted(TARGETS), default="qpp-cpu")
    p.add_argument(
        "--out", type=Path, default=None, help="default results/ (quick: results/_scratch/quick)"
    )
    p.add_argument("--quick", action="store_true", help="5 bond lengths, 0.30-2.50 A")
    p.add_argument("--no-plots", action="store_true")
    # Bypasses ADR-8's fp64 guard. Only for the T2.5 precision study; never for published results.
    p.add_argument("--precision-study-allow-fp32", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.quick:
        args.step = 0.55
        args.out = args.out or Path("results/_scratch/quick")
    out = ensure_dir(args.out or Path("results"))
    allow_fp32 = bool(args.precision_study_allow_fp32)
    cq.set_target(TARGETS[args.target])
    if not allow_fp32:
        cq.require_fp64()  # ADR-8: fail before any work, not halfway through

    # Convergence trace at equilibrium, from the Hartree-Fock start.
    eq = build_h2(CONVERGENCE_R, args.backend)
    print(f"H2/STO-3G Jordan-Wigner Hamiltonian at R={CONVERGENCE_R} A: {eq.n_terms} Pauli terms")
    conv = run_vqe(eq.hamiltonian, None, args.method, allow_fp32=allow_fp32)
    hist_csv = write_csv(
        out / "h2_convergence.csv",
        history_rows(conv.history, CONVERGENCE_R, eq.e_fci, eq.e_hf, args.method),
        HISTORY_FIELDS,
    )
    print(
        f"convergence at R={CONVERGENCE_R}: {conv.n_evals} evaluations,"
        f" |E-FCI| = {abs(conv.energy - eq.e_fci) * 1e3:.2e} mHa"
    )

    rows, _ = sweep(
        bond_grid(args.start, args.stop, args.step),
        args.method,
        args.backend,
        allow_fp32=allow_fp32,
    )
    pes_csv = write_csv(out / "h2_pes.csv", rows, FIELDS)
    # Equilibrium (computed while the run's target is still active).
    r_grid, e_grid = equilibrium(rows)
    eq_meta: dict[str, float | None] = {
        "R_grid_A": r_grid,
        "E_grid_Ha": e_grid,
        "R_fit_A": None,
        "E_vqe_at_fit_Ha": None,
        "E_fci_at_fit_Ha": None,
    }
    if can_fit_equilibrium(rows):
        r_fit, _ = fitted_equilibrium(rows)
        at_fit = build_h2(round(r_fit, 4), args.backend)
        e_fit = run_vqe(at_fit.hamiltonian, None, args.method, allow_fp32=allow_fp32).energy
        eq_meta.update(R_fit_A=round(r_fit, 4), E_vqe_at_fit_Ha=e_fit, E_fci_at_fit_Ha=at_fit.e_fci)
        print(
            f"RESULT: equilibrium R = {r_fit:.3f} A (parabola through the 3 lowest grid points);"
            f" VQE energy there {e_fit:.6f} Ha vs FCI {at_fit.e_fci:.6f} Ha;"
            f" lowest grid point R = {r_grid:.2f} A, E = {e_grid:.6f} Ha"
        )
    else:
        print(
            f"RESULT: lowest grid point R = {r_grid:.2f} A, E = {e_grid:.6f} Ha"
            " (grid too coarse to fit an equilibrium; use step <= 0.1 A)"
        )
    limit = dissociation_limit()
    write_metadata(
        out / "h2_run_metadata.json",
        {
            "experiment": "h2_vqe",
            "target": TARGETS[args.target].label,
            "precision": cq.current_precision(),
            "dissociation_limit_Ha": limit,
            "equilibrium": eq_meta,
            "convergence": {
                "R_A": CONVERGENCE_R,
                "n_evals": conv.n_evals,
                "abs_error_mHa": abs(conv.energy - eq.e_fci) * 1e3,
            },
            "args": {k: str(v) for k, v in vars(args).items()},
        },
    )
    if not args.no_plots:
        for path in (
            plot_convergence(hist_csv, out / "vqe_convergence.png"),
            plot_pes(pes_csv, out / "h2_pes.png", limit),
            plot_error(pes_csv, out / "h2_error.png"),
        ):
            print(f"wrote {path}")
    cq.set_target(cq.QPP_CPU)

    worst = max(float(r["abs_error_mHa"]) for r in rows)
    ok = worst < CHEMICAL_ACCURACY_MHA
    print(
        f"RESULT: max |E_vqe - E_fci| = {worst:.3g} mHa over {len(rows)} points ->"
        f" {'within' if ok else 'OUTSIDE'} chemical accuracy"
    )
    return 0 if ok or allow_fp32 else 1


if __name__ == "__main__":
    raise SystemExit(main())
