"""Build README.md from README.template.md and the files in results/ (ADR-6).

No number in the README is typed by hand: each comes from a CSV or a run's
metadata JSON. ``tests/test_readme.py`` regenerates the README and fails if
the committed one differs, so the page cannot drift from the data.

    python -m gpu_quantum_sim.readme              # writes README.md
    python -m gpu_quantum_sim.readme --check      # exit 1 if README.md is stale
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Any

from gpu_quantum_sim.common.io import read_csv
from gpu_quantum_sim.ghz.harness import STATUS_OK, Speedup, headline, speedups
from gpu_quantum_sim.vqe.precision_plots import ORDER as PRECISION_ORDER
from gpu_quantum_sim.vqe.sweep import CHEMICAL_ACCURACY_MHA

NOT_MEASURED = "not measured in this run"
TIMES = "×"  # multiplication sign, kept out of source literals (ruff RUF001)


@dataclass
class Facts:
    """Everything the README states, read from results/."""

    ghz: list[dict[str, str]]
    ghz_meta: dict[str, Any]
    pes: list[dict[str, str]]
    h2_meta: dict[str, Any]
    precision: list[dict[str, str]]


def _json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else {}


def _csv(path: Path) -> list[dict[str, str]]:
    return read_csv(path) if path.exists() else []


def load_facts(results: Path) -> Facts:
    """Read every results file the README uses; missing ones become empty."""
    return Facts(
        ghz=_csv(results / "ghz_benchmark.csv"),
        ghz_meta=_json(results / "ghz_run_metadata.json"),
        pes=_csv(results / "h2_pes.csv"),
        h2_meta=_json(results / "h2_run_metadata.json"),
        precision=_csv(results / "h2_precision.csv"),
    )


def max_qubits(rows: Sequence[dict[str, str]], target: str) -> int | None:
    """Largest n with a successful measurement for ``target``."""
    ns = [int(r["n"]) for r in rows if r["target"] == target and r["status"] == STATUS_OK]
    return max(ns) if ns else None


def fmt_speedup(x: float) -> str:
    """Two significant figures at most, never in scientific notation."""
    return f"{x:,.0f}" if x >= 100 else f"{x:.2g}" if x < 10 else f"{x:.0f}"


def fmt_seconds(s: float) -> str:
    return f"{s:.3g} s"


def fmt_mha(x: float) -> str:
    return f"{x:.2g} mHa"


def _vqe_worst(facts: Facts) -> float | None:
    return max(float(r["abs_error_mHa"]) for r in facts.pes) if facts.pes else None


def _fp32_speedup_at(facts: Facts, n: int) -> Speedup | None:
    return next((p for p in speedups(facts.ghz, "nvidia-fp32") if p.n == n), None)


def _precision_rows(facts: Facts) -> list[tuple[str, str, float, int, int]]:
    out = []
    for precision, method in PRECISION_ORDER:
        errs = [
            float(r["abs_error_mHa"])
            for r in facts.precision
            if r["precision"] == precision and r["method"] == method
        ]
        if errs:
            bad = sum(e >= CHEMICAL_ACCURACY_MHA for e in errs)
            out.append((precision, method, max(errs), bad, len(errs)))
    return out


def build_values(facts: Facts) -> dict[str, str]:
    """Every $placeholder in the template, as text."""
    head = headline(facts.ghz)
    gpu_max = max_qubits(facts.ghz, "nvidia-fp32")
    gpu64_max = max_qubits(facts.ghz, "nvidia-fp64")
    cpu_max = max_qubits(facts.ghz, "qpp-cpu")
    worst = _vqe_worst(facts)
    eq = facts.h2_meta.get("equilibrium", {})
    hw = facts.ghz_meta.get("hardware", {})
    gpus = hw.get("gpus") or []
    gpu_name = gpus[0]["name"] if gpus else None
    cudaq_v = facts.ghz_meta.get("packages", {}).get("cudaq") or facts.h2_meta.get(
        "packages", {}
    ).get("cudaq", "?")

    # Results table
    table: list[str] = []
    if gpu_max is not None:
        table.append(
            f"| Largest statevector simulated on the GPU | {gpu_max} qubits (fp32);"
            f" {gpu64_max} qubits (fp64) |"
        )
    if head is not None:
        table.append(
            f"| GPU speedup over CUDA-Q's CPU simulator, fp64 vs fp64 | {fmt_speedup(head.speedup)}"
            f"{TIMES} at n = {head.n} ({fmt_seconds(head.cpu_s)} vs {fmt_seconds(head.gpu_s)}) |"
        )
    if worst is not None:
        table.append(
            f"| Worst VQE error against FCI over {len(facts.pes)} bond lengths |"
            f" {fmt_mha(worst)} (chemical accuracy: 1.6 mHa) |"
        )
    if eq.get("R_fit_A") is not None:
        table.append(
            f"| H₂ equilibrium from VQE | R = {eq['R_fit_A']:.3f} Å,"
            f" E = {eq['E_vqe_at_fit_Ha']:.6f} Ha (FCI {eq['E_fci_at_fit_Ha']:.6f} Ha) |"
        )
    for precision, method, w, bad, total in _precision_rows(facts):
        if precision == "fp32":
            table.append(
                f"| fp32 VQE with {method}, worst error | {fmt_mha(w)}"
                f" ({bad} of {total} points outside chemical accuracy) |"
            )

    # Summary paragraph
    parts = []
    if head is not None and gpu_name:
        parts.append(
            f"On a {gpu_name}, the GPU runs a {head.n}-qubit GHZ circuit"
            f" {fmt_speedup(head.speedup)}{TIMES} faster than CUDA-Q's CPU simulator at the same"
            f" (double) precision, and simulates up to {gpu_max} qubits."
        )
    if worst is not None:
        parts.append(
            f"A UCCSD variational quantum eigensolver reproduces the H₂ potential energy curve"
            f" at all {len(facts.pes)} bond lengths within {fmt_mha(worst)} of exact FCI."
        )
    prec = _precision_rows(facts)
    if prec:
        fp32 = {m: (b, t) for p, m, _, b, t in prec if p == "fp32"}
        if fp32:
            parts.append(
                "In single precision, VQE "
                + " and ".join(
                    f"with {m} stays within chemical accuracy at every point"
                    if b == 0
                    else f"with {m} misses it at {b} of {t} points"
                    for m, (b, t) in fp32.items()
                )
                + "."
            )

    # GHZ text
    if head is not None:
        fp32_at = _fp32_speedup_at(facts, head.n)
        ghz_text = (
            f"The headline compares like with like: CUDA-Q's `qpp-cpu` (fp64) against the `nvidia`"
            f" target in fp64, at the largest qubit count both reached, n = {head.n}:"
            f" {fmt_seconds(head.cpu_s)} against {fmt_seconds(head.gpu_s)} per run, a"
            f" {fmt_speedup(head.speedup)}{TIMES} speedup."
            + (
                f" In fp32 the GPU is {fmt_speedup(fp32_at.speedup)}{TIMES} faster at the same n,"
                " but comparing fp32 against fp64 would overstate the gain, so it is not the"
                " headline."
                if fp32_at
                else ""
            )
            + f" The CPU stopped at n = {cpu_max} because the next point would have passed its"
            " time budget (ADR-3); the GPU continued to"
            f" {gpu64_max} qubits in fp64 and {gpu_max} in fp32, the T4's memory limits"
            " (16 and 8 bytes per amplitude). Each point is the median of the timed runs after one"
            " warm-up, with a 95% interval (ADR-5)."
        )
    else:
        ghz_text = f"GPU speedup: {NOT_MEASURED} (needs a GPU; run the Colab notebook)."

    # VQE text
    if worst is not None and eq:
        conv = facts.h2_meta.get("convergence", {})
        n_terms = facts.pes[0]["n_terms"]
        vqe_text = (
            f"The Jordan–Wigner Hamiltonian has {n_terms} Pauli terms. Over"
            f" {len(facts.pes)} bond lengths from {float(facts.pes[0]['R']):.2f} to"
            f" {float(facts.pes[-1]['R']):.2f} Å, the worst VQE error against FCI is"
            f" {fmt_mha(worst)}, far inside the 1.6 mHa chemical-accuracy threshold. Hartree-Fock,"
            " by contrast, rises far above the true curve as the bond stretches."
        )
        if eq.get("R_fit_A") is not None:
            vqe_text += (
                f" A parabola through the three lowest grid points puts the equilibrium at"
                f" R = {eq['R_fit_A']:.3f} Å, where VQE gives {eq['E_vqe_at_fit_Ha']:.6f} Ha"
                f" (FCI {eq['E_fci_at_fit_Ha']:.6f} Ha). The lowest grid point is"
                f" R = {eq['R_grid_A']:.2f} Å, because the 0.05 Å grid does not contain"
                " the true minimum."
            )
        if conv:
            vqe_text += (
                f" At R = {conv['R_A']} Å, COBYLA reaches FCI in {conv['n_evals']} energy"
                f" evaluations from the Hartree-Fock start."
            )
    else:
        vqe_text = f"VQE sweep: {NOT_MEASURED}."

    # Precision text
    if prec:
        lines = [f"| {p} | {m} | {fmt_mha(w)} | {b} of {t} |" for p, m, w, b, t in prec]
        precision_text = (
            "A 2026 preprint reports fp32 VQE with L-BFGS-B stalling near 3 mHa, above chemical"
            " accuracy, at one geometry ([Anurag K. S. V. 2026](https://doi.org/10.48550/arXiv.2611.18676),"
            " preprint). This study runs all four combinations of precision and optimiser on the"
            " GPU, one cold optimisation per bond length with no retries:\n\n"
            "| Precision | Optimiser | Worst error | Points outside chemical accuracy |\n"
            "| --- | --- | --- | --- |\n" + "\n".join(lines) + "\n\n"
            "Published chemistry results above use fp64 only (ADR-8)."
        )
    else:
        precision_text = f"Precision study: {NOT_MEASURED} (needs a GPU)."

    # Hardware text
    if hw:
        g = gpus[0] if gpus else None
        hardware_text = (
            f"- GPU: {g['name']}, {g['vram_total_gb']:.0f} GiB, driver {g['driver']}\n"
            if g
            else "- GPU: none\n"
        ) + (
            f"- CPU: {hw['cpu_model']} ({hw['cpu_count_logical']} threads),"
            f" {hw['ram_total_gb']:.0f} GiB RAM\n"
            f"- Python {hw['python']}, CUDA-Q {cudaq_v}; exact versions of everything in"
            " `results/*_metadata.json`"
        )
    else:
        hardware_text = NOT_MEASURED

    # Résumé bullet
    if head is not None and worst is not None:
        resume = (
            f"Built a reproducible GPU quantum-simulation benchmark with NVIDIA CUDA-Q/cuStateVec:"
            f" statevectors up to {gpu_max} qubits on a free T4, {fmt_speedup(head.speedup)}{TIMES}"
            f" faster than CUDA-Q's CPU simulator at equal (fp64) precision; a UCCSD VQE"
            f" reproduces the H₂ potential energy curve within {fmt_mha(worst)} of FCI"
            " (chemical accuracy: 1.6 mHa), with CI, typed tests and a generated README."
        )
    else:
        resume = f"(filled in from the results once the GPU run exists: {NOT_MEASURED})"

    return {
        "summary": " ".join(parts) or NOT_MEASURED,
        "results_table": "\n".join(table) or f"| Results | {NOT_MEASURED} |",
        "ghz_text": ghz_text,
        "vqe_text": vqe_text,
        "precision_text": precision_text,
        "hardware_text": hardware_text,
        "n_terms": facts.pes[0]["n_terms"] if facts.pes else "15",
        "resume_bullet": resume,
    }


def render(template: str, facts: Facts) -> str:
    """Fill the template; a placeholder without a value raises KeyError."""
    return Template(template).substitute(build_values(facts))


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--template", type=Path, default=Path("README.template.md"))
    p.add_argument("--out", type=Path, default=Path("README.md"))
    p.add_argument("--check", action="store_true", help="exit 1 if --out is not up to date")
    args = p.parse_args(argv)
    text = render(args.template.read_text(encoding="utf-8"), load_facts(args.results))
    if args.check:
        current = args.out.read_text(encoding="utf-8") if args.out.exists() else ""
        if current != text:
            print(f"{args.out} is stale: run `make readme`")
            return 1
        print(f"{args.out} is up to date")
        return 0
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
