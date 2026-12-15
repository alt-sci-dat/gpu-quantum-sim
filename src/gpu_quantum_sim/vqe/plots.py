"""H2 plots, drawn only from the CSVs (ADR-6).

* ``vqe_convergence.png``: energy per evaluation at R = 0.735 angstrom, and its
  error against FCI on a log axis with the chemical-accuracy band.
* ``h2_pes.png``: potential energy curve: VQE points, FCI line, HF dashed,
  dissociation limit 2 x E(H) dotted.
* ``h2_error.png``: |E_vqe - E_fci| in mHa against R on a log axis, with the
  region below 1.6 mHa shaded and labelled "chemical accuracy".
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator

from gpu_quantum_sim.common.io import read_csv

FIGSIZE = (7.2, 4.0)
SIZES = {"base": 10, "small": 9, "tick": 8}
VQE_COLOR = "#1f4e9c"  # focal series
REF_COLOR = "#222222"
HF_COLOR = "#6b6b6b"
BAND_COLOR = "#d9ead3"
CHEMICAL_ACCURACY_MHA = 1.6
ERROR_FLOOR_MHA = 1e-12  # a log axis cannot show 0; exact-zero errors are drawn here and noted


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": SIZES["base"],
            "axes.titlesize": SIZES["base"],
            "axes.labelsize": SIZES["base"],
            "xtick.labelsize": SIZES["tick"],
            "ytick.labelsize": SIZES["tick"],
            "legend.fontsize": SIZES["small"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def _save(fig: Figure, out_png: str | os.PathLike[str]) -> Path:
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def _floored(errs: Sequence[float]) -> tuple[list[float], int]:
    n_zero = sum(e <= 0 for e in errs)
    return [max(e, ERROR_FLOOR_MHA) for e in errs], n_zero


def _band(ax: Axes, annotate: bool = True) -> None:
    ax.axhspan(
        ERROR_FLOOR_MHA / 10,
        CHEMICAL_ACCURACY_MHA,
        color=BAND_COLOR,
        zorder=0,
        lw=0,
        label="chemical accuracy (< 1.6 mHa)",
    )
    ax.axhline(CHEMICAL_ACCURACY_MHA, color="#4f7f3f", lw=0.8, ls="--", zorder=1)
    if not annotate:
        return
    ax.text(
        0.99,
        CHEMICAL_ACCURACY_MHA * 0.55,
        "chemical accuracy (< 1.6 mHa)",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="top",
        fontsize=SIZES["small"],
        color="#2f5a24",
    )


def plot_convergence(history_csv: str | os.PathLike[str], out_png: str | os.PathLike[str]) -> Path:
    """Energy per evaluation (top) and its error against FCI (bottom) at one R."""
    rows = read_csv(history_csv)
    evals = [int(r["eval"]) for r in rows]
    energy = [float(r["energy"]) for r in rows]
    e_fci, e_hf, r_bond = float(rows[0]["E_fci"]), float(rows[0]["E_hf"]), float(rows[0]["R"])
    errs, n_zero = _floored([abs(e - e_fci) * 1e3 for e in energy])
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(7.2, 5.2),
        sharex=True,
        gridspec_kw={"hspace": 0.12, "height_ratios": [1, 1.1]},
    )
    ax1.plot(evals, energy, color=VQE_COLOR, lw=1.6, marker="o", ms=2.5, label="VQE energy")
    ax1.axhline(e_fci, color=REF_COLOR, lw=1.0, ls="-", label="FCI (exact)")
    ax1.axhline(e_hf, color=HF_COLOR, lw=1.0, ls="--", label="Hartree-Fock")
    # The band between the HF and FCI lines is empty after the first few evaluations.
    ax1.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), frameon=False)
    ax1.margins(y=0.08)
    ax1.set_ylabel("Energy (Ha)")
    ax1.set_title(f"VQE (UCCSD, {rows[0]['method']}) converges to FCI at R = {r_bond:.3f} Å")
    ax2.plot(evals, errs, color=VQE_COLOR, lw=1.6, marker="o", ms=2.5)
    ax2.set_yscale("log")
    ax2.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
    _band(ax2)
    ax2.set_ylim(bottom=min(errs) / 5, top=max(errs) * 5)
    ax2.set_ylabel("|E - E_FCI| (mHa)")
    ax2.set_xlabel("Energy evaluation")
    note = f"{len(evals)} evaluations from the Hartree-Fock start (all parameters 0)."
    if n_zero:
        note += f" {n_zero} exact-zero errors drawn at {ERROR_FLOOR_MHA:g} mHa."
    ax2.text(0.0, -0.32, note, transform=ax2.transAxes, fontsize=SIZES["tick"], color=HF_COLOR)
    return _save(fig, out_png)


def plot_pes(
    pes_csv: str | os.PathLike[str], out_png: str | os.PathLike[str], e_limit: float
) -> Path:
    """Potential energy curve: VQE points over FCI, HF and the dissociation limit."""
    rows = read_csv(pes_csv)
    r = [float(x["R"]) for x in rows]
    e_vqe = [float(x["E_vqe"]) for x in rows]
    e_fci = [float(x["E_fci"]) for x in rows]
    e_hf = [float(x["E_hf"]) for x in rows]
    i_min = min(range(len(e_vqe)), key=e_vqe.__getitem__)
    _apply_style()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(r, e_hf, color=HF_COLOR, lw=1.4, ls="--", label="Hartree-Fock")
    ax.plot(r, e_fci, color=REF_COLOR, lw=1.2, label="FCI (exact)")
    ax.plot(
        r,
        e_vqe,
        ls="none",
        marker="o",
        ms=4.5,
        mfc="white",
        mec=VQE_COLOR,
        mew=1.4,
        label="VQE (UCCSD)",
    )
    ax.axhline(e_limit, color=HF_COLOR, lw=0.9, ls=":", label="2 x E(H atom)")
    ax.annotate(
        f"lowest grid point: R = {r[i_min]:.2f} \u00c5, E = {e_vqe[i_min]:.4f} Ha",
        (r[i_min], e_vqe[i_min]),
        xytext=(0.36, 0.07),
        textcoords="axes fraction",
        fontsize=SIZES["small"],
        color=VQE_COLOR,
        arrowprops={"arrowstyle": "-", "color": VQE_COLOR, "lw": 0.8, "shrinkB": 4},
    )
    ax.set_xlabel("Bond length R (Å)")
    ax.set_ylabel("Energy (Ha)")
    ax.set_title("H₂ potential energy curve (STO-3G): VQE matches FCI; HF fails at large R")
    ax.legend(loc="upper right", frameon=False)
    ax.margins(x=0.03, y=0.06)
    return _save(fig, out_png)


def plot_error(pes_csv: str | os.PathLike[str], out_png: str | os.PathLike[str]) -> Path:
    """|E_vqe - E_fci| against R, log scale, with the chemical-accuracy band."""
    rows = read_csv(pes_csv)
    r = [float(x["R"]) for x in rows]
    errs, n_zero = _floored([float(x["abs_error_mHa"]) for x in rows])
    _apply_style()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(r, errs, color=VQE_COLOR, lw=1.4, marker="o", ms=4)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
    _band(ax)
    ax.set_ylim(bottom=min(errs) / 10, top=max(CHEMICAL_ACCURACY_MHA * 20, max(errs) * 5))
    ax.set_xlabel("Bond length R (Å)")
    ax.set_ylabel("|E_VQE - E_FCI| (mHa, log scale)")
    worst = max(errs)
    ax.set_title(
        f"VQE error stays below chemical accuracy at all {len(r)} bond lengths"
        if worst < CHEMICAL_ACCURACY_MHA
        else f"VQE error vs FCI at {len(r)} bond lengths"
    )
    note = f"Worst point: {worst:.2g} mHa. One VQE per point, warm-started from the previous R."
    if n_zero:
        note += f" {n_zero} exact-zero errors drawn at {ERROR_FLOOR_MHA:g} mHa."
    ax.text(0.0, -0.17, note, transform=ax.transAxes, fontsize=SIZES["tick"], color=HF_COLOR)
    ax.margins(x=0.03)
    return _save(fig, out_png)


def history_rows(
    history: Sequence[float], r: float, e_fci: float, e_hf: float, method: str
) -> list[Mapping[str, object]]:
    """Rows for the convergence CSV (one per energy evaluation)."""
    return [
        {"eval": i + 1, "energy": e, "R": r, "E_fci": e_fci, "E_hf": e_hf, "method": method}
        for i, e in enumerate(history)
    ]
