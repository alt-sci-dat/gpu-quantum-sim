"""T2.5 plot and summary, from the precision-study CSV only (ADR-6).

Four series: precision is the colour *and* the line style (fp64 solid dark
blue, fp32 dashed orange), the optimiser is the marker (COBYLA circle,
L-BFGS-B square), so all four stay distinct in greyscale. The title is built
from the data, so it is true of whatever the run measured.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

from gpu_quantum_sim.common.io import read_csv
from gpu_quantum_sim.vqe.plots import (
    CHEMICAL_ACCURACY_MHA,
    FIGSIZE,
    HF_COLOR,
    SIZES,
    _apply_style,
    _band,
    _floored,
    _save,
)

PRECISION_STYLE = {
    "fp64": {"color": "#1f4e9c", "ls": "-"},
    "fp32": {"color": "#c46a00", "ls": "--"},
}
METHOD_MARKER = {"COBYLA": "o", "L-BFGS-B": "s"}
ORDER = (("fp64", "COBYLA"), ("fp64", "L-BFGS-B"), ("fp32", "COBYLA"), ("fp32", "L-BFGS-B"))


def _series(
    rows: Iterable[Mapping[str, object]], precision: str, method: str
) -> list[Mapping[str, object]]:
    return sorted(
        (r for r in rows if r["precision"] == precision and r["method"] == method),
        key=lambda r: float(str(r["R"])),
    )


def summarize_precision(rows: Iterable[Mapping[str, object]]) -> list[str]:
    """One line per combination: worst error and points outside chemical accuracy."""
    rows = list(rows)
    lines = []
    for precision, method in ORDER:
        pts = _series(rows, precision, method)
        if not pts:
            continue
        errs = [float(str(r["abs_error_mHa"])) for r in pts]
        bad = sum(e >= CHEMICAL_ACCURACY_MHA for e in errs)
        median = sorted(errs)[len(errs) // 2]
        lines.append(
            f"{precision} {method}: worst {max(errs):.3g} mHa, median {median:.3g} mHa;"
            f" {bad} of {len(errs)} points outside chemical accuracy"
        )
    return lines


def _title(rows: list[Mapping[str, object]]) -> str:
    parts = []
    for method in ("COBYLA", "L-BFGS-B"):
        pts = _series(rows, "fp32", method)
        if not pts:
            continue
        bad = sum(float(str(r["abs_error_mHa"])) >= CHEMICAL_ACCURACY_MHA for r in pts)
        parts.append(
            f"{method} {'misses' if bad else 'keeps'} chemical accuracy"
            + (f" at {bad} of {len(pts)} points" if bad else "")
        )
    return "fp32 VQE: " + ";\n".join(parts) if parts else "VQE error by precision and optimiser"


def plot_precision(csv_path: str | os.PathLike[str], out_png: str | os.PathLike[str]) -> Path:
    """|E_vqe - E_fci| against R for the four precision x optimiser runs."""
    rows: list[Mapping[str, object]] = list(read_csv(csv_path))
    _apply_style()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    all_errs: list[float] = []
    n_zero_total = 0
    for precision, method in ORDER:
        pts = _series(rows, precision, method)
        if not pts:
            continue
        errs, n_zero = _floored([float(str(r["abs_error_mHa"])) for r in pts])
        n_zero_total += n_zero
        all_errs += errs
        st = PRECISION_STYLE[precision]
        ax.plot(
            [float(str(r["R"])) for r in pts],
            errs,
            color=st["color"],
            ls=st["ls"],
            lw=1.4,
            marker=METHOD_MARKER[method],
            ms=4,
            mfc="white" if precision == "fp32" else st["color"],
            label=f"{precision} {method}",
        )
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    _band(ax, annotate=False)  # named in the legend instead: the label would sit on data
    if all_errs:
        ax.set_ylim(
            bottom=min(all_errs) / 10, top=max(CHEMICAL_ACCURACY_MHA * 50, max(all_errs) * 10)
        )
    ax.set_xlabel("Bond length R (Å)")
    ax.set_ylabel("|E_VQE - E_FCI| (mHa, log scale)")
    ax.set_title(_title(rows))
    # Outside the axes: the four series span the full height of the plot.
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    note = (
        "GPU (nvidia target). Each point: one optimisation from Hartree-Fock,"
        " no warm start, no retry."
    )
    if n_zero_total:
        note += f" {n_zero_total} exact-zero errors drawn at the floor."
    ax.text(0.0, -0.17, note, transform=ax.transAxes, fontsize=SIZES["tick"], color=HF_COLOR)
    ax.margins(x=0.03)
    return _save(fig, out_png)
