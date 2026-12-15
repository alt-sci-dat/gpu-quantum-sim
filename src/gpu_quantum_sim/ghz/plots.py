"""GHZ plots, drawn only from the CSV (ADR-6).

* ``ghz_benchmark.png``: time per run against qubits, log time axis, one line
  per target with its 95% interval as whiskers, named at the line's end.
* ``ghz_speedup.png``: qpp-cpu time divided by GPU time. fp64 is the headline
  (ADR-9), fp32 is drawn dashed beside it, and the largest shared n is
  annotated with both absolute times.

Series differ by marker and line style as well as colour, so they stay
distinguishable in greyscale and for colour-blind readers.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator

from gpu_quantum_sim.common.io import read_csv
from gpu_quantum_sim.ghz.harness import STATUS_OK, speedups

FIGSIZE = (7.2, 4.0)  # full page width; also reads well in a GitHub README
SIZES = {"base": 10, "small": 9, "tick": 8}
STYLE: dict[str, dict[str, Any]] = {
    # Focal series (ADR-9 headline) is the strong blue; others quieter.
    "nvidia-fp64": {"color": "#1f4e9c", "marker": "s", "ls": "-", "lw": 2.2, "label": "GPU fp64"},
    "nvidia-fp32": {"color": "#6a8fc7", "marker": "^", "ls": "--", "lw": 1.6, "label": "GPU fp32"},
    "qpp-cpu": {"color": "#6b6b6b", "marker": "o", "ls": "-", "lw": 1.6, "label": "CPU (qpp) fp64"},
}
ORDER = ("qpp-cpu", "nvidia-fp64", "nvidia-fp32")
NOTE = "Median of {runs} timed runs after 1 warm-up; whiskers: 95% interval; {shots} shots."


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


def _end_labels(ax: Axes, items: list[tuple[str, float, float, str]]) -> None:
    """Label each series at its last point, nudging labels apart so none overlap.

    ``items`` holds (text, x, y, colour). Positions are separated in screen
    space by at least 1.3 line heights, moving the lower label down.
    """
    if not items:
        return
    fig = ax.figure
    fig.canvas.draw()
    gap_px = SIZES["small"] * 1.3 * fig.dpi / 72
    pts = sorted(
        ((ax.transData.transform((x, y)), text, color, (x, y)) for text, x, y, color in items),
        key=lambda p: -p[0][1],
    )
    placed_y: list[float] = []
    for (_, py), text, color, (x, y) in pts:
        target_y = py
        for prev in placed_y:
            if abs(prev - target_y) < gap_px:
                target_y = prev - gap_px
        placed_y.append(target_y)
        ax.annotate(
            text,
            (x, y),
            xytext=(6, (target_y - py) * 72 / fig.dpi),
            textcoords="offset points",
            va="center",
            color=color,
            fontsize=SIZES["small"],
        )


def _ok_rows(rows: Sequence[Mapping[str, str]], target: str) -> list[Mapping[str, str]]:
    return sorted(
        (r for r in rows if r["target"] == target and r["status"] == STATUS_OK),
        key=lambda r: int(r["n"]),
    )


def _note(rows: Sequence[Mapping[str, str]]) -> str:
    ok = [r for r in rows if r["status"] == STATUS_OK]
    runs = ok[0]["runs"] if ok else "?"
    shots = f"{int(ok[0]['shots']):,}" if ok else "?"
    return NOTE.format(runs=runs, shots=shots)


def plot_runtime(csv_path: str | os.PathLike[str], out_png: str | os.PathLike[str]) -> Path:
    """Time per run against n for every target in the CSV (legend: lower right)."""
    rows = read_csv(csv_path)
    _apply_style()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    last_x = 0
    for target in ORDER:
        pts = _ok_rows(rows, target)
        if not pts:
            continue
        st = STYLE[target]
        xs = [int(r["n"]) for r in pts]
        med = [float(r["median_s"]) for r in pts]
        lo = [m - float(r["ci_low_s"]) for m, r in zip(med, pts, strict=True)]
        hi = [float(r["ci_high_s"]) - m for m, r in zip(med, pts, strict=True)]
        ax.errorbar(
            xs,
            med,
            yerr=[lo, hi],
            color=st["color"],
            marker=st["marker"],
            ls=st["ls"],
            lw=st["lw"],
            ms=5,
            capsize=2.5,
            elinewidth=1,
            label=st["label"],
        )
        last_x = max(last_x, xs[-1])
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.set_xlabel("Qubits (n)")
    ax.set_ylabel("Time per run (s, log scale)")
    ax.set_title("GHZ statevector simulation time by qubit count and target")
    ax.margins(x=0.04, y=0.08)
    if last_x:
        # Lower right is empty: every series rises to the right. The legend
        # repeats each marker and dash, so series differ without colour.
        ax.legend(loc="lower right", frameon=False, handlelength=2.6)
    ax.text(
        0.0, -0.17, _note(rows), transform=ax.transAxes, fontsize=SIZES["tick"], color="#6b6b6b"
    )
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_speedup(csv_path: str | os.PathLike[str], out_png: str | os.PathLike[str]) -> Path:
    """qpp-cpu time / GPU time against n; fp64 is the headline (ADR-9)."""
    rows = read_csv(csv_path)
    _apply_style()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    drawn = False
    labels: list[tuple[str, float, float, str]] = []
    for target in ("nvidia-fp64", "nvidia-fp32"):
        pts = speedups(rows, target)
        if not pts:
            continue
        st = STYLE[target]
        xs = [p.n for p in pts]
        ys = [p.speedup for p in pts]
        ax.plot(xs, ys, color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"], ms=5)
        labels.append((st["label"], xs[-1], ys[-1], st["color"]))
        drawn = True
    head = speedups(rows, "nvidia-fp64")
    if head:
        h = head[-1]
        ax.annotate(
            f"{h.speedup:,.0f}x at n={h.n}\nCPU {h.cpu_s:.3g} s vs GPU {h.gpu_s:.3g} s",
            (h.n, h.speedup),
            xytext=(0.98, 0.06),
            textcoords="axes fraction",
            ha="right",
            va="bottom",
            fontsize=SIZES["small"],
            color="#1f4e9c",
            arrowprops={"arrowstyle": "-", "color": "#1f4e9c", "lw": 0.8, "shrinkB": 5},
        )
    if drawn:
        all_pts = [p for t in ("nvidia-fp64", "nvidia-fp32") for p in speedups(rows, t)]
        lo, hi = min(p.speedup for p in all_pts), max(p.speedup for p in all_pts)
        if hi / lo > 10:  # spans more than a decade: log scale reads better
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
            ax.margins(y=0.1)
        else:  # under a decade: linear from zero, so every value sits near a labelled tick
            ax.set_ylim(0, hi * 1.12)
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:,.0f}x" if v >= 1 or v == 0 else f"{v:g}x")
        )
        ns = [p.n for p in all_pts]
        span = max(ns) - min(ns)
        ax.set_xlim(min(ns) - max(0.2, 0.04 * span), max(ns) + max(0.8, 0.25 * span))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        _end_labels(ax, labels)
        ax.text(
            0.0,
            -0.17,
            "Speedup = qpp-cpu median / GPU median at the same n. "
            "Headline compares fp64 with fp64.",
            transform=ax.transAxes,
            fontsize=SIZES["tick"],
            color="#6b6b6b",
        )
    else:
        ax.text(
            0.5,
            0.5,
            "No GPU rows in this run.\nRun on a GPU (for example a Colab T4) to measure speedup.",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=SIZES["base"],
            color="#6b6b6b",
        )
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_xlabel("Qubits (n)")
    ax.set_ylabel("Speedup over CUDA-Q qpp-cpu (x)")
    ax.set_title("GPU speedup over the CUDA-Q CPU simulator")
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
