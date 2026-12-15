"""`make plots`: every plot can be rebuilt from the CSVs alone (ADR-6)."""

from __future__ import annotations

from pathlib import Path

import pytest

from gpu_quantum_sim.ghz_benchmark import main as ghz_main
from gpu_quantum_sim.h2_vqe import main as vqe_main
from gpu_quantum_sim.replot import replot


def test_missing_csvs_are_skipped(tmp_path: Path) -> None:
    assert replot(tmp_path) == []


@pytest.mark.slow
def test_replot_rebuilds_deleted_pngs(tmp_path: Path) -> None:
    assert ghz_main(["--quick", "--out", str(tmp_path), "--targets", "qpp-cpu", "--no-plots"]) == 0
    assert vqe_main(["--quick", "--out", str(tmp_path), "--no-plots"]) == 0
    assert not list(tmp_path.glob("*.png"))
    names = {p.name for p in replot(tmp_path)}
    assert names == {
        "ghz_benchmark.png",
        "ghz_speedup.png",
        "vqe_convergence.png",
        "h2_pes.png",
        "h2_error.png",
    }
