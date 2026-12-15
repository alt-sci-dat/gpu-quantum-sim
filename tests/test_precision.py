"""T2.5 precision study: summary, data-driven title, plot, and the no-GPU path."""

from __future__ import annotations

from pathlib import Path

import pytest

from gpu_quantum_sim.common.io import read_csv, write_csv
from gpu_quantum_sim.precision_study import FIELDS, main
from gpu_quantum_sim.vqe import precision_plots as pp
from tests.conftest import HAS_NVIDIA


def _rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for precision, method, err in [
        ("fp64", "COBYLA", 1e-6),
        ("fp64", "L-BFGS-B", 1e-9),
        ("fp32", "COBYLA", 5e-3),
        ("fp32", "L-BFGS-B", 3.0),
    ]:
        for r in (0.5, 1.0, 1.5):
            e = err if not (precision == "fp32" and method == "L-BFGS-B" and r == 0.5) else 0.2
            rows.append(
                {
                    "target": f"nvidia-{precision}",
                    "precision": precision,
                    "R": r,
                    "E_vqe": -1.0,
                    "E_fci": -1.0,
                    "E_hf": -0.9,
                    "abs_error_mHa": e,
                    "n_evals": 10,
                    "n_terms": 15,
                    "method": method,
                    "retried": False,
                    "wall_s": 0.1,
                }
            )
    return rows


def test_summary_counts_points_outside_accuracy() -> None:
    lines = pp.summarize_precision(_rows())
    assert len(lines) == 4
    assert lines[3].startswith("fp32 L-BFGS-B") and "2 of 3 points outside" in lines[3]
    assert "0 of 3 points outside" in lines[2]


def test_title_is_built_from_the_data() -> None:
    title = pp._title(_rows())
    assert "COBYLA keeps chemical accuracy" in title
    assert "L-BFGS-B misses chemical accuracy at 2 of 3 points" in title


def test_plot_renders_from_csv(tmp_path: Path) -> None:
    csv_path = write_csv(tmp_path / "h2_precision.csv", _rows(), FIELDS)
    out = pp.plot_precision(csv_path, tmp_path / "h2_precision_error.png")
    assert out.stat().st_size > 0
    assert len(read_csv(csv_path)) == 12


@pytest.mark.skipif(HAS_NVIDIA, reason="checks the no-GPU path")
def test_cli_skips_cleanly_without_gpu(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--quick", "--out", str(tmp_path)]) == 0
    assert "skipped" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


@pytest.mark.gpu
def test_quick_study_on_gpu(tmp_path: Path) -> None:
    assert main(["--quick", "--out", str(tmp_path), "--no-plots"]) == 0
    rows = read_csv(tmp_path / "h2_precision.csv")
    assert {(r["precision"], r["method"]) for r in rows} == set(pp.ORDER)
    fp64 = [float(r["abs_error_mHa"]) for r in rows if r["precision"] == "fp64"]
    assert max(fp64) < 1.6
