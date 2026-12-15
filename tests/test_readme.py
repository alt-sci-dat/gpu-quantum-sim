"""The README is generated from results/ and must agree with it number for number (ADR-6)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from gpu_quantum_sim import readme
from gpu_quantum_sim.common.io import write_csv
from gpu_quantum_sim.ghz.harness import FIELDS as GHZ_FIELDS
from gpu_quantum_sim.ghz.harness import headline
from gpu_quantum_sim.precision_study import FIELDS as PREC_FIELDS
from gpu_quantum_sim.vqe.sweep import FIELDS as PES_FIELDS

REPO = Path(__file__).resolve().parents[1]
TEMPLATE = (REPO / "docs" / "README.template.md").read_text(encoding="utf-8")


def _ghz_row(
    target: str, precision: str, n: int, med: float, status: str = "ok"
) -> dict[str, object]:
    row: dict[str, object] = dict.fromkeys(GHZ_FIELDS, "")
    row.update(target=target, precision=precision, n=n, shots=1000, est_mem_gb=0.1, status=status)
    if status == "ok":
        row.update(
            median_s=med, std_s=med * 0.05, ci_low_s=med * 0.95, ci_high_s=med * 1.05, runs=10
        )
    return row


@pytest.fixture
def results(tmp_path: Path) -> Path:
    ghz = [
        _ghz_row("qpp-cpu", "fp64", 20, 10.0),
        _ghz_row("qpp-cpu", "fp64", 21, 23.0),
        _ghz_row("qpp-cpu", "fp64", 22, 0, "skipped: time budget"),
        _ghz_row("nvidia-fp64", "fp64", 20, 0.02),
        _ghz_row("nvidia-fp64", "fp64", 21, 0.04),
        _ghz_row("nvidia-fp64", "fp64", 29, 4.0),
        _ghz_row("nvidia-fp32", "fp32", 21, 0.03),
        _ghz_row("nvidia-fp32", "fp32", 30, 5.0),
    ]
    write_csv(tmp_path / "ghz_benchmark.csv", ghz, GHZ_FIELDS)
    hw = {
        "gpus": [
            {"name": "Tesla T4", "driver": "580.82.07", "vram_total_gb": 15.0, "vram_free_gb": 14.5}
        ],
        "cpu_model": "Intel Xeon",
        "cpu_count_logical": 2,
        "ram_total_gb": 12.7,
        "python": "3.13.18",
    }
    (tmp_path / "ghz_run_metadata.json").write_text(
        json.dumps({"hardware": hw, "packages": {"cudaq": "0.17.0"}}), encoding="utf-8"
    )
    pes = [
        {
            "R": r,
            "E_vqe": -1.1,
            "E_fci": -1.1,
            "E_hf": -1.0,
            "abs_error_mHa": e,
            "n_evals": 30,
            "n_terms": 15,
            "method": "COBYLA",
            "retried": False,
            "wall_s": 1.0,
        }
        for r, e in [(0.30, 1e-6), (0.35, 1.3e-4), (0.40, 2e-6)]
    ]
    write_csv(tmp_path / "h2_pes.csv", pes, PES_FIELDS)
    (tmp_path / "h2_run_metadata.json").write_text(
        json.dumps(
            {
                "equilibrium": {
                    "R_grid_A": 0.75,
                    "E_grid_Ha": -1.137117,
                    "R_fit_A": 0.7369,
                    "E_vqe_at_fit_Ha": -1.1373025,
                    "E_fci_at_fit_Ha": -1.1373025,
                },
                "convergence": {"R_A": 0.735, "n_evals": 42, "abs_error_mHa": 2e-7},
            }
        ),
        encoding="utf-8",
    )
    prec = [
        {"target": f"nvidia-{p}", "precision": p, "method": m, **row}
        for p, m, err in [
            ("fp64", "COBYLA", 1e-6),
            ("fp64", "L-BFGS-B", 1e-9),
            ("fp32", "COBYLA", 5e-3),
            ("fp32", "L-BFGS-B", 3.0),
        ]
        for row in [
            {
                "R": 0.5,
                "E_vqe": -1,
                "E_fci": -1,
                "E_hf": -1,
                "abs_error_mHa": err,
                "n_evals": 9,
                "n_terms": 15,
                "retried": False,
                "wall_s": 0.1,
            }
        ]
    ]
    write_csv(tmp_path / "h2_precision.csv", prec, PREC_FIELDS)
    return tmp_path


def test_no_placeholder_left(results: Path) -> None:
    text = readme.render(TEMPLATE, readme.load_facts(results))
    assert not re.search(r"\$[a-z_]+", text)


def test_headline_numbers_match_the_csv(results: Path) -> None:
    facts = readme.load_facts(results)
    text = readme.render(TEMPLATE, facts)
    h = headline(facts.ghz)
    assert h is not None and h.n == 21  # largest n where both qpp-cpu and nvidia-fp64 ran
    assert f"{readme.fmt_speedup(h.speedup)}× at n = 21" in text
    assert "575×" in text  # 23.0 s / 0.04 s
    assert "30 qubits (fp32); 29 qubits (fp64)" in text


def test_vqe_and_precision_numbers_match_the_csv(results: Path) -> None:
    text = readme.render(TEMPLATE, readme.load_facts(results))
    assert "within 0.00013 mHa of exact FCI" in text
    assert "R = 0.737 Å" in text
    assert "| fp32 | L-BFGS-B | 3 mHa | 1 of 1 |" in text
    assert "with COBYLA stays within" in text


def test_hardware_comes_from_metadata(results: Path) -> None:
    text = readme.render(TEMPLATE, readme.load_facts(results))
    assert "Tesla T4, 15 GiB, driver 580.82.07" in text
    assert "CUDA-Q 0.17.0" in text


def test_missing_results_say_so(tmp_path: Path) -> None:
    text = readme.render(TEMPLATE, readme.load_facts(tmp_path))
    assert readme.NOT_MEASURED in text
    assert not re.search(r"\$[a-z_]+", text)


def test_fmt_speedup_keeps_two_significant_figures_or_whole_numbers() -> None:
    assert readme.fmt_speedup(575.0) == "575"
    assert readme.fmt_speedup(1234.4) == "1,234"
    assert readme.fmt_speedup(42.4) == "42"
    assert readme.fmt_speedup(3.14) == "3.1"


@pytest.mark.skipif(
    not (REPO / "results" / "ghz_benchmark.csv").exists(),
    reason="no published results committed yet",
)
def test_committed_readme_is_current() -> None:
    assert (
        readme.main(
            [
                "--results",
                str(REPO / "results"),
                "--template",
                str(REPO / "docs" / "README.template.md"),
                "--out",
                str(REPO / "README.md"),
                "--check",
            ]
        )
        == 0
    )
