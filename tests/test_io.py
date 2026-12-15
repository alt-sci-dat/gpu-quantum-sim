"""Results I/O: atomic CSV writes, strict columns and complete metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gpu_quantum_sim.common import io
from gpu_quantum_sim.common.hardware import HardwareInfo

FIELDS = ["target", "n", "median_s"]


def test_csv_round_trip(tmp_path: Path) -> None:
    rows = [
        {"target": "qpp-cpu", "n": 20, "median_s": 3.4},
        {"target": "nvidia-fp64", "n": 20, "median_s": 0.01},
    ]
    path = io.write_csv(tmp_path / "out" / "bench.csv", rows, FIELDS)
    back = io.read_csv(path)
    assert [r["target"] for r in back] == ["qpp-cpu", "nvidia-fp64"]
    assert back[0]["median_s"] == "3.4"


def test_csv_rejects_unknown_column(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        row = {"target": "a", "n": 1, "median_s": 1, "oops": 2}
        io.write_csv(tmp_path / "x.csv", [row], FIELDS)
    assert not (tmp_path / "x.csv").exists()


def test_failed_write_leaves_no_temp_files(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        io.write_csv(tmp_path / "x.csv", [{"bad": 1}], FIELDS)
    assert list(tmp_path.iterdir()) == []


def test_metadata_is_complete_json(tmp_path: Path) -> None:
    hw = HardwareInfo(False, (), "test-cpu", 2, 8.0, 4.0, "3.13.0", "linux")
    path = io.write_metadata(tmp_path / "run_metadata.json", {"experiment": "unit"}, hw)
    meta = json.loads(path.read_text(encoding="utf-8"))
    for key in ("timestamp_utc", "git_sha", "argv", "packages", "hardware", "experiment"):
        assert key in meta
    assert meta["hardware"]["cpu_model"] == "test-cpu"
    assert meta["packages"]["cudaq"] == "0.17.0"


def test_git_sha_outside_repo_is_unknown(tmp_path: Path) -> None:
    assert io.git_sha(cwd=tmp_path) == "unknown"
