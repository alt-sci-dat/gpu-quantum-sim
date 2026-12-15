"""Results I/O: CSV rows and run metadata, nothing executable (ADR-6).

Experiments write CSVs plus ``run_metadata.json``; plots and the README are
built only from those files. Writes are atomic (temp file, then rename) so an
interrupted run never leaves a half-written CSV that a plot would trust.
Formats are CSV and JSON only: no pickle, no eval.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from gpu_quantum_sim.common.hardware import HardwareInfo, detect_hardware

TRACKED_PACKAGES = (
    "cudaq",
    "cuda-quantum-cu12",
    "cuda-quantum-cu13",
    "custatevec-cu12",
    "custatevec-cu13",
    "numpy",
    "scipy",
    "pyscf",
    "openfermion",
    "openfermionpyscf",
    "matplotlib",
)


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    """Create ``path`` (and parents) if needed and return it as a ``Path``."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _atomic_write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_csv(
    path: str | os.PathLike[str],
    rows: Iterable[Mapping[str, Any]],
    fieldnames: Sequence[str],
) -> Path:
    """Write ``rows`` to ``path`` atomically, columns in ``fieldnames`` order.

    A row with a key outside ``fieldnames`` raises ``ValueError``: silently
    dropping a measured value is worse than failing.
    """
    import io as _io

    buf = _io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(fieldnames), extrasaction="raise")
    writer.writeheader()
    for row in rows:
        writer.writerow(dict(row))
    out = Path(path)
    _atomic_write_text(out, buf.getvalue())
    return out


def read_csv(path: str | os.PathLike[str]) -> list[dict[str, str]]:
    """Read a CSV written by ``write_csv`` back as a list of string dicts."""
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def git_sha(cwd: str | os.PathLike[str] | None = None) -> str:
    """Current commit, with ``-dirty`` if there are uncommitted changes; ``unknown`` outside git."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
            cwd=cwd,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
            cwd=cwd,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def package_versions(names: Iterable[str] = TRACKED_PACKAGES) -> dict[str, str]:
    """Installed versions of the packages that can change a result; absent ones are omitted."""
    found: dict[str, str] = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def build_metadata(
    extra: Mapping[str, Any] | None = None, hardware: HardwareInfo | None = None
) -> dict[str, Any]:
    """Everything needed to say where and how a run happened (ADR-6, ADR-11)."""
    hw = hardware if hardware is not None else detect_hardware()
    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "argv": sys.argv,
        "packages": package_versions(),
        "hardware": hw.to_dict(),
    }
    if extra:
        meta.update(extra)
    return meta


def write_metadata(
    path: str | os.PathLike[str],
    extra: Mapping[str, Any] | None = None,
    hardware: HardwareInfo | None = None,
) -> Path:
    """Write ``build_metadata(...)`` to ``path`` as pretty JSON, atomically."""
    out = Path(path)
    _atomic_write_text(out, json.dumps(build_metadata(extra, hardware), indent=2) + "\n")
    return out
