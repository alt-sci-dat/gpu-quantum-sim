# ADR-6: Results are data; plots and README are generated from them

Status: Accepted, 2026-12-15

## Context
Hand-typed numbers in a README drift from the data after every rerun.

## Decision
Experiments write CSVs and `results/run_metadata.json` (git SHA, package versions, hardware, arguments) through `common/io.py`, atomically and in CSV/JSON only. Plot scripts read only CSVs. `scripts/build_readme.py` fills the README from a template and the CSVs, and `tests/test_readme.py` checks every number.

## Consequences
No pickle, eval or exec anywhere in the results path, so loading results cannot run code.
