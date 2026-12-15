# ADR-10: Change control: no mid-build swaps

Status: Accepted, 2026-12-15

## Context
Swapping libraries, versions or methods mid-build makes earlier results incomparable and hides regressions.

## Decision
An ADR changes only through a new ADR that names its evidence and supersedes the old one; the old file stays, marked superseded. Dependency updates land in one dedicated pull request that reruns the full tests and `make quick`, and records new versions in `run_metadata.json`. CUDA-Q 0.17.0, `cudaq.chemistry` and SciPy COBYLA stay fixed until v1.0.0. Dependabot pull requests are reviewed, never auto-merged.

## Consequences
Slower to adopt new releases, by design.
