# AGAP MD-RLT reproducibility artifact

This private companion repository accompanies the manuscript **Tighter bounds for airport gate assignment using corridor and zone flows**. It packages the solver source, tests, 74 synthetic input instances, manuscript source, and deterministic table-checking scripts. The public paper claim is supported by the source and CSV summaries in this repository.

## Contents

- `src/agap_sat/` contains the exact MIP, SAT, MaxSAT, Lagrangian, and hybrid implementations.
- `inputs/synthetic/` contains the 74 synthetic instances used in the reported K21/Extra8/Sim38 analyses.
- `paper/` contains the current v19 manuscript source, supplementary data, and checks.
- `drivers/` contains the controlled-diagnostic drivers used for the reported LP/MIP runs.
- `tests/` contains the unit and regression suite.

The source snapshot was based on `sat_agap` commit `4ac68092a3ac8be1395fe3e500a265fda92f194a`.

## Reproduce the packaged checks

Python 3.12 is recommended. The commands below do not require a Gurobi license because they validate the deterministic, packaged analysis and the non-Gurobi test subset.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install -e '.[test,plots]'
.venv/bin/python -m pytest -q
.venv/bin/python -B paper/supplement/reproduce.py
.venv/bin/python -B paper/supplement/verify_tables.py
.venv/bin/python -B paper/supplement/check_clique.py
```

On the release machine, the test suite completed with **69 passed and 28 skipped**. The skipped cases exercise Gurobi-only paths when `gurobipy` is unavailable.

## Fresh solver reruns

A fresh MIP rerun requires Gurobi 12.0.3, a valid license supplied outside this repository, and the exact input staging described in `docs/reruns.md`. The license file is deliberately not included. Reported manuscript tables are checked from the packaged, immutable CSV and record archives.

## Data provenance

The 74 synthetic inputs are fully included and hashed in `data/synthetic_manifest.csv`. Original Incheon provider matrices are not redistributed. The conversion interface is documented in `src/agap_sat/official_data.py`.

## Citation and reuse

See `CITATION.cff` and `NOTICE.md`. This private artifact does not grant an open-source license at this stage.
