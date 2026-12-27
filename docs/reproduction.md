# Reproduction guide

## 1. Install

Use Python 3.12 and install the package with the test and plotting extras:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install -e '.[test,plots]'
```

The exact package pins are in `pyproject.toml`.

## 2. Software checks

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -B paper/supplement/reproduce.py
.venv/bin/python -B paper/supplement/verify_tables.py
.venv/bin/python -B paper/supplement/check_clique.py
```

The release check was 69 passed and 28 skipped. Skips are restricted to tests that require `gurobipy`. The deterministic supplementary checks validate the published CSV tables and the three-flight clique examples.

## 3. Inputs

The 74 synthetic inputs are under `inputs/synthetic/`. Their SHA-256 digests are in `data/synthetic_manifest.csv`. The manuscript's supplementary scripts refer to these inputs with portable relative paths.

The Incheon provider matrices are not redistributed. Use the provider-authorized files with `agap_sat.official_data` and preserve their provenance when regenerating the converted summary.

## 4. Manuscript

The source is under `paper/`. The release PDF is outside this repository in `output/caie_revision_v19_20261227/CAIE_manuscript.pdf`. A local LaTeX build can be made from `paper/` when TeX Live and the referenced fonts are installed.
