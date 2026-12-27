#!/usr/bin/env bash
# Reproduction wrapper for a configured experiment host. No automatic power operations.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="../sat_agap/src"
export PYTHONDONTWRITEBYTECODE=1
python3 -u batch.py check
python3 -u batch.py pilot
python3 -u batch.py full
