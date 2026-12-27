#!/bin/bash
# Reproduction wrapper. Requires an activated environment and a configured license.
set -eu
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/../sat_agap/src" PYTHONDONTWRITEBYTECODE=1
python3 prepare.py ../sat_agap
for stage in check pilot full
do
    python3 -u batch.py "$stage"
done
