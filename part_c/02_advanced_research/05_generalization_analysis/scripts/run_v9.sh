#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
G10_LAB=$(cd .. && pwd)
. "$G10_LAB/shared/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
py="${G10_PYTHON:-$PWD/../../01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python}"
if [[ ! -s results/v8_context_runs.csv ]]; then "$py" -u evaluation/v8_check.py; fi
"$py" -B ../06_kaggle_submission/builders/build_v9.py
"$py" -u evaluation/v9_study.py
"$py" -u evaluation/verify_v9.py
"$py" -B analysis/v9_plot.py
"$py" -B -m pytest -q -p no:cacheprovider ../tests/test_v9.py
