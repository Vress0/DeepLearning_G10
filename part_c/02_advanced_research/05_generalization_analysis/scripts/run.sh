#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
G10_LAB=$(cd .. && pwd)
. "$G10_LAB/shared/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
export G10_PYTHON="${G10_PYTHON:-$PWD/../../01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python}"
mkdir -p private results
./scripts/run_curves.sh
"$G10_PYTHON" -u analysis/token_features.py
"$G10_PYTHON" -u analysis/distribution.py
./scripts/run_extended.sh
"$G10_PYTHON" -u evaluation/replay.py
"$G10_PYTHON" -u evaluation/v8_check.py
./scripts/run_v9.sh
"$G10_PYTHON" -u evaluation/evaluate_study.py
"$G10_PYTHON" -u evaluation/audit.py
"$G10_PYTHON" -u analysis/figures.py
"$G10_PYTHON" -m pytest -q -p no:cacheprovider ../tests/test_study.py
"$G10_PYTHON" -B scripts/package_report.py
