#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
G10_LAB=$(cd .. && pwd)
. "$G10_LAB/shared/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python_bin="${G10_PYTHON:-$PWD/../../01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python}"
mkdir -p private results
pids=()
for fold in 0 1 2 3 4; do
    "$python_bin" -u analysis/extended.py --fold "$fold" >"private/extended$fold.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if [ "$failed" -ne 0 ]; then tail -n 12 private/extended*.log; exit 1; fi
"$python_bin" -u analysis/extended.py --collect
