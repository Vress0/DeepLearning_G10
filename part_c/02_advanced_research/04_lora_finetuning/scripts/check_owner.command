#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")/../.." && pwd)
G10_LAB="$here"
. "$G10_LAB/shared/env.sh"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec "$here/../01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python" -B "$here/04_lora_finetuning/evaluation/evaluate_owner.py" "$@"
