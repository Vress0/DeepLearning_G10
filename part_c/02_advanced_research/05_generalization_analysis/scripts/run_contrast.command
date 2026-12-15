#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")/../.." && pwd)
G10_LAB="$here"
. "$G10_LAB/shared/env.sh"
cd "$here"
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$here/../01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python" -B -u 05_generalization_analysis/analysis/mac_contrast.py
