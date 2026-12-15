#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")/../.." && pwd)
G10_LAB="$here"
. "$G10_LAB/shared/env.sh"
cd "$here"
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
python_bin="$here/../01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python"
"$python_bin" -B -u "$here/03_clustering_matching/features/mac_roberta.py" "$@"
if [ -f "$here/local/g10_Qwen7B.csv" ]; then
    set -- "$@" --qwen7b "$here/local/g10_Qwen7B.csv"
fi
exec "$python_bin" -B -u "$here/03_clustering_matching/evaluation/evaluate_mac.py" "$@"
