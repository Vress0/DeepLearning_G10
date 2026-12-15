#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")/../.." && pwd)
G10_LAB="$here"
. "$G10_LAB/shared/env.sh"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
archive=$HOME/Downloads/g10_v6_t4_fold1.zip
if [ "$#" -gt 0 ]; then archive=$1; fi
if [ ! -f "$archive" ]; then
    echo "找不到 $archive，請確認 T4 正式訓練已完成並下載 ZIP。" >&2
    exit 1
fi
exec "$here/../01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python" -B "$here/04_lora_finetuning/evaluation/evaluate_v9_lora.py" "$archive" --fold 1 --t4
