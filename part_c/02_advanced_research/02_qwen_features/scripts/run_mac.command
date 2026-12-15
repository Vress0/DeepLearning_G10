#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")/../.." && pwd)
G10_LAB="$here"
. "$G10_LAB/shared/env.sh"
cd "$here"
export OMP_NUM_THREADS=4
if [ -x "$here/.venv/bin/python" ]; then
    python_bin="$here/.venv/bin/python"
else
    python_bin="$here/../01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python"
fi
if [ "$#" -eq 0 ]; then set -- --downloads; fi
exec "$python_bin" -B -u "$here/02_qwen_features/scripts/run_round.py" "$@"
