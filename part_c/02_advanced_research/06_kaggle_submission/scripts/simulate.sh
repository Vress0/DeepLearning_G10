#!/bin/sh
# Launch from any directory. Reuse the project environment when available.
set -eu
here=$(cd "$(dirname "$0")/../.." && pwd)
G10_LAB="$here"
. "$G10_LAB/shared/env.sh"
if [ -x "$here/.venv/bin/python" ]; then
    python_bin="$here/.venv/bin/python"
elif [ -x "$here/../01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python" ]; then
    python_bin="$here/../01_stylometry_and_fusion/CP2/C_transformer_fusion/.venv/bin/python"
else
    python_bin=python3
fi
exec "$python_bin" -B -u "$here/06_kaggle_submission/scripts/simulate_submission.py" "$@"
