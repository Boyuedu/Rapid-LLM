#!/usr/bin/env bash
set -euo pipefail

mode=${1:-full}
if [[ $# -gt 1 ]]; then
    echo "Usage: bash reproduce.sh [review|quick|full]" >&2
    exit 2
fi
case "$mode" in
    review|quick|full) ;;
    *) echo "Usage: bash reproduce.sh [review|quick|full]" >&2; exit 2 ;;
esac

cd "$(dirname "$0")"
export PROJECT3_MODE="$mode"
export PROJECT3_RESULTS="${PROJECT3_RESULTS:-$PWD/project3_results}"
export PROJECT3_PYTHON="${PROJECT3_PYTHON:-$(python -c 'import sys; print(sys.executable)')}"
output_dir="$PROJECT3_RESULTS/$mode"
mkdir -p "$output_dir"

# The notebook cells are plain Python. Execute them in order using this environment.
export MPLBACKEND=Agg
python -m nbconvert --to python --stdout project3_block_diffusion_final.ipynb | python -

echo "Completed $mode. Results: $output_dir"
