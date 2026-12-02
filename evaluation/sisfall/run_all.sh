#!/usr/bin/env bash
# Reproduce the SisFall benchmark from scratch on CPU.
#   1. download + verify SisFall into data/external/SisFall/   (~750 MB, needs git)
#   2. parse, convert to g and deg/s, decimate 200 -> 20 Hz, cache
#   3. train 3 autoencoder variants x 5 subject splits, score every window
#   4. rule baseline, thresholds, metrics, figures
# Outputs: evaluation/results/sisfall.json, evaluation/figures/sisfall_*.png
# Run from anywhere:  bash evaluation/sisfall/run_all.sh
# Uses $PYTHON if set, else python. Python is run with -I (isolated mode) so
# nothing in the working directory or the downloaded data can shadow a module.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"

"$PY" -I "$HERE/download.py"
"$PY" -I "$HERE/loader.py"
"$PY" -I "$HERE/train.py"
"$PY" -I "$HERE/evaluate.py"
