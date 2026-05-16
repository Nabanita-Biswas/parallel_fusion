#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_SH="/home/user/miniconda3/etc/profile.d/conda.sh"
ENV_NAME="${ENV_NAME:-gnn}"
ATLAS_PATH="${1:-/home/user/ankit/Brain_graph/ABIDE_data/Craddock}"
EPOCHS="${EPOCHS:-200}"
REPEAT_TIME="${REPEAT_TIME:-1}"
MODEL="${MODEL:-lrbgt}"

if [[ ! -d "$ATLAS_PATH" ]]; then
  echo "Dataset path not found: $ATLAS_PATH" >&2
  exit 1
fi

if [[ ! -f "$ATLAS_PATH/X.npz" || ! -f "$ATLAS_PATH/Y.npy" || ! -f "$ATLAS_PATH/demographics.csv" ]]; then
  echo "Dataset folder must contain X.npz, Y.npy, and demographics.csv: $ATLAS_PATH" >&2
  exit 1
fi

if [[ ! -f "$CONDA_SH" ]]; then
  echo "Conda activation script not found: $CONDA_SH" >&2
  exit 1
fi

cd "$SCRIPT_DIR"

before_latest="$(find result -maxdepth 1 -mindepth 1 -type d -printf '%f\n' 2>/dev/null | sort | tail -n 1 || true)"

source "$CONDA_SH"
conda activate "$ENV_NAME"

python3 -m alter \
  model="$MODEL" \
  dataset=ABIDE \
  dataset.path="$ATLAS_PATH" \
  repeat_time="$REPEAT_TIME" \
  training.epochs="$EPOCHS"

after_latest="$(find result -maxdepth 1 -mindepth 1 -type d -printf '%f\n' 2>/dev/null | sort | tail -n 1 || true)"

if [[ -z "$after_latest" || "$after_latest" == "$before_latest" ]]; then
  echo "Could not identify a new result directory in $SCRIPT_DIR/result" >&2
  exit 1
fi

RESULT_DIR="$SCRIPT_DIR/result/$after_latest"
METRICS_FILE="$RESULT_DIR/training_process.npy"

if [[ ! -f "$METRICS_FILE" ]]; then
  echo "Metrics file not found: $METRICS_FILE" >&2
  exit 1
fi

python3 - "$METRICS_FILE" "$RESULT_DIR" <<'PY'
import sys
import numpy as np

metrics_path = sys.argv[1]
result_dir = sys.argv[2]
arr = np.load(metrics_path, allow_pickle=True)
last = arr[-1]

print(f"Result directory: {result_dir}")
print(f"Epoch: {last['Epoch']}")
print(f"AUC: {last['Test AUC']:.6f}")
print(f"ROC-AUC: {last['Test AUC']:.6f}")
print(f"F1_score: {last['micro F1']:.6f}")
print(f"Sensitivity: {last['Test Sensitivity']:.6f}")
print(f"Specificity: {last['Test Specificity']:.6f}")
PY
