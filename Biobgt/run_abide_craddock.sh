#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_SH="${CONDA_SH:-/home/user/miniconda3/etc/profile.d/conda.sh}"
ENV_NAME="${ENV_NAME:-gnn}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-16}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-auto}"
AMP="${AMP:-false}"
PATIENCE="${PATIENCE:-30}"
MIN_DELTA="${MIN_DELTA:-0.0}"

if [[ ! -f "$CONDA_SH" ]]; then
  echo "Conda activation script not found: $CONDA_SH" >&2
  exit 1
fi

# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$ENV_NAME"

cd "$SCRIPT_DIR"

EXTRA_ARGS=()
if [[ "$AMP" == "true" ]]; then
  EXTRA_ARGS+=(--amp)
fi

python experiments/train_abide_craddock.py \
  --data-dir /home/user/ankit/Brain_graph1/ABIDE_data/Craddock \
  --split-file /home/user/ankit/Brain_graph1/common_splits/Craddock/abide_craddock_site_70_10_20_seed42.npz \
  --outdir /home/user/ankit/Brain_graph1/Biobgt/results/abide_craddock_seed"${SEED}" \
  --seed "$SEED" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --device "$DEVICE" \
  --patience "$PATIENCE" \
  --min-delta "$MIN_DELTA" \
  "${EXTRA_ARGS[@]}" \
  "$@"
