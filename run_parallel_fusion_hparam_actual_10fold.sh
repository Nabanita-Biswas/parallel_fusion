#!/usr/bin/env bash
set -euo pipefail

# Actual full 10-fold hyperparameter sweep for ALTER+BGA+METIS+ParallelFusion.
# This wrapper avoids accidentally reusing smoke-test settings such as EPOCHS=1,
# MAX_SETTINGS=1, or MAX_FOLDS=1 from the shell.

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CONDA_ENV_NAME="${CONDA_ENV_NAME:-gnn310}"
export EPOCHS="${EPOCHS:-200}"
export SEED="${SEED:-42}"
export MAX_SETTINGS=0
export MAX_FOLDS=0
export SWEEP_NAME="${SWEEP_NAME:-parallel_fusion_hparam_10fold_seed${SEED}_$(date +%m-%d-%H-%M-%S)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

bash "$SCRIPT_DIR/run_parallel_fusion_hparam_10fold.sh"
