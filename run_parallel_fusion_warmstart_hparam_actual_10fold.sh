#!/usr/bin/env bash
set -euo pipefail

# Full 10-fold hyperparameter sweep initialized from saved
# ALTER+BGA+METIS+ParallelFusion fold checkpoints.

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CONDA_ENV_NAME="${CONDA_ENV_NAME:-gnn310}"
export EPOCHS="${EPOCHS:-200}"
export SEED="${SEED:-42}"
export MAX_SETTINGS=0
export MAX_FOLDS=0
export WARM_START_FROM_SAVED_PARALLEL_FUSION=true
export WARM_START_STRICT="${WARM_START_STRICT:-true}"
export SWEEP_NAME="${SWEEP_NAME:-parallel_fusion_warmstart_hparam_10fold_seed${SEED}_$(date +%m-%d-%H-%M-%S)}"

export SAVED_PARALLEL_FUSION_RESULT_ROOT="${SAVED_PARALLEL_FUSION_RESULT_ROOT:-/home/user/ankit/Brain_graph1/ALTER/result}"
export SAVED_PARALLEL_FUSION_RESULT_DIRS="${SAVED_PARALLEL_FUSION_RESULT_DIRS:-06-11-00-32-45 06-11-00-42-22 06-11-00-51-38 06-11-01-01-09 06-11-01-10-43 06-11-01-20-20 06-11-01-29-59 06-11-01-39-32 06-11-01-48-49 06-11-01-58-23}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

bash "$SCRIPT_DIR/run_parallel_fusion_hparam_10fold.sh"
