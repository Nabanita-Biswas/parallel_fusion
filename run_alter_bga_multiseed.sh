#!/usr/bin/env bash

set -euo pipefail

ROOT="${ROOT:-/home/user/ankit/Brain_graph1/ALTER}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-gnn}"
ATLAS_PATH="${ATLAS_PATH:-/home/user/ankit/Brain_graph1/ABIDE_data/Craddock}"
SPLIT_PATH="${SPLIT_PATH:-/home/user/ankit/Brain_graph1/common_splits/Craddock/abide_craddock_site_70_10_20_seed42.npz}"
EPOCHS="${EPOCHS:-200}"
SEEDS="${SEEDS:-11 22 33}"
PATCH_SIZE="${PATCH_SIZE:-16}"
USE_PATCH_ATTN="${USE_PATCH_ATTN:-true}"
BGA_DROPOUT="${BGA_DROPOUT:-0.1}"
RUN_LOG_DIR="${RUN_LOG_DIR:-$ROOT/multiseed_logs}"

activate_conda() {
  # shellcheck disable=SC1091
  source /home/user/miniconda3/etc/profile.d/conda.sh
  conda activate "$CONDA_ENV_NAME"
}

latest_result_dir() {
  local result_root="$1"
  find "$result_root" -maxdepth 1 -mindepth 1 -type d -printf '%f\n' 2>/dev/null | sort | tail -n 1 || true
}

main() {
  mkdir -p "$RUN_LOG_DIR"
  activate_conda
  cd "$ROOT"

  for seed in $SEEDS; do
    echo "Running ALTER+BGA with seed=$seed"
    before_latest="$(latest_result_dir "$ROOT/result")"
    log_file="$RUN_LOG_DIR/alter_bga_seed_${seed}.log"

    python3 -m alter \
      model=lrbgt \
      dataset=ABIDE \
      dataset.path="$ATLAS_PATH" \
      dataset.split_path="$SPLIT_PATH" \
      repeat_time=1 \
      training.epochs="$EPOCHS" \
      seed="$seed" \
      model.use_bga=true \
      model.bga_patch_size="$PATCH_SIZE" \
      model.bga_use_patch_attn="$USE_PATCH_ATTN" \
      model.bga_dropout="$BGA_DROPOUT" \
      2>&1 | tee "$log_file"

    after_latest="$(latest_result_dir "$ROOT/result")"
    if [[ -z "$after_latest" || "$after_latest" == "$before_latest" ]]; then
      echo "Could not detect a new result directory for seed=$seed" >&2
      exit 1
    fi
    echo "seed=$seed result_dir=$ROOT/result/$after_latest" | tee -a "$log_file"
  done

  echo
  echo "Run summary:"
  grep -h "^seed=.*result_dir=" "$RUN_LOG_DIR"/alter_bga_seed_*.log || true
}

main "$@"
