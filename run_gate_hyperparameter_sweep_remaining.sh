#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/user/ankit/Brain_graph1
ALTER_DIR="$ROOT/ALTER"
LOG_ROOT="$ALTER_DIR/hparam_logs"
RUN_ID="${RUN_ID:-global_gate_remaining_sweep}"
RUN_DIR="$LOG_ROOT/$RUN_ID"

PATCH_SIZES="${PATCH_SIZES:-8 12 16 20}"
GATE_INITS="${GATE_INITS:-0.10 0.25 0.50}"
BGA_DROPOUTS="${BGA_DROPOUTS:-0.05 0.10 0.20}"
GATE_TYPE="${BGA_GATE_TYPE:-global}"
METIS_TOP_K="${METIS_TOP_K:-12}"
EPOCHS="${EPOCHS:-200}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-gnn310}"

mkdir -p "$RUN_DIR"
cd "$ALTER_DIR"

{
  echo "RUN_ID=$RUN_ID"
  echo "PATCH_SIZES=$PATCH_SIZES"
  echo "GATE_INITS=$GATE_INITS"
  echo "BGA_DROPOUTS=$BGA_DROPOUTS"
  echo "BGA_GATE_TYPE=$GATE_TYPE"
  echo "METIS_TOP_K=$METIS_TOP_K"
  echo "EPOCHS=$EPOCHS"
  echo "CONDA_ENV_NAME=$CONDA_ENV_NAME"
} | tee "$RUN_DIR/sweep_config.txt"

is_completed_elsewhere() {
  local tag="$1"
  find "$LOG_ROOT" -mindepth 2 -maxdepth 2 -type f -name "${tag}.log" \
    -exec grep -l "Epoch\\[199/200\\]" {} \; | grep -q .
}

for patch_size in $PATCH_SIZES; do
  for gate_init in $GATE_INITS; do
    for dropout in $BGA_DROPOUTS; do
      tag="patch${patch_size}_gate${gate_init}_dropout${dropout}"
      log_file="$RUN_DIR/${tag}.log"

      if is_completed_elsewhere "$tag"; then
        echo "Skipping completed $tag"
        continue
      fi

      if [[ -f "$log_file" ]] && grep -q "Epoch\\[199/200\\]" "$log_file"; then
        echo "Skipping completed $tag"
        continue
      fi

      echo "Running $tag"
      echo "Log: $log_file"

      CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
      CONDA_ENV_NAME="$CONDA_ENV_NAME" \
      USE_BGA=true \
      USE_METIS_CLUSTERS=true \
      BGA_RESIDUAL_GATE=true \
      BGA_GATE_TYPE="$GATE_TYPE" \
      BGA_GATE_INIT="$gate_init" \
      BGA_DROPOUT="$dropout" \
      PATCH_SIZE="$patch_size" \
      METIS_TOP_K="$METIS_TOP_K" \
      EPOCHS="$EPOCHS" \
      bash run_alter_label_cv_10fold.sh 2>&1 | tee "$log_file"
    done
  done
done

echo "Remaining sweep logs saved to $RUN_DIR"
