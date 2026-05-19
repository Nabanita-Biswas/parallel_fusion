#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/user/ankit/Brain_graph1
ALTER_DIR="$ROOT/ALTER"
ATLAS="${ATLAS:-Craddock}"
DATASET_PATH="${DATASET_PATH:-$ROOT/ABIDE_data/$ATLAS}"
FOLD_DIR="${FOLD_DIR:-$ROOT/common_splits/$ATLAS/abide_${ATLAS,,}_label_stratified_10fold_seed42}"
BUNDLE_PATH="${BUNDLE_PATH:-$ROOT/common_splits/$ATLAS/abide_${ATLAS,,}.npy}"
EPOCHS="${EPOCHS:-200}"
MODEL_NAME="${MODEL_NAME:-lrbgt}"
USE_BGA="${USE_BGA:-false}"
PATCH_SIZE="${PATCH_SIZE:-16}"
USE_METIS_CLUSTERS="${USE_METIS_CLUSTERS:-false}"
METIS_TOP_K="${METIS_TOP_K:-12}"
METIS_POSITIVE_ONLY="${METIS_POSITIVE_ONLY:-false}"
SEED="${SEED:-42}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-gnn}"

# Conda activation/deactivation hooks are not always nounset-safe.
set +u
source /home/user/miniconda3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV_NAME"
set -u

cd "$ALTER_DIR"

for fold_file in "$FOLD_DIR"/fold_*.npz; do
  fold_name="$(basename "$fold_file" .npz)"
  echo "Running $fold_name with split $fold_file"
  EXTRA_ARGS=()

  if [[ "$USE_BGA" == "true" && "$USE_METIS_CLUSTERS" == "true" ]]; then
    CLUSTER_DIR="$FOLD_DIR/metis_patch${PATCH_SIZE}_top${METIS_TOP_K}"
    mkdir -p "$CLUSTER_DIR"
    CLUSTER_FILE="$CLUSTER_DIR/${fold_name}_clusters.npz"

    if [[ ! -f "$CLUSTER_FILE" ]]; then
      CLUSTER_CMD=(
        python3 "$ROOT/common_splits/generate_metis_roi_clusters.py"
        --bundle_path "$BUNDLE_PATH"
        --split_path "$fold_file"
        --output_path "$CLUSTER_FILE"
        --patch_size "$PATCH_SIZE"
        --top_k "$METIS_TOP_K"
      )
      if [[ "$METIS_POSITIVE_ONLY" == "true" ]]; then
        CLUSTER_CMD+=(--positive_only)
      fi
      "${CLUSTER_CMD[@]}"
    fi

    EXTRA_ARGS+=("model.bga_cluster_file=$CLUSTER_FILE")
  fi

  CMD=(
    python3 -m alter
    "model=$MODEL_NAME"
    "dataset=ABIDE"
    "dataset.path=$DATASET_PATH"
    "dataset.split_path=$fold_file"
    "repeat_time=1"
    "seed=$SEED"
    "training.epochs=$EPOCHS"
    "model.use_bga=$USE_BGA"
    "model.bga_patch_size=$PATCH_SIZE"
  )
  CMD+=("${EXTRA_ARGS[@]}")
  "${CMD[@]}"
done
