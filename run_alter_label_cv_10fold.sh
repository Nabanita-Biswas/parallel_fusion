#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/user/ankit/Brain_graph1
ALTER_DIR="$ROOT/ALTER"
ATLAS="${ATLAS:-Craddock}"
DATASET_PATH="${DATASET_PATH:-$ROOT/ABIDE_data/$ATLAS}"
FOLD_DIR="${FOLD_DIR:-$ROOT/common_splits/$ATLAS/abide_${ATLAS,,}_label_stratified_10fold_seed42}"
EPOCHS="${EPOCHS:-200}"
MODEL_NAME="${MODEL_NAME:-lrbgt}"
USE_BGA="${USE_BGA:-false}"
PATCH_SIZE="${PATCH_SIZE:-16}"
SEED="${SEED:-42}"

source /home/user/miniconda3/etc/profile.d/conda.sh
conda activate gnn

cd "$ALTER_DIR"

for fold_file in "$FOLD_DIR"/fold_*.npz; do
  fold_name="$(basename "$fold_file" .npz)"
  echo "Running $fold_name with split $fold_file"
  python3 -m alter \
    model="$MODEL_NAME" \
    dataset=ABIDE \
    dataset.path="$DATASET_PATH" \
    dataset.split_path="$fold_file" \
    repeat_time=1 \
    seed="$SEED" \
    training.epochs="$EPOCHS" \
    model.use_bga="$USE_BGA" \
    model.bga_patch_size="$PATCH_SIZE"
done
