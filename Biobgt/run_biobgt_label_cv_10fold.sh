#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/user/ankit/Brain_graph1}"
BIOBGT_DIR="$ROOT/Biobgt"
ATLAS="${ATLAS:-Craddock}"
DATASET_PATH="${DATASET_PATH:-$ROOT/ABIDE_data/$ATLAS}"
FOLD_DIR="${FOLD_DIR:-$ROOT/common_splits/$ATLAS/abide_${ATLAS,,}_label_stratified_10fold_seed42}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-16}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-auto}"
AMP="${AMP:-false}"
PATIENCE="${PATIENCE:-30}"
MIN_DELTA="${MIN_DELTA:-0.0}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-gnn}"
MAX_ROIS="${MAX_ROIS:-200}"
TIMEPOINTS="${TIMEPOINTS:-200}"
DIM_HIDDEN="${DIM_HIDDEN:-128}"
NUM_HEADS="${NUM_HEADS:-8}"
NUM_LAYERS="${NUM_LAYERS:-3}"
THRESHOLD="${THRESHOLD:-0.2}"
RESULT_ROOT="${RESULT_ROOT:-$BIOBGT_DIR/results/abide_craddock_label_cv10fold_seed${SEED}}"
CACHE_FILE="${CACHE_FILE:-$BIOBGT_DIR/cache/abide_craddock_biobgt_rois${MAX_ROIS}_t${TIMEPOINTS}_h${DIM_HIDDEN}_thr${THRESHOLD}.npz}"
SUMMARY_CSV="${SUMMARY_CSV:-$BIOBGT_DIR/biobgt_craddock_label_cv10fold_summary.csv}"

if [[ ! -d "$FOLD_DIR" ]]; then
  echo "Fold directory not found: $FOLD_DIR" >&2
  echo "Generate it with: python3 $ROOT/common_splits/generate_abide_label_stratified_10fold.py --labels_path $DATASET_PATH/Y.npy --output_dir $FOLD_DIR" >&2
  exit 1
fi

set +u
source /home/user/miniconda3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV_NAME"
set -u

cd "$BIOBGT_DIR"
mkdir -p "$RESULT_ROOT"

RESULT_DIRS=()
for fold_file in "$FOLD_DIR"/fold_*.npz; do
  fold_name="$(basename "$fold_file" .npz)"
  outdir="$RESULT_ROOT/$fold_name"
  echo "Running BioBGT $fold_name with split $fold_file"
  EXTRA_ARGS=()
  if [[ "$AMP" == "true" ]]; then
    EXTRA_ARGS+=(--amp)
  fi

  python experiments/train_abide_craddock.py \
    --data-dir "$DATASET_PATH" \
    --split-file "$fold_file" \
    --cache-file "$CACHE_FILE" \
    --outdir "$outdir" \
    --seed "$SEED" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --device "$DEVICE" \
    --max-rois "$MAX_ROIS" \
    --timepoints "$TIMEPOINTS" \
    --dim-hidden "$DIM_HIDDEN" \
    --num-heads "$NUM_HEADS" \
    --num-layers "$NUM_LAYERS" \
    --threshold "$THRESHOLD" \
    --patience "$PATIENCE" \
    --min-delta "$MIN_DELTA" \
    "${EXTRA_ARGS[@]}" \
    "$@"

  RESULT_DIRS+=("$outdir")
done

python experiments/summarize_biobgt_cv10fold.py \
  --result_dirs "${RESULT_DIRS[@]}" \
  --output_csv "$SUMMARY_CSV" \
  --label "BioBGT"
