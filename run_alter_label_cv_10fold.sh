#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/user/ankit/Brain_graph1
ALTER_DIR="$ROOT/ALTER"
ATLAS="${ATLAS:-Craddock}"
DATASET_PATH="${DATASET_PATH:-$ROOT/ABIDE_data/$ATLAS}"
FOLD_DIR="${FOLD_DIR:-$ROOT/common_splits/$ATLAS/abide_${ATLAS,,}_label_stratified_10fold_seed42}"
BUNDLE_PATH="${BUNDLE_PATH:-$ROOT/common_splits/$ATLAS/abide_${ATLAS,,}.npy}"
EPOCHS="${EPOCHS:-200}"
TUNE_THRESHOLD="${TUNE_THRESHOLD:-false}"
THRESHOLD_METRIC="${THRESHOLD_METRIC:-f1}"
MODEL_NAME="${MODEL_NAME:-lrbgt}"
USE_BGA="${USE_BGA:-false}"
PATCH_SIZE="${PATCH_SIZE:-16}"
BGA_DROPOUT="${BGA_DROPOUT:-0.1}"
BGA_RESIDUAL_GATE="${BGA_RESIDUAL_GATE:-false}"
BGA_GATE_INIT="${BGA_GATE_INIT:-0.25}"
BGA_GATE_TYPE="${BGA_GATE_TYPE:-global}"
BGA_CLUSTER_QUALITY_WEIGHTING="${BGA_CLUSTER_QUALITY_WEIGHTING:-false}"
BGA_CLUSTER_QUALITY_ALPHA="${BGA_CLUSTER_QUALITY_ALPHA:-1.0}"
BGA_CLUSTER_QUALITY_MIN="${BGA_CLUSTER_QUALITY_MIN:-0.25}"
BGA_PARALLEL_FUSION="${BGA_PARALLEL_FUSION:-false}"
BGA_PARALLEL_DROPOUT="${BGA_PARALLEL_DROPOUT:-0.1}"
USE_METIS_CLUSTERS="${USE_METIS_CLUSTERS:-false}"
METIS_TOP_K="${METIS_TOP_K:-12}"
METIS_POSITIVE_ONLY="${METIS_POSITIVE_ONLY:-false}"
METIS_DISEASE_AWARE="${METIS_DISEASE_AWARE:-false}"
METIS_DISEASE_LAMBDA="${METIS_DISEASE_LAMBDA:-0.25}"
METIS_DISEASE_LABEL="${METIS_DISEASE_LABEL:-1.0}"
METIS_SOFT_MEMBERSHIP="${METIS_SOFT_MEMBERSHIP:-false}"
METIS_SOFT_OVERLAP_COUNT="${METIS_SOFT_OVERLAP_COUNT:-1}"
METIS_SOFT_MIN_RATIO="${METIS_SOFT_MIN_RATIO:-0.75}"
METIS_SOFT_SECONDARY_WEIGHT="${METIS_SOFT_SECONDARY_WEIGHT:-0.5}"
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
    if [[ "$METIS_DISEASE_AWARE" == "true" ]]; then
      CLUSTER_DIR="$FOLD_DIR/disease_aware_metis_patch${PATCH_SIZE}_top${METIS_TOP_K}_lambda${METIS_DISEASE_LAMBDA}"
    else
      CLUSTER_DIR="$FOLD_DIR/metis_patch${PATCH_SIZE}_top${METIS_TOP_K}"
    fi
    mkdir -p "$CLUSTER_DIR"
    HARD_CLUSTER_FILE="$CLUSTER_DIR/${fold_name}_clusters.npz"

    if [[ ! -f "$HARD_CLUSTER_FILE" ]]; then
      if [[ "$METIS_DISEASE_AWARE" == "true" ]]; then
        CLUSTER_CMD=(
          python3 "$ROOT/common_splits/generate_disease_aware_metis_roi_clusters.py"
          --bundle_path "$BUNDLE_PATH"
          --split_path "$fold_file"
          --output_path "$HARD_CLUSTER_FILE"
          --patch_size "$PATCH_SIZE"
          --top_k "$METIS_TOP_K"
          --disease_lambda "$METIS_DISEASE_LAMBDA"
          --disease_label "$METIS_DISEASE_LABEL"
        )
      else
        CLUSTER_CMD=(
          python3 "$ROOT/common_splits/generate_metis_roi_clusters.py"
          --bundle_path "$BUNDLE_PATH"
          --split_path "$fold_file"
          --output_path "$HARD_CLUSTER_FILE"
          --patch_size "$PATCH_SIZE"
          --top_k "$METIS_TOP_K"
        )
      fi
      if [[ "$METIS_POSITIVE_ONLY" == "true" ]]; then
        CLUSTER_CMD+=(--positive_only)
      fi
      "${CLUSTER_CMD[@]}"
    fi

    CLUSTER_FILE="$HARD_CLUSTER_FILE"
    if [[ "$METIS_SOFT_MEMBERSHIP" == "true" ]]; then
      SOFT_CLUSTER_DIR="${CLUSTER_DIR}_soft_overlap${METIS_SOFT_OVERLAP_COUNT}_ratio${METIS_SOFT_MIN_RATIO}_w${METIS_SOFT_SECONDARY_WEIGHT}"
      mkdir -p "$SOFT_CLUSTER_DIR"
      SOFT_CLUSTER_FILE="$SOFT_CLUSTER_DIR/${fold_name}_clusters.npz"
      if [[ ! -f "$SOFT_CLUSTER_FILE" ]]; then
        python3 "$ROOT/common_splits/generate_soft_metis_roi_clusters.py" \
          --hard_cluster_file "$HARD_CLUSTER_FILE" \
          --output_path "$SOFT_CLUSTER_FILE" \
          --overlap_count "$METIS_SOFT_OVERLAP_COUNT" \
          --min_ratio "$METIS_SOFT_MIN_RATIO" \
          --secondary_weight "$METIS_SOFT_SECONDARY_WEIGHT"
      fi
      CLUSTER_FILE="$SOFT_CLUSTER_FILE"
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
    "training.tune_threshold=$TUNE_THRESHOLD"
    "training.threshold_metric=$THRESHOLD_METRIC"
    "model.use_bga=$USE_BGA"
    "model.bga_patch_size=$PATCH_SIZE"
    "model.bga_dropout=$BGA_DROPOUT"
    "model.bga_residual_gate=$BGA_RESIDUAL_GATE"
    "model.bga_gate_init=$BGA_GATE_INIT"
    "model.bga_gate_type=$BGA_GATE_TYPE"
    "model.bga_cluster_quality_weighting=$BGA_CLUSTER_QUALITY_WEIGHTING"
    "model.bga_cluster_quality_alpha=$BGA_CLUSTER_QUALITY_ALPHA"
    "model.bga_cluster_quality_min=$BGA_CLUSTER_QUALITY_MIN"
    "model.bga_parallel_fusion=$BGA_PARALLEL_FUSION"
    "model.bga_parallel_dropout=$BGA_PARALLEL_DROPOUT"
  )
  CMD+=("${EXTRA_ARGS[@]}")
  "${CMD[@]}"
done
