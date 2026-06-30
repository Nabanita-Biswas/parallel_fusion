#!/usr/bin/env bash
set -euo pipefail

# LLM-guided biological METIS clustering for ALTER+BGA+ParallelFusion.
# This keeps RRWP disabled and biases METIS with Qwen ROI biological similarity.

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
DATA_ROOT="${DATA_ROOT:-/home/user/ankit/Brain_graph1}"
RESULTS_ROOT="${RESULTS_ROOT:-$REPO_DIR/results_llm_guided_metis_parallel_fusion}"

ATLAS="${ATLAS:-Craddock}"
DATASET_PATH="${DATASET_PATH:-$DATA_ROOT/ABIDE_data/$ATLAS}"
FOLD_DIR="${FOLD_DIR:-$DATA_ROOT/common_splits/$ATLAS/abide_${ATLAS,,}_label_stratified_10fold_seed42}"
BUNDLE_PATH="${BUNDLE_PATH:-$DATA_ROOT/common_splits/$ATLAS/abide_${ATLAS,,}.npy}"
LLM_SIMILARITY_PATH="${LLM_SIMILARITY_PATH:-$DATA_ROOT/common_splits/$ATLAS/craddock_qwen4b_roi_similarity.npy}"
METIS_GENERATOR="${METIS_GENERATOR:-$DATA_ROOT/common_splits/generate_metis_roi_clusters.py}"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-gnn310}"
PYTHON_BIN="${PYTHON_BIN:-/home/user/miniconda3/envs/$CONDA_ENV_NAME/bin/python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-200}"
MAX_SETTINGS="${MAX_SETTINGS:-0}"
MAX_FOLDS="${MAX_FOLDS:-0}"

PATCH_SIZE="${PATCH_SIZE:-16}"
METIS_TOP_K="${METIS_TOP_K:-8}"
BGA_DROPOUT="${BGA_DROPOUT:-0.10}"
BGA_PARALLEL_DROPOUT="${BGA_PARALLEL_DROPOUT:-0.10}"
BGA_GATE_INIT="${BGA_GATE_INIT:-0.25}"
BGA_GATE_TYPE="${BGA_GATE_TYPE:-global}"
BGA_CLUSTER_QUALITY_WEIGHTING="${BGA_CLUSTER_QUALITY_WEIGHTING:-true}"
BGA_CLUSTER_QUALITY_ALPHA="${BGA_CLUSTER_QUALITY_ALPHA:-1.0}"
BGA_CLUSTER_QUALITY_MIN="${BGA_CLUSTER_QUALITY_MIN:-0.25}"
TUNE_THRESHOLD="${TUNE_THRESHOLD:-true}"
THRESHOLD_METRIC="${THRESHOLD_METRIC:-balanced_accuracy}"
TEXT_EMBEDDING_FILE="${TEXT_EMBEDDING_FILE:-}"
TEXT_EMBEDDING_FUSION="${TEXT_EMBEDDING_FUSION:-none}"
TEXT_EMBEDDING_DROPOUT="${TEXT_EMBEDDING_DROPOUT:-0.0}"

WARM_START_FROM_SAVED_PARALLEL_FUSION="${WARM_START_FROM_SAVED_PARALLEL_FUSION:-false}"
WARM_START_STRICT="${WARM_START_STRICT:-true}"
SAVED_PARALLEL_FUSION_RESULT_ROOT="${SAVED_PARALLEL_FUSION_RESULT_ROOT:-/home/user/ankit/Brain_graph1/ALTER/result}"
SAVED_PARALLEL_FUSION_RESULT_DIRS="${SAVED_PARALLEL_FUSION_RESULT_DIRS:-06-11-00-32-45 06-11-00-42-22 06-11-00-51-38 06-11-01-01-09 06-11-01-10-43 06-11-01-20-20 06-11-01-29-59 06-11-01-39-32 06-11-01-48-49 06-11-01-58-23}"
read -r -a SAVED_PARALLEL_FUSION_RESULT_DIR_ARRAY <<< "$SAVED_PARALLEL_FUSION_RESULT_DIRS"

# name|fc_similarity_weight|llm_similarity_weight
SETTINGS="${SETTINGS:-pf_metis_fc_only|1.00|0.00 pf_metis_fc_llm005|0.95|0.05 pf_metis_fc_llm010|0.90|0.10 pf_metis_fc_llm020|0.80|0.20}"

SWEEP_NAME="${SWEEP_NAME:-llm_guided_metis_parallel_fusion_$(date +%m-%d-%H-%M-%S)}"
SWEEP_DIR="$RESULTS_ROOT/$SWEEP_NAME"
LEADERBOARD="$SWEEP_DIR/leaderboard.csv"
mkdir -p "$SWEEP_DIR"

set +u
CONDA_SH="${CONDA_SH:-/home/user/miniconda3/etc/profile.d/conda.sh}"
if [[ -f "$CONDA_SH" ]]; then
  source "$CONDA_SH"
  conda activate "$CONDA_ENV_NAME"
else
  echo "Conda activation script not found at $CONDA_SH; using current Python: $PYTHON_BIN"
fi
set -u

cd "$REPO_DIR"

cat > "$SWEEP_DIR/sweep_config.txt" <<EOF
REPO_DIR=$REPO_DIR
DATA_ROOT=$DATA_ROOT
RESULTS_ROOT=$RESULTS_ROOT
SWEEP_NAME=$SWEEP_NAME
DATASET_PATH=$DATASET_PATH
FOLD_DIR=$FOLD_DIR
BUNDLE_PATH=$BUNDLE_PATH
LLM_SIMILARITY_PATH=$LLM_SIMILARITY_PATH
METIS_GENERATOR=$METIS_GENERATOR
SETTINGS=$SETTINGS
PATCH_SIZE=$PATCH_SIZE
METIS_TOP_K=$METIS_TOP_K
BGA_DROPOUT=$BGA_DROPOUT
BGA_PARALLEL_DROPOUT=$BGA_PARALLEL_DROPOUT
BGA_GATE_INIT=$BGA_GATE_INIT
TEXT_EMBEDDING_FILE=$TEXT_EMBEDDING_FILE
TEXT_EMBEDDING_FUSION=$TEXT_EMBEDDING_FUSION
TEXT_EMBEDDING_DROPOUT=$TEXT_EMBEDDING_DROPOUT
EPOCHS=$EPOCHS
SEED=$SEED
WARM_START_FROM_SAVED_PARALLEL_FUSION=$WARM_START_FROM_SAVED_PARALLEL_FUSION
SAVED_PARALLEL_FUSION_RESULT_ROOT=$SAVED_PARALLEL_FUSION_RESULT_ROOT
EOF

printf "setting,fc_weight,llm_weight,accuracy,test_auc,f1,sensitivity,specificity,std_accuracy,std_test_auc,std_f1,std_sensitivity,std_specificity,summary_csv\n" > "$LEADERBOARD"

run_setting_count=0
for setting in $SETTINGS; do
  run_setting_count=$((run_setting_count + 1))
  if [[ "$MAX_SETTINGS" != "0" && "$run_setting_count" -gt "$MAX_SETTINGS" ]]; then
    break
  fi

  IFS="|" read -r SETTING_NAME FC_WEIGHT LLM_WEIGHT <<< "$setting"
  SETTING_DIR="$SWEEP_DIR/$SETTING_NAME"
  LOG_DIR="$SETTING_DIR/logs"
  CLUSTER_DIR="$SETTING_DIR/clusters"
  RESULT_DIR="$SETTING_DIR/checkpoints"
  SUMMARY_CSV="$SETTING_DIR/${SETTING_NAME}_cv10fold_summary.csv"
  FOLD_MAP="$SETTING_DIR/fold_result_dirs.csv"
  mkdir -p "$LOG_DIR" "$CLUSTER_DIR" "$RESULT_DIR"

  echo "===== START LLM-GUIDED METIS SETTING $SETTING_NAME $(date) =====" | tee "$SETTING_DIR/setting.log"
  echo "fold,result_dir,best_model,model,training_process,train_log,cluster_file,warm_start_checkpoint" > "$FOLD_MAP"
  RESULT_DIRS=()

  run_fold_count=0
  for fold_file in "$FOLD_DIR"/fold_*.npz; do
    run_fold_count=$((run_fold_count + 1))
    if [[ "$MAX_FOLDS" != "0" && "$run_fold_count" -gt "$MAX_FOLDS" ]]; then
      break
    fi

    fold_name="$(basename "$fold_file" .npz)"
    fold_log="$LOG_DIR/${fold_name}_train.log"
    cluster_log="$LOG_DIR/${fold_name}_cluster.log"
    cluster_file="$CLUSTER_DIR/${fold_name}_clusters.npz"
    warm_start_checkpoint=""

    if [[ "$WARM_START_FROM_SAVED_PARALLEL_FUSION" == "true" ]]; then
      warm_start_result_dir="${SAVED_PARALLEL_FUSION_RESULT_DIR_ARRAY[$((run_fold_count - 1))]}"
      warm_start_checkpoint="$SAVED_PARALLEL_FUSION_RESULT_ROOT/$warm_start_result_dir/best_model.pt"
      if [[ ! -f "$warm_start_checkpoint" ]]; then
        echo "Missing warm-start checkpoint: $warm_start_checkpoint" >&2
        exit 1
      fi
    fi

    echo "===== START $SETTING_NAME $fold_name $(date) =====" | tee "$fold_log"

    CLUSTER_CMD=(
      "$PYTHON_BIN" "$METIS_GENERATOR"
      --bundle_path "$BUNDLE_PATH"
      --split_path "$fold_file"
      --output_path "$cluster_file"
      --patch_size "$PATCH_SIZE"
      --top_k "$METIS_TOP_K"
      --fc_similarity_weight "$FC_WEIGHT"
      --llm_similarity_weight "$LLM_WEIGHT"
      --rrwp_similarity_weight 0.0
      --log_path "$cluster_log"
    )
    if [[ "$LLM_WEIGHT" != "0.00" && "$LLM_WEIGHT" != "0" ]]; then
      CLUSTER_CMD+=(--llm_similarity_path "$LLM_SIMILARITY_PATH")
    fi

    printf '%q ' "${CLUSTER_CMD[@]}" > "$LOG_DIR/${fold_name}_cluster_command.txt"
    printf '\n' >> "$LOG_DIR/${fold_name}_cluster_command.txt"
    "${CLUSTER_CMD[@]}" 2>&1 | tee -a "$fold_log"

    TRAIN_CMD=(
      "$PYTHON_BIN" -m alter
      model=lrbgt
      dataset=ABIDE
      "dataset.path=$DATASET_PATH"
      "dataset.split_path=$fold_file"
      repeat_time=1
      "seed=$SEED"
      "training.epochs=$EPOCHS"
      "training.tune_threshold=$TUNE_THRESHOLD"
      "training.threshold_metric=$THRESHOLD_METRIC"
      model.use_bga=true
      "model.bga_cluster_file=$cluster_file"
      "model.bga_patch_size=$PATCH_SIZE"
      "model.bga_dropout=$BGA_DROPOUT"
      model.bga_parallel_fusion=true
      "model.bga_parallel_dropout=$BGA_PARALLEL_DROPOUT"
      model.bga_residual_gate=true
      "model.bga_gate_type=$BGA_GATE_TYPE"
      "model.bga_gate_init=$BGA_GATE_INIT"
      "model.bga_cluster_quality_weighting=$BGA_CLUSTER_QUALITY_WEIGHTING"
      "model.bga_cluster_quality_alpha=$BGA_CLUSTER_QUALITY_ALPHA"
      "model.bga_cluster_quality_min=$BGA_CLUSTER_QUALITY_MIN"
      "model.text_embedding_fusion=$TEXT_EMBEDDING_FUSION"
      "model.text_embedding_dropout=$TEXT_EMBEDDING_DROPOUT"
      "log_path=$RESULT_DIR/$fold_name"
      "hydra.run.dir=$SETTING_DIR/hydra/$fold_name"
    )
    if [[ "$TEXT_EMBEDDING_FUSION" != "none" ]]; then
      if [[ -z "$TEXT_EMBEDDING_FILE" || ! -f "$TEXT_EMBEDDING_FILE" ]]; then
        echo "TEXT_EMBEDDING_FILE is required and must exist when TEXT_EMBEDDING_FUSION=$TEXT_EMBEDDING_FUSION" >&2
        exit 1
      fi
      TRAIN_CMD+=("model.text_embedding_file=$TEXT_EMBEDDING_FILE")
    fi
    if [[ -n "$warm_start_checkpoint" ]]; then
      TRAIN_CMD+=("warm_start_path=$warm_start_checkpoint" "warm_start_strict=$WARM_START_STRICT")
    fi

    printf '%q ' "${TRAIN_CMD[@]}" > "$LOG_DIR/${fold_name}_train_command.txt"
    printf '\n' >> "$LOG_DIR/${fold_name}_train_command.txt"
    CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" "${TRAIN_CMD[@]}" 2>&1 | tee -a "$fold_log"

    latest_result="$(ls -1dt "$RESULT_DIR/$fold_name"/* | head -1)"
    RESULT_DIRS+=("$latest_result")
    echo "$fold_name,$latest_result,$latest_result/best_model.pt,$latest_result/model.pt,$latest_result/training_process.npy,$fold_log,$cluster_file,$warm_start_checkpoint" >> "$FOLD_MAP"
    echo "===== END $SETTING_NAME $fold_name $(date) result=$latest_result =====" | tee -a "$fold_log"
  done

  "$PYTHON_BIN" "$REPO_DIR/summarize_alter_cv10fold.py" \
    --label "ALTER+BGA+LLMGuidedMETIS+ParallelFusion_${SETTING_NAME}" \
    --result_dirs "${RESULT_DIRS[@]}" \
    --output_csv "$SUMMARY_CSV" \
    2>&1 | tee "$SETTING_DIR/summary.log"

  "$PYTHON_BIN" - "$SUMMARY_CSV" "$SETTING_NAME" "$FC_WEIGHT" "$LLM_WEIGHT" "$LEADERBOARD" <<'PY'
import csv
import sys
from pathlib import Path

summary_csv = Path(sys.argv[1])
setting = sys.argv[2]
fc_weight = sys.argv[3]
llm_weight = sys.argv[4]
leaderboard = Path(sys.argv[5])
rows = list(csv.DictReader(summary_csv.open()))
mean = next(row for row in rows if row["fold"] == "mean")
std = next(row for row in rows if row["fold"] == "std")
with leaderboard.open("a", newline="") as f:
    csv.writer(f).writerow([
        setting,
        fc_weight,
        llm_weight,
        mean["accuracy"],
        mean["test_auc"],
        mean["f1"],
        mean["sensitivity"],
        mean["specificity"],
        std["accuracy"],
        std["test_auc"],
        std["f1"],
        std["sensitivity"],
        std["specificity"],
        str(summary_csv),
    ])
PY

  echo "===== END LLM-GUIDED METIS SETTING $SETTING_NAME $(date) =====" | tee -a "$SETTING_DIR/setting.log"
done

echo "LLM-guided METIS ParallelFusion sweep saved to: $SWEEP_DIR"
echo "Leaderboard: $LEADERBOARD"
