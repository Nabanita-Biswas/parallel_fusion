#!/usr/bin/env bash
set -euo pipefail

# Full 10-fold hyperparameter tuning for ALTER+BGA+METIS+ParallelFusion.
# All logs, checkpoints, summaries, and fold mappings are written under RESULTS_ROOT.

REPO_DIR="${REPO_DIR:-/home/user/ankit/Brain_graph1_parallel_fusion_export_code}"
DATA_ROOT="${DATA_ROOT:-/home/user/ankit/Brain_graph1}"
RESULTS_ROOT="${RESULTS_ROOT:-$REPO_DIR/results_hpam}"

ATLAS="${ATLAS:-Craddock}"
DATASET_PATH="${DATASET_PATH:-$DATA_ROOT/ABIDE_data/$ATLAS}"
FOLD_DIR="${FOLD_DIR:-$DATA_ROOT/common_splits/$ATLAS/abide_${ATLAS,,}_label_stratified_10fold_seed42}"
BUNDLE_PATH="${BUNDLE_PATH:-$DATA_ROOT/common_splits/$ATLAS/abide_${ATLAS,,}.npy}"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-gnn310}"
PYTHON_BIN="${PYTHON_BIN:-/home/user/miniconda3/envs/$CONDA_ENV_NAME/bin/python}"
EPOCHS="${EPOCHS:-200}"
SEED="${SEED:-42}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

TUNE_THRESHOLD="${TUNE_THRESHOLD:-true}"
THRESHOLD_METRIC="${THRESHOLD_METRIC:-balanced_accuracy}"

BGA_CLUSTER_QUALITY_WEIGHTING="${BGA_CLUSTER_QUALITY_WEIGHTING:-true}"
BGA_CLUSTER_QUALITY_ALPHA="${BGA_CLUSTER_QUALITY_ALPHA:-1.0}"
BGA_CLUSTER_QUALITY_MIN="${BGA_CLUSTER_QUALITY_MIN:-0.25}"
BGA_GATE_TYPE="${BGA_GATE_TYPE:-global}"

METIS_POSITIVE_ONLY="${METIS_POSITIVE_ONLY:-false}"
MAX_SETTINGS="${MAX_SETTINGS:-0}"  # 0 means run all settings.
MAX_FOLDS="${MAX_FOLDS:-0}"  # 0 means run all folds.
WARM_START_FROM_SAVED_PARALLEL_FUSION="${WARM_START_FROM_SAVED_PARALLEL_FUSION:-false}"
WARM_START_STRICT="${WARM_START_STRICT:-true}"

SAVED_PARALLEL_FUSION_RESULT_ROOT="${SAVED_PARALLEL_FUSION_RESULT_ROOT:-/home/user/ankit/Brain_graph1/ALTER/result}"
SAVED_PARALLEL_FUSION_RESULT_DIRS="${SAVED_PARALLEL_FUSION_RESULT_DIRS:-06-11-00-32-45 06-11-00-42-22 06-11-00-51-38 06-11-01-01-09 06-11-01-10-43 06-11-01-20-20 06-11-01-29-59 06-11-01-39-32 06-11-01-48-49 06-11-01-58-23}"
read -r -a SAVED_PARALLEL_FUSION_RESULT_DIR_ARRAY <<< "$SAVED_PARALLEL_FUSION_RESULT_DIRS"

SWEEP_NAME="${SWEEP_NAME:-parallel_fusion_10fold_$(date +%m-%d-%H-%M-%S)}"
SWEEP_DIR="$RESULTS_ROOT/$SWEEP_NAME"
LEADERBOARD="$SWEEP_DIR/leaderboard.csv"

mkdir -p "$SWEEP_DIR"

cat > "$SWEEP_DIR/sweep_config.txt" <<EOF
REPO_DIR=$REPO_DIR
DATA_ROOT=$DATA_ROOT
RESULTS_ROOT=$RESULTS_ROOT
SWEEP_NAME=$SWEEP_NAME
ATLAS=$ATLAS
DATASET_PATH=$DATASET_PATH
FOLD_DIR=$FOLD_DIR
BUNDLE_PATH=$BUNDLE_PATH
CONDA_ENV_NAME=$CONDA_ENV_NAME
PYTHON_BIN=$PYTHON_BIN
EPOCHS=$EPOCHS
SEED=$SEED
CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
TUNE_THRESHOLD=$TUNE_THRESHOLD
THRESHOLD_METRIC=$THRESHOLD_METRIC
BGA_CLUSTER_QUALITY_WEIGHTING=$BGA_CLUSTER_QUALITY_WEIGHTING
BGA_CLUSTER_QUALITY_ALPHA=$BGA_CLUSTER_QUALITY_ALPHA
BGA_CLUSTER_QUALITY_MIN=$BGA_CLUSTER_QUALITY_MIN
BGA_GATE_TYPE=$BGA_GATE_TYPE
METIS_POSITIVE_ONLY=$METIS_POSITIVE_ONLY
MAX_SETTINGS=$MAX_SETTINGS
MAX_FOLDS=$MAX_FOLDS
WARM_START_FROM_SAVED_PARALLEL_FUSION=$WARM_START_FROM_SAVED_PARALLEL_FUSION
WARM_START_STRICT=$WARM_START_STRICT
SAVED_PARALLEL_FUSION_RESULT_ROOT=$SAVED_PARALLEL_FUSION_RESULT_ROOT
SAVED_PARALLEL_FUSION_RESULT_DIRS=$SAVED_PARALLEL_FUSION_RESULT_DIRS
EOF

printf "setting,accuracy,test_auc,f1,sensitivity,specificity,std_accuracy,std_test_auc,std_f1,std_sensitivity,std_specificity,summary_csv\n" > "$LEADERBOARD"

# name|patch_size|metis_top_k|bga_dropout|parallel_dropout|gate_init
SETTINGS=(
  "p16_k12_d010_pd010_g025|16|12|0.10|0.10|0.25"
  "p16_k12_d010_pd005_g025|16|12|0.10|0.05|0.25"
  "p16_k12_d010_pd020_g025|16|12|0.10|0.20|0.25"
  "p16_k12_d005_pd010_g025|16|12|0.05|0.10|0.25"
  "p16_k12_d020_pd010_g025|16|12|0.20|0.10|0.25"
  "p16_k12_d010_pd010_g010|16|12|0.10|0.10|0.10"
  "p16_k12_d010_pd010_g050|16|12|0.10|0.10|0.50"
  "p12_k12_d010_pd010_g025|12|12|0.10|0.10|0.25"
  "p20_k12_d010_pd010_g025|20|12|0.10|0.10|0.25"
  "p16_k08_d010_pd010_g025|16|8|0.10|0.10|0.25"
  "p16_k16_d010_pd010_g025|16|16|0.10|0.10|0.25"
)

run_setting_count=0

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

for setting in "${SETTINGS[@]}"; do
  IFS="|" read -r SETTING_NAME PATCH_SIZE METIS_TOP_K BGA_DROPOUT BGA_PARALLEL_DROPOUT BGA_GATE_INIT <<< "$setting"
  run_setting_count=$((run_setting_count + 1))
  if [[ "$MAX_SETTINGS" != "0" && "$run_setting_count" -gt "$MAX_SETTINGS" ]]; then
    break
  fi

  SETTING_DIR="$SWEEP_DIR/$SETTING_NAME"
  LOG_DIR="$SETTING_DIR/logs"
  RESULT_DIR="$SETTING_DIR/checkpoints"
  CLUSTER_DIR="$SETTING_DIR/clusters"
  SUMMARY_CSV="$SETTING_DIR/${SETTING_NAME}_cv10fold_summary.csv"
  FOLD_MAP="$SETTING_DIR/fold_result_dirs.csv"

  mkdir -p "$LOG_DIR" "$RESULT_DIR" "$CLUSTER_DIR"

  cat > "$SETTING_DIR/setting_config.txt" <<EOF
SETTING_NAME=$SETTING_NAME
PATCH_SIZE=$PATCH_SIZE
METIS_TOP_K=$METIS_TOP_K
BGA_DROPOUT=$BGA_DROPOUT
BGA_PARALLEL_DROPOUT=$BGA_PARALLEL_DROPOUT
BGA_GATE_INIT=$BGA_GATE_INIT
EOF

  echo "===== START SETTING $SETTING_NAME $(date) =====" | tee "$SETTING_DIR/setting.log"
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

    if [[ ! -f "$cluster_file" ]]; then
      CLUSTER_CMD=(
        "$PYTHON_BIN" "$DATA_ROOT/common_splits/generate_metis_roi_clusters.py"
        --bundle_path "$BUNDLE_PATH"
        --split_path "$fold_file"
        --output_path "$cluster_file"
        --patch_size "$PATCH_SIZE"
        --top_k "$METIS_TOP_K"
        --log_path "$cluster_log"
      )
      if [[ "$METIS_POSITIVE_ONLY" == "true" ]]; then
        CLUSTER_CMD+=(--positive_only)
      fi
      printf '%q ' "${CLUSTER_CMD[@]}" > "$LOG_DIR/${fold_name}_cluster_command.txt"
      printf '\n' >> "$LOG_DIR/${fold_name}_cluster_command.txt"
      "${CLUSTER_CMD[@]}" 2>&1 | tee -a "$fold_log"
    fi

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
      "log_path=$RESULT_DIR/$fold_name"
      "hydra.run.dir=$SETTING_DIR/hydra/$fold_name"
    )
    if [[ -n "$warm_start_checkpoint" ]]; then
      TRAIN_CMD+=(
        "warm_start_path=$warm_start_checkpoint"
        "warm_start_strict=$WARM_START_STRICT"
      )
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
    --label "ALTER+BGA+METIS+ParallelFusion_${SETTING_NAME}" \
    --result_dirs "${RESULT_DIRS[@]}" \
    --output_csv "$SUMMARY_CSV" \
    2>&1 | tee "$SETTING_DIR/summary.log"

  "$PYTHON_BIN" - "$SUMMARY_CSV" "$SETTING_NAME" "$LEADERBOARD" <<'PY'
import csv
import sys
from pathlib import Path

summary_csv = Path(sys.argv[1])
setting_name = sys.argv[2]
leaderboard = Path(sys.argv[3])

rows = list(csv.DictReader(summary_csv.open()))
mean = next(row for row in rows if row["fold"] == "mean")
std = next(row for row in rows if row["fold"] == "std")

with leaderboard.open("a", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        setting_name,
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

  echo "===== END SETTING $SETTING_NAME $(date) =====" | tee -a "$SETTING_DIR/setting.log"
done

echo "Sweep saved to: $SWEEP_DIR"
echo "Leaderboard: $LEADERBOARD"
