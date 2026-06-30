#!/usr/bin/env bash
set -euo pipefail

# Runs LLM text-embedding node augmentation on top of LLM-guided METIS + ParallelFusion.
# Expected input: embedding_manifest.csv from generate_roi_text_embeddings.py.

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
RESULTS_ROOT="${RESULTS_ROOT:-$REPO_DIR/results_text_embedding_llm_guided_metis}"
EMBEDDING_MANIFEST="${EMBEDDING_MANIFEST:-$REPO_DIR/roi_text_embeddings/embedding_manifest.csv}"
TEXT_FUSIONS="${TEXT_FUSIONS:-concat gated}"
TEXT_EMBEDDING_DROPOUT="${TEXT_EMBEDDING_DROPOUT:-0.1}"
MAX_EMBEDDING_MODELS="${MAX_EMBEDDING_MODELS:-0}"
MAX_FUSIONS="${MAX_FUSIONS:-0}"

# name|fc_similarity_weight|llm_similarity_weight
SETTINGS="${SETTINGS:-pf_metis_fc090_llm010|0.90|0.10 pf_metis_fc050_llm050|0.50|0.50 pf_metis_fc010_llm090|0.10|0.90}"
SWEEP_PREFIX="${SWEEP_PREFIX:-text_embedding_llm_guided_metis_10fold_seed42}"
MASTER_LEADERBOARD="$RESULTS_ROOT/${SWEEP_PREFIX}_master_leaderboard.csv"

mkdir -p "$RESULTS_ROOT"
if [[ ! -f "$EMBEDDING_MANIFEST" ]]; then
  echo "Missing EMBEDDING_MANIFEST: $EMBEDDING_MANIFEST" >&2
  echo "Run generate_roi_text_embeddings.py first." >&2
  exit 1
fi

printf "embedding_model,fusion,setting,fc_weight,llm_weight,accuracy,test_auc,f1,sensitivity,specificity,std_accuracy,std_test_auc,std_f1,std_sensitivity,std_specificity,summary_csv\n" > "$MASTER_LEADERBOARD"

model_count=0
tail -n +2 "$EMBEDDING_MANIFEST" | while IFS=',' read -r model_key model_name raw_dim downscaled_dim raw_npy raw_csv downscaled_npy downscaled_csv; do
  model_count=$((model_count + 1))
  if [[ "$MAX_EMBEDDING_MODELS" != "0" && "$model_count" -gt "$MAX_EMBEDDING_MODELS" ]]; then
    break
  fi
  if [[ ! -f "$downscaled_npy" ]]; then
    echo "Missing downscaled embedding npy: $downscaled_npy" >&2
    exit 1
  fi

  fusion_count=0
  for fusion in $TEXT_FUSIONS; do
    fusion_count=$((fusion_count + 1))
    if [[ "$MAX_FUSIONS" != "0" && "$fusion_count" -gt "$MAX_FUSIONS" ]]; then
      break
    fi

    safe_model="${model_key//\//__}"
    safe_model="${safe_model//-/_}"
    sweep_name="${SWEEP_PREFIX}_${safe_model}_${fusion}"
    echo "===== START text embedding model=$model_key fusion=$fusion sweep=$sweep_name ====="

    REPO_DIR="$REPO_DIR" \
    RESULTS_ROOT="$RESULTS_ROOT" \
    SETTINGS="$SETTINGS" \
    TEXT_EMBEDDING_FILE="$downscaled_npy" \
    TEXT_EMBEDDING_FUSION="$fusion" \
    TEXT_EMBEDDING_DROPOUT="$TEXT_EMBEDDING_DROPOUT" \
    SWEEP_NAME="$sweep_name" \
    bash "$REPO_DIR/run_llm_guided_metis_parallel_fusion_10fold.sh"

    leaderboard="$RESULTS_ROOT/$sweep_name/leaderboard.csv"
    if [[ ! -f "$leaderboard" ]]; then
      echo "Missing child leaderboard: $leaderboard" >&2
      exit 1
    fi
    tail -n +2 "$leaderboard" | while IFS=',' read -r setting fc_weight llm_weight accuracy test_auc f1 sensitivity specificity std_accuracy std_test_auc std_f1 std_sensitivity std_specificity summary_csv; do
      printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n" \
        "$model_key" "$fusion" "$setting" "$fc_weight" "$llm_weight" "$accuracy" "$test_auc" "$f1" "$sensitivity" "$specificity" "$std_accuracy" "$std_test_auc" "$std_f1" "$std_sensitivity" "$std_specificity" "$summary_csv" \
        >> "$MASTER_LEADERBOARD"
    done
  done
done

echo "Text embedding LLM-guided METIS sweep saved to: $RESULTS_ROOT"
echo "Master leaderboard: $MASTER_LEADERBOARD"
