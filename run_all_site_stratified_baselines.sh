#!/usr/bin/env bash

set -euo pipefail

ROOT="${ROOT:-/home/user/ankit/Brain_graph1}"
ATLAS="${ATLAS:-Craddock}"
ATLAS_DIR="${ATLAS_DIR:-$ROOT/ABIDE_data/$ATLAS}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-gnn}"
REPEAT_TIME="${REPEAT_TIME:-1}"
EPOCHS="${EPOCHS:-200}"
SEED="${SEED:-42}"
TRAIN_FRAC="${TRAIN_FRAC:-0.7}"
VAL_FRAC="${VAL_FRAC:-0.1}"
TEST_FRAC="${TEST_FRAC:-0.2}"
INCLUDE_MAIN_MODELS="${INCLUDE_MAIN_MODELS:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
WANDB_MODE="${WANDB_MODE:-disabled}"
FBNETGEN_WINDOW_SIZE="${FBNETGEN_WINDOW_SIZE:-}"

ALTER_MODELS=(brainnetcnn transformer)
BNT_MODELS=(brainnetcnn fbnetgen transformer)

if [[ "$INCLUDE_MAIN_MODELS" == "1" ]]; then
  ALTER_MODELS+=(lrbgt)
  BNT_MODELS+=(bnt)
fi

COMMON_DIR="$ROOT/common_splits/$ATLAS"
LEGACY_BUNDLE="$COMMON_DIR/abide_${ATLAS,,}.npy"
SPLIT_FILE="$COMMON_DIR/abide_${ATLAS,,}_site_70_10_20_seed${SEED}.npz"

require_path() {
  local path="$1"
  if [[ ! -e "$path" ]]; then
    echo "Missing required path: $path" >&2
    exit 1
  fi
}

detect_fbnetgen_window_size() {
  if [[ -n "$FBNETGEN_WINDOW_SIZE" ]]; then
    echo "$FBNETGEN_WINDOW_SIZE"
    return
  fi

  "$PYTHON_BIN" - "$ATLAS_DIR" <<'PY'
import sys
from pathlib import Path
import numpy as np

atlas_dir = Path(sys.argv[1])
signals = np.load(atlas_dir / "X.npz", allow_pickle=True)
keys = sorted(signals.files, key=lambda key: int(key.split("_")[1]))
min_length = min(signals[key].shape[1] for key in keys)

for candidate in (8, 6, 5, 4, 3, 2, 1):
    if min_length % candidate == 0:
        print(candidate)
        break
else:
    print(1)
PY
}

latest_result_dir() {
  local result_root="$1"
  find "$result_root" -maxdepth 1 -mindepth 1 -type d -printf '%f\n' 2>/dev/null | sort | tail -n 1 || true
}

print_metrics() {
  local repo_name="$1"
  local model_name="$2"
  local result_root="$3"
  local result_dir="$4"
  local metrics_file="$result_root/$result_dir/training_process.npy"

  if [[ ! -f "$metrics_file" ]]; then
    echo "Metrics file not found for $repo_name/$model_name: $metrics_file" >&2
    return 1
  fi

  "$PYTHON_BIN" - "$repo_name" "$model_name" "$metrics_file" <<'PY'
import sys
import numpy as np

repo_name = sys.argv[1]
model_name = sys.argv[2]
metrics_path = sys.argv[3]

arr = np.load(metrics_path, allow_pickle=True)
records = list(arr)
best_candidates = [record for record in records if record.get("Is Best Val Epoch")]
if best_candidates:
    best = max(best_candidates, key=lambda record: (record.get("Val AUC", float("-inf")), record.get("Epoch", -1)))
else:
    best = max(records, key=lambda record: (record.get("Val AUC", float("-inf")), record.get("Epoch", -1)))
cm = best.get("Confusion Matrix")

print(f"[{repo_name}] model={model_name}")
print(f"  Best val epoch: {best['Epoch']}")
print(f"  Val AUC: {best['Val AUC']:.6f}")
print(f"  AUC-ROC: {best['Test AUC']:.6f}")
print(f"  F1-score: {best['micro F1']:.6f}")
print(f"  Sensitivity: {best['Test Sensitivity']:.6f}")
print(f"  Specificity: {best['Test Specificity']:.6f}")
if cm is not None:
    print(f"  Confusion matrix: {cm}")
else:
    tn = int(best.get('TN', 0))
    fp = int(best.get('FP', 0))
    fn = int(best.get('FN', 0))
    tp = int(best.get('TP', 0))
    print(f"  Confusion matrix: [[{tn}, {fp}], [{fn}, {tp}]]")
PY
}

activate_conda() {
  if [[ -f "/home/user/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source /home/user/miniconda3/etc/profile.d/conda.sh
    conda activate "$CONDA_ENV_NAME"
    return
  fi

  if command -v conda >/dev/null 2>&1; then
    local conda_base
    conda_base="$(conda info --base)"
    # shellcheck disable=SC1090
    source "$conda_base/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV_NAME"
    return
  fi

  echo "Could not find conda. Set CONDA_ENV_NAME/PYTHON_BIN manually." >&2
  exit 1
}

prepare_common_inputs() {
  require_path "$ATLAS_DIR/X.npz"
  require_path "$ATLAS_DIR/Y.npy"
  require_path "$ATLAS_DIR/demographics.csv"

  mkdir -p "$COMMON_DIR"

  "$PYTHON_BIN" - "$ATLAS_DIR" "$LEGACY_BUNDLE" "$SPLIT_FILE" "$TRAIN_FRAC" "$VAL_FRAC" "$TEST_FRAC" "$SEED" <<'PY'
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

atlas_dir = Path(sys.argv[1])
legacy_bundle = Path(sys.argv[2])
split_file = Path(sys.argv[3])
train_frac = float(sys.argv[4])
val_frac = float(sys.argv[5])
test_frac = float(sys.argv[6])
seed = int(sys.argv[7])

if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-8:
    raise ValueError("train/val/test fractions must sum to 1.0")

signals = np.load(atlas_dir / "X.npz", allow_pickle=True)
signal_keys = sorted(signals.files, key=lambda key: int(key.split("_")[1]))
time_series = [signals[key].astype(np.float32) for key in signal_keys]
min_length = min(sample.shape[1] for sample in time_series)
final_timeseires = np.stack([sample[:, :min_length] for sample in time_series], axis=0)

corr = []
for sample in final_timeseires:
    sample_corr = np.corrcoef(sample)
    corr.append(np.nan_to_num(sample_corr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
final_pearson = np.stack(corr, axis=0)

labels = np.load(atlas_dir / "Y.npy", allow_pickle=True).astype(np.float32)
site = pd.read_csv(atlas_dir / "demographics.csv")["SITE_ID"].to_numpy()

if len(labels) != len(site) or len(labels) != final_timeseires.shape[0]:
    raise ValueError("ABIDE atlas files have inconsistent subject counts")

if not legacy_bundle.exists():
    np.save(
        legacy_bundle,
        {
            "timeseires": final_timeseires,
            "corr": final_pearson,
            "label": labels,
            "site": site,
        },
        allow_pickle=True,
    )

if not split_file.exists():
    n_subjects = final_timeseires.shape[0]
    train_len = int(n_subjects * train_frac)
    val_len = int(n_subjects * val_frac)
    test_len = n_subjects - train_len - val_len

    split1 = StratifiedShuffleSplit(
        n_splits=1,
        train_size=train_len,
        test_size=val_len + test_len,
        random_state=seed,
    )
    train_idx, val_test_idx = next(split1.split(final_timeseires, site))

    split2 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_len,
        random_state=seed,
    )
    test_rel_idx, val_rel_idx = next(split2.split(final_timeseires[val_test_idx], site[val_test_idx]))

    val_idx = val_test_idx[val_rel_idx]
    test_idx = val_test_idx[test_rel_idx]

    np.savez(
        split_file,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        site=site,
        label=labels,
    )

print(f"Legacy bundle: {legacy_bundle}")
print(f"Split file: {split_file}")
PY
}

run_alter_models() {
  pushd "$ROOT/ALTER" >/dev/null
  for model in "${ALTER_MODELS[@]}"; do
    echo "Running ALTER model=$model atlas=$ATLAS"
    local before_latest
    before_latest="$(latest_result_dir "$PWD/result")"
    WANDB_MODE="$WANDB_MODE" "$PYTHON_BIN" -m alter \
      model="$model" \
      dataset=ABIDE \
      dataset.path="$ATLAS_DIR" \
      dataset.split_path="$SPLIT_FILE" \
      repeat_time="$REPEAT_TIME" \
      training.epochs="$EPOCHS"
    local after_latest
    after_latest="$(latest_result_dir "$PWD/result")"
    if [[ -z "$after_latest" || "$after_latest" == "$before_latest" ]]; then
      echo "Could not identify new ALTER result directory for model=$model" >&2
      exit 1
    fi
    print_metrics "ALTER" "$model" "$PWD/result" "$after_latest"
  done
  popd >/dev/null
}

run_bnt_models() {
  pushd "$ROOT/BrainNETTF/BrainNetworkTransformer" >/dev/null
  for model in "${BNT_MODELS[@]}"; do
    echo "Running BrainNETTF model=$model atlas=$ATLAS"
    local before_latest
    before_latest="$(latest_result_dir "$PWD/result")"
    if [[ "$model" == "fbnetgen" ]]; then
      local fbnetgen_window_size
      fbnetgen_window_size="$(detect_fbnetgen_window_size)"
      echo "Using fbnetgen window_size=$fbnetgen_window_size"
      WANDB_MODE="$WANDB_MODE" "$PYTHON_BIN" -m source \
        dataset=ABIDE \
        model="$model" \
        dataset.path="$LEGACY_BUNDLE" \
        +dataset.split_path="$SPLIT_FILE" \
        repeat_time="$REPEAT_TIME" \
        training.epochs="$EPOCHS" \
        model.window_size="$fbnetgen_window_size"
    else
      WANDB_MODE="$WANDB_MODE" "$PYTHON_BIN" -m source \
        dataset=ABIDE \
        model="$model" \
        dataset.path="$LEGACY_BUNDLE" \
        +dataset.split_path="$SPLIT_FILE" \
        repeat_time="$REPEAT_TIME" \
        training.epochs="$EPOCHS"
    fi
    local after_latest
    after_latest="$(latest_result_dir "$PWD/result")"
    if [[ -z "$after_latest" || "$after_latest" == "$before_latest" ]]; then
      echo "Could not identify new BrainNETTF result directory for model=$model" >&2
      exit 1
    fi
    print_metrics "BrainNETTF" "$model" "$PWD/result" "$after_latest"
  done
  popd >/dev/null
}

main() {
  require_path "$ROOT/ALTER"
  require_path "$ROOT/BrainNETTF/BrainNetworkTransformer"
  activate_conda
  prepare_common_inputs
  run_alter_models
  run_bnt_models
}

main "$@"
