# ALTER: BGA, RRWP, and Parallel Fusion Experiments

This repository is a working research snapshot of the `ALTER` codebase with modifications for:

- BGA-based cluster-aware modeling
- RRWP positional encoding controls
- parallel fusion readout experiments
- LLM-informed ROI similarity and text annotation workflows
- 10-fold label-stratified ABIDE evaluation
- analysis and failure-analysis utilities

This branch is being used as an experiment checkpoint for the `RRWP_before_METIS` stage.

## LLM Modified Code Snapshot

The `LLM_modified_code` branch is intended to capture the stage where atlas-overlap ROI descriptions and LLM-style semantic similarity inputs are incorporated into the workflow.

This snapshot includes:

- updated ROI-to-atlas mapping logic in `map_top_craddock_rois_to_anatomy.py`
- refreshed functional/anatomical ROI annotation files under `failure_analysis/attention_rois/`
- verification notes in `failure_analysis/attention_rois/atlas_voxel_mapping_verification.md`
- additional METIS launcher options for LLM similarity weighting in `run_alter_label_cv_10fold.sh`

The main new METIS-related environment variables are:

- `METIS_LLM_SIMILARITY_PATH`
- `METIS_FC_SIMILARITY_WEIGHT`
- `METIS_RRWP_SIMILARITY_WEIGHT`
- `METIS_LLM_SIMILARITY_WEIGHT`

## Repository Layout

Main code:

- `alter/` - core training package
- `alter/conf/` - Hydra configs for dataset, model, optimizer, and training
- `alter/models/LRBGT/` - LRBGT / BrainNetworkTransformer implementation
- `alter/training/` - training loop and evaluation logic

Useful scripts:

- `run_alter_with_metrics.sh` - single-run training wrapper with metrics summary
- `run_alter_label_cv_10fold.sh` - 10-fold evaluation driver
- `run_alter_bga_multiseed.sh` - multi-seed BGA runs
- `summarize_alter_cv10fold.py` - summarize cross-validation runs
- `summarize_alter_bga_multiseed.py` - summarize multiseed runs
- `compare_alter_cv10fold_summaries.py` - compare ALTER variants

Analysis artifacts in this snapshot:

- `experiments/`
- `failure_analysis/`
- `run_logs/`
- summary CSV files at the repository root

## Environment

The scripts in this repo expect a Conda environment named `gnn`.

Example:

```bash
source /home/user/miniconda3/etc/profile.d/conda.sh
conda activate gnn
```

## Main Training Entry Point

The core entry point is:

```bash
python3 -m alter
```

The current Hydra defaults are driven by:

- `alter/conf/config.yaml`
- `alter/conf/model/lrbgt.yaml`
- `alter/conf/dataset/ABIDE.yaml`

Important default values:

- model: `lrbgt`
- dataset: `ABIDE`
- default dataset path: `/home/user/ankit/Brain_graph/ABIDE_data/Craddock`
- default split path: `/home/user/ankit/Brain_graph/common_splits/abide_craddock_site_70_10_20_seed42.npz`

## Single Run Commands

### 1. Baseline ALTER / LRBGT

```bash
cd /home/user/ankit/Brain_graph1/ALTER
source /home/user/miniconda3/etc/profile.d/conda.sh
conda activate gnn

python3 -m alter \
  model=lrbgt \
  dataset=ABIDE \
  dataset.path=/home/user/ankit/Brain_graph/ABIDE_data/Craddock \
  dataset.split_path=/home/user/ankit/Brain_graph/common_splits/abide_craddock_site_70_10_20_seed42.npz \
  repeat_time=1 \
  seed=42 \
  training.epochs=200
```

### 2. Convenience wrapper with final metrics

```bash
cd /home/user/ankit/Brain_graph1/ALTER
bash run_alter_with_metrics.sh /home/user/ankit/Brain_graph/ABIDE_data/Craddock
```

This wrapper:

- activates the `gnn` Conda environment
- runs `python3 -m alter`
- finds the latest result directory
- prints the final AUC, F1, sensitivity, and specificity

## 10-Fold Cross-Validation

The main 10-fold launcher is:

```bash
cd /home/user/ankit/Brain_graph1/ALTER
bash run_alter_label_cv_10fold.sh
```

By default this script uses:

- atlas: `Craddock`
- fold directory under `/home/user/ankit/Brain_graph1/common_splits/Craddock/`
- bundle path under `/home/user/ankit/Brain_graph1/common_splits/Craddock/`
- `EPOCHS=200`
- `MODEL_NAME=lrbgt`

## BGA Variants

### 1. BGA only

```bash
cd /home/user/ankit/Brain_graph1/ALTER
USE_BGA=true \
BGA_READOUT_MODE=bga_only \
bash run_alter_label_cv_10fold.sh
```

### 2. BGA with parallel fusion

```bash
cd /home/user/ankit/Brain_graph1/ALTER
USE_BGA=true \
BGA_PARALLEL_FUSION=true \
BGA_READOUT_MODE=parallel_fusion \
bash run_alter_label_cv_10fold.sh
```

### 3. BGA with residual gate

```bash
cd /home/user/ankit/Brain_graph1/ALTER
USE_BGA=true \
BGA_RESIDUAL_GATE=true \
BGA_GATE_TYPE=global \
BGA_GATE_INIT=0.25 \
bash run_alter_label_cv_10fold.sh
```

## RRWP Settings

The model config currently uses:

```yaml
pos_encoding: rrwp
pos_embed_dim: 32
```

To run with RRWP-aware cluster generation in the CV launcher:

```bash
cd /home/user/ankit/Brain_graph1/ALTER
USE_BGA=true \
USE_METIS_CLUSTERS=true \
METIS_USE_RRWP_EMBEDDING=true \
METIS_RRWP_DIM=32 \
METIS_RRWP_FEATURE_WEIGHT=0.2 \
bash run_alter_label_cv_10fold.sh
```

## METIS / Soft Membership Options

The CV launcher supports:

- hard METIS clusters
- RRWP-augmented cluster generation
- disease-aware METIS
- soft cluster overlap

Example:

```bash
cd /home/user/ankit/Brain_graph1/ALTER
USE_BGA=true \
USE_METIS_CLUSTERS=true \
METIS_TOP_K=12 \
METIS_SOFT_MEMBERSHIP=true \
METIS_SOFT_OVERLAP_COUNT=1 \
METIS_SOFT_MIN_RATIO=0.75 \
METIS_SOFT_SECONDARY_WEIGHT=0.5 \
bash run_alter_label_cv_10fold.sh
```

## Multiseed BGA Runs

```bash
cd /home/user/ankit/Brain_graph1/ALTER
bash run_alter_bga_multiseed.sh
```

## Summaries and Comparisons

After runs complete, useful commands include:

```bash
cd /home/user/ankit/Brain_graph1/ALTER
python3 summarize_alter_cv10fold.py
python3 summarize_alter_bga_multiseed.py
python3 compare_alter_cv10fold_summaries.py
```

## Notes

- This repository snapshot intentionally includes experiment outputs, summaries, and failure-analysis files tracked at this stage.
- The working branch name for this checkpoint is `RRWP_before_METIS`.
- The codebase uses Hydra configuration overrides heavily, so most experiment changes are expressed directly on the command line.
