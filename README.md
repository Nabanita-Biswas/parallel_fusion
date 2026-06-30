# ALTER

Local working copy of `ALTER` (Adaptive Long-range aware TransformER) for brain graph classification on ABIDE-style data.

This repository is set up to run directly on the local dataset folders in:

- `/home/user/ankit/Brain_graph/ABIDE_data/AAL`
- `/home/user/ankit/Brain_graph/ABIDE_data/Craddock`
- `/home/user/ankit/Brain_graph/ABIDE_data/Dosenbach`

The current codebase has already been adapted to:

- load an atlas folder directly instead of requiring a single `abide.npy`
- run without mandatory `wandb`
- run on either CPU or GPU
- support newer PyTorch transformer APIs
- print final test metrics through a helper shell script

## Project Layout

```text
ALTER/
├── alter/
│   ├── __main__.py              # Hydra entrypoint
│   ├── conf/                    # Dataset, model, optimizer, training configs
│   ├── dataset/                 # ABIDE data loading and splitting
│   ├── models/                  # ALTER / BrainNetworkTransformer and baselines
│   ├── training/                # Training loop and metrics
│   └── utils/
├── figure/
├── result/                      # Saved run outputs
├── outputs/                     # Hydra outputs
└── run_alter_with_metrics.sh    # End-to-end runner + metrics printer
```

## Expected Dataset Format

Each atlas folder under `ABIDE_data` should contain:

```text
<atlas>/
├── X.npz
├── Y.npy
└── demographics.csv
```

Meaning:

- `X.npz`: one `(ROIs x timepoints)` matrix per subject
- `Y.npy`: subject labels
- `demographics.csv`: metadata including `SITE_ID`

The local loader reads these files directly and computes:

- normalized ROI time series
- subject-level Pearson correlation matrices
- site labels for stratified splitting

## Environment

The local runner assumes a conda environment named `gnn`.

Minimum packages needed:

- `python`
- `torch`
- `numpy`
- `scikit-learn`
- `pandas`
- `hydra-core`
- `omegaconf`

Example setup:

```bash
conda create -n gnn python=3.8 -y
conda activate gnn
pip install torch torchvision torchaudio
pip install numpy pandas scikit-learn hydra-core omegaconf
```

## How the Data Is Split

For `ALTER`, the dataset split is:

- train: `70%`
- validation: `10%`
- test: `20%`

This is configured in `alter/conf/dataset/ABIDE.yaml`.

The current implementation uses stratified splitting by `SITE_ID`.

## Run Training Directly

Example with `Craddock`:

```bash
cd /home/user/ankit/Brain_graph/ALTER
source /home/user/miniconda3/etc/profile.d/conda.sh
conda activate gnn

python3 -m alter \
  model=lrbgt \
  dataset=ABIDE \
  dataset.path=/home/user/ankit/Brain_graph/ABIDE_data/Craddock \
  repeat_time=1
```

Example with `AAL`:

```bash
python3 -m alter \
  model=lrbgt \
  dataset=ABIDE \
  dataset.path=/home/user/ankit/Brain_graph/ABIDE_data/AAL \
  repeat_time=1
```

Short smoke test:

```bash
python3 -m alter \
  model=lrbgt \
  dataset=ABIDE \
  dataset.path=/home/user/ankit/Brain_graph/ABIDE_data/Craddock \
  repeat_time=1 \
  training.epochs=5
```

## Run End-to-End and Print Final Metrics

Use the helper script:

```bash
cd /home/user/ankit/Brain_graph/ALTER
./run_alter_with_metrics.sh
```

Default behavior:

- atlas: `Craddock`
- env: `gnn`
- model: `lrbgt`
- epochs: `200`
- repeat_time: `1`

The script prints:

- `AUC`
- `ROC-AUC`
- `F1_score`
- `Sensitivity`
- `Specificity`

Use another atlas:

```bash
./run_alter_with_metrics.sh /home/user/ankit/Brain_graph/ABIDE_data/AAL
```

Use fewer epochs:

```bash
EPOCHS=5 ./run_alter_with_metrics.sh
```

Use another model:

```bash
MODEL=transformer ./run_alter_with_metrics.sh /home/user/ankit/Brain_graph/ABIDE_data/Craddock
```

## Outputs

Training outputs are saved in:

- `result/<timestamp>/`
- `outputs/<date>/<time>/`

The main result file is:

```text
result/<timestamp>/training_process.npy
```

This file contains per-epoch metrics such as:

- `Test AUC`
- `micro F1`
- `Test Sensitivity`
- `Test Specificity`

Model weights are saved as:

```text
result/<timestamp>/model.pt
```

## Three-Model Text Embedding Experiments

Branch `3model_txt_embeddings` adds ROI text-description embeddings to the
LLM-guided METIS + ParallelFusion workflow.

The text source is the ROI annotation field:

```python
row["one_sentence_description"]
```

The embedding generator supports three models:

| Role | Model | Raw dimension | Downscaled dimension |
| --- | ---: | ---: | ---: |
| Main | `NeuML/pubmedbert-base-embeddings` | 768 | 200 |
| Baseline | `BAAI/bge-m3` | 1024 | 200 |
| Ablation | `allenai/specter2_base` | 768 | 200 |

The raw text embeddings are standardized, reduced with PCA, and standardized
again so the final text feature dimension matches the Craddock node-feature
dimension:

```python
scaled = StandardScaler().fit_transform(raw)
downscaled = PCA(n_components=200, random_state=42).fit_transform(scaled)
downscaled = StandardScaler().fit_transform(downscaled)
```

Generate ROI text embeddings:

```bash
cd /home/user/ankit/Brain_graph1_parallel_fusion_export_code

/home/user/miniconda3/envs/gnn310/bin/python generate_roi_text_embeddings.py \
  --input_jsonl /home/user/ankit/Brain_graph1/common_splits/Craddock/craddock_qwen4b_roi_annotations.jsonl \
  --output_dir /home/user/ankit/Brain_graph1_parallel_fusion_export_code/roi_text_embeddings \
  --models pubmedbert bge_m3 specter2 \
  --target_dim 200 \
  --batch_size 16 \
  --device cuda \
  --log_path /home/user/ankit/Brain_graph1_parallel_fusion_export_code/roi_text_embeddings/generate_embeddings.log
```

The generator writes `.npy` matrices for training and `.csv` files for
inspection. The sweep script reads:

```text
roi_text_embeddings/embedding_manifest.csv
```

### Text Fusion Modes

Two text-fusion modes are implemented in `alter/models/LRBGT/lrbgt.py`.

`concat` projects the text embedding to the node-feature dimension, concatenates
it with the original node feature, and projects back to the original dimension.

`gated` learns how much to use the original node feature versus projected text:

```python
t_proj = text_proj(t)
g = torch.sigmoid(gate(torch.cat([h, t_proj], dim=-1)))
z = g * h + (1.0 - g) * t_proj
```

### Full Sweep

The full text-embedding sweep evaluates:

- 3 embedding models: PubMedBERT, BGE-M3, SPECTER2
- 2 fusion modes: `concat`, `gated`
- 3 METIS scoring settings:
  - `0.90 * Functional + 0.10 * LLM`
  - `0.50 * Functional + 0.50 * LLM`
  - `0.10 * Functional + 0.90 * LLM`
- 10 folds

That is `3 x 2 x 3 x 10 = 180` training jobs.

Run the full sweep:

```bash
cd /home/user/ankit/Brain_graph1_parallel_fusion_export_code

CUDA_VISIBLE_DEVICES=0 \
CONDA_ENV_NAME=gnn310 \
PYTHON_BIN=/home/user/miniconda3/envs/gnn310/bin/python \
DATA_ROOT=/home/user/ankit/Brain_graph1 \
FOLD_DIR=/home/user/ankit/Brain_graph1/common_splits/Craddock/abide_craddock_label_stratified_10fold_seed42 \
BUNDLE_PATH=/home/user/ankit/Brain_graph1/common_splits/Craddock/abide_craddock.npy \
DATASET_PATH=/home/user/ankit/Brain_graph1/ABIDE_data/Craddock \
LLM_SIMILARITY_PATH=/home/user/ankit/Brain_graph1/common_splits/Craddock/craddock_qwen4b_roi_similarity.npy \
METIS_GENERATOR=/home/user/ankit/Brain_graph1/common_splits/generate_metis_roi_clusters.py \
EMBEDDING_MANIFEST=/home/user/ankit/Brain_graph1_parallel_fusion_export_code/roi_text_embeddings/embedding_manifest.csv \
TEXT_FUSIONS="concat gated" \
TEXT_EMBEDDING_DROPOUT=0.1 \
SETTINGS="pf_metis_fc090_llm010|0.90|0.10 pf_metis_fc050_llm050|0.50|0.50 pf_metis_fc010_llm090|0.10|0.90" \
EPOCHS=200 \
SEED=42 \
SWEEP_PREFIX=text_embedding_llm_guided_metis_10fold_seed42 \
bash run_text_embedding_llm_guided_metis_10fold.sh
```

Run a quick smoke test:

```bash
MAX_EMBEDDING_MODELS=1 \
MAX_FUSIONS=1 \
MAX_SETTINGS=1 \
MAX_FOLDS=1 \
EPOCHS=2 \
bash run_text_embedding_llm_guided_metis_10fold.sh
```

### Text-Embedding Outputs

Embedding files are generated locally under:

```text
roi_text_embeddings/
```

Training outputs are generated under:

```text
results_text_embedding_llm_guided_metis/
```

The master comparison file is:

```text
results_text_embedding_llm_guided_metis/text_embedding_llm_guided_metis_10fold_seed42_master_leaderboard.csv
```

For each model/fusion/setting/fold, the best checkpoint is saved under:

```text
results_text_embedding_llm_guided_metis/<sweep_name>/<setting>/checkpoints/fold_XX/<run_id>/best_model.pt
```

## Local Notes

This local checkout is not an untouched upstream copy. It includes practical fixes so the code can run in the current workspace:

- direct atlas-folder loading from `ABIDE_data`
- fallback when `wandb` is not installed
- device handling without hard-coded `.cuda()`
- training import cleanup
- compatibility with newer PyTorch transformer internals

Because of these changes, this repository should be treated as a runnable local adaptation of ALTER rather than a strict reproduction of the original upstream environment.

## Reference

Paper: `Long-range Brain Graph Transformer (ALTER)`

The original method reports ABIDE experiments using the `Craddock 200` atlas and a `7:1:2` train/validation/test split.
