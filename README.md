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
