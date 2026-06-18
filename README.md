# Brain Graph 1: LLM-Modified Snapshot

This repository is a code-and-analysis snapshot of the `Brain_graph1` workspace, prepared for the branch `LLM_modified1_code`.

It brings together:

- `ALTER/` for RRWP, BGA, METIS, and parallel-fusion experiments
- `Biobgt/` for biologically plausible brain graph transformer experiments
- `common_splits/` for dataset splitting, ROI annotation, LLM similarity generation, and METIS cluster utilities
- additional baseline code folders such as `A-GCL/`, `BrainGNN/`, `BrainNETTF/`, `ContrastPool/`, and `FBNETGEN/`

This export intentionally excludes large datasets, cached atlases, binary checkpoints, processed tensors, and heavyweight run outputs so the branch remains GitHub-friendly.

## Included Content

The branch includes:

- source code
- shell launch scripts
- configuration files
- summary CSVs
- ROI annotation JSONL and CSV files
- markdown notes

The branch excludes:

- `ABIDE_data/`
- `atlas_cache/`
- model checkpoints and `.pt`/`.pth` files
- `.npy` / `.npz` binary data bundles
- cached outputs and logs
- embedded `.git` directories from nested repos

## Main Project Areas

### ALTER

Relevant path: `ALTER/`

Key files:

- `ALTER/README.md`
- `ALTER/run_alter_label_cv_10fold.sh`
- `ALTER/run_alter_with_metrics.sh`
- `ALTER/alter/__main__.py`
- `ALTER/alter/models/LRBGT/lrbgt.py`

This snapshot includes LLM-related updates such as:

- ROI text/functional annotations
- atlas voxel mapping verification
- LLM similarity hooks for METIS-style cluster generation

### Common Splits and ROI Utilities

Relevant path: `common_splits/`

Key scripts:

- `common_splits/generate_llm_roi_annotations.py`
- `common_splits/generate_llm_roi_similarity.py`
- `common_splits/generate_metis_roi_clusters.py`
- `common_splits/generate_soft_metis_roi_clusters.py`
- `common_splits/generate_disease_aware_metis_roi_clusters.py`
- `common_splits/analyze_metis_clusters.py`
- `common_splits/map_craddock_to_reference_atlas.py`

Important text artifacts included in this snapshot:

- `common_splits/Craddock/craddock_qwen4b_roi_annotations.jsonl`
- `common_splits/Craddock/craddock_metis_clusters_k13_analysis_ranked.csv`

### BioBGT

Relevant path: `Biobgt/`

Key files:

- `Biobgt/README.md`
- `Biobgt/run_biobgt_label_cv_10fold.sh`
- `Biobgt/run_abide_craddock.sh`

## Environment Notes

For the ALTER subproject, a minimal cluster-friendly dependency file is available at:

- `ALTER/requirements_min.txt`

The larger environment snapshot is:

- `ALTER/requirements.txt`

For cluster use, the recommended pattern is:

1. install compiled/scientific packages with Conda
2. install PyTorch appropriately for the target CUDA/runtime
3. install the remaining small Python dependencies with pip

## Example Commands

### Run ALTER baseline

```bash
cd ALTER
python3 -m alter model=lrbgt dataset=ABIDE repeat_time=1 seed=42 training.epochs=200
```

### Run ALTER 10-fold CV

```bash
cd ALTER
bash run_alter_label_cv_10fold.sh
```

### Run BioBGT 10-fold script

```bash
cd Biobgt
bash run_biobgt_label_cv_10fold.sh
```

### Generate LLM ROI annotations

```bash
cd common_splits
python3 generate_llm_roi_annotations.py --help
```

### Generate LLM ROI similarity

```bash
cd common_splits
python3 generate_llm_roi_similarity.py --help
```

## Branch Context

This top-level export corresponds to the `LLM_modified1_code` snapshot requested for the `parallel_fusion` GitHub repository.
