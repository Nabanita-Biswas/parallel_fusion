# ALTER/BioBGT/BGA/METIS Project Chat Export and Handoff

This file is a clean export-style summary of the project work discussed in the chat. It is not the raw UI transcript, but it captures the important technical decisions, dataset paths, model variants, commands, results, code changes, failure analysis, and next steps.

## 1. Project Objective

The main goal is to improve ASD/control classification on the ABIDE Craddock dataset using ALTER as the baseline and adding biologically motivated graph improvements.

The explored direction was:

```text
ABIDE Craddock brain graphs
  -> ALTER baseline
  -> ALTER+BGA
  -> ALTER+BGA+METIS
  -> ALTER+BGA+METIS+Gate
  -> ALTER+BGA+METIS+NodeGate
  -> ALTER+BGA+METIS+QualityGate
  -> ALTER+BGA+METIS+Soft Membership
  -> ALTER+BGA+METIS+Parallel Fusion
  -> ALTER+RRWP+BGA+Parallel Fusion
  -> LLM-guided biological METIS clustering
```

The practical target is to beat ALTER under the same 10-fold label-stratified cross-validation setup.

## 2. Dataset and Splits

The ABIDE Craddock source folder used for ALTER, BioBGT, and all model variants:

```text
/home/user/ankit/Brain_graph1/ABIDE_data/Craddock
```

Important files:

```text
X.npz
Y.npy
demographics.csv
processed_data.pt
processed/data.pt
```

The common 10-fold split folder:

```text
/home/user/ankit/Brain_graph1/common_splits/Craddock/abide_craddock_label_stratified_10fold_seed42
```

The processed bundle used by helper scripts and METIS generation:

```text
/home/user/ankit/Brain_graph1/common_splits/Craddock/abide_craddock.npy
```

The reproducibility zip created for ALTER/BioBGT data and splits:

```text
/home/user/ankit/Brain_graph1/abide_craddock_ALTER_BioBGT_only.zip
```

This zip contains the data and split files, but reproducibility also requires the code folders:

```text
/home/user/ankit/Brain_graph1/ALTER
/home/user/ankit/Brain_graph1/Biobgt
```

## 3. Evaluation Protocol

All model variants use the same label-stratified 10-fold cross-validation split.

Each fold uses approximately:

```text
train : validation : test = 8 : 1 : 1
```

Stratification is based on binary labels:

```text
control = 0
disease / ASD = 1
```

Metrics reported:

```text
Accuracy
Test AUC
F1
Sensitivity
Specificity
```

## 4. Main Model Variants

### ALTER

Original baseline model. It applies transformer-based ROI interaction modeling, DEC pooling, dimensionality reduction, flattening, and graph-level classification.

Workflow:

```text
ROI features
  -> ALTER transformer
  -> DEC pooling
  -> dimension reduction
  -> flatten node features into graph vector
  -> MLP classifier
```

### ALTER+BGA

BGA replaces or modifies the transformer representation by introducing intra-cluster and inter-cluster attention.

Workflow:

```text
ROI features
  -> group ROIs into patches/clusters
  -> intra-cluster attention
  -> cluster summaries
  -> inter-cluster attention
  -> scatter back to ROI/node features
  -> graph-level classifier
```

Observation:

Direct BGA often underperformed ALTER because cluster-based grouping can dilute global whole-brain information.

### ALTER+BGA+METIS

METIS was added before BGA to replace sequential ROI patches with graph-aware clusters.

Workflow:

```text
average train-fold connectivity graph
  -> METIS partition
  -> ROI clusters
  -> BGA intra/inter-cluster attention
  -> graph classifier
```

Observation:

METIS is better than sequential grouping in principle, but hard clusters can still mix biologically different ROIs or force bridge ROIs into only one cluster.

### Gate / Residual Gate

A residual gate was added to control how strongly the BGA/METIS-updated feature replaces the original feature.

Expression:

```text
X_out = X + gate * (X_BGA - X)
```

Interpretation:

If gate is small, the model stays close to original ALTER-like features.
If gate is large, the model trusts BGA/METIS more.

### NodeGate

NodeGate makes the residual gate node-wise instead of one global scalar.

Expression:

```text
X_out = X + G_node * (X_BGA - X)
```

Interpretation:

Different ROIs can receive different BGA strengths.

### Cluster Quality Gate

Cluster quality weighting uses the estimated quality of each METIS cluster to decide how much to trust BGA updates.

Expression:

```text
X_out = X + G_quality * (X_BGA - X)
```

Good clusters receive stronger BGA contribution.
Weak or mixed clusters receive weaker BGA contribution.

### Soft METIS Membership

Soft membership allows bridge ROIs to belong partially to more than one cluster.

Motivation:

Some brain regions participate in multiple systems. For example, medial prefrontal cortex can relate to default mode, social cognition, and executive control networks.

### Parallel Fusion

Parallel fusion preserves the original ALTER branch and adds BGA/METIS as an auxiliary branch.

Workflow:

```text
ROI features
  -> ALTER branch
  -> BGA/METIS branch
  -> concatenate
  -> fusion layer
  -> residual addition to ALTER representation
  -> graph classifier
```

Reason:

This avoids fully replacing ALTER. If BGA/METIS is useful, the model can use it. If BGA/METIS is noisy, the ALTER path preserves baseline information.

### RRWP+BGA

RRWP means Relative Random Walk Positional Encoding. It adds graph-structural positional information to ROI features before clustering/BGA.

Workflow:

```text
connectivity graph
  -> random walk transition powers
  -> RRWP embedding
  -> augment ROI features
  -> METIS/BGA
```

### ALTER+RRWP+BGA+Parallel Fusion

This combines:

```text
original ALTER global representation
RRWP graph-structural information
BGA local/inter-cluster attention
parallel fusion
```

## 5. Important Code Files

Main ALTER model:

```text
/home/user/ankit/Brain_graph1/ALTER/alter/models/LRBGT/lrbgt.py
```

BGA/METIS encoder:

```text
/home/user/ankit/Brain_graph1/ALTER/alter/models/LRBGT/components/bilevel_transformer_encoder.py
```

Training:

```text
/home/user/ankit/Brain_graph1/ALTER/alter/training/training.py
```

Config:

```text
/home/user/ankit/Brain_graph1/ALTER/alter/conf/model/lrbgt.yaml
```

10-fold ALTER runner:

```text
/home/user/ankit/Brain_graph1/ALTER/run_alter_label_cv_10fold.sh
```

METIS cluster generator:

```text
/home/user/ankit/Brain_graph1/common_splits/generate_metis_roi_clusters.py
```

Soft METIS generator:

```text
/home/user/ankit/Brain_graph1/common_splits/generate_soft_metis_roi_clusters.py
```

Disease-aware METIS generator:

```text
/home/user/ankit/Brain_graph1/common_splits/generate_disease_aware_metis_roi_clusters.py
```

LLM annotation script:

```text
/home/user/ankit/Brain_graph1/common_splits/generate_llm_roi_annotations.py
```

LLM ROI similarity script:

```text
/home/user/ankit/Brain_graph1/common_splits/generate_llm_roi_similarity.py
```

## 6. Main Results Discussed

Approximate 10-fold CV table:

```text
Variant                              Accuracy        Test AUC         Sensitivity      Specificity
ALTER                                0.6380±0.05     0.6759±0.06     0.7637±0.12     0.4923±0.23
BGA                                  0.6041±0.05     0.6678±0.05     0.7187±0.18     0.4723±0.26
ALTER+BGA+Parallel Fusion            0.6566±0.0246   0.6974±0.0374   0.6377±0.0637   0.6785±0.0710
RRWP_BGA                             61.10±3.19      0.6489±0.0408   0.5833±0.1163   0.6428±0.1270
ALTER+RRWP_BGA+Parallel Fusion       63.79±4.11      0.6976±0.0456   0.6397±0.1325   0.6354±0.1646
```

Main interpretation:

Parallel fusion is the most promising because it preserves ALTER while using BGA/METIS as additional information.

## 7. Failure Analysis Summary

Guide requested:

```text
Check ablations
Check learning curves
Check ROIs
Check attentions
```

Findings:

```text
BGA/METIS can shift graph features but not always in a class-discriminative direction.
Hard METIS can group biologically mixed ROIs.
Some disease samples shift strongly after METIS, but the shift can move them toward the wrong decision region.
Parallel fusion helps because it protects the original ALTER representation.
```

Important generated files:

```text
/home/user/ankit/Brain_graph1/ALTER/failure_analysis/ablation_scores.png
/home/user/ankit/Brain_graph1/ALTER/failure_analysis/learning_curves.png
/home/user/ankit/Brain_graph1/ALTER/failure_analysis/alter_bga_metis_failure_analysis_guide_report.pdf
```

## 8. ROI Mapping and Text Attributes

Important ROI text file:

```text
/home/user/ankit/Brain_graph1/ALTER/failure_analysis/attention_rois/SoftBestAUC_all_200_roi_functional_text_attributes.jsonl
```

It contains fields such as:

```text
roi_index
centroid_x, centroid_y, centroid_z
best_anatomical_label
harvard_oxford_cortical_top3
harvard_oxford_subcortical_top3
yeo_7_network
yeo_7_top3
neuroquery_top_terms
functional_description
text
```

Avoid using these fields for LLM biological clustering:

```text
rank
attention_strength
```

Reason:

They come from model attention/failure analysis and can bias the biological prior.

## 9. LLM-Based Augmentation Plan

Local model:

```text
Qwen4B through Ollama
model name used: qwen3:4b
```

LLM should not classify ASD/control.

LLM should be used before clustering to create a biological ROI similarity prior:

```text
ROI text attributes
  -> Qwen/Ollama
  -> structured biological ROI annotations
  -> ROI-to-ROI biological similarity matrix
  -> combine with FC and RRWP
  -> LLM-guided METIS clusters
  -> BGA/Parallel Fusion model
```

Combination:

```text
S_final = 0.70 * S_FC + 0.20 * S_RRWP + 0.10 * S_LLM
```

Why weak LLM weight:

The LLM prior should guide clustering, not override real fMRI connectivity.

## 10. LLM Implementation Commands

Generate ROI annotations:

```bash
cd /home/user/ankit/Brain_graph1
conda activate gnn310

python common_splits/generate_llm_roi_annotations.py \
  --input_jsonl /home/user/ankit/Brain_graph1/ALTER/failure_analysis/attention_rois/SoftBestAUC_all_200_roi_functional_text_attributes.jsonl \
  --output_jsonl /home/user/ankit/Brain_graph1/common_splits/Craddock/craddock_qwen4b_roi_annotations.jsonl \
  --model qwen3:4b \
  --log_path /home/user/ankit/Brain_graph1/common_splits/Craddock/craddock_qwen4b_roi_annotations.log
```

Generate LLM similarity matrix:

```bash
python common_splits/generate_llm_roi_similarity.py \
  --roi_annotations /home/user/ankit/Brain_graph1/common_splits/Craddock/craddock_qwen4b_roi_annotations.jsonl \
  --output_npy /home/user/ankit/Brain_graph1/common_splits/Craddock/craddock_qwen4b_roi_similarity.npy \
  --output_csv /home/user/ankit/Brain_graph1/common_splits/Craddock/craddock_qwen4b_roi_similarity.csv \
  --model qwen3:4b \
  --candidate_mode metadata \
  --log_path /home/user/ankit/Brain_graph1/common_splits/Craddock/craddock_qwen4b_roi_similarity.log
```

Run ALTER+BGA+ParallelFusion with LLM-guided METIS:

```bash
cd /home/user/ankit/Brain_graph1/ALTER

CUDA_VISIBLE_DEVICES=0 \
CONDA_ENV_NAME=gnn310 \
USE_BGA=true \
USE_METIS_CLUSTERS=true \
PATCH_SIZE=16 \
METIS_TOP_K=12 \
METIS_USE_RRWP_EMBEDDING=true \
METIS_RRWP_DIM=32 \
METIS_RRWP_FEATURE_WEIGHT=0.2 \
METIS_LLM_SIMILARITY_PATH=/home/user/ankit/Brain_graph1/common_splits/Craddock/craddock_qwen4b_roi_similarity.npy \
METIS_FC_SIMILARITY_WEIGHT=0.70 \
METIS_RRWP_SIMILARITY_WEIGHT=0.20 \
METIS_LLM_SIMILARITY_WEIGHT=0.10 \
BGA_READOUT_MODE=parallel_fusion \
BGA_RESIDUAL_GATE=true \
BGA_GATE_TYPE=global \
BGA_GATE_INIT=0.25 \
BGA_DROPOUT=0.10 \
BGA_CLUSTER_QUALITY_WEIGHTING=true \
BGA_CLUSTER_QUALITY_ALPHA=1.0 \
BGA_CLUSTER_QUALITY_MIN=0.25 \
TUNE_THRESHOLD=true \
THRESHOLD_METRIC=balanced_accuracy \
EPOCHS=200 \
RUN_LOG_DIR=/home/user/ankit/Brain_graph1/ALTER/run_logs/llm_metis_parallel_$(date +%m-%d-%H-%M-%S) \
bash run_alter_label_cv_10fold.sh
```

## 11. Required LLM Ablation

Run three variants:

```text
1. RRWP + ParallelFusion without LLM
2. RRWP + ParallelFusion + real LLM prior
3. RRWP + ParallelFusion + shuffled LLM prior
```

Interpretation:

```text
If real LLM > no LLM and real LLM > shuffled LLM:
    biological prior is meaningful.

If real LLM and shuffled LLM both improve:
    improvement is probably regularization/noise.

If real LLM does not improve:
    ROI descriptions or LLM weight may not be useful enough.
```

## 12. Debugging Notes

Important breakpoints for parallel fusion:

```text
lrbgt.py:
  construction of parallel fusion
  ALTER branch forward
  BGA/METIS branch forward
  concatenation/fusion
  final graph feature
  classifier logits

bilevel_transformer_encoder.py:
  cluster file loading
  patch_index / patch_mask / patch_weight
  gather ROIs into clusters
  intra-cluster attention
  cluster summary
  inter-cluster attention
  scatter back to ROI order
  quality gate
  residual gate
```

## 13. Paper-Backed Motivation

Papers discussed as relevant:

```text
BLEG: LLM Functions as Powerful fMRI Graph-Enhancer for Brain Network Analysis
NeuroMambaLLM: Dynamic Graph Learning of fMRI Functional Connectivity in Autistic Brains Using Mamba and Language Model Reasoning
Community-Aware Transformer for Autism Prediction in fMRI Connectome
GraphGPS / Recipe for a General, Powerful, Scalable Graph Transformer
GRPE: Relative Positional Encoding for Graph Transformer
BrainGNN
Task-aware effective brain connectivity for fMRI analysis with GNNs
```

Argument:

LLM is not the classifier. The LLM is used as a graph enhancer or biological prior before METIS clustering.

## 14. Current Practical Next Steps

1. Finish Qwen ROI annotation generation.
2. Generate the LLM ROI similarity matrix.
3. Run LLM-guided METIS with weak LLM weight.
4. Train ALTER+RRWP+BGA+ParallelFusion using LLM-guided METIS clusters.
5. Compare against:

```text
ALTER
ALTER+BGA+ParallelFusion
ALTER+RRWP+BGA+ParallelFusion
shuffled LLM prior control
```

6. Run cluster biological coherence analysis:

```text
internal FC
external FC
separation ratio
mean LLM similarity
dominant anatomical/functional network
bridge ROI count
```

## 15. Important Reminder

The central research claim should be careful:

```text
We do not use an LLM to classify ASD/control directly.
We use a local LLM to construct a biological ROI similarity prior.
This prior guides METIS clustering so that BGA operates on more biologically coherent ROI groups.
The final prediction is still made by the graph neural network.
```
