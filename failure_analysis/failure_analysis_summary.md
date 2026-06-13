# Failure Analysis Summary

## Main observation

BGA/METIS variants can get close to ALTER in AUC, but most fail to improve accuracy/F1.
This means probability ranking is sometimes competitive, but the final decision boundary and class separation remain weak.

## Key rows

- ALTER baseline: AUC=0.6759, Acc=0.6380, F1=0.6380, Sen=0.7637, Spec=0.4923.
- Best AUC variant: ALTER+BGA+METIS+ParallelFusion with AUC=0.6974, Acc=0.6566, F1=0.6566.
- Best accuracy variant: ALTER+BGA+METIS+ParallelFusion with Acc=0.6566, AUC=0.6974, F1=0.6566.
- Best F1 variant: ALTER+BGA+METIS+ParallelFusion with F1=0.6566, AUC=0.6974, Acc=0.6566.

## Interpretation

- Sequential or hard clustering can mix biologically different ROIs and dilute ASD-specific signals.
- METIS improves biological grouping, but average-connectivity clusters are not always disease-discriminative.
- Quality gates and soft membership reduce damage, but may also suppress true ASD signal if the cluster score is not disease-specific.
- Threshold tuning changes accuracy/sensitivity/specificity, but does not improve AUC because AUC depends on ranking, not class cutoff.

## Recommended next ablations

- Parallel ALTER + BGA/METIS fusion, so BGA adds information without replacing ALTER features.
- Disease-aware soft clusters with smaller secondary weights.
- ROI/attention analysis of samples where ALTER is correct but BGA/METIS is wrong.
