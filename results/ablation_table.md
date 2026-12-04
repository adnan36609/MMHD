# Verified 12-Stage MMHD Ablation & Evaluation Table (5-Fold GroupKFold)

| Configuration | Accuracy | Macro F1 | Balanced Acc | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Human Inter-Annotator Agreement Ceiling (100 double-annotated) | 61.00% | — | — | — |
| Baseline: Equal-Weight Text-Audio Late Fusion (391 complete-case) | 63.17% | 63.06% | 63.17% | — |
| **12-Stage MLLM Direct Prompt Output (Stages 1-11)** | **59.63%** | **50.30%** | 52.68% | 0.5601 |
| **Ablation: Text + OCR Only (No Audio/Vision/Graph)** | **57.59%** | **56.71%** | 57.21% | 0.6190 |
| **Ablation: W/o Stage-4 Cross-Image Reasoning** | **60.74%** | **58.91%** | 58.94% | 0.6784 |
| **Ablation: W/o Stage-5/6/7 Graph & Cultural Context** | **62.04%** | **61.25%** | 61.88% | 0.6797 |
| **Proposed 12-Stage Stacker (Supervised 540 Only)** | **62.04%** | **60.23%** | 60.26% | 0.6795 |
| **Proposed 12-Stage Stacker + 7,289 Semi-Supervised** | **64.63%** | **63.50%** | 63.83% | 0.6620 |
