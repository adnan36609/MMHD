# Verified 12-Stage MMHD Multimodal Ablation Table (5-Fold GroupKFold, N=540)

| Configuration | Accuracy | Macro F1 | Balanced Acc | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Human Inter-Annotator Agreement Ceiling (100 double-annotated) | 61.00% | — | — | — |
| Baseline: Equal-Weight Text-Audio Late Fusion (391 complete-case) | 63.17% | 63.06% | 63.17% | — |
| **Text + OCR Only (Unimodal)** | **57.78%** | **57.21%** | 58.04% | 0.6198 |
| **Audio Prosody Only (13 Acoustic Features)** | **62.04%** | **60.66%** | 60.86% | 0.6730 |
| **Acoustic + Dense Encoders (No MLLM Stages 8-11)** | **62.04%** | **60.66%** | 60.86% | 0.6730 |
| **12-Stage Pipeline W/o Stage-4 Cross-Image** | **65.00%** | **63.88%** | 64.22% | 0.6614 |
| **12-Stage Pipeline W/o Acoustic Prosody** | **61.67%** | **59.64%** | 59.62% | 0.6468 |
| **Proposed Full 12-Stage Multimodal Architecture** | **65.37%** | **64.01%** | 64.19% | 0.6624 |
