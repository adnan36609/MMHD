# Master Component Ablation Matrix (MMHD v1.1 ? Zero Speaker/Episode Leakage)

| Model / Architecture | Split & Protocol | Acc (%) | Macro F1 (%) | ROC-AUC | Key Contribution |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Human Annotator Ceiling | N=100 Double-Annotated | 61.00 | 59.84 | ? | Inter-annotator kappa = 0.2383 |
| Raw Stage-12 MLLM (Zero-Shot) | N=540 Gold Subset | 59.63 | 58.90 | 0.5601 | Unstacked MLLM baseline |
| Qiu et al. Model 7 (Window Incongruity) | N=540 5-Fold GroupKFold | 60.19 | 59.48 | 0.6382 | Setup-punchline emotional contrast |
| Qiu et al. Model 6 (Commonsense) | N=540 5-Fold GroupKFold | 61.67 | 61.29 | 0.6446 | Commonsense emotional incongruity |
| v0.1 Text-Audio Late Fusion | N=391 Complete-Case | 63.17 | 63.06 | 0.6612 | Early multimodal baseline |
| Day 1: Swin-Tiny + FreqDebias | N=540 5-Fold GroupKFold | 64.07 | 63.18 | 0.6932 | Spectral shortcut suppression |
| Day 2: K-StyleLoRA + MC-Dropout | N=540 5-Fold GroupKFold | 64.44 | 63.52 | 0.6811 | MI adapter + 30-pass uncertainty |
| Unified 12-Stage Stacker (Gold) | N=540 5-Fold GroupKFold | 65.56 | 64.12 | 0.7045 | ViT + prosody + MLLM (p=0.016 vs human) |
| **Full-Corpus Student Distillation** | **N=7,289 5-Fold GroupKFold** | **73.74** | **69.27** | **0.7795** | **Zero-leakage multimodal scaling (+8.18%)** |

## Statistical Significance & Audits (v1.1)
- **Unified Stacker vs. Human Ceiling (61.00%)**: One-sided binomial `p = 0.01621` (statistically significant at alpha = 0.05)
- **Unified Stacker vs. Raw Stage-12 (59.63%)**: One-sided binomial `p = 0.00268` (statistically significant at alpha = 0.01)
- **CFMS Counterfactual Completeness (N=7,289)**: `71.67%` | **High-Confidence (>=0.90) Coverage**: `68.36%` (`N=4,983` scenes)
