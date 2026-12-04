# Post-Corpus Optimization & Evaluation Plan (Target: 75%+ GroupKFold Accuracy)

1. **Master Corpus Merge:** Combine 540 gold benchmark + 5,750 remaining valid corpus predictions + 999 `unavailable_no_modalities` records into `results/full_corpus_stage12_master.jsonl`.
2. **Zero-Leakage Stage-2 + Stage-12 Stacking:** Compress Hinglish `MuRIL`, `SigLIP`, and `Wav2Vec2` embeddings via in-fold `TruncatedSVD` inside 5-fold `GroupKFold` (`video_id`), augmented with high-confidence (`>= 0.85`) pseudo-labels from the 6,290 corpus.
3. **Leakage-Safe Few-Shot Calibration:** Evaluate dynamic in-context exemplar retrieval (strictly from training-fold videos) + self-consistency voting on the 540 gold benchmark.
4. **Dynamic Ablation Table:** Re-run full unimodal and stage-ablation comparisons strictly out-of-fold.
