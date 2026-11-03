"""Phase-I Artifact Inventory Generator for MMHD v0.9 (Milestone 0).

Scans and registers key Phase-I artifacts with metadata:
- Path (relative to repository root)
- Category (Dataset, Annotation, Model, Metric, Prediction, Cache, Documentation, Code)
- Git Tracking Status (Tracked vs Ignored / Untracked)
- Local Existence (Verified on filesystem)
- Reproducibility Role (Essential for reproduction vs Optional / Exploratory)
- Provenance (Manually maintained vs Automatically generated)
"""

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# List of critical Phase-I files and directories to audit
CANDIDATE_ARTIFACTS = [
    # Documentation & Config
    {"path": "readme.md", "category": "Documentation", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "MMHD_TECHNICAL_HANDOFF.md", "category": "Documentation", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "docs/research_results.md", "category": "Documentation", "role": "Reference", "provenance": "Manually maintained"},
    {"path": "requirements.txt", "category": "Configuration", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "cpu_environment.yml", "category": "Configuration", "role": "Essential", "provenance": "Manually maintained"},
    {"path": ".gitignore", "category": "Configuration", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "urls.txt", "category": "Dataset", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "batches/batch_01_standup.txt", "category": "Dataset", "role": "Reference", "provenance": "Manually maintained"},
    {"path": "batches/batch_02_sketches.txt", "category": "Dataset", "role": "Reference", "provenance": "Manually maintained"},

    # Pipeline Scripts
    {"path": "validate_dataset.py", "category": "Code", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "benchmark_cpu.py", "category": "Code", "role": "Verification", "provenance": "Manually maintained"},
    {"path": "src/candidate.py", "category": "Code", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "src/download.py", "category": "Code", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "src/extract.py", "category": "Code", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "src/pipeline.py", "category": "Code", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "src/segment.py", "category": "Code", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "src/mmhd_dashboard.py", "category": "Code", "role": "Essential", "provenance": "Manually maintained"},

    # Baseline & Comparative Model Scripts
    {"path": "src/train_text_baseline_540.py", "category": "Code", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "src/train_audio_baseline_540.py", "category": "Code", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "src/compare_multimodal_540.py", "category": "Code", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "src/compare_late_fusion_540.py", "category": "Code", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "src/compare_five_streams_540.py", "category": "Code", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "src/compare_minilm_text_540.py", "category": "Code", "role": "Exploratory", "provenance": "Manually maintained"},
    {"path": "src/compare_cross_frame_vit_540.py", "category": "Code", "role": "Exploratory", "provenance": "Manually maintained"},
    {"path": "src/train_cross_modal_attention_391.py", "category": "Code", "role": "Exploratory", "provenance": "Manually maintained"},
    {"path": "src/predict_full_corpus_humor.py", "category": "Code", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "src/explain_full_corpus_humor.py", "category": "Code", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "src/identify_humor_targets.py", "category": "Code", "role": "Exploratory", "provenance": "Manually maintained"},
    {"path": "src/enrich_structured_output_with_context.py", "category": "Code", "role": "Essential", "provenance": "Manually maintained"},

    # Annotations
    {"path": "annotations/annotation_app.py", "category": "Annotation Tool", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "annotations/pilot/ANNOTATION_GUIDELINES.md", "category": "Annotation Guideline", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "annotations/pilot/pilot_samples.json", "category": "Annotation Dataset", "role": "Essential", "provenance": "Generated"},
    {"path": "annotations/pilot/pilot_annotations_second_completed.json", "category": "Annotation Dataset", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "annotations/round2_300/annotation_batch_300.csv", "category": "Annotation Dataset", "role": "Essential", "provenance": "Generated"},
    {"path": "annotations/round2_300/second_annotator_100.csv", "category": "Annotation Dataset", "role": "Essential", "provenance": "Generated"},
    {"path": "annotations/round2_returns/primary_annotator_300.csv", "category": "Annotation Return", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "annotations/round2_returns/independent_annotator_100.csv", "category": "Annotation Return", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "annotations/round2_returns/adjudication_required.csv", "category": "Annotation Adjudication", "role": "Essential", "provenance": "Generated"},
    {"path": "annotations/round2_returns/adjudication_completed.csv", "category": "Annotation Adjudication", "role": "Essential", "provenance": "Manually maintained"},
    {"path": "annotations/round2_returns/round2_annotations_300_final.csv", "category": "Annotation Dataset", "role": "Essential", "provenance": "Generated"},
    {"path": "annotations/expanded_540/annotations_540.json", "category": "Annotation Dataset", "role": "Essential", "provenance": "Generated"},
    {"path": "annotations/expanded_540/samples_540.json", "category": "Annotation Dataset", "role": "Essential", "provenance": "Generated"},
    {"path": "annotations/master_humor_annotations_540.csv", "category": "Annotation Dataset", "role": "Essential", "provenance": "Generated"},

    # Datasets & Validation Logs
    {"path": "results/dataset_validation.log", "category": "Verification Log", "role": "Essential", "provenance": "Generated"},
    {"path": "results/modality_examples.csv", "category": "Dataset", "role": "Essential", "provenance": "Generated"},

    # Models (joblib binaries)
    {"path": "results/expanded_540/text_baseline/model.joblib", "category": "Trained Model", "role": "Inference Dependency", "provenance": "Generated"},
    {"path": "results/expanded_540/audio_baseline/model.joblib", "category": "Trained Model", "role": "Inference Dependency", "provenance": "Generated"},
    {"path": "results/expanded_540/multimodal_comparison/models/text_audio.joblib", "category": "Trained Model", "role": "Reference", "provenance": "Generated"},

    # Evaluated Metrics & Predictions
    {"path": "results/expanded_540/late_fusion/metrics.json", "category": "Benchmark Metric", "role": "Baseline Reference", "provenance": "Generated"},
    {"path": "results/expanded_540/late_fusion/oof_predictions.csv", "category": "OOF Prediction", "role": "Baseline Reference", "provenance": "Generated"},
    {"path": "results/expanded_540/late_fusion/bootstrap_comparison.json", "category": "Statistical Metric", "role": "Baseline Reference", "provenance": "Generated"},
    {"path": "results/expanded_540/five_stream_comparison/metrics.json", "category": "Benchmark Metric", "role": "Ablation Reference", "provenance": "Generated"},
    {"path": "results/expanded_540/five_stream_comparison/oof_predictions.csv", "category": "OOF Prediction", "role": "Ablation Reference", "provenance": "Generated"},
    {"path": "results/expanded_540/model_comparison_391/metrics.json", "category": "Benchmark Metric", "role": "Comparative Reference", "provenance": "Generated"},
    {"path": "results/expanded_540/semantic_text_comparison/metrics.json", "category": "Benchmark Metric", "role": "Exploratory Reference", "provenance": "Generated"},
    {"path": "results/expanded_540/semi_supervised_minilm/metrics.json", "category": "Benchmark Metric", "role": "Exploratory Reference", "provenance": "Generated"},
    {"path": "results/expanded_540/cross_frame_vit/metrics.json", "category": "Benchmark Metric", "role": "Exploratory Reference", "provenance": "Generated"},
    {"path": "results/expanded_540/visual_late_fusion/metrics.json", "category": "Benchmark Metric", "role": "Exploratory Reference", "provenance": "Generated"},
    {"path": "results/expanded_540/cross_modal_reasoning/metrics.json", "category": "Benchmark Metric", "role": "Exploratory Reference", "provenance": "Generated"},
    {"path": "results/expanded_540/cross_modal_reasoning/oof_predictions.csv", "category": "OOF Prediction", "role": "Exploratory Reference", "provenance": "Generated"},
    {"path": "results/expanded_540/ocr_debranding/metrics.json", "category": "Benchmark Metric", "role": "Exploratory Reference", "provenance": "Generated"},

    # Full Corpus Inference
    {"path": "results/full_corpus/humor_predictions.csv", "category": "Corpus Inference", "role": "Inference Output", "provenance": "Generated"},
    {"path": "results/full_corpus/humor_predictions_summary.json", "category": "Inference Summary", "role": "Inference Output", "provenance": "Generated"},
    {"path": "results/full_corpus/humor_structured_output.csv", "category": "Corpus Inference", "role": "Inference Output", "provenance": "Generated"},
    {"path": "results/full_corpus/humor_structured_output_summary.json", "category": "Inference Summary", "role": "Inference Output", "provenance": "Generated"},
    {"path": "results/full_corpus/humor_explanations.csv", "category": "Corpus Inference", "role": "Inference Output", "provenance": "Generated"},
    {"path": "results/full_corpus/humor_explanations_summary.json", "category": "Inference Summary", "role": "Inference Output", "provenance": "Generated"},
    {"path": "results/full_corpus/humor_context_enriched.csv", "category": "Corpus Inference", "role": "Inference Output", "provenance": "Generated"},
    {"path": "results/full_corpus/humor_context_enriched_summary.json", "category": "Inference Summary", "role": "Inference Output", "provenance": "Generated"},

    # High-Dimensional Caches
    {"path": "results/expanded_540/cross_modal_reasoning/text_token_embeddings.npz", "category": "Feature Cache", "role": "Exploratory Cache", "provenance": "Generated"},
    {"path": "results/expanded_540/vit_keyframe_embeddings/embeddings.csv", "category": "Feature Cache", "role": "Exploratory Cache", "provenance": "Generated"},
]


def get_git_tracked_files():
    try:
        res = subprocess.run(
            ["git", "ls-files"],
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        return set(res.stdout.splitlines())
    except Exception:
        return set()


def main():
    tracked = get_git_tracked_files()
    inventory = []

    for item in CANDIDATE_ARTIFACTS:
        rel_path = item["path"].replace("\\", "/")
        full_path = ROOT / rel_path

        exists = full_path.exists()
        is_tracked = rel_path in tracked
        size_bytes = full_path.stat().st_size if exists else 0

        record = {
            "path": rel_path,
            "category": item["category"],
            "tracked_by_git": is_tracked,
            "exists_locally": exists,
            "size_bytes": size_bytes,
            "role": item["role"],
            "provenance": item["provenance"],
        }
        inventory.append(record)

    output_path = ROOT / "results" / "phase1_artifact_inventory.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(inventory, f, indent=2)

    print(f"Generated inventory with {len(inventory)} items at {output_path}")


if __name__ == "__main__":
    main()
