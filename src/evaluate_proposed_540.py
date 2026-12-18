#!/usr/bin/env python3
"""
src/evaluate_proposed_540.py
Checkpointed Stage 8-11 zero-shot MLLM inference runner across the 540 Human Gold
scenes (or full 7,289-scene corpus with --full-corpus), with deduplicated JSONL
checkpointing (src/text_utils.py) and live metric reporting.

Note on Evaluation Protocol:
  - This script runs Raw Zero-Shot MLLM inference (Stages 8-11; locked N=540 Gold:
    59.63% Acc, 50.30% Macro F1, 52.68% Balanced Acc, 0.5601 ROC-AUC).
  - For calibrated Stage-12 5-Fold GroupKFold Meta-Stacker (65.37% Acc, 62.43%
    Macro F1, 0.6862-0.6965 ROC-AUC), selective abstention, and 6-channel OOD
    benchmarks, run:  python src/run_paper_final_locked.py
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple

from dotenv import load_dotenv

try:
    from src.mllm_pipeline import MLLMPipeline, DailyQuotaExceeded
    from src.text_utils import load_jsonl_dedup, unwrap_modality_text
except ImportError:
    from mllm_pipeline import MLLMPipeline, DailyQuotaExceeded
    from text_utils import load_jsonl_dedup, unwrap_modality_text

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PREDICTIONS_JSONL = RESULTS_DIR / "proposed_540_predictions.jsonl"
COMPARISON_MD = RESULTS_DIR / "proposed_vs_baseline.md"


def load_corpus() -> List[Dict[str, Any]]:
    """Load metadata for all accepted scene records across source videos."""
    records = []
    seen_ids = set()
    sample_root = Path("sample_clips")
    manifest_files = sorted(sample_root.glob("*/dataset.json"))

    if not manifest_files:
        raise FileNotFoundError(f"No dataset manifests found under {sample_root}")

    for manifest_path in manifest_files:
        with manifest_path.open("r", encoding="utf-8-sig") as file:
            manifest = json.load(file)

        if isinstance(manifest, dict) and isinstance(manifest.get("scenes"), list):
            scenes_iter = manifest["scenes"]
        elif isinstance(manifest, list):
            scenes_iter = manifest
        else:
            raise ValueError(f"Unexpected manifest format: {manifest_path}")

        for raw in scenes_iter:
            sample_id = str(raw.get("sample_id") or "").strip()
            if not sample_id:
                continue
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate corpus sample ID: {sample_id}")
            seen_ids.add(sample_id)

            source = raw.get("source") or {}
            timing = raw.get("timing") or {}
            metadata = raw.get("metadata") or {}
            modalities = raw.get("modalities") or {}

            text_data = modalities.get("text") or {}
            image_data = modalities.get("image") or {}
            audio_data = modalities.get("audio") or {}
            ocr_data = modalities.get("ocr") or {}
            emoji_data = modalities.get("emoji") or {}

            text = unwrap_modality_text(text_data.get("value") if isinstance(text_data, dict) else text_data)
            ocr = unwrap_modality_text(ocr_data.get("value") if isinstance(ocr_data, dict) else ocr_data)
            emoji = unwrap_modality_text(emoji_data.get("value") if isinstance(emoji_data, dict) else emoji_data)

            image_paths = image_data.get("paths") or []
            if isinstance(image_paths, str):
                image_paths = [image_paths]
            image_paths = [str(path) for path in image_paths if path]
            audio_path = audio_data.get("path") if isinstance(audio_data, dict) else None

            records.append(
                {
                    "sample_id": sample_id,
                    "video_id": str(source.get("video_id") or ""),
                    "source_scene": str(source.get("source_scene") or ""),
                    "source_file": str(source.get("source_file") or ""),
                    "start_seconds": timing.get("start_seconds"),
                    "end_seconds": timing.get("end_seconds"),
                    "duration_seconds": timing.get("duration_seconds"),
                    "candidate_type": str(metadata.get("candidate_type") or "unknown"),
                    "text": text,
                    "ocr": ocr,
                    "emoji": emoji,
                    "audio_path": str(audio_path) if audio_path else "",
                    "image_paths": image_paths,
                    "image_count": len(image_paths),
                    "has_text": bool(text),
                    "has_audio": bool(
                        audio_path and isinstance(audio_data, dict) and audio_data.get("status") == "success"
                    ),
                    "has_image": bool(
                        image_paths and isinstance(image_data, dict) and image_data.get("status") == "success"
                    ),
                    "has_ocr": bool(ocr),
                    "has_emoji": bool(emoji),
                }
            )

    return records


def load_existing_predictions(jsonl_path: Path) -> Dict[str, Dict[str, Any]]:
    """Deduplicated UTF-8-SIG JSONL checkpoint loader via src/text_utils.py."""
    return load_jsonl_dedup(jsonl_path, key="sample_id")


def compute_binary_metrics(y_true: List[int], y_pred: List[int]) -> Tuple[float, float, float]:
    """Compute (accuracy_pct, macro_f1_pct, balanced_acc_pct) without hard external deps."""
    if not y_true:
        return 0.0, 0.0, 0.0
    n = len(y_true)
    acc = 100.0 * sum(1 for a, b in zip(y_true, y_pred) if a == b) / n

    f1s = []
    recalls = []
    for cls in (0, 1):
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == cls and b == cls)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != cls and b == cls)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == cls and b != cls)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        recalls.append(rec)

    macro_f1 = 100.0 * sum(f1s) / 2.0
    bal_acc = 100.0 * sum(recalls) / 2.0
    return round(acc, 2), round(macro_f1, 2), round(bal_acc, 2)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Raw Zero-Shot MLLM Pipeline (Stages 8-11)")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples to evaluate")
    parser.add_argument("--full-corpus", action="store_true", help="Evaluate across all 7,289 accepted scene records")
    args = parser.parse_args()

    logger.info("Initializing MLLMPipeline for evaluation...")
    pipeline = MLLMPipeline()

    predictions_jsonl_path = PREDICTIONS_JSONL
    if args.full_corpus:
        predictions_jsonl_path = RESULTS_DIR / "proposed_7289_predictions.jsonl"
        logger.info("Loading full corpus (all 7,289 accepted scene records)...")
        samples = load_corpus()
        logger.info(f"Loaded {len(samples)} total samples from full corpus.")
    else:
        samples = pipeline.loader.samples
        logger.info(f"Loaded {len(samples)} samples from 540 annotated set.")

    if args.limit:
        samples = samples[: args.limit]
        logger.info(f"Restricted evaluation to {args.limit} samples due to --limit flag.")

    # Deduplicated skip across both checkpoint files
    existing_540 = load_jsonl_dedup(PREDICTIONS_JSONL, key="sample_id")
    existing_7289 = load_jsonl_dedup(RESULTS_DIR / "proposed_7289_predictions.jsonl", key="sample_id")

    combined_existing = {**existing_540, **existing_7289}
    logger.info(
        f"Found {len(existing_540)} existing in proposed_540_predictions.jsonl and "
        f"{len(existing_7289)} in proposed_7289_predictions.jsonl (Total unique skipped: {len(combined_existing)})"
    )

    target_predictions_path = predictions_jsonl_path
    logger.info(f"Checkpointing new Stage 8-11 MLLM results to {target_predictions_path}")

    annotations_path = Path("annotations/expanded_540/annotations_540.json")
    ground_truth: Dict[str, Any] = {}
    if annotations_path.exists():
        with annotations_path.open("r", encoding="utf-8-sig") as f:
            ann_data = json.load(f)
            if isinstance(ann_data, list):
                for item in ann_data:
                    sid = item.get("sample_id")
                    label = item.get("humor", item.get("label"))
                    if sid is not None:
                        ground_truth[sid] = label
            elif isinstance(ann_data, dict):
                ground_truth = ann_data

    target_predictions_path.parent.mkdir(parents=True, exist_ok=True)
    y_true: List[int] = []
    y_pred: List[int] = []

    with target_predictions_path.open("a", encoding="utf-8") as results_file:
        for idx, sample in enumerate(samples):
            sid = sample.get("sample_id")
            if not sid:
                continue

            if sid in combined_existing:
                rec = combined_existing[sid]
                pred = (
                    rec.get("prediction")
                    or (rec.get("analysis") or {}).get("output", {}).get("prediction")
                    or "non_humorous"
                )
            else:
                logger.info(f"Processing sample {idx + 1}/{len(samples)} (ID: {sid})...")
                try:
                    analysis = pipeline.analyze_scene(sample)
                    if isinstance(analysis, dict) and (analysis.get("status") == "error" or analysis.get("error")):
                        err_msg = str(analysis.get("error", ""))
                        if "429" in err_msg or "quota" in err_msg.lower() or "RESOURCE_EXHAUSTED" in err_msg:
                            raise DailyQuotaExceeded(err_msg)
                        raise RuntimeError(err_msg)
                    pred = analysis.get("output", {}).get("prediction", analysis.get("prediction", "non_humorous"))
                    rec = {
                        "sample_id": sid,
                        "video_id": sample.get("video_id"),
                        "prediction": pred,
                        "analysis": analysis,
                    }
                    results_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    results_file.flush()
                    combined_existing[sid] = rec
                except DailyQuotaExceeded as dq_err:
                    logger.warning(
                        f"Daily quota exceeded (429 Daily Quota) hit on sample {sid}: {dq_err}. "
                        "Gracefully stopping execution without writing error row."
                    )
                    print(
                        f"\n[QUOTA STOP] Daily quota exceeded. Exiting cleanly. "
                        f"Checkpointed samples are safe in {target_predictions_path}."
                    )
                    break
                except Exception as e:
                    logger.error(f"Error analyzing sample {sid}: {e}")
                    pred = "non_humorous"
                    rec = {
                        "sample_id": sid,
                        "video_id": sample.get("video_id"),
                        "prediction": pred,
                        "error": str(e),
                    }
                    results_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    results_file.flush()
                    combined_existing[sid] = rec

            gt = ground_truth.get(sid)
            if gt is not None:
                gt_bin = 1 if gt in (True, 1, "humorous", "True", "1") else 0
                pred_bin = 1 if pred in (True, 1, "humorous", "True", "1") else 0
                y_true.append(gt_bin)
                y_pred.append(pred_bin)

    live_acc, live_f1, live_bal = compute_binary_metrics(y_true, y_pred)
    logger.info(
        f"Live Raw Zero-Shot MLLM metrics on N={len(y_true)} Gold scenes: "
        f"Acc={live_acc:.2f}% | Macro F1={live_f1:.2f}% | Bal. Acc={live_bal:.2f}%"
    )

    comparison_content = f"""# MMHD Stage 8-11 Zero-Shot MLLM Evaluation & Paper-Locked Reference

> **Important:** This script executes **Raw Zero-Shot MLLM Inference (Stages 8-11)** with per-sample JSONL checkpointing.  
> For the full calibrated **Stage-12 5-Fold GroupKFold Meta-Stacker**, class-balanced selective abstention, and 6-channel OOD transfer results reported in the paper, run:
> ```bash
> python src/run_paper_final_locked.py
> ```

## Live Run Summary (Stages 8-11 Zero-Shot MLLM)
- **Evaluated Human Gold Scenes (`N`)**: `{len(y_true)}`
- **Accuracy**: `{live_acc:.2f}%`
- **Macro F1**: `{live_f1:.2f}%`
- **Balanced Accuracy**: `{live_bal:.2f}%`

## Locked Camera-Ready Benchmark Reference (5-Fold `GroupKFold` by `video_id`, $N = 540$, $t = 0.50$)

| Configuration (Zero Speaker & Studio Leakage) | Acc (%) | Macro F1 (%) | Bal. Acc (%) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Human Consistency Baseline ($N = 100$, $\\kappa = 0.2383$) | 61.00 | 59.84 | — | — |
| End-to-End Neural `CIRMNet` (Real Dual-ViT + Text + OCR) | 44.07 | 43.82 | 47.81 | 0.4552 |
| Raw Zero-Shot MLLM (`Gemini 3.5 Flash-Lite`, Stages 8-11) | 59.63 | 50.30 | 52.68 | 0.5601 |
| Unimodal Acoustic Prosody Only (13 Voice Features) | 62.04 | 61.58 | **62.64** | 0.6876 |
| **Full 12-Stage MMHD Meta-Stacker (+ 5,125 Western Cultural RAG)** | **65.37** | **62.43** | 62.23 | **0.6862** |
| MMHD (12-Stage w/o Cultural RAG) | 65.37 | 62.43 | 62.23 | **0.6965** |
| **Class-Balanced Selective Abstention (25% Coverage, $N = 136$)** | **75.00** | **70.32** | **71.83** | **0.7554** |

## Checkpointing & Reproducibility
- Checkpointed outputs are stored in `{target_predictions_path}` and loaded safely via `load_jsonl_dedup()` (`src/text_utils.py`).
- Daily quota limits (`DailyQuotaExceeded`) halt cleanly without writing corrupted error rows.
"""

    COMPARISON_MD.write_text(comparison_content, encoding="utf-8")
    logger.info(f"Evaluation complete. Comparison report saved to {COMPARISON_MD}")


if __name__ == "__main__":
    main()
