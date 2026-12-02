"""EXP-P2-02: nested source-video-grouped calibration of the audio-only model.

This reuses the validated cohort loader and evaluation utilities from
calibrate_late_fusion_nested.py. It does not modify EXP-P2-01 artifacts.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import calibrate_late_fusion_nested as shared  # noqa: E402


EXPERIMENT_ID = "EXP-P2-02"
OUTPUT_DIR = ROOT / "results" / "phase2_v09" / "exp_p2_02_audio_calibration"


def _assert_disjoint(train_groups: np.ndarray, test_groups: np.ndarray, context: str) -> None:
    overlap = set(train_groups.tolist()) & set(test_groups.tolist())
    if overlap:
        raise RuntimeError(f"Source-video leakage in {context}: {sorted(overlap)}")


def _label_name(value: int) -> str:
    return str(shared.INT_TO_LABEL[int(value)])


def main() -> None:
    records, labels, groups = shared.load_and_validate_cohort()
    labels = np.asarray(labels, dtype=int)
    groups = np.asarray(groups)

    audio_features = shared.baseline.build_input(records, ["audio"])
    sample_count = len(records)
    if audio_features.shape[0] != sample_count:
        raise RuntimeError("Audio feature count does not match the validated cohort.")

    raw_oof = np.full(sample_count, np.nan, dtype=float)
    platt_oof = np.full(sample_count, np.nan, dtype=float)
    isotonic_oof = np.full(sample_count, np.nan, dtype=float)
    outer_fold_assignment = np.full(sample_count, -1, dtype=int)

    calibration_fit_rows: list[dict[str, Any]] = []
    fold_audit_rows: list[dict[str, Any]] = []

    outer_splitter = GroupKFold(n_splits=shared.OUTER_SPLITS)
    outer_splits = list(
        outer_splitter.split(np.zeros(sample_count), labels, groups)
    )

    print(f"Cohort verified: {sample_count} samples, {len(np.unique(groups))} source videos")
    print(
        f"Starting {EXPERIMENT_ID}: audio-only nested calibration; "
        f"outer folds={shared.OUTER_SPLITS}, inner folds={shared.INNER_SPLITS}"
    )

    for outer_fold, (outer_train_idx, outer_test_idx) in enumerate(outer_splits, start=1):
        y_outer_train = labels[outer_train_idx]
        groups_outer_train = groups[outer_train_idx]
        _assert_disjoint(
            groups[outer_train_idx], groups[outer_test_idx],
            f"outer fold {outer_fold}",
        )
        if len(np.unique(y_outer_train)) != 2:
            raise RuntimeError(f"Outer fold {outer_fold} training partition lacks one class.")

        # Generate inner out-of-fold audio probabilities for fitting calibrators.
        inner_audio_oof = np.full(len(outer_train_idx), np.nan, dtype=float)
        inner_fold_assignment = np.full(len(outer_train_idx), -1, dtype=int)
        inner_splitter = GroupKFold(n_splits=shared.INNER_SPLITS)
        inner_splits = list(
            inner_splitter.split(
                np.zeros(len(outer_train_idx)),
                y_outer_train,
                groups_outer_train,
            )
        )

        for inner_fold, (inner_train_local, inner_valid_local) in enumerate(inner_splits, start=1):
            inner_train_global = outer_train_idx[inner_train_local]
            inner_valid_global = outer_train_idx[inner_valid_local]
            y_inner_train = labels[inner_train_global]
            _assert_disjoint(
                groups[inner_train_global], groups[inner_valid_global],
                f"outer fold {outer_fold}, inner fold {inner_fold}",
            )
            if len(np.unique(y_inner_train)) != 2:
                raise RuntimeError(
                    f"Outer fold {outer_fold}, inner fold {inner_fold} "
                    "training partition lacks one class."
                )

            model = shared.baseline.build_model(
                ["audio"], int(audio_features.shape[1])
            )
            model.fit(audio_features[inner_train_global], y_inner_train)
            inner_audio_oof[inner_valid_local] = shared.positive_probability(
                model, audio_features[inner_valid_global]
            )
            inner_fold_assignment[inner_valid_local] = inner_fold

        if not np.isfinite(inner_audio_oof).all():
            raise RuntimeError(f"Missing inner OOF audio probabilities in outer fold {outer_fold}.")
        if (inner_fold_assignment < 1).any():
            raise RuntimeError(f"Missing inner fold assignment in outer fold {outer_fold}.")

        # Fit both calibration mappings exclusively on inner OOF predictions.
        platt_calibrator = shared.fit_platt_calibrator(inner_audio_oof, y_outer_train)
        isotonic_calibrator = IsotonicRegression(
            y_min=0.0, y_max=1.0, out_of_bounds="clip"
        )
        isotonic_calibrator.fit(inner_audio_oof, y_outer_train)

        for local_index, global_index in enumerate(outer_train_idx):
            record = records[int(global_index)]
            calibration_fit_rows.append(
                {
                    "sample_id": record["sample_id"],
                    "video_id": record["video_id"],
                    "outer_fold": outer_fold,
                    "inner_fold": int(inner_fold_assignment[local_index]),
                    "y_true": _label_name(labels[global_index]),
                    "p_audio_inner_oof": float(inner_audio_oof[local_index]),
                }
            )

        # Refit the audio model on all outer-training videos; score untouched videos.
        outer_model = shared.baseline.build_model(
            ["audio"], int(audio_features.shape[1])
        )
        outer_model.fit(audio_features[outer_train_idx], y_outer_train)
        raw_test = shared.positive_probability(
            outer_model, audio_features[outer_test_idx]
        )
        platt_test = shared.apply_platt_calibrator(platt_calibrator, raw_test)
        isotonic_test = isotonic_calibrator.predict(raw_test)

        raw_oof[outer_test_idx] = raw_test
        platt_oof[outer_test_idx] = platt_test
        isotonic_oof[outer_test_idx] = isotonic_test
        outer_fold_assignment[outer_test_idx] = outer_fold

        fold_audit_rows.append(
            {
                "outer_fold": outer_fold,
                "train_samples": int(len(outer_train_idx)),
                "test_samples": int(len(outer_test_idx)),
                "train_source_videos": int(len(np.unique(groups[outer_train_idx]))),
                "test_source_videos": int(len(np.unique(groups[outer_test_idx]))),
                "inner_folds": int(len(inner_splits)),
                "calibration_fit_samples": int(len(outer_train_idx)),
                "source_video_overlap": 0,
            }
        )
        print(
            f"  Outer fold {outer_fold}/{len(outer_splits)}: "
            f"train={len(outer_train_idx)}, test={len(outer_test_idx)}, "
            f"train videos={len(np.unique(groups[outer_train_idx]))}, "
            f"test videos={len(np.unique(groups[outer_test_idx]))}"
        )

    for name, values in {
        "raw": raw_oof,
        "platt": platt_oof,
        "isotonic": isotonic_oof,
    }.items():
        if not np.isfinite(values).all():
            raise RuntimeError(f"Final {name} OOF predictions contain missing values.")

    probability_sets = {
        "raw": raw_oof,
        "platt": platt_oof,
        "isotonic": isotonic_oof,
    }
    metrics = {
        method: shared.calculate_metrics(labels, probabilities)
        for method, probabilities in probability_sets.items()
    }
    bootstrap = shared.cluster_bootstrap_comparisons(
        labels, groups, probability_sets
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prediction_rows: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        prediction_rows.append(
            {
                "sample_id": record["sample_id"],
                "video_id": record["video_id"],
                "fold": int(outer_fold_assignment[index]),
                "y_true": _label_name(labels[index]),
                "p_audio_raw": float(raw_oof[index]),
                "p_audio_platt": float(platt_oof[index]),
                "p_audio_isotonic": float(isotonic_oof[index]),
                "raw_y_pred": _label_name(int(raw_oof[index] >= 0.5)),
                "platt_y_pred": _label_name(int(platt_oof[index] >= 0.5)),
                "isotonic_y_pred": _label_name(int(isotonic_oof[index] >= 0.5)),
            }
        )

    shared.write_csv(
        OUTPUT_DIR / "oof_predictions.csv",
        list(prediction_rows[0].keys()),
        prediction_rows,
    )
    shared.write_csv(
        OUTPUT_DIR / "calibration_fit_predictions.csv",
        list(calibration_fit_rows[0].keys()),
        calibration_fit_rows,
    )
    shared.write_csv(
        OUTPUT_DIR / "fold_audit.csv",
        list(fold_audit_rows[0].keys()),
        fold_audit_rows,
    )
    shared.create_reliability_diagram(
        labels,
        probability_sets,
        OUTPUT_DIR / "reliability_diagram.png",
    )

    label_counts = {
        _label_name(int(label)): int(np.sum(labels == label))
        for label in np.unique(labels)
    }
    result: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "status": "completed",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Evaluate nested source-video-grouped calibration of the audio-only fallback model.",
        "cohort": {
            "samples": int(sample_count),
            "source_videos": int(len(np.unique(groups))),
            "label_counts": label_counts,
        },
        "protocol": {
            "outer_cv": "GroupKFold",
            "outer_folds": int(shared.OUTER_SPLITS),
            "inner_cv": "GroupKFold",
            "inner_folds": int(shared.INNER_SPLITS),
            "base_model": "Audio-only LogisticRegression with StandardScaler; existing baseline configuration.",
            "calibration_fit": "Inner out-of-fold audio probabilities from outer-training videos only.",
            "evaluation": "Outer held-out source videos; raw, Platt and isotonic probabilities.",
            "threshold_for_supplementary_classification_metrics": 0.5,
        },
        "metrics": {
            "primary": ["brier_score", "log_loss", "ece_equal_frequency_10_bins"],
            "supplementary": [
                "roc_auc", "accuracy_at_0_5", "balanced_accuracy_at_0_5", "macro_f1_at_0_5"
            ],
            "by_method": metrics,
            "ece_definition": "Weighted absolute gap between observed positive frequency and mean predicted probability in 10 equal-frequency bins.",
        },
        "paired_video_cluster_bootstrap": bootstrap,
        "fold_audit": fold_audit_rows,
        "historical_baseline_parity": {
            "performed": False,
            "reason": "This experiment evaluates audio-only calibration; the EXP-P2-01 late-fusion parity check is not applicable.",
        },
        "interpretation_caution": (
            "The calibration cohort is the 391-record complete-case subset. "
            "Results do not independently establish calibration quality for the separate "
            "audio-only fallback population across the full 7,289-record corpus."
        ),
    }
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\n--- EXP-P2-02 results ---")
    for method, method_metrics in metrics.items():
        print(
            f"{method:>8}: "
            f"Brier={method_metrics['brier_score']:.5f}, "
            f"LogLoss={method_metrics['log_loss']:.5f}, "
            f"ECE={method_metrics['ece_equal_frequency_10_bins']:.5f}"
        )
    print("\nArtifacts written:")
    for filename in (
        "oof_predictions.csv",
        "calibration_fit_predictions.csv",
        "fold_audit.csv",
        "reliability_diagram.png",
        "metrics.json",
    ):
        print(f"  {OUTPUT_DIR / filename}")


if __name__ == "__main__":
    main()
