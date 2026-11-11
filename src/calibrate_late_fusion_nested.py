"""Nested, source-video-grouped calibration experiment for MMHD late fusion.

This script reuses the Phase-I cohort loader and model builders from
compare_multimodal_540.py. It does not modify or overwrite Phase-I artifacts.

Run from the repository root:
    python src/calibrate_late_fusion_nested.py
"""

from __future__ import annotations

import csv
import json
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import compare_multimodal_540 as baseline  # noqa: E402


EXPERIMENT_ID = "EXP-P2-01"
OUTPUT_DIR = ROOT / "results" / "phase2_v09" / "exp_p2_01_nested_calibration"
BASELINE_OOF_FILE = (
    ROOT / "results" / "expanded_540" / "late_fusion" / "oof_predictions.csv"
)

OUTER_SPLITS = 5
INNER_SPLITS = 5
EXPECTED_SAMPLES = 391
EXPECTED_VIDEO_GROUPS = 24
EXPECTED_LABEL_COUNTS = {"non_humorous": 212, "humorous": 179}
N_CALIBRATION_BINS = 10
BOOTSTRAP_REPLICATES = 2000
RANDOM_STATE = 42
PROBABILITY_EPSILON = 1e-6
BASELINE_PARITY_TOLERANCE = 2e-6

LABEL_TO_INT = {"non_humorous": 0, "humorous": 1}
INT_TO_LABEL = {value: key for key, value in LABEL_TO_INT.items()}


def positive_probability(model: Any, features: np.ndarray) -> np.ndarray:
    """Extract P(humorous) from the integer-encoded target class (1)."""
    probabilities = model.predict_proba(features)
    classifier = model.named_steps.get("classifier")
    if classifier is None or not hasattr(classifier, "classes_"):
        raise RuntimeError("Fitted base pipeline does not expose classifier classes.")

    # load_and_validate_cohort() maps non_humorous -> 0 and humorous -> 1.
    positive_label = LABEL_TO_INT["humorous"]
    classes = list(classifier.classes_)
    if positive_label not in classes:
        raise RuntimeError(
            f"Fitted base model does not expose the humorous class ({positive_label})."
        )
    return np.asarray(probabilities[:, classes.index(positive_label)], dtype=float)


def clipped_logit(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.clip(
        np.asarray(probabilities, dtype=float),
        PROBABILITY_EPSILON,
        1.0 - PROBABILITY_EPSILON,
    )
    return np.log(probabilities / (1.0 - probabilities)).reshape(-1, 1)


def fit_platt_calibrator(
    probabilities: np.ndarray, labels: np.ndarray
) -> LogisticRegression:
    """Fit logistic recalibration on inner-OOF probabilities only."""
    calibrator = LogisticRegression(
        C=1e6,
        solver="lbfgs",
        max_iter=2000,
        random_state=RANDOM_STATE,
    )
    calibrator.fit(clipped_logit(probabilities), labels)
    return calibrator


def apply_platt_calibrator(
    calibrator: LogisticRegression, probabilities: np.ndarray
) -> np.ndarray:
    return calibrator.predict_proba(clipped_logit(probabilities))[:, 1]


def expected_calibration_error(
    labels: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = N_CALIBRATION_BINS,
) -> tuple[float, list[dict[str, float | int]]]:
    """Equal-frequency ECE, with bins formed by sorting predicted probabilities."""
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if len(labels) != len(probabilities) or len(labels) == 0:
        raise ValueError("ECE requires non-empty, equally sized arrays.")

    order = np.argsort(probabilities, kind="mergesort")
    bins = np.array_split(order, min(n_bins, len(order)))
    ece = 0.0
    details: list[dict[str, float | int]] = []

    for bin_indices in bins:
        mean_confidence = float(np.mean(probabilities[bin_indices]))
        observed_frequency = float(np.mean(labels[bin_indices]))
        count = int(len(bin_indices))
        ece += (count / len(labels)) * abs(
            observed_frequency - mean_confidence
        )
        details.append(
            {
                "count": count,
                "mean_predicted_probability": mean_confidence,
                "observed_humorous_frequency": observed_frequency,
            }
        )

    return float(ece), details


def calculate_metrics(
    labels: np.ndarray, probabilities: np.ndarray
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
    predictions = (probabilities >= 0.5).astype(int)
    ece, reliability_bins = expected_calibration_error(labels, probabilities)

    return {
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "ece_equal_frequency_10_bins": ece,
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "accuracy_at_0_5": float(accuracy_score(labels, predictions)),
        "balanced_accuracy_at_0_5": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "macro_f1_at_0_5": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "reliability_bins": reliability_bins,
    }


def load_and_validate_cohort() -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    records, summary = baseline.load_records()
    if len(records) != EXPECTED_SAMPLES:
        raise ValueError(
            f"Expected the Phase-I 391-sample complete-case cohort; "
            f"loader returned {len(records)} samples. No experiment was run."
        )

    labels_text = np.asarray([record["label"] for record in records], dtype=object)
    unknown_labels = sorted(set(labels_text) - set(LABEL_TO_INT))
    if unknown_labels:
        raise ValueError(f"Unexpected labels in cohort: {unknown_labels}")

    counts = dict(Counter(labels_text.tolist()))
    if counts != EXPECTED_LABEL_COUNTS:
        raise ValueError(
            f"Cohort label counts changed: expected {EXPECTED_LABEL_COUNTS}, "
            f"received {counts}. No experiment was run."
        )

    groups = np.asarray([record["video_id"] for record in records], dtype=object)
    group_count = len(set(groups.tolist()))
    if group_count != EXPECTED_VIDEO_GROUPS:
        raise ValueError(
            f"Expected {EXPECTED_VIDEO_GROUPS} source-video groups, "
            f"received {group_count}. No experiment was run."
        )

    labels = np.asarray([LABEL_TO_INT[label] for label in labels_text], dtype=int)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Both humorous and non_humorous labels are required.")

    print("Cohort verified:")
    print(f"  Samples: {len(records)}")
    print(f"  Source videos: {group_count}")
    print(f"  Labels: {counts}")
    print(f"  Loader summary: {summary}")
    return records, labels, groups


def validate_historical_baseline(
    records: list[dict[str, Any]], raw_probabilities: np.ndarray
) -> dict[str, Any]:
    """Verify this run reproduces historical raw 50:50 OOF probabilities."""
    if not BASELINE_OOF_FILE.is_file():
        raise FileNotFoundError(
            f"Historical baseline OOF file not found: {BASELINE_OOF_FILE}"
        )

    with BASELINE_OOF_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    baseline_by_id: dict[str, dict[str, str]] = {}
    for row in rows:
        sample_id = row["sample_id"]
        if sample_id in baseline_by_id:
            raise ValueError(f"Duplicate sample in historical OOF file: {sample_id}")
        baseline_by_id[sample_id] = row

    current_ids = [record["sample_id"] for record in records]
    if set(current_ids) != set(baseline_by_id):
        missing = sorted(set(current_ids) - set(baseline_by_id))[:5]
        extra = sorted(set(baseline_by_id) - set(current_ids))[:5]
        raise ValueError(
            "Current cohort does not match historical OOF sample IDs. "
            f"Missing from baseline (first 5): {missing}; "
            f"extra in baseline (first 5): {extra}."
        )

    historical = np.empty(len(records), dtype=float)
    for index, record in enumerate(records):
        row = baseline_by_id[record["sample_id"]]
        if row["video_id"] != record["video_id"]:
            raise ValueError(
                f"Historical video_id mismatch for {record['sample_id']}."
            )
        if row["true_label"] != record["label"]:
            raise ValueError(
                f"Historical label mismatch for {record['sample_id']}."
            )
        historical[index] = float(row["late_fusion_humorous_probability"])

    maximum_absolute_difference = float(
        np.max(np.abs(raw_probabilities - historical))
    )
    parity = {
        "historical_file": str(BASELINE_OOF_FILE.relative_to(ROOT)),
        "sample_ids_match": True,
        "labels_and_video_ids_match": True,
        "max_absolute_probability_difference": maximum_absolute_difference,
        "tolerance": BASELINE_PARITY_TOLERANCE,
        "passed": maximum_absolute_difference <= BASELINE_PARITY_TOLERANCE,
    }
    if not parity["passed"]:
        raise RuntimeError(
            "New raw OOF probabilities do not reproduce the historical "
            "50:50 late-fusion baseline within tolerance. Calibration outputs "
            "were not written. Difference: "
            f"{maximum_absolute_difference:.10g}; "
            f"tolerance: {BASELINE_PARITY_TOLERANCE:.10g}."
        )
    return parity


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def cluster_bootstrap_comparisons(
    labels: np.ndarray,
    groups: np.ndarray,
    probability_sets: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Paired source-video cluster bootstrap; positive delta means improvement."""
    rng = np.random.default_rng(RANDOM_STATE)
    unique_groups = np.asarray(sorted(set(groups.tolist())), dtype=object)
    indices_by_group = {
        group: np.flatnonzero(groups == group) for group in unique_groups
    }
    method_names = [name for name in probability_sets if name != "raw"]
    deltas: dict[str, dict[str, list[float]]] = {
        method: {"brier_score": [], "log_loss": [], "ece": []}
        for method in method_names
    }

    for _ in range(BOOTSTRAP_REPLICATES):
        sampled_groups = rng.choice(
            unique_groups, size=len(unique_groups), replace=True
        )
        sampled_indices = np.concatenate(
            [indices_by_group[group] for group in sampled_groups]
        )
        y_boot = labels[sampled_indices]
        raw_boot = probability_sets["raw"][sampled_indices]
        raw_ece, _ = expected_calibration_error(y_boot, raw_boot)
        raw_brier = float(brier_score_loss(y_boot, raw_boot))
        raw_log_loss = float(log_loss(y_boot, raw_boot, labels=[0, 1]))

        for method in method_names:
            calibrated_boot = probability_sets[method][sampled_indices]
            calibrated_ece, _ = expected_calibration_error(
                y_boot, calibrated_boot
            )
            deltas[method]["brier_score"].append(
                raw_brier - float(brier_score_loss(y_boot, calibrated_boot))
            )
            deltas[method]["log_loss"].append(
                raw_log_loss - float(log_loss(y_boot, calibrated_boot, labels=[0, 1]))
            )
            deltas[method]["ece"].append(raw_ece - calibrated_ece)

    summary: dict[str, Any] = {
        "method": "paired source-video cluster bootstrap",
        "independent_clusters": int(len(unique_groups)),
        "replicates": BOOTSTRAP_REPLICATES,
        "random_state": RANDOM_STATE,
        "delta_definition": "raw metric minus calibrated metric; positive favors calibration",
        "comparisons": {},
        "caution": (
            "Only 24 independent source videos are available; percentile "
            "intervals may be unstable and should be interpreted cautiously."
        ),
    }

    for method, metric_values in deltas.items():
        summary["comparisons"][method] = {}
        for metric, values in metric_values.items():
            array = np.asarray(values, dtype=float)
            lower, upper = np.percentile(array, [2.5, 97.5])
            summary["comparisons"][method][metric] = {
                "mean_delta": float(np.mean(array)),
                "ci_95_percentile": [float(lower), float(upper)],
                "proportion_replicates_delta_gt_zero": float(np.mean(array > 0)),
            }

    return summary


def create_reliability_diagram(
    labels: np.ndarray, probability_sets: dict[str, np.ndarray], output_path: Path
) -> None:
    figure, axis = plt.subplots(figsize=(7.5, 7.0))
    axis.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")

    display_names = {
        "raw": "Raw 50:50 late fusion",
        "platt": "Platt scaling",
        "isotonic": "Isotonic regression",
    }
    for method, probabilities in probability_sets.items():
        _, bins = expected_calibration_error(labels, probabilities)
        mean_predicted = [item["mean_predicted_probability"] for item in bins]
        observed = [item["observed_humorous_frequency"] for item in bins]
        axis.plot(
            mean_predicted,
            observed,
            marker="o",
            linewidth=1.8,
            label=display_names[method],
        )

    axis.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Mean predicted probability",
        ylabel="Observed humorous frequency",
        title="MMHD nested out-of-fold reliability diagram",
    )
    axis.grid(alpha=0.25)
    axis.legend(loc="best")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    records, labels, groups = load_and_validate_cohort()
    text_features = baseline.build_input(records, ["text"])
    audio_features = baseline.build_input(records, ["audio"])
    audio_numeric_count = int(audio_features.shape[1])

    sample_count = len(records)
    raw_oof = np.full(sample_count, np.nan, dtype=float)
    platt_oof = np.full(sample_count, np.nan, dtype=float)
    isotonic_oof = np.full(sample_count, np.nan, dtype=float)
    outer_fold_assignment = np.full(sample_count, -1, dtype=int)

    inner_audit_rows: list[dict[str, Any]] = []
    outer_fold_metadata: list[dict[str, Any]] = []

    outer_splitter = GroupKFold(n_splits=OUTER_SPLITS)
    outer_splits = list(
        outer_splitter.split(np.zeros(sample_count), labels, groups)
    )

    print("\nStarting nested source-video calibration...")
    print(f"Outer folds: {OUTER_SPLITS}; inner folds: {INNER_SPLITS}")

    for outer_fold, (outer_train_idx, outer_test_idx) in enumerate(
        outer_splits, start=1
    ):
        outer_train_groups = groups[outer_train_idx]
        outer_test_groups = groups[outer_test_idx]
        overlap = set(outer_train_groups) & set(outer_test_groups)
        if overlap:
            raise RuntimeError(
                f"Outer fold {outer_fold} has source-video leakage: {sorted(overlap)}"
            )

        y_outer_train = labels[outer_train_idx]
        if set(np.unique(y_outer_train)) != {0, 1}:
            raise ValueError(
                f"Outer fold {outer_fold} training data lacks one class."
            )

        # Inner grouped OOF probabilities train the calibrators without using
        # the outer test videos or their labels.
        inner_text_oof = np.full(len(outer_train_idx), np.nan, dtype=float)
        inner_audio_oof = np.full(len(outer_train_idx), np.nan, dtype=float)
        inner_fold_assignment = np.full(len(outer_train_idx), -1, dtype=int)
        inner_splitter = GroupKFold(n_splits=INNER_SPLITS)
        inner_splits = list(
            inner_splitter.split(
                np.zeros(len(outer_train_idx)),
                y_outer_train,
                outer_train_groups,
            )
        )

        for inner_fold, (inner_train_local, inner_valid_local) in enumerate(
            inner_splits, start=1
        ):
            inner_train_global = outer_train_idx[inner_train_local]
            inner_valid_global = outer_train_idx[inner_valid_local]
            inner_train_groups = groups[inner_train_global]
            inner_valid_groups = groups[inner_valid_global]
            inner_overlap = set(inner_train_groups) & set(inner_valid_groups)
            if inner_overlap:
                raise RuntimeError(
                    f"Outer {outer_fold}, inner {inner_fold} has source-video leakage."
                )

            y_inner_train = labels[inner_train_global]
            if set(np.unique(y_inner_train)) != {0, 1}:
                raise ValueError(
                    f"Outer {outer_fold}, inner {inner_fold} training data "
                    "lacks one class."
                )

            text_model = baseline.build_model(["text"], 0)
            audio_model = baseline.build_model(["audio"], audio_numeric_count)
            text_model.fit(text_features[inner_train_global], y_inner_train)
            audio_model.fit(audio_features[inner_train_global], y_inner_train)

            inner_text_oof[inner_valid_local] = positive_probability(
                text_model, text_features[inner_valid_global]
            )
            inner_audio_oof[inner_valid_local] = positive_probability(
                audio_model, audio_features[inner_valid_global]
            )
            inner_fold_assignment[inner_valid_local] = inner_fold

        if (
            not np.all(np.isfinite(inner_text_oof))
            or not np.all(np.isfinite(inner_audio_oof))
            or np.any(inner_fold_assignment < 1)
        ):
            raise RuntimeError(
                f"Outer fold {outer_fold} has incomplete inner OOF predictions."
            )

        inner_late_fusion = (inner_text_oof + inner_audio_oof) / 2.0
        platt_calibrator = fit_platt_calibrator(inner_late_fusion, y_outer_train)
        isotonic_calibrator = IsotonicRegression(
            y_min=0.0, y_max=1.0, out_of_bounds="clip"
        )
        isotonic_calibrator.fit(inner_late_fusion, y_outer_train)

        for local_index, global_index in enumerate(outer_train_idx):
            inner_audit_rows.append(
                {
                    "outer_fold": outer_fold,
                    "inner_fold": int(inner_fold_assignment[local_index]),
                    "sample_id": records[global_index]["sample_id"],
                    "video_id": records[global_index]["video_id"],
                    "true_label": INT_TO_LABEL[int(labels[global_index])],
                    "text_humorous_probability": f"{inner_text_oof[local_index]:.10f}",
                    "audio_humorous_probability": f"{inner_audio_oof[local_index]:.10f}",
                    "late_fusion_humorous_probability": f"{inner_late_fusion[local_index]:.10f}",
                }
            )

        # Refit base predictors on all outer-training videos, then evaluate on
        # the untouched outer test videos.
        outer_text_model = baseline.build_model(["text"], 0)
        outer_audio_model = baseline.build_model(["audio"], audio_numeric_count)
        outer_text_model.fit(text_features[outer_train_idx], y_outer_train)
        outer_audio_model.fit(audio_features[outer_train_idx], y_outer_train)

        test_text = positive_probability(
            outer_text_model, text_features[outer_test_idx]
        )
        test_audio = positive_probability(
            outer_audio_model, audio_features[outer_test_idx]
        )
        test_raw = (test_text + test_audio) / 2.0
        test_platt = apply_platt_calibrator(platt_calibrator, test_raw)
        test_isotonic = np.asarray(
            isotonic_calibrator.predict(test_raw), dtype=float
        )

        raw_oof[outer_test_idx] = test_raw
        platt_oof[outer_test_idx] = test_platt
        isotonic_oof[outer_test_idx] = test_isotonic
        outer_fold_assignment[outer_test_idx] = outer_fold

        outer_fold_metadata.append(
            {
                "outer_fold": outer_fold,
                "training_samples": int(len(outer_train_idx)),
                "validation_samples": int(len(outer_test_idx)),
                "training_video_groups": sorted(set(outer_train_groups.tolist())),
                "validation_video_groups": sorted(set(outer_test_groups.tolist())),
                "platt_scaling": {
                    "coefficient_on_logit_raw_probability": float(
                        platt_calibrator.coef_[0, 0]
                    ),
                    "intercept": float(platt_calibrator.intercept_[0]),
                    "C": 1e6,
                    "solver": "lbfgs",
                },
                "isotonic_regression": {
                    "threshold_count": int(len(isotonic_calibrator.X_thresholds_)),
                    "x_thresholds": isotonic_calibrator.X_thresholds_.astype(float).tolist(),
                    "y_thresholds": isotonic_calibrator.y_thresholds_.astype(float).tolist(),
                    "out_of_bounds": "clip",
                },
            }
        )

        print(
            f"  Outer fold {outer_fold}/{OUTER_SPLITS}: "
            f"train={len(outer_train_idx)}, test={len(outer_test_idx)}, "
            f"train videos={len(set(outer_train_groups))}, "
            f"test videos={len(set(outer_test_groups))}"
        )

    for name, values in {
        "raw": raw_oof,
        "platt": platt_oof,
        "isotonic": isotonic_oof,
    }.items():
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"Incomplete outer OOF predictions for {name}.")

    baseline_parity = validate_historical_baseline(records, raw_oof)
    print(
        "Historical raw baseline parity passed; maximum absolute difference: "
        f"{baseline_parity['max_absolute_probability_difference']:.10g}"
    )

    probability_sets = {
        "raw": raw_oof,
        "platt": platt_oof,
        "isotonic": isotonic_oof,
    }
    all_metrics = {
        method: calculate_metrics(labels, probabilities)
        for method, probabilities in probability_sets.items()
    }
    bootstrap = cluster_bootstrap_comparisons(labels, groups, probability_sets)

    prediction_rows: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        prediction_rows.append(
            {
                "sample_id": record["sample_id"],
                "video_id": record["video_id"],
                "outer_fold": int(outer_fold_assignment[index]),
                "true_label": INT_TO_LABEL[int(labels[index])],
                "raw_late_fusion_probability": f"{raw_oof[index]:.10f}",
                "platt_calibrated_probability": f"{platt_oof[index]:.10f}",
                "isotonic_calibrated_probability": f"{isotonic_oof[index]:.10f}",
            }
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(
        OUTPUT_DIR / "oof_predictions.csv",
        [
            "sample_id",
            "video_id",
            "outer_fold",
            "true_label",
            "raw_late_fusion_probability",
            "platt_calibrated_probability",
            "isotonic_calibrated_probability",
        ],
        prediction_rows,
    )
    write_csv(
        OUTPUT_DIR / "calibration_fit_predictions.csv",
        [
            "outer_fold",
            "inner_fold",
            "sample_id",
            "video_id",
            "true_label",
            "text_humorous_probability",
            "audio_humorous_probability",
            "late_fusion_humorous_probability",
        ],
        inner_audit_rows,
    )
    create_reliability_diagram(
        labels,
        probability_sets,
        OUTPUT_DIR / "reliability_diagram.png",
    )

    metrics_payload = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": "Nested source-video-grouped calibration of fixed text-audio late fusion",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "dataset": {
            "cohort": "Phase-I expanded_540 complete-case text+audio+visual cohort",
            "sample_count": int(sample_count),
            "source_video_group_count": int(len(set(groups.tolist()))),
            "label_counts": dict(Counter(
                INT_TO_LABEL[int(value)] for value in labels
            )),
            "positive_class": "humorous",
            "cohort_loader": "compare_multimodal_540.load_records",
        },
        "base_predictor": {
            "text_model": "existing TF-IDF (unigrams+bigrams) + class-weighted LogisticRegression",
            "audio_model": "existing StandardScaler + class-weighted LogisticRegression",
            "late_fusion": "fixed arithmetic mean: 0.5 * text_probability + 0.5 * audio_probability",
            "fusion_weights_tuned": False,
            "training_code_reused_from": "src/compare_multimodal_540.py",
        },
        "evaluation_protocol": {
            "outer_splitter": "GroupKFold",
            "outer_splits": OUTER_SPLITS,
            "inner_splitter": "GroupKFold",
            "inner_splits": INNER_SPLITS,
            "grouping_variable": "video_id",
            "random_state_for_base_models": RANDOM_STATE,
            "outer_fold_assignments_saved": True,
            "inner_calibration_fit_predictions_saved": True,
            "calibration_fit_uses_only_inner_oof_predictions": True,
            "outer_test_labels_used_for_calibration": False,
        },
        "calibration_methods": {
            "platt": {
                "role": "primary",
                "method": "LogisticRegression on logit-transformed inner OOF late-fusion probabilities",
                "C": 1e6,
                "solver": "lbfgs",
                "max_iter": 2000,
            },
            "isotonic": {
                "role": "exploratory",
                "method": "IsotonicRegression",
                "out_of_bounds": "clip",
                "caution": "Potential overfitting with the available calibration sample size.",
            },
        },
        "metrics": {
            "primary": ["brier_score", "log_loss", "ece_equal_frequency_10_bins"],
            "supplementary": [
                "roc_auc",
                "accuracy_at_0_5",
                "balanced_accuracy_at_0_5",
                "macro_f1_at_0_5",
            ],
            "by_method": all_metrics,
            "ece_definition": "Weighted absolute gap between observed positive frequency and mean predicted probability in 10 equal-frequency bins.",
        },
        "paired_video_cluster_bootstrap": bootstrap,
        "historical_baseline_parity": baseline_parity,
        "outer_fold_calibration_parameters": outer_fold_metadata,
        "reproducibility": {
            "random_state": RANDOM_STATE,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "calibration_bins": N_CALIBRATION_BINS,
            "probability_clipping_epsilon": PROBABILITY_EPSILON,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "scikit_learn_version": sklearn.__version__,
            "matplotlib_version": matplotlib.__version__,
        },
        "artifacts": {
            "oof_predictions": "oof_predictions.csv",
            "calibration_fit_predictions": "calibration_fit_predictions.csv",
            "reliability_diagram": "reliability_diagram.png",
            "metrics": "metrics.json",
        },
        "interpretation_cautions": [
            "Only 24 independent source-video groups are available; confidence intervals may be unstable.",
            "Platt scaling is the prespecified primary calibrator; isotonic regression is exploratory.",
            "A calibration improvement does not by itself demonstrate improved humor classification performance.",
            "The current evaluation is an internal grouped cross-validation experiment, not external validation.",
        ],
    }

    metrics_path = OUTPUT_DIR / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics_payload, file, indent=2, ensure_ascii=False)

    print("\n--- EXP-P2-01 results ---")
    for method, method_metrics in all_metrics.items():
        print(
            f"{method:>9}: "
            f"Brier={method_metrics['brier_score']:.5f}, "
            f"LogLoss={method_metrics['log_loss']:.5f}, "
            f"ECE={method_metrics['ece_equal_frequency_10_bins']:.5f}"
        )

    print("\nArtifacts written:")
    print(f"  {OUTPUT_DIR / 'oof_predictions.csv'}")
    print(f"  {OUTPUT_DIR / 'calibration_fit_predictions.csv'}")
    print(f"  {OUTPUT_DIR / 'reliability_diagram.png'}")
    print(f"  {metrics_path}")


if __name__ == "__main__":
    main()
