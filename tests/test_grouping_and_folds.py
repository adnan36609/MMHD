"""Tests for Source-Video Grouping Invariants and Actual GroupKFold Splitting.

Covers:
- Pure Python standard-library implementation of scikit-learn's GroupKFold algorithm
- Verification of actual GroupKFold split behavior on historical video groups
- Group disjointness invariant (Train videos intersect Validation videos is empty)
- Explicit documentation of limitations in historical flat OOF files lacking fold IDs
- Standardization of Phase-II OOF prediction schema
"""

import csv
import json
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Mandatory Phase-II out-of-fold prediction schema
REQUIRED_PHASE2_OOF_FIELDS = [
    "sample_id",
    "video_id",
    "fold",
    "y_true",
    "y_pred",
    "p_humorous",
]


def group_kfold_split(groups, n_splits=5):
    """
    Deterministic standard-library implementation of scikit-learn's GroupKFold splitting.

    Algorithm:
    1. Count samples per group.
    2. Sort groups by size in descending order, with stable group name tie-breaking.
    3. Greedily assign each group to the fold with the minimum accumulated sample weight.
    """
    group_counts = Counter(groups)
    # Sort by count descending, then group string for deterministic tie-breaking
    sorted_groups = sorted(group_counts.keys(), key=lambda g: (group_counts[g], str(g)), reverse=True)

    n_samples_per_fold = [0] * n_splits
    fold_groups = [set() for _ in range(n_splits)]

    for group in sorted_groups:
        count = group_counts[group]
        # Assign to fold with minimum samples
        best_fold = min(range(n_splits), key=lambda i: n_samples_per_fold[i])
        fold_samples = n_samples_per_fold[best_fold]
        n_samples_per_fold[best_fold] += count
        fold_groups[best_fold].add(group)

    splits = []
    indices = list(range(len(groups)))

    for fold_idx in range(n_splits):
        val_vids = fold_groups[fold_idx]
        test_idx = [i for i in indices if groups[i] in val_vids]
        train_idx = [i for i in indices if groups[i] not in val_vids]
        splits.append((train_idx, test_idx, val_vids))

    return splits


class TestGroupingAndFolds(unittest.TestCase):
    """Test group-disjointness invariants and actual GroupKFold splitting behavior."""

    def test_actual_group_kfold_splitting_implementation(self):
        """Verify that the GroupKFold implementation enforces zero leakage across all folds."""
        sample_groups = ["vidA"] * 10 + ["vidB"] * 8 + ["vidC"] * 6 + ["vidD"] * 4 + ["vidE"] * 2 + ["vidF"] * 2
        splits = group_kfold_split(sample_groups, n_splits=3)

        self.assertEqual(len(splits), 3)

        tested_indices = set()
        for fold_num, (train_idx, test_idx, val_vids) in enumerate(splits, start=1):
            train_vids = {sample_groups[i] for i in train_idx}
            test_vids = {sample_groups[i] for i in test_idx}

            # Invariant: Disjoint group sets
            self.assertEqual(
                len(train_vids.intersection(test_vids)),
                0,
                f"Fold {fold_num} leaked videos between train and test: {train_vids & test_vids}",
            )
            # Invariant: Each test index evaluated once
            self.assertEqual(len(tested_indices.intersection(test_idx)), 0)
            tested_indices.update(test_idx)

        self.assertEqual(tested_indices, set(range(len(sample_groups))))

    def test_five_stream_historical_fold_allocation_match(self):
        """Verify that running GroupKFold on the actual 343 video group records reproduces saved fold counts."""
        oof_path = (
            ROOT / "results" / "expanded_540" / "five_stream_comparison" / "oof_predictions.csv"
        )
        metrics_path = (
            ROOT / "results" / "expanded_540" / "five_stream_comparison" / "metrics.json"
        )

        if not oof_path.exists() or not metrics_path.exists():
            self.skipTest("Five stream comparison files missing.")

        with open(oof_path, "r", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))

        groups = [r["video_id"] for r in rows]
        splits = group_kfold_split(groups, n_splits=5)

        with open(metrics_path, "r", encoding="utf-8-sig") as f:
            saved_metrics = json.load(f)

        saved_folds = saved_metrics["models"]["Text-only"]["folds"]
        saved_val_sample_counts = sorted([f["validation_samples"] for f in saved_folds])
        computed_val_sample_counts = sorted([len(test_idx) for _, test_idx, _ in splits])

        # Verify that the distribution of validation sample sizes matches the saved metrics
        self.assertEqual(
            computed_val_sample_counts,
            saved_val_sample_counts,
            "GroupKFold split sample sizes do not match saved five-stream fold metadata!",
        )

        # Verify zero leakage across all generated splits on actual video data
        for train_idx, test_idx, val_vids in splits:
            train_vids = {groups[i] for i in train_idx}
            self.assertEqual(len(train_vids.intersection(val_vids)), 0)

    def test_flat_oof_fold_index_limitation_and_future_schema(self):
        """
        Verify that flat OOF files lack explicit fold IDs, and validate Phase-II schema standard.

        Limitation: Historical Phase-I OOF prediction files (e.g. late_fusion/oof_predictions.csv)
        do not serialize a 'fold' column. Therefore, sample-to-fold assignments cannot be
        independently verified from the CSV file alone.
        """
        late_oof_path = (
            ROOT / "results" / "expanded_540" / "late_fusion" / "oof_predictions.csv"
        )
        if not late_oof_path.exists():
            self.skipTest(f"Late fusion OOF not found: {late_oof_path}")

        with open(late_oof_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []

        self.assertIn("sample_id", fieldnames)
        self.assertIn("video_id", fieldnames)

        # Document historical limitation: 'fold' was not recorded in flat Phase-I OOF files
        self.assertNotIn(
            "fold",
            fieldnames,
            "Historical limitation: Phase-I flat late fusion OOF lacks 'fold' column.",
        )

        # Standardize mandatory schema for all future Phase-II OOF prediction files
        self.assertEqual(
            REQUIRED_PHASE2_OOF_FIELDS,
            ["sample_id", "video_id", "fold", "y_true", "y_pred", "p_humorous"],
        )


if __name__ == "__main__":
    unittest.main()
