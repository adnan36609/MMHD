"""Tests for Independent Verification of Phase-I Evaluation Metrics.

Independently recalculates classification metrics directly from out-of-fold
prediction CSVs and verifies them against saved metrics.json artifacts:
- Primary Late Fusion metrics (391 samples)
- Five-Stream Ablation metrics (343 samples)
"""

import csv
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def compute_binary_metrics(y_true, y_pred, positive_label="humorous", negative_label="non_humorous"):
    """Pure Python calculation of binary classification metrics."""
    assert len(y_true) == len(y_pred)
    n = len(y_true)

    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == positive_label and yp == positive_label)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == negative_label and yp == negative_label)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == negative_label and yp == positive_label)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == positive_label and yp == negative_label)

    accuracy = (tp + tn) / n if n > 0 else 0.0

    rec_pos = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    rec_neg = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    balanced_accuracy = (rec_pos + rec_neg) / 2.0

    prec_pos = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1_pos = 2 * prec_pos * rec_pos / (prec_pos + rec_pos) if (prec_pos + rec_pos) > 0 else 0.0

    prec_neg = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1_neg = 2 * prec_neg * rec_neg / (prec_neg + rec_neg) if (prec_neg + rec_neg) > 0 else 0.0

    macro_f1 = (f1_pos + f1_neg) / 2.0

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision_humorous": prec_pos,
        "recall_humorous": rec_pos,
        "f1_humorous": f1_pos,
        "macro_f1": macro_f1,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "counts": {"total": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


class TestMetricReproducibility(unittest.TestCase):
    """Verify independent metric recalculation from saved OOF predictions."""

    def test_reproduce_primary_late_fusion_metrics(self):
        """Independently reproduce documented primary late-fusion metrics on 391 samples."""
        oof_path = (
            ROOT / "results" / "expanded_540" / "late_fusion" / "oof_predictions.csv"
        )
        metrics_path = (
            ROOT / "results" / "expanded_540" / "late_fusion" / "metrics.json"
        )

        if not oof_path.exists() or not metrics_path.exists():
            self.skipTest("Late fusion prediction or metric file missing.")

        with open(metrics_path, "r", encoding="utf-8-sig") as f:
            saved_metrics = json.load(f)

        with open(oof_path, "r", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))

        self.assertEqual(len(rows), 391)

        y_true = [r["true_label"] for r in rows]

        # 1. Text-only
        y_pred_text = [
            "humorous" if float(r["text_humorous_probability"]) >= 0.5 else "non_humorous"
            for r in rows
        ]
        text_recalc = compute_binary_metrics(y_true, y_pred_text)
        saved_text = saved_metrics["models"]["Text-only"]

        self.assertAlmostEqual(text_recalc["accuracy"], saved_text["accuracy"], places=5)
        self.assertAlmostEqual(text_recalc["macro_f1"], saved_text["macro_f1"], places=5)
        self.assertAlmostEqual(text_recalc["balanced_accuracy"], saved_text["balanced_accuracy"], places=5)

        # 2. Audio-only
        y_pred_audio = [
            "humorous" if float(r["audio_humorous_probability"]) >= 0.5 else "non_humorous"
            for r in rows
        ]
        audio_recalc = compute_binary_metrics(y_true, y_pred_audio)
        saved_audio = saved_metrics["models"]["Audio-only"]

        self.assertAlmostEqual(audio_recalc["accuracy"], saved_audio["accuracy"], places=5)
        self.assertAlmostEqual(audio_recalc["macro_f1"], saved_audio["macro_f1"], places=5)
        self.assertAlmostEqual(audio_recalc["balanced_accuracy"], saved_audio["balanced_accuracy"], places=5)

        # 3. Late Fusion (Equal-weight)
        y_pred_late = [r["late_fusion_prediction"] for r in rows]
        late_recalc = compute_binary_metrics(y_true, y_pred_late)
        saved_late = saved_metrics["models"]["Equal-weight Late Fusion (Text + Audio)"]

        self.assertAlmostEqual(late_recalc["accuracy"], saved_late["accuracy"], places=5)
        self.assertAlmostEqual(late_recalc["macro_f1"], saved_late["macro_f1"], places=5)
        self.assertAlmostEqual(late_recalc["balanced_accuracy"], saved_late["balanced_accuracy"], places=5)

        # Verify documented figures: Macro F1 0.630648 vs Audio 0.624809 -> Delta +0.005839
        delta_recalc = late_recalc["macro_f1"] - audio_recalc["macro_f1"]
        self.assertAlmostEqual(delta_recalc, 0.0058387, places=5)

    def test_reproduce_five_stream_metrics(self):
        """Independently reproduce documented 5-stream ablation metrics on 343 samples."""
        oof_path = (
            ROOT / "results" / "expanded_540" / "five_stream_comparison" / "oof_predictions.csv"
        )
        metrics_path = (
            ROOT / "results" / "expanded_540" / "five_stream_comparison" / "metrics.json"
        )

        if not oof_path.exists() or not metrics_path.exists():
            self.skipTest("Five stream prediction or metric file missing.")

        with open(metrics_path, "r", encoding="utf-8-sig") as f:
            saved_metrics = json.load(f)

        with open(oof_path, "r", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))

        self.assertEqual(len(rows), 343)
        y_true = [r["true_label"] for r in rows]

        # Verify Audio-only (best performer in 5-stream set)
        y_pred_audio = [
            "humorous" if float(r["audio_only_humorous_probability"]) >= 0.5 else "non_humorous"
            for r in rows
        ]
        audio_recalc = compute_binary_metrics(y_true, y_pred_audio)
        saved_audio = saved_metrics["models"]["Audio-only"]["out_of_fold_metrics"]
        self.assertAlmostEqual(audio_recalc["macro_f1"], saved_audio["macro_f1"], places=5)
        self.assertAlmostEqual(audio_recalc["accuracy"], saved_audio["accuracy"], places=5)

        # Verify All Five Streams
        y_pred_all = [
            "humorous" if float(r["all_five_streams_humorous_probability"]) >= 0.5 else "non_humorous"
            for r in rows
        ]
        all_recalc = compute_binary_metrics(y_true, y_pred_all)
        saved_all = saved_metrics["models"]["All five streams"]["out_of_fold_metrics"]
        self.assertAlmostEqual(all_recalc["macro_f1"], saved_all["macro_f1"], places=5)
        self.assertAlmostEqual(all_recalc["accuracy"], saved_all["accuracy"], places=5)

        # Confirm the degradation in 5-stream vs audio-only: 0.525314 vs 0.604730
        self.assertLess(all_recalc["macro_f1"], audio_recalc["macro_f1"])


if __name__ == "__main__":
    unittest.main()
