"""Tests for MMHD Prediction Invariants, Decision Thresholds, and Fusion Logic.

Covers:
- Probability score bounds in [0.0, 1.0]
- Decision threshold consistency at 0.5
- Explicit handling of missing modalities in fusion and fallback
- Verification against Phase-I full-corpus and OOF prediction files
"""

import csv
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def compute_prediction_and_method(text_prob, audio_prob):
    """Synthetic reference implementation of the Phase-I primary inference logic."""
    if text_prob is not None and audio_prob is not None:
        p = (text_prob + audio_prob) / 2.0
        method = "text_audio_late_fusion"
    elif text_prob is not None:
        p = text_prob
        method = "text_only_fallback"
    elif audio_prob is not None:
        p = audio_prob
        method = "audio_only_fallback"
    else:
        p = None
        method = "no_available_model"

    if p is None:
        label = "unavailable"
    else:
        label = "humorous" if p >= 0.5 else "non_humorous"

    return label, p, method


class TestPredictionInvariants(unittest.TestCase):
    """Test invariants for humor classification outputs and fusion rules."""

    def test_synthetic_fusion_rules(self):
        """Test deterministic fusion and fallback behavior on synthetic inputs."""
        # 1. Both available
        lbl, prob, mtd = compute_prediction_and_method(0.8, 0.4)
        self.assertEqual(mtd, "text_audio_late_fusion")
        self.assertAlmostEqual(prob, 0.6)
        self.assertEqual(lbl, "humorous")

        lbl, prob, mtd = compute_prediction_and_method(0.4, 0.4)
        self.assertEqual(mtd, "text_audio_late_fusion")
        self.assertAlmostEqual(prob, 0.4)
        self.assertEqual(lbl, "non_humorous")

        # Boundary condition at exact 0.5
        lbl, prob, mtd = compute_prediction_and_method(0.5, 0.5)
        self.assertAlmostEqual(prob, 0.5)
        self.assertEqual(lbl, "humorous")

        # 2. Audio fallback
        lbl, prob, mtd = compute_prediction_and_method(None, 0.72)
        self.assertEqual(mtd, "audio_only_fallback")
        self.assertAlmostEqual(prob, 0.72)
        self.assertEqual(lbl, "humorous")

        # 3. Text fallback
        lbl, prob, mtd = compute_prediction_and_method(0.25, None)
        self.assertEqual(mtd, "text_only_fallback")
        self.assertAlmostEqual(prob, 0.25)
        self.assertEqual(lbl, "non_humorous")

        # 4. Neither available
        lbl, prob, mtd = compute_prediction_and_method(None, None)
        self.assertEqual(mtd, "no_available_model")
        self.assertIsNone(prob)
        self.assertEqual(lbl, "unavailable")

    def test_late_fusion_oof_predictions_invariants(self):
        """Verify saved Phase-I late fusion out-of-fold predictions."""
        oof_path = ROOT / "results" / "expanded_540" / "late_fusion" / "oof_predictions.csv"
        if not oof_path.exists():
            self.skipTest(f"OOF predictions file not found: {oof_path}")

        with open(oof_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        self.assertEqual(len(rows), 391, "Expected exactly 391 primary evaluation cases")

        for r in rows:
            p_text = float(r["text_humorous_probability"])
            p_audio = float(r["audio_humorous_probability"])
            p_late = float(r["late_fusion_humorous_probability"])
            pred = r["late_fusion_prediction"]

            # Probability range invariant
            for p in [p_text, p_audio, p_late]:
                self.assertTrue(0.0 <= p <= 1.0, f"Probability out of range: {p}")
                self.assertFalse(math.isnan(p))

            # Deterministic 50:50 late fusion invariant (within serialized 5 decimal places)
            self.assertAlmostEqual(p_late, (p_text + p_audio) / 2.0, places=5)

            # Label threshold invariant
            expected_lbl = "humorous" if p_late >= 0.5 else "non_humorous"
            self.assertEqual(pred, expected_lbl)

    def test_full_corpus_predictions_invariants(self):
        """Verify saved full-corpus predictions file invariants if present locally."""
        pred_path = ROOT / "results" / "full_corpus" / "humor_predictions.csv"
        if not pred_path.exists():
            self.skipTest(f"Full-corpus predictions file not found: {pred_path}")

        with open(pred_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        self.assertEqual(len(rows), 7289, "Expected 7,289 records in full corpus predictions")

        sample_ids = set()
        for r in rows:
            sid = r["sample_id"]
            self.assertNotIn(sid, sample_ids, f"Duplicate sample_id in predictions: {sid}")
            sample_ids.add(sid)

            mtd = r["prediction_method"]
            raw_p = r.get("humor_probability", "")
            pred = r["humor_prediction"]

            if mtd == "no_available_model":
                self.assertEqual(pred, "unavailable")
                self.assertIn(raw_p, ["", "None", None])
            else:
                self.assertIn(mtd, ["text_audio_late_fusion", "audio_only_fallback", "text_only_fallback"])
                p = float(raw_p)
                self.assertTrue(0.0 <= p <= 1.0)
                expected_lbl = "humorous" if p >= 0.5 else "non_humorous"
                self.assertEqual(pred, expected_lbl)


if __name__ == "__main__":
    unittest.main()
