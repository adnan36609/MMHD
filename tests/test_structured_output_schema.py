"""Tests for MMHD Structured Output Schema Integrity and Epistemic Metadata.

Verifies:
- Required field presence in structured outputs
- Consistency between predictions, explanations, and target statuses
- Epistemic integrity flags (e.g. context_is_verified_dialogue == 'false')
"""

import csv
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_STRUCTURED_FIELDS = {
    "sample_id",
    "video_id",
    "source_scene",
    "prediction_method",
    "humor_prediction",
    "humor_probability",
    "target_status",
    "target_candidates",
    "target_of_humor",
}

EXPECTED_CONTEXT_FIELDS = {
    "sample_id",
    "video_id",
    "source_scene",
    "prediction_method",
    "humor_prediction",
    "humor_probability",
    "previous_scene_id",
    "previous_scene_text",
    "next_scene_id",
    "next_scene_text",
    "context_availability",
    "context_is_verified_dialogue",
}


class TestStructuredOutputSchema(unittest.TestCase):
    """Test schema validity and epistemic flags in Phase-I structured exports."""

    def test_structured_output_schema_and_logic(self):
        """Verify field completeness and target-status logic in structured output."""
        struct_path = ROOT / "results" / "full_corpus" / "humor_structured_output.csv"
        if not struct_path.exists():
            self.skipTest(f"Structured output not found: {struct_path}")

        with open(struct_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            header = set(reader.fieldnames or [])
            self.assertTrue(
                EXPECTED_STRUCTURED_FIELDS.issubset(header),
                f"Missing fields in structured output: {EXPECTED_STRUCTURED_FIELDS - header}",
            )
            rows = list(reader)

        self.assertEqual(len(rows), 7289)

        for r in rows:
            pred = r["humor_prediction"]
            tgt_status = r["target_status"]
            raw_prob = r.get("humor_probability", "")
            tgt_cand = r.get("target_candidates", "").strip()

            if pred == "unavailable" or not raw_prob:
                self.assertEqual(tgt_status, "no_humor_prediction")
                self.assertIn(tgt_cand, ["", "[]"])
            else:
                prob = float(raw_prob)
                if 0.45 <= prob <= 0.55:
                    self.assertEqual(tgt_status, "uncertain_humor_prediction")
                    self.assertIn(tgt_cand, ["", "[]"])
                elif pred == "non_humorous":
                    self.assertEqual(tgt_status, "not_applicable_predicted_non_humorous")
                    self.assertIn(tgt_cand, ["", "[]"])
                elif pred == "humorous":
                    self.assertIn(
                        tgt_status,
                        [
                            "candidate_found_needs_validation",
                            "unknown_insufficient_target_evidence",
                        ],
                    )
                    if tgt_status == "candidate_found_needs_validation":
                        self.assertNotIn(tgt_cand, ["", "[]"])

    def test_context_enriched_epistemic_flags(self):
        """Verify context fields and verify context_is_verified_dialogue is explicitly false."""
        ctx_path = ROOT / "results" / "full_corpus" / "humor_context_enriched.csv"
        if not ctx_path.exists():
            self.skipTest(f"Context enriched file not found: {ctx_path}")

        with open(ctx_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            header = set(reader.fieldnames or [])
            self.assertTrue(
                EXPECTED_CONTEXT_FIELDS.issubset(header),
                f"Missing fields in context file: {EXPECTED_CONTEXT_FIELDS - header}",
            )
            rows = list(reader)

        self.assertEqual(len(rows), 7289)

        for r in rows:
            # Epistemic guardrail: chronological context must never be claimed as verified dialogue
            dialogue_flag = r.get("context_is_verified_dialogue", "").strip().lower()
            self.assertEqual(
                dialogue_flag,
                "false",
                f"Sample {r['sample_id']} incorrectly marked with verified dialogue context",
            )
            avail = r.get("context_availability")
            self.assertIn(
                avail,
                ["both_available", "previous_only", "next_only", "no_neighbor_text"],
            )


if __name__ == "__main__":
    unittest.main()
