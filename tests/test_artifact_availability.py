"""Tests for Phase-I Artifact Availability and Manifest Integrity."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestArtifactAvailability(unittest.TestCase):
    """Verify presence and accessibility of essential Phase-I artifacts."""

    def test_inventory_manifest_exists_and_valid(self):
        """Verify results/phase1_artifact_inventory.json exists and contains valid records."""
        inv_path = ROOT / "results" / "phase1_artifact_inventory.json"
        self.assertTrue(inv_path.exists(), "Artifact inventory file missing!")

        with open(inv_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertIsInstance(data, list)
        self.assertGreaterEqual(len(data), 50, "Expected at least 50 registered artifacts")

        missing_essential = []
        for item in data:
            if item.get("role") == "Essential" and not item.get("exists_locally"):
                missing_essential.append(item["path"])

        self.assertEqual(
            len(missing_essential),
            0,
            f"Essential Phase-I artifacts missing locally: {missing_essential}",
        )

    def test_primary_metrics_files_readable(self):
        """Verify readability of core benchmark JSON metrics."""
        core_jsons = [
            ROOT / "results" / "expanded_540" / "late_fusion" / "metrics.json",
            ROOT / "results" / "expanded_540" / "late_fusion" / "bootstrap_comparison.json",
            ROOT / "results" / "expanded_540" / "five_stream_comparison" / "metrics.json",
            ROOT / "results" / "full_corpus" / "humor_predictions_summary.json",
            ROOT / "results" / "full_corpus" / "humor_structured_output_summary.json",
        ]

        for p in core_jsons:
            self.assertTrue(p.exists(), f"Core metric file missing: {p}")
            with open(p, "r", encoding="utf-8") as f:
                content = json.load(f)
            self.assertIsInstance(content, dict)


if __name__ == "__main__":
    unittest.main()
