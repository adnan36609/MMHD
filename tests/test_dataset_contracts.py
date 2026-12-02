"""Tests for MMHD Dataset Contract, Identifier Integrity, and Modality Handling.

Uses isolated synthetic fixtures to test contract logic and verifies
available local Phase-I annotation manifests.
"""

import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Sample IDs have 3 to 4 digits for scenes (e.g. Scene-001 up to Scene-1195)
ID_PATTERN = re.compile(r"^[\w-]+-Scene-\d{3,4}(-Window-\d{3})?$")


class TestDatasetContracts(unittest.TestCase):
    """Unit tests for dataset identifier integrity and schema contracts."""

    def setUp(self):
        """Set up synthetic sample fixtures."""
        self.synthetic_natural_scene = {
            "sample_id": "vid01-Scene-001",
            "video_id": "vid01",
            "source_scene": "Scene-001",
            "candidate_type": "natural_scene",
            "start_seconds": 0.0,
            "end_seconds": 12.5,
            "duration_seconds": 12.5,
            "modalities": {
                "text": {"status": "success", "value": "A funny setup here"},
                "audio": {"status": "success", "path": "sample_clips/vid01/audio/Scene-001.wav"},
                "images": {"status": "success", "paths": ["img1.jpg", "img2.jpg"]},
                "ocr": {"status": "empty", "value": ""},
                "emoji": {"status": "empty", "value": ""},
            },
        }

        self.synthetic_window_scene = {
            "sample_id": "vid02-Scene-005-Window-001",
            "video_id": "vid02",
            "source_scene": "Scene-005",
            "candidate_type": "long_scene_window",
            "start_seconds": 0.0,
            "end_seconds": 10.0,
            "duration_seconds": 10.0,
            "modalities": {
                "text": {"status": "empty", "value": ""},
                "audio": {"status": "success", "path": "sample_clips/vid02/audio/Scene-005-Window-001.wav"},
                "images": {"status": "success", "paths": ["img1.jpg", "img2.jpg"]},
                "ocr": {"status": "failed", "value": ""},
                "emoji": {"status": "empty", "value": ""},
            },
        }

    def test_synthetic_identifier_format(self):
        """Verify candidate sample IDs adhere strictly to the ID regex."""
        self.assertTrue(ID_PATTERN.match(self.synthetic_natural_scene["sample_id"]))
        self.assertTrue(ID_PATTERN.match(self.synthetic_window_scene["sample_id"]))
        self.assertTrue(ID_PATTERN.match("JoGjIRVY9t4-Scene-1000"))

        invalid_ids = ["Scene-001", "vid_01", "vid:Scene:01", "", "vid-01-Scene"]
        for bad_id in invalid_ids:
            self.assertFalse(bool(ID_PATTERN.match(bad_id)), f"Failed on invalid ID: {bad_id}")

    def test_synthetic_duration_bounds(self):
        """Verify candidate duration bounds: 0 < duration <= 30.0 seconds."""
        for sample in [self.synthetic_natural_scene, self.synthetic_window_scene]:
            dur = sample["duration_seconds"]
            self.assertGreater(dur, 0.0)
            self.assertLessEqual(dur, 30.0)
            self.assertAlmostEqual(sample["end_seconds"] - sample["start_seconds"], dur)

    def test_missing_modality_contract(self):
        """Verify missing or failed modalities preserve schema and do not inject dummy text."""
        window_sample = self.synthetic_window_scene
        text_mod = window_sample["modalities"]["text"]
        ocr_mod = window_sample["modalities"]["ocr"]

        self.assertIn(text_mod["status"], ["empty", "failed"])
        self.assertEqual(text_mod["value"], "")

        self.assertIn(ocr_mod["status"], ["empty", "failed"])
        self.assertEqual(ocr_mod["value"], "")

    def test_expanded_540_sample_integrity(self):
        """Verify identifier uniqueness and structure in the actual 540 annotation manifest."""
        samples_path = ROOT / "annotations" / "expanded_540" / "samples_540.json"
        annotations_path = ROOT / "annotations" / "expanded_540" / "annotations_540.json"

        if not samples_path.exists() or not annotations_path.exists():
            self.skipTest("540 samples or annotations manifest not found.")

        with open(samples_path, "r", encoding="utf-8-sig") as f:
            samples = json.load(f)

        with open(annotations_path, "r", encoding="utf-8-sig") as f:
            annotations = json.load(f)

        self.assertEqual(len(samples), 540)
        self.assertEqual(len(annotations), 540)

        anno_map = {a["sample_id"]: a["humor_label"] for a in annotations}
        self.assertEqual(len(anno_map), 540, "Duplicate sample IDs in annotations_540.json")

        sample_ids = [s["sample_id"] for s in samples]
        self.assertEqual(len(sample_ids), len(set(sample_ids)), "Duplicate sample IDs detected in samples_540.json")

        for s in samples:
            sid = s["sample_id"]
            self.assertTrue(ID_PATTERN.match(sid), f"Malformed sample ID: {sid}")
            self.assertIn(sid, anno_map, f"Sample ID {sid} missing from annotations_540.json")
            self.assertIn(anno_map[sid], ["humorous", "non_humorous"])
            self.assertIn("video_id", s)
            self.assertGreater(s.get("duration_seconds", 1.0), 0.0)


if __name__ == "__main__":
    unittest.main()
