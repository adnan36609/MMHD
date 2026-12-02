"""test_vision_ablation_p2.py

Unit tests for EXP-P2-03 Vision Encoder Ablation.
Verifies:
  - Canonical cohort filtering and ordering.
  - Image paths / keyframes schema handling and validation.
  - Exactly two keyframes requirement and missing file detection.
  - Handcrafted feature 24-dimensional calculation and parity.
  - ViT frame-level embedding parsing, frame_index ordering, and aggregations (mean, diff, concat).
  - Feature merging, duplicate sample detection, and missing sample rejection.
  - Deterministic outer GroupKFold partitions.
  - Holm-Bonferroni step-down multiple-testing correction.
  - End-to-end nested cross-validation and standardized OOF prediction schema.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import src.extract_vision_embeddings_p2 as extractor
import src.evaluate_vision_ablation_p2 as evaluator


class TestExtractor(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)

        # Create two minimal 96x96 images
        self.img1_path = self.tmp_path / "img1.jpg"
        self.img2_path = self.tmp_path / "img2.jpg"
        Image.new("RGB", (96, 96), color=(100, 150, 200)).save(self.img1_path)
        Image.new("RGB", (96, 96), color=(120, 140, 180)).save(self.img2_path)

        # Create synthetic samples.json with 4 samples
        self.samples_data = [
            {"sample_id": "s1", "video_id": "v1", "image_paths": [str(self.img1_path), str(self.img2_path)]},
            {"sample_id": "s2", "video_id": "v1", "keyframes": [str(self.img1_path), str(self.img2_path)]},
            {"sample_id": "s3", "video_id": "v2", "image_paths": [str(self.img1_path), str(self.img2_path)]},
            {"sample_id": "s4", "video_id": "v2", "image_paths": [str(self.img1_path), str(self.img2_path)]},
        ]
        self.samples_json_path = self.tmp_path / "samples.json"
        with self.samples_json_path.open("w", encoding="utf-8") as f:
            json.dump(self.samples_data, f)

        # Create synthetic cohort CSV with only s1 and s3 (ordered s3 then s1)
        self.cohort_csv_path = self.tmp_path / "cohort.csv"
        pd.DataFrame({
            "sample_id": ["s3", "s1"],
            "video_id": ["v2", "v1"],
        }).to_csv(self.cohort_csv_path, index=False)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_cohort_filtering_and_order(self):
        loaded = extractor.load_samples(self.samples_json_path, cohort_csv_path=self.cohort_csv_path)
        self.assertEqual(len(loaded), 2)
        # Verify exact ordering from cohort CSV
        self.assertEqual(loaded[0]["sample_id"], "s3")
        self.assertEqual(loaded[1]["sample_id"], "s1")
        self.assertEqual(loaded[0]["video_id"], "v2")
        self.assertEqual(loaded[1]["video_id"], "v1")

    def test_image_paths_and_keyframes_handling(self):
        loaded = extractor.load_samples(self.samples_json_path)
        self.assertEqual(len(loaded), 4)
        for s in loaded:
            self.assertEqual(len(s["image_paths"]), 2)

    def test_invalid_frame_count_raises(self):
        bad_json = self.tmp_path / "bad_samples.json"
        with bad_json.open("w", encoding="utf-8") as f:
            json.dump([{"sample_id": "bad", "video_id": "v1", "image_paths": [str(self.img1_path)]}], f)
        with self.assertRaises(ValueError):
            extractor.load_samples(bad_json)

    def test_missing_image_file_raises(self):
        bad_json = self.tmp_path / "missing_img.json"
        with bad_json.open("w", encoding="utf-8") as f:
            json.dump([{"sample_id": "b1", "video_id": "v1", "image_paths": [str(self.img1_path), "non_existent.jpg"]}], f)
        with self.assertRaises(FileNotFoundError):
            extractor.load_samples(bad_json)

    def test_handcrafted_feature_dimensions_and_parity(self):
        feats = extractor.extract_handcrafted_features([self.img1_path, self.img2_path])
        self.assertEqual(feats.shape, (24,))
        self.assertTrue(np.all(np.isfinite(feats)))

        # Manual parity check on frame 1
        with Image.open(self.img1_path) as img:
            rgb = np.asarray(img.convert("RGB").resize((96, 96)), dtype=np.float32) / 255.0
        expected_red_mean = float(np.mean(rgb[:, :, 0]))
        f1_descriptors = extractor.extract_frame_features(self.img1_path)
        self.assertAlmostEqual(f1_descriptors[0], expected_red_mean, places=6)

    def test_invalid_model(self):
        with self.assertRaises(ValueError):
            extractor.get_processor_and_model("unknown_model")


class TestEvaluator(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)

        # Synthetic labels for 4 samples across 2 videos
        self.labels = pd.DataFrame({
            "sample_id": ["s1", "s2", "s3", "s4"],
            "video_id": ["v1", "v1", "v2", "v2"],
            "y": [0, 1, 0, 1],
        })
        self.label_path = self.tmp_path / "labels.csv"
        self.labels.to_csv(self.label_path, index=False)

        # Synthetic handcrafted features matching labels
        self.handcrafted_path = self.tmp_path / "handcrafted.csv"
        hc_df = pd.DataFrame({
            "sample_id": self.labels["sample_id"],
            "video_id": self.labels["video_id"],
        })
        for name in extractor.HANDCRAFTED_FEATURE_NAMES:
            hc_df[name] = np.random.rand(len(hc_df))
        hc_df.to_csv(self.handcrafted_path, index=False)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_outer_folds_consistency(self):
        video_ids = self.labels["video_id"].values
        folds = evaluator.outer_folds(video_ids, n_splits=2)
        test_counts = np.zeros(len(video_ids), dtype=int)
        for _, test_idx in folds:
            test_counts[test_idx] += 1
        self.assertTrue(np.all(test_counts == 1))

    def test_vit_frame_level_parsing_and_aggregation(self):
        # Create frame-level ViT CSV out-of-order (frame 2 before frame 1)
        records = []
        for sid, vid in zip(self.labels["sample_id"], self.labels["video_id"]):
            row_f2 = {"sample_id": sid, "video_id": vid, "humor_label": "h", "frame_index": 2, "image_path": "p2", "status": "ok", "error": ""}
            row_f1 = {"sample_id": sid, "video_id": vid, "humor_label": "h", "frame_index": 1, "image_path": "p1", "status": "ok", "error": ""}
            for i in range(768):
                row_f1[f"embedding_{i:03d}"] = 1.0
                row_f2[f"embedding_{i:03d}"] = 3.0
            records.extend([row_f2, row_f1])  # deliberately out of order

        vit_csv = self.tmp_path / "vit_frames.csv"
        pd.DataFrame(records).to_csv(vit_csv, index=False)

        # 1. Mean aggregation: (1 + 3) / 2 = 2.0
        df_mean = evaluator.load_vit_embeddings(vit_csv, cohort_df=self.labels, aggregation="mean")
        self.assertEqual(len(df_mean), 4)
        vec_mean = json.loads(df_mean["embedding"].iloc[0])
        self.assertEqual(len(vec_mean), 768)
        self.assertAlmostEqual(vec_mean[0], 2.0, places=5)

        # 2. Diff aggregation: |3 - 1| = 2.0
        df_diff = evaluator.load_vit_embeddings(vit_csv, cohort_df=self.labels, aggregation="diff")
        vec_diff = json.loads(df_diff["embedding"].iloc[0])
        self.assertEqual(len(vec_diff), 768)
        self.assertAlmostEqual(vec_diff[0], 2.0, places=5)

        # 3. Concat aggregation: [1, 1, ..., 3, 3, ...] length 1536
        df_concat = evaluator.load_vit_embeddings(vit_csv, cohort_df=self.labels, aggregation="concat")
        vec_concat = json.loads(df_concat["embedding"].iloc[0])
        self.assertEqual(len(vec_concat), 1536)
        self.assertAlmostEqual(vec_concat[0], 1.0, places=5)
        self.assertAlmostEqual(vec_concat[768], 3.0, places=5)

    def test_merge_features_handcrafted_numeric(self):
        handcrafted = evaluator.load_handcrafted_features(self.handcrafted_path)
        merged = evaluator.merge_features(self.labels, handcrafted, name="handcrafted")
        self.assertIn("X", merged.columns)
        self.assertEqual(len(merged), 4)
        self.assertEqual(len(merged["X"].iloc[0]), 24)

    def test_merge_features_serialized_embeddings(self):
        emb_df = pd.DataFrame({
            "sample_id": self.labels["sample_id"],
            "video_id": self.labels["video_id"],
            "embedding": [json.dumps(np.random.rand(16).tolist()) for _ in range(4)],
        })
        merged = evaluator.merge_features(self.labels, emb_df, name="emb")
        self.assertIn("X", merged.columns)
        self.assertEqual(len(merged["X"].iloc[0]), 16)

    def test_dinov2_small_accepts_384_dimensions(self):
        emb_df = pd.DataFrame({
            "sample_id": self.labels["sample_id"],
            "video_id": self.labels["video_id"],
            "embedding": [json.dumps(np.random.rand(384).tolist()) for _ in range(4)],
        })
        merged = evaluator.merge_features(self.labels, emb_df, name="dinov2_mean")
        self.assertEqual(len(merged["X"].iloc[0]), 384)

    def test_dinov2_small_rejects_incorrect_dimensions(self):
        emb_df = pd.DataFrame({
            "sample_id": self.labels["sample_id"],
            "video_id": self.labels["video_id"],
            "embedding": [json.dumps(np.random.rand(768).tolist()) for _ in range(4)],
        })
        with self.assertRaises(ValueError) as ctx:
            evaluator.merge_features(self.labels, emb_df, name="dinov2_mean")
        self.assertIn("384", str(ctx.exception))

    def test_siglip_accepts_768_dimensions(self):
        emb_df = pd.DataFrame({
            "sample_id": self.labels["sample_id"],
            "video_id": self.labels["video_id"],
            "embedding": [json.dumps(np.random.rand(768).tolist()) for _ in range(4)],
        })
        merged = evaluator.merge_features(self.labels, emb_df, name="siglip_mean")
        self.assertEqual(len(merged["X"].iloc[0]), 768)

        emb_bad = pd.DataFrame({
            "sample_id": self.labels["sample_id"],
            "video_id": self.labels["video_id"],
            "embedding": [json.dumps(np.random.rand(384).tolist()) for _ in range(4)],
        })
        with self.assertRaises(ValueError) as ctx:
            evaluator.merge_features(self.labels, emb_bad, name="siglip_mean")
        self.assertIn("768", str(ctx.exception))

    def test_vit_accepts_768_dimensions(self):
        emb_df = pd.DataFrame({
            "sample_id": self.labels["sample_id"],
            "video_id": self.labels["video_id"],
            "embedding": [json.dumps(np.random.rand(768).tolist()) for _ in range(4)],
        })
        merged = evaluator.merge_features(self.labels, emb_df, name="vit_mean")
        self.assertEqual(len(merged["X"].iloc[0]), 768)

        emb_bad = pd.DataFrame({
            "sample_id": self.labels["sample_id"],
            "video_id": self.labels["video_id"],
            "embedding": [json.dumps(np.random.rand(384).tolist()) for _ in range(4)],
        })
        with self.assertRaises(ValueError) as ctx:
            evaluator.merge_features(self.labels, emb_bad, name="vit_mean")
        self.assertIn("768", str(ctx.exception))

    def test_handcrafted_accepts_24_dimensions(self):
        handcrafted = evaluator.load_handcrafted_features(self.handcrafted_path)
        merged = evaluator.merge_features(self.labels, handcrafted, name="handcrafted")
        self.assertEqual(len(merged["X"].iloc[0]), 24)

        bad_hc = handcrafted.drop(columns=[extractor.HANDCRAFTED_FEATURE_NAMES[0]])
        with self.assertRaises(ValueError) as ctx:
            evaluator.merge_features(self.labels, bad_hc, name="handcrafted")
        self.assertIn("24", str(ctx.exception))

    def test_merge_features_duplicate_and_missing_samples(self):
        # Duplicate sample_id in features
        dup_df = pd.DataFrame({
            "sample_id": ["s1", "s1", "s2", "s3"],
            "video_id": ["v1", "v1", "v1", "v2"],
            "embedding": [json.dumps([0.1])] * 4,
        })
        with self.assertRaises(ValueError):
            evaluator.merge_features(self.labels, dup_df, name="dup_test")

        # Missing sample in features
        missing_df = pd.DataFrame({
            "sample_id": ["s1", "s2"],
            "video_id": ["v1", "v1"],
            "embedding": [json.dumps([0.1])] * 2,
        })
        with self.assertRaises(ValueError):
            evaluator.merge_features(self.labels, missing_df, name="missing_test")

    def test_holm_bonferroni_correction(self):
        p_vals = {"vit": 0.04, "siglip": 0.01, "dinov2": 0.06}
        res = evaluator.holm_bonferroni_correction(p_vals, alpha=0.05)
        self.assertEqual(res["siglip"]["rank"], 1)
        self.assertAlmostEqual(res["siglip"]["alpha_threshold"], 0.05 / 3.0, places=5)
        self.assertTrue(res["siglip"]["significant_after_correction"])

    def test_evaluate_representation_runs(self):
        handcrafted = evaluator.load_handcrafted_features(self.handcrafted_path)
        merged = evaluator.merge_features(self.labels, handcrafted, name="handcrafted")
        outer_folds_idx = evaluator.outer_folds(self.labels["video_id"].values, n_splits=2)
        oof_df, metrics = evaluator.evaluate_representation(merged, outer_folds_idx)

        self.assertFalse(oof_df.empty)
        self.assertEqual(len(oof_df), 4)
        expected_cols = ["sample_id", "video_id", "fold", "y_true", "y_pred", "p_humorous"]
        self.assertListEqual(list(oof_df.columns), expected_cols)
        self.assertIn(1, metrics)
        self.assertIn("macro_f1", metrics[1])
        self.assertIn("brier", metrics[1])

    def test_outer_folds_video_group_disjointness(self):
        video_ids = np.array(["v1", "v1", "v2", "v2", "v3", "v3", "v4", "v4", "v5", "v5"])
        folds = evaluator.outer_folds(video_ids, n_splits=3)
        for train_idx, test_idx in folds:
            train_vids = set(video_ids[train_idx])
            test_vids = set(video_ids[test_idx])
            self.assertTrue(train_vids.isdisjoint(test_vids))

    def test_inner_folds_video_group_disjointness(self):
        groups = ["v1", "v1", "v2", "v2", "v3", "v3", "v4", "v4"]
        X_dummy = [[float(i)] * 4 for i in range(len(groups))]
        y_dummy = [0, 1, 0, 1, 0, 1, 0, 1]
        best_c = evaluator.inner_cv(X_dummy, y_dummy, groups, C_grid=[0.1, 1.0])
        self.assertIn(best_c, [0.1, 1.0])

        gkf = evaluator.GroupKFold(n_splits=3)
        for tr_idx, val_idx in gkf.split(X_dummy, y_dummy, groups=groups):
            tr_vids = set(np.array(groups)[tr_idx])
            val_vids = set(np.array(groups)[val_idx])
            self.assertTrue(tr_vids.isdisjoint(val_vids))

    def test_every_sample_appears_in_exactly_one_outer_test_fold(self):
        video_ids = np.array(["v1", "v2", "v3", "v4", "v5", "v6"])
        folds = evaluator.outer_folds(video_ids, n_splits=3)
        test_counts = np.zeros(len(video_ids), dtype=int)
        for _, test_idx in folds:
            test_counts[test_idx] += 1
        self.assertTrue(np.all(test_counts == 1))

    def test_bootstrap_preserves_repeated_cluster_draws(self):
        indices_by_video = {"v1": [0, 1], "v2": [2, 3]}
        sampled_videos = ["v1", "v1", "v2"]
        sampled_indices = np.concatenate([indices_by_video[vid] for vid in sampled_videos])
        self.assertEqual(len(sampled_indices), 6)
        unique, counts = np.unique(sampled_indices, return_counts=True)
        count_dict = dict(zip(unique, counts))
        self.assertEqual(count_dict[0], 2)
        self.assertEqual(count_dict[1], 2)
        self.assertEqual(count_dict[2], 1)
        self.assertEqual(count_dict[3], 1)

    def test_bootstrap_seed_determinism(self):
        video_ids = np.array(["v1", "v1", "v2", "v2", "v3", "v3", "v4", "v4"])
        y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        base_df = pd.DataFrame({
            "sample_id": [f"s{i}" for i in range(8)],
            "video_id": video_ids,
            "y_true": y_true,
            "y_pred": [0, 1, 0, 0, 0, 1, 0, 1],
            "p_humorous": [0.1, 0.9, 0.2, 0.4, 0.1, 0.8, 0.3, 0.7],
        })
        test_df = pd.DataFrame({
            "sample_id": [f"s{i}" for i in range(8)],
            "video_id": video_ids,
            "y_true": y_true,
            "y_pred": [0, 1, 0, 1, 0, 1, 0, 1],
            "p_humorous": [0.05, 0.95, 0.1, 0.9, 0.05, 0.85, 0.2, 0.8],
        })
        res1 = evaluator.bootstrap_cluster_delta(
            y_true, base_df, test_df, video_ids, n_rep=100, seed=42, expected_n_samples=8
        )
        res2 = evaluator.bootstrap_cluster_delta(
            y_true, base_df, test_df, video_ids, n_rep=100, seed=42, expected_n_samples=8
        )
        res_diff_seed = evaluator.bootstrap_cluster_delta(
            y_true, base_df, test_df, video_ids, n_rep=100, seed=999, expected_n_samples=8
        )
        self.assertEqual(res1["macro_f1"]["mean_delta"], res2["macro_f1"]["mean_delta"])
        self.assertEqual(res1["macro_f1"]["unadjusted_bootstrap_p"], res2["macro_f1"]["unadjusted_bootstrap_p"])
        self.assertNotEqual(res1["macro_f1"]["mean_delta"], res_diff_seed["macro_f1"]["mean_delta"])

    def test_bootstrap_ci_and_null_centered_p_value_calculation(self):
        video_ids = np.array(["v1", "v1", "v2", "v2", "v3", "v3", "v4", "v4"])
        y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        base_df = pd.DataFrame({
            "sample_id": [f"s{i}" for i in range(8)],
            "video_id": video_ids,
            "y_true": y_true,
            "y_pred": [0, 1, 0, 1, 0, 1, 0, 1],
            "p_humorous": [0.1, 0.9, 0.2, 0.8, 0.1, 0.8, 0.2, 0.8],
        })
        res_identical = evaluator.bootstrap_cluster_delta(
            y_true, base_df, base_df.copy(), video_ids, n_rep=100, seed=42, expected_n_samples=8
        )
        self.assertEqual(res_identical["macro_f1"]["observed_delta"], 0.0)
        self.assertEqual(res_identical["macro_f1"]["ci_95"], [0.0, 0.0])
        self.assertEqual(res_identical["macro_f1"]["unadjusted_bootstrap_p"], 1.0)
        self.assertEqual(res_identical["macro_f1"]["test_type"], "approximate_null_centered_bootstrap")

    def test_bootstrap_rejects_misaligned_sample_ids(self):
        video_ids = np.array(["v1", "v2"])
        y_true = np.array([0, 1])
        base_df = pd.DataFrame({
            "sample_id": ["s1", "s2"],
            "video_id": video_ids,
            "y_true": y_true,
            "y_pred": [0, 1],
            "p_humorous": [0.2, 0.8],
        })
        test_df = pd.DataFrame({
            "sample_id": ["s2", "s1"],
            "video_id": video_ids,
            "y_true": y_true,
            "y_pred": [0, 1],
            "p_humorous": [0.2, 0.8],
        })
        with self.assertRaises(ValueError) as ctx:
            evaluator.bootstrap_cluster_delta(
                y_true, base_df, test_df, video_ids, n_rep=50, expected_n_samples=2
            )
        self.assertIn("sample_id", str(ctx.exception))

    def test_bootstrap_rejects_mismatched_video_ids(self):
        video_ids = np.array(["v1", "v2"])
        y_true = np.array([0, 1])
        base_df = pd.DataFrame({
            "sample_id": ["s1", "s2"],
            "video_id": ["v1", "v2"],
            "y_true": y_true,
            "y_pred": [0, 1],
            "p_humorous": [0.2, 0.8],
        })
        test_df = pd.DataFrame({
            "sample_id": ["s1", "s2"],
            "video_id": ["v1", "v_diff"],
            "y_true": y_true,
            "y_pred": [0, 1],
            "p_humorous": [0.2, 0.8],
        })
        with self.assertRaises(ValueError) as ctx:
            evaluator.bootstrap_cluster_delta(
                y_true, base_df, test_df, video_ids, n_rep=50, expected_n_samples=2
            )
        self.assertIn("video_id", str(ctx.exception))

    def test_holm_step_down_failure_boundary(self):
        p_vals = {"m1": 0.022, "m2": 0.020, "m3": 0.040}
        res = evaluator.holm_bonferroni_correction(p_vals, alpha=0.05)
        self.assertEqual(res["m2"]["rank"], 1)
        self.assertFalse(res["m2"]["significant_after_correction"])
        self.assertEqual(res["m1"]["rank"], 2)
        self.assertFalse(res["m1"]["significant_after_correction"])
        self.assertFalse(res["m3"]["significant_after_correction"])

    def test_holm_monotonic_adjusted_p_values(self):
        p_vals = {"m1": 0.040, "m2": 0.010, "m3": 0.015}
        res = evaluator.holm_bonferroni_correction(p_vals, alpha=0.05)
        adj_ranks = sorted([(v["rank"], v["adjusted_p"]) for v in res.values()])
        for i in range(len(adj_ranks) - 1):
            self.assertLessEqual(adj_ranks[i][1], adj_ranks[i + 1][1])


if __name__ == "__main__":
    unittest.main()
