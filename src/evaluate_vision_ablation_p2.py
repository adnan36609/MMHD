"""evaluate_vision_ablation_p2.py

Evaluation script for EXP-P2-03 Vision Encoder Ablation.

Evaluates visual representations for binary humor detection:
  1. Handcrafted color/gradient baseline (24 dimensions)
  2. ViT-base embeddings (768 dimensions)
  3. SigLIP-base embeddings (768 dimensions)
  4. DINOv2-small embeddings (384 dimensions)

Evaluation protocol:
  - Identical 5-fold outer GroupKFold partitions grouped by source video (`video_id`).
  - Inner 5-fold GroupKFold for hyperparameter (C) selection strictly on training folds.
  - StandardScaler fitted exclusively on training folds (zero data leakage).
  - Standardized OOF prediction schema:
      sample_id, video_id, fold, y_true, y_pred, p_humorous
  - Paired source-video cluster bootstrap evaluation (2,000 replicates, seed 42)
    calculating delta vs. the freshly re-evaluated handcrafted baseline.

Statistical Pre-Registration & Multiple-Comparison Control:
  - Primary Aggregation: Mean-pooling across the two keyframes is the sole primary aggregation.
  - Primary Outcome Metric: Macro F1 is the sole primary performance metric.
  - Primary Hypothesis Tests (locked m = 3 family):
      1. ViT-base (mean-pooled) vs. Handcrafted baseline
      2. SigLIP-base (mean-pooled) vs. Handcrafted baseline
      3. DINOv2-small (mean-pooled) vs. Handcrafted baseline
  - Multiple Testing Correction: Holm-Bonferroni step-down correction across the three primary tests
    at family-wise alpha = 0.05.
  - Significance Test: Approximate null-centred paired cluster bootstrap test.
  - Decision Rule: A candidate encoder is declared statistically superior to the handcrafted baseline
    if and only if its Holm-adjusted bootstrap p-value <= 0.05 and its 95% paired cluster bootstrap CI
    strictly excludes zero.
  - Exploratory Analyses: Difference ('diff') and concatenation ('concat') aggregations, as well as
    ROC-AUC, Brier score, and Log loss, are secondary exploratory analyses.
"""

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Pre-Registered Primary Hypothesis Family Configuration
# ---------------------------------------------------------------------------
PRIMARY_HYPOTHESIS_FAMILY: List[str] = [
    "vit_mean",     # 1. ViT-base (mean-pooled, 768-dim) vs. Handcrafted baseline (24-dim)
    "siglip_mean",  # 2. SigLIP-base (mean-pooled, 768-dim) vs. Handcrafted baseline (24-dim)
    "dinov2_mean",  # 3. DINOv2-small (mean-pooled, 384-dim) vs. Handcrafted baseline (24-dim)
]
PRIMARY_AGGREGATION: str = "mean"
PRIMARY_METRIC: str = "macro_f1"
PRIMARY_ALPHA: float = 0.05
BOOTSTRAP_REPLICATES: int = 2000
BOOTSTRAP_SEED: int = 42
DEFAULT_HANDCRAFTED_CSV: str = "results/phase2_v09/exp_p2_03_vision_ablation/handcrafted.csv"

# Model-specific feature dimensions for validated backbones
EXPECTED_BASE_DIMENSIONS: Dict[str, int] = {
    "handcrafted": 24,
    "vit": 768,
    "siglip": 768,
    "dinov2": 384,
}


def get_expected_dimension(name: str) -> Optional[int]:
    """Return expected feature dimension given the representation key/name."""
    name_lower = name.lower()
    multiplier = 2 if name_lower.endswith("_concat") or "concat" in name_lower else 1

    if "handcrafted" in name_lower:
        return 24
    elif "dinov2" in name_lower:
        return 384 * multiplier
    elif "siglip" in name_lower:
        return 768 * multiplier
    elif "vit" in name_lower:
        return 768 * multiplier
    return None

# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_handcrafted_features(path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Load the 24-dim handcrafted visual features.

    If path is provided, it is used directly. Otherwise the function checks the
    HANDCRAFTED_FEATURES environment variable; if unset, it falls back to the
    default repository location.
    """
    if path is None:
        env_path = os.getenv("HANDCRAFTED_FEATURES")
        target_path = Path(env_path) if env_path else Path(DEFAULT_HANDCRAFTED_CSV)
    else:
        target_path = Path(path)

    if not target_path.is_file():
        raise FileNotFoundError(f"Handcrafted visual features not found at {target_path}")

    return pd.read_csv(target_path)


def load_vit_embeddings(
    path: Optional[Union[str, Path]] = None,
    cohort_df: Optional[pd.DataFrame] = None,
    aggregation: str = "mean",
) -> pd.DataFrame:
    """Load cached ViT keyframe embeddings and construct requested representation.

    Supports:
      1. Frame-level CSV with columns embedding_000 ... embedding_767 and frame_index
         (results/expanded_540/vit_keyframe_embeddings/embeddings.csv).
      2. Pre-aggregated CSV with a serialized 'embedding' column (unit tests).

    Guarantees:
      - Filters strictly to canonical cohort IDs (if cohort_df provided).
      - Enforces exactly two frame records (frame_index 1 and 2) per sample.
      - Orders frames by verified frame_index (1 then 2), NOT arbitrary CSV row order.
      - Constructs mean, diff (|frame2 - frame1|), or concat ([frame1, frame2]).
      - Asserts all dimensions and finite numeric values.
    """
    target_path = Path(path) if path else Path("results/expanded_540/vit_keyframe_embeddings/embeddings.csv")
    if not target_path.is_file():
        raise FileNotFoundError(f"ViT embeddings not found at {target_path}")

    df = pd.read_csv(target_path)

    # Case 1: Frame-level cache with individual embedding_XXX columns
    if "embedding_000" in df.columns:
        emb_cols = sorted([c for c in df.columns if c.startswith("embedding_")])
        if len(emb_cols) != 768:
            raise ValueError(f"Expected 768 ViT embedding columns, found {len(emb_cols)}")

        # Cohort filtering
        if cohort_df is not None:
            canonical_ids = set(cohort_df["sample_id"])
            df = df[df["sample_id"].isin(canonical_ids)].copy()

        # Check frame indices
        if "frame_index" not in df.columns:
            raise ValueError("Frame-level ViT embeddings CSV missing 'frame_index' column")

        # Sort strictly by sample_id, frame_index
        df = df.sort_values(["sample_id", "frame_index"])

        rows = []
        for sid, group in df.groupby("sample_id", sort=False):
            if len(group) != 2:
                raise ValueError(
                    f"Sample '{sid}' has {len(group)} frame records in ViT cache; exactly 2 required"
                )

            f1_row = group[group["frame_index"] == 1]
            f2_row = group[group["frame_index"] == 2]
            if len(f1_row) != 1 or len(f2_row) != 1:
                raise ValueError(
                    f"Sample '{sid}' does not have exactly frame_index 1 and 2: indices={group['frame_index'].tolist()}"
                )

            vid = group["video_id"].iloc[0]
            vec1 = f1_row[emb_cols].to_numpy(dtype=np.float32)[0]
            vec2 = f2_row[emb_cols].to_numpy(dtype=np.float32)[0]

            if not np.all(np.isfinite(vec1)) or not np.all(np.isfinite(vec2)):
                raise ValueError(f"Non-finite ViT embedding values found for sample '{sid}'")

            if aggregation == "mean":
                agg_vec = (vec1 + vec2) / 2.0
            elif aggregation == "diff":
                agg_vec = np.abs(vec2 - vec1)
            elif aggregation == "concat":
                agg_vec = np.concatenate([vec1, vec2])
            else:
                raise ValueError(f"Unsupported ViT aggregation: '{aggregation}'")

            rows.append({
                "sample_id": sid,
                "video_id": vid,
                "embedding": json.dumps(agg_vec.tolist()),
            })

        return pd.DataFrame(rows)

    # Case 2: Pre-aggregated CSV with 'embedding' column
    elif "embedding" in df.columns:
        if cohort_df is not None:
            canonical_ids = set(cohort_df["sample_id"])
            df = df[df["sample_id"].isin(canonical_ids)].copy()
        return df[["sample_id", "video_id", "embedding"]]

    else:
        raise ValueError(
            f"Unrecognized schema in ViT embeddings file {target_path}: "
            "neither 'embedding_000' nor 'embedding' columns found"
        )


def load_custom_embeddings(dir_path: Path, model: str, agg: str) -> pd.DataFrame:
    """Load embeddings produced by extract_vision_embeddings_p2.py."""
    csv_path = dir_path / f"{model}_{agg}_embeddings.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"{model.upper()} {agg} embeddings not found at {csv_path}")

    df = pd.read_csv(csv_path)
    return df[["sample_id", "video_id", "embedding"]]


def merge_features(
    label_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    name: str = "",
    expected_dim: Optional[int] = None,
) -> pd.DataFrame:
    """Merge label information with a visual feature representation.

    Supports:
      A. Serialized embeddings in an 'embedding' column.
      B. Handcrafted features represented by individual numeric columns.

    Validates:
      - Presence of sample_id and video_id.
      - Absence of duplicate sample identifiers.
      - Exact sample alignment (no silently dropped samples).
      - Finite, numeric values.
      - Dimensional consistency across all samples.
      - Model-specific expected dimensions for locked comparison backbones.

    Returns DataFrame with columns: ['sample_id', 'video_id', 'X', 'y'].
    """
    for req_col in ["sample_id", "video_id", "y"]:
        if req_col not in label_df.columns:
            raise ValueError(f"label_df missing required column: '{req_col}'")
    for req_col in ["sample_id", "video_id"]:
        if req_col not in feature_df.columns:
            raise ValueError(f"feature_df missing required column: '{req_col}'")

    # Check for duplicate sample identifiers
    if label_df["sample_id"].duplicated().any():
        dups = label_df["sample_id"][label_df["sample_id"].duplicated()].tolist()
        raise ValueError(f"Duplicate sample_id detected in label DataFrame for '{name}': {dups[:5]}")
    if feature_df["sample_id"].duplicated().any():
        dups = feature_df["sample_id"][feature_df["sample_id"].duplicated()].tolist()
        raise ValueError(f"Duplicate sample_id detected in feature DataFrame for '{name}': {dups[:5]}")

    # Check sample alignment: all samples in label_df must exist in feature_df
    label_samples = set(label_df["sample_id"])
    feature_samples = set(feature_df["sample_id"])
    missing_samples = label_samples - feature_samples
    if missing_samples:
        raise ValueError(
            f"Sample alignment error in '{name}': {len(missing_samples)} samples in label_df "
            f"are missing from feature_df. First missing: {sorted(list(missing_samples))[:5]}"
        )

    # Perform inner merge on (sample_id, video_id)
    merged = label_df[["sample_id", "video_id", "y"]].merge(
        feature_df, on=["sample_id", "video_id"], how="inner"
    )
    if len(merged) != len(label_df):
        mismatched_count = len(label_df) - len(merged)
        raise ValueError(
            f"Sample alignment error in '{name}': {mismatched_count} samples had video_id "
            "or alignment mismatches between label_df and feature_df."
        )

    # Preserve exact row order of label_df to ensure identical fold partitions
    merged = merged.set_index("sample_id").loc[label_df["sample_id"]].reset_index()

    # Determine model-specific expected dimension if specified or known
    target_dim = expected_dim if expected_dim is not None else get_expected_dimension(name)

    # Format A: Serialized embeddings column
    if "embedding" in feature_df.columns:
        parsed_vectors = []
        inferred_dim = None
        for idx, raw_val in enumerate(merged["embedding"]):
            if isinstance(raw_val, str):
                try:
                    vec = json.loads(raw_val)
                except Exception as e:
                    raise ValueError(f"Failed to JSON-parse embedding at row {idx} for '{name}': {e}")
            elif isinstance(raw_val, (list, tuple, np.ndarray)):
                vec = list(raw_val)
            else:
                raise ValueError(f"Invalid embedding type at row {idx} for '{name}': {type(raw_val)}")

            if not isinstance(vec, (list, tuple)) or len(vec) == 0:
                raise ValueError(f"Empty or invalid vector at row {idx} for '{name}'")

            for elem_idx, val in enumerate(vec):
                if not isinstance(val, (int, float, np.number)) or not math.isfinite(val):
                    raise ValueError(
                        f"Non-numeric or non-finite value '{val}' at row {idx}, index {elem_idx} in '{name}'"
                    )

            vec_float = [float(v) for v in vec]
            if inferred_dim is None:
                inferred_dim = len(vec_float)
                if target_dim is not None and inferred_dim != target_dim:
                    raise ValueError(
                        f"Dimension mismatch for '{name}': expected {target_dim} dimensions, "
                        f"got {inferred_dim}"
                    )
            elif len(vec_float) != inferred_dim:
                raise ValueError(
                    f"Inconsistent embedding dimension in '{name}': expected {inferred_dim}, "
                    f"got {len(vec_float)} at row {idx}"
                )
            parsed_vectors.append(vec_float)

        merged["X"] = parsed_vectors

    # Format B: Handcrafted features represented by individual numeric columns
    else:
        id_metadata_cols = {
            "sample_id", "video_id", "y", "fold", "label", "keyframes",
            "split", "id", "true_label", "predicted_label", "image_paths",
        }
        feature_cols = [c for c in feature_df.columns if c not in id_metadata_cols]
        if not feature_cols:
            raise ValueError(f"No numeric feature columns found in feature_df for '{name}'")

        if target_dim is not None and len(feature_cols) != target_dim:
            raise ValueError(
                f"Dimension mismatch for '{name}': expected {target_dim} columns, "
                f"found {len(feature_cols)}"
            )

        feat_df = merged[feature_cols].copy()
        for col in feature_cols:
            num_series = pd.to_numeric(feat_df[col], errors="coerce")
            if num_series.isna().any():
                nan_idx = int(num_series.isna().to_numpy().nonzero()[0][0])
                raise ValueError(
                    f"Non-numeric or NaN value found in column '{col}' at row {nan_idx} for '{name}'"
                )
            if not np.all(np.isfinite(num_series.to_numpy())):
                inf_idx = int((~np.isfinite(num_series.to_numpy())).nonzero()[0][0])
                raise ValueError(
                    f"Non-finite (inf) value found in column '{col}' at row {inf_idx} for '{name}'"
                )
            feat_df[col] = num_series

        feat_matrix = feat_df.to_numpy(dtype=np.float64)
        if feat_matrix.shape[1] != len(feature_cols):
            raise ValueError(f"Inconsistent feature dimension in '{name}'")

        merged["X"] = feat_matrix.tolist()

    return merged[["sample_id", "video_id", "X", "y"]]

# ---------------------------------------------------------------------------
# Cross-validation and evaluation
# ---------------------------------------------------------------------------

def outer_folds(video_ids: Union[List[int], np.ndarray], n_splits: int = 5) -> List[Tuple[List[int], List[int]]]:
    """Return deterministic list of (train_indices, test_indices) for outer GroupKFold."""
    video_ids_arr = np.asarray(video_ids)
    n_groups = len(set(video_ids_arr.tolist()))
    actual_splits = min(n_splits, n_groups)
    gkf = GroupKFold(n_splits=actual_splits)
    indices = np.arange(len(video_ids_arr))
    folds = []
    for train_idx, test_idx in gkf.split(indices, groups=video_ids_arr):
        folds.append((train_idx.tolist(), test_idx.tolist()))
    return folds


def inner_cv(X_train: List[List[float]], y_train: List[int], groups: List[int], C_grid: List[float]) -> float:
    """Select regularizer C via inner GroupKFold strictly on outer training data."""
    n_groups = len(set(groups))
    if n_groups < 2:
        return 1.0

    n_splits = min(5, n_groups)
    gkf = GroupKFold(n_splits=n_splits)
    best_c = C_grid[0]
    best_score = -float("inf")
    X_train_arr = np.asarray(X_train, dtype=np.float64)
    y_train_arr = np.asarray(y_train, dtype=int)
    groups_arr = np.asarray(groups)

    for C in C_grid:
        scores = []
        for tr_idx, val_idx in gkf.split(X_train_arr, y_train_arr, groups=groups_arr):
            y_val = y_train_arr[val_idx]
            if len(set(y_val.tolist())) < 2:
                continue
            pipe = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=C, max_iter=1000, class_weight="balanced", random_state=42),
            )
            pipe.fit(X_train_arr[tr_idx], y_train_arr[tr_idx])
            preds = pipe.predict(X_train_arr[val_idx])
            # Macro F1 is the primary tuning metric
            f1 = f1_score(y_val, preds, average="macro")
            scores.append(f1)

        if scores:
            mean_score = sum(scores) / len(scores)
            if mean_score > best_score:
                best_score = mean_score
                best_c = C

    return best_c


def evaluate_representation(df: pd.DataFrame, outer_folds_idx: List[Tuple[List[int], List[int]]]) -> Tuple[pd.DataFrame, dict]:
    """Fit nested CV on a visual representation, returning OOF predictions and fold metrics."""
    X = np.asarray(df["X"].tolist(), dtype=np.float64)
    y = np.asarray(df["y"].tolist(), dtype=int)
    video_ids = np.asarray(df["video_id"].tolist())
    C_grid = [0.001, 0.01, 0.1, 1.0, 10.0]
    oof_records = []
    per_fold = {}

    for fold_num, (train_idx, test_idx) in enumerate(outer_folds_idx, start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        groups_train = video_ids[train_idx]

        # Inner CV selects C on training fold only
        best_c = inner_cv(X_train.tolist(), y_train.tolist(), groups_train.tolist(), C_grid)

        # Pipeline fits scaler and classifier on outer training fold only
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced", random_state=42),
        )
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        test_sample_ids = df.iloc[test_idx]["sample_id"].tolist()
        test_video_ids = df.iloc[test_idx]["video_id"].tolist()

        for sid, vid, true, pred, p in zip(test_sample_ids, test_video_ids, y_test, preds, probs):
            oof_records.append({
                "sample_id": sid,
                "video_id": vid,
                "fold": fold_num,
                "y_true": int(true),
                "y_pred": int(pred),
                "p_humorous": float(p),
            })

        macro_f1 = float(f1_score(y_test, preds, average="macro"))
        accuracy = float(accuracy_score(y_test, preds))
        brier = float(brier_score_loss(y_test, probs))
        logloss = float(log_loss(y_test, probs, labels=[0, 1]))
        if len(set(y_test.tolist())) >= 2:
            auc = float(roc_auc_score(y_test, probs))
        else:
            auc = 0.5

        per_fold[fold_num] = {
            "macro_f1": macro_f1,
            "accuracy": accuracy,
            "roc_auc": auc,
            "brier": brier,
            "log_loss": logloss,
            "C": best_c,
        }

    oof_df = pd.DataFrame(oof_records)
    return oof_df, per_fold


def bootstrap_cluster_delta(
    y_true: np.ndarray,
    baseline_oof: pd.DataFrame,
    test_oof: pd.DataFrame,
    video_ids: np.ndarray,
    n_rep: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    expected_n_samples: Optional[int] = 391,
) -> Dict[str, Any]:
    """Paired source-video cluster bootstrap evaluation with approximate null-centred test.

    Computes paired delta (candidate - baseline) for:
      - Primary metric: Macro F1
      - Secondary metric: ROC-AUC
    Returns 95% bootstrap percentile confidence intervals, mean delta,
    proportion Delta > 0, and approximate null-centred two-sided bootstrap p-value.
    """
    # TASK 2: Assert pairing integrity before resampling
    for df_name, df in [("baseline_oof", baseline_oof), ("test_oof", test_oof)]:
        for req_col in ["sample_id", "video_id", "y_true", "y_pred", "p_humorous"]:
            if req_col not in df.columns:
                raise ValueError(f"{df_name} missing required column '{req_col}'")
        if df["sample_id"].duplicated().any():
            dups = df["sample_id"][df["sample_id"].duplicated()].tolist()
            raise ValueError(f"Duplicate sample IDs detected in {df_name}: {dups[:5]}")

    if len(baseline_oof) != len(test_oof):
        raise ValueError(
            f"Sample count mismatch: baseline has {len(baseline_oof)}, test has {len(test_oof)}"
        )
    if len(baseline_oof) != len(y_true) or len(video_ids) != len(y_true):
        raise ValueError(
            f"Array length mismatch: baseline={len(baseline_oof)}, y_true={len(y_true)}, video_ids={len(video_ids)}"
        )
    if expected_n_samples is not None and len(baseline_oof) != expected_n_samples:
        raise ValueError(
            f"Cohort size mismatch: expected exactly {expected_n_samples} samples, found {len(baseline_oof)}"
        )

    base_sids = baseline_oof["sample_id"].to_numpy()
    test_sids = test_oof["sample_id"].to_numpy()
    if not np.array_equal(base_sids, test_sids):
        raise ValueError("Baseline and candidate sample_id arrays do not match exactly in content or order")

    base_vids = baseline_oof["video_id"].to_numpy()
    test_vids = test_oof["video_id"].to_numpy()
    if not np.array_equal(base_vids, test_vids):
        raise ValueError("Baseline and candidate video_id arrays do not match exactly in content or order")
    if not np.array_equal(base_vids, np.asarray(video_ids)):
        raise ValueError("OOF video_id array does not match provided video_ids parameter")

    base_y = baseline_oof["y_true"].to_numpy(dtype=int)
    test_y = test_oof["y_true"].to_numpy(dtype=int)
    y_true_arr = np.asarray(y_true, dtype=int)
    if not np.array_equal(base_y, test_y) or not np.array_equal(base_y, y_true_arr):
        raise ValueError("Ground-truth label mismatch between baseline, candidate, or y_true")

    # Observed original predictions
    base_preds = baseline_oof["y_pred"].to_numpy(dtype=int)
    base_probs = baseline_oof["p_humorous"].to_numpy(dtype=float)
    test_preds = test_oof["y_pred"].to_numpy(dtype=int)
    test_probs = test_oof["p_humorous"].to_numpy(dtype=float)

    # Calculate observed delta from the original paired predictions
    observed_f1_base = float(f1_score(y_true_arr, base_preds, average="macro"))
    observed_f1_test = float(f1_score(y_true_arr, test_preds, average="macro"))
    observed_delta_f1 = observed_f1_test - observed_f1_base

    observed_auc_base = float(roc_auc_score(y_true_arr, base_probs))
    observed_auc_test = float(roc_auc_score(y_true_arr, test_probs))
    observed_delta_auc = observed_auc_test - observed_auc_base

    # Resampling setup
    rng = np.random.default_rng(seed)
    unique_videos = np.asarray(sorted(set(video_ids.tolist())))
    indices_by_video = {vid: np.flatnonzero(video_ids == vid) for vid in unique_videos}

    deltas_f1 = []
    deltas_auc = []

    for _ in range(n_rep):
        # 1. Resample video_id clusters with replacement.
        sampled_videos = rng.choice(unique_videos, size=len(unique_videos), replace=True)
        # 2. Preserve repeated cluster draws, including multiplicity.
        sampled_indices = np.concatenate([indices_by_video[vid] for vid in sampled_videos])
        y_boot = y_true_arr[sampled_indices]
        if len(np.unique(y_boot)) < 2:
            continue

        # 3. Resample candidate and baseline using exactly the same cluster draws.
        # 4. Recompute Macro F1 for both models.
        b_f1 = float(f1_score(y_boot, base_preds[sampled_indices], average="macro"))
        t_f1 = float(f1_score(y_boot, test_preds[sampled_indices], average="macro"))
        # 5. Calculate delta_star = candidate_macro_f1 - baseline_macro_f1
        deltas_f1.append(t_f1 - b_f1)

        b_auc = float(roc_auc_score(y_boot, base_probs[sampled_indices]))
        t_auc = float(roc_auc_score(y_boot, test_probs[sampled_indices]))
        deltas_auc.append(t_auc - b_auc)

    deltas_f1_arr = np.asarray(deltas_f1, dtype=np.float64)
    deltas_auc_arr = np.asarray(deltas_auc, dtype=np.float64)

    # 6. Retain existing paired percentile 95% CI
    f1_low, f1_high = np.percentile(deltas_f1_arr, [2.5, 97.5])
    auc_low, auc_high = np.percentile(deltas_auc_arr, [2.5, 97.5])

    # 8. Centre bootstrap differences: centered_error = delta_star - observed_delta
    centered_error_f1 = deltas_f1_arr - observed_delta_f1

    # 9. Calculate approximate null-centred bootstrap p-value:
    # p = (1 + count(abs(centered_error) >= abs(observed_delta))) / (B + 1)
    B = len(deltas_f1_arr)
    n_extreme_f1 = int(np.sum(np.abs(centered_error_f1) >= np.abs(observed_delta_f1)))
    p_f1 = float((1 + n_extreme_f1) / (B + 1))
    p_f1 = min(1.0, max(0.0, p_f1))

    return {
        "macro_f1": {
            "observed_delta": float(observed_delta_f1),
            "mean_delta": float(np.mean(deltas_f1_arr)),
            "ci_95": [float(f1_low), float(f1_high)],
            "proportion_delta_gt_zero": float(np.mean(deltas_f1_arr > 0)),
            "unadjusted_bootstrap_p": float(p_f1),
            "test_type": "approximate_null_centered_bootstrap",
            "b_replicates": int(B),
        },
        "roc_auc": {
            "observed_delta": float(observed_delta_auc),
            "mean_delta": float(np.mean(deltas_auc_arr)),
            "ci_95": [float(auc_low), float(auc_high)],
            "proportion_delta_gt_zero": float(np.mean(deltas_auc_arr > 0)),
        },
    }


def holm_bonferroni_correction(
    primary_p_values: Dict[str, float],
    alpha: float = PRIMARY_ALPHA,
) -> Dict[str, Dict[str, Any]]:
    """Applies Holm-Bonferroni step-down correction across primary hypothesis tests.

    Family of m comparisons: ViT-base, SigLIP-base, DINOv2-small (mean-pooled) vs. Handcrafted baseline.
    Family-wise error rate alpha = 0.05.

    Requirements:
      - Sort the primary comparison p-values in ascending order.
      - Calculate Holm-adjusted p-values: raw_adj = p_val * (m - rank + 1).
      - Maintain monotonicity using the cumulative maximum.
      - Determine significance using adjusted_p <= alpha.
      - Ensure a failed earlier rank prevents rejection at all later ranks.
    """
    sorted_items = sorted(primary_p_values.items(), key=lambda x: x[1])
    m = len(sorted_items)
    results = {}
    running_max_p = 0.0
    step_down_stopped = False

    for rank, (name, p_val) in enumerate(sorted_items, start=1):
        multiplier = m - rank + 1
        raw_adj = p_val * multiplier
        running_max_p = max(running_max_p, raw_adj)
        adj_p = min(1.0, running_max_p)
        threshold = alpha / multiplier

        # Holm step-down stopping rule:
        # Rejection requires adjusted_p <= alpha AND no failure at any earlier rank.
        if adj_p > alpha or p_val > threshold:
            step_down_stopped = True

        significant = (not step_down_stopped) and (adj_p <= alpha)

        results[name] = {
            "rank": rank,
            "unadjusted_p": float(p_val),
            "adjusted_p": float(adj_p),
            "alpha_threshold": float(threshold),
            "significant_after_correction": bool(significant),
        }

    return results


# ---------------------------------------------------------------------------
# Master Evaluation Driver
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate vision encoder ablation experiments (EXP-P2-03)")
    parser.add_argument("--label_csv", required=True, help="CSV with columns sample_id, video_id, y (or canonical OOF)")
    parser.add_argument("--output_dir", required=True, help="Directory to write OOF CSVs and metrics JSON")
    parser.add_argument(
        "--embeddings_dir",
        default="results/phase2_v09/exp_p2_03_vision_ablation",
        help="Directory containing generated SigLIP/DINOv2 embeddings",
    )
    parser.add_argument(
        "--handcrafted_csv",
        default=DEFAULT_HANDCRAFTED_CSV,
        help=f"Path to handcrafted visual features CSV (default: {DEFAULT_HANDCRAFTED_CSV})",
    )
    parser.add_argument(
        "--vit_cache_csv",
        default="results/expanded_540/vit_keyframe_embeddings/embeddings.csv",
        help="Path to cached ViT embeddings CSV",
    )
    args = parser.parse_args()

    label_df = pd.read_csv(args.label_csv)
    # Support 'true_label' mapped to 'y' if passing late_fusion oof_predictions.csv
    if "y" not in label_df.columns and "true_label" in label_df.columns:
        label_df["y"] = label_df["true_label"].apply(lambda v: 1 if v in [1, "humorous"] else 0)

    if not {"sample_id", "video_id", "y"}.issubset(label_df.columns):
        raise ValueError("Label CSV must contain sample_id, video_id, and y (or true_label) columns")

    video_id_list = label_df["video_id"].tolist()
    outer_folds_idx = outer_folds(video_id_list)

    os.makedirs(args.output_dir, exist_ok=True)
    results = {}

    # 1. Handcrafted visual features (re-evaluated baseline)
    handcrafted = load_handcrafted_features(args.handcrafted_csv)
    base_df = merge_features(label_df, handcrafted, name="handcrafted")
    base_oof, base_metrics = evaluate_representation(base_df, outer_folds_idx)
    base_oof_path = Path(args.output_dir) / "handcrafted_oof.csv"
    base_oof.to_csv(base_oof_path, index=False)
    results["handcrafted"] = {
        "metrics": base_metrics,
        "oof_path": str(base_oof_path),
        "overall_macro_f1": float(f1_score(base_oof["y_true"], base_oof["y_pred"], average="macro")),
        "overall_roc_auc": float(roc_auc_score(base_oof["y_true"], base_oof["p_humorous"])),
    }

    # 2. Existing ViT representations (mean, diff, concat)
    for agg in ["mean", "diff", "concat"]:
        try:
            vit_feat = load_vit_embeddings(args.vit_cache_csv, cohort_df=label_df, aggregation=agg)
            key = f"vit_{agg}"
            vit_df = merge_features(label_df, vit_feat, name=key)
            vit_oof, vit_metrics = evaluate_representation(vit_df, outer_folds_idx)
            vit_oof_path = Path(args.output_dir) / f"{key}_oof.csv"
            vit_oof.to_csv(vit_oof_path, index=False)
            results[key] = {
                "metrics": vit_metrics,
                "oof_path": str(vit_oof_path),
                "overall_macro_f1": float(f1_score(vit_oof["y_true"], vit_oof["y_pred"], average="macro")),
                "overall_roc_auc": float(roc_auc_score(vit_oof["y_true"], vit_oof["p_humorous"])),
            }
        except FileNotFoundError:
            pass

    # 3. SigLIP and DINOv2 embeddings (if extracted)
    for model_name in ["siglip", "dinov2"]:
        for agg in ["mean", "diff", "concat"]:
            try:
                emb = load_custom_embeddings(Path(args.embeddings_dir), model_name, agg)
            except FileNotFoundError:
                continue

            key = f"{model_name}_{agg}"
            df = merge_features(label_df, emb, name=key)
            oof_df, metrics = evaluate_representation(df, outer_folds_idx)
            oof_path = Path(args.output_dir) / f"{key}_oof.csv"
            oof_df.to_csv(oof_path, index=False)
            results[key] = {
                "metrics": metrics,
                "oof_path": str(oof_path),
                "overall_macro_f1": float(f1_score(oof_df["y_true"], oof_df["y_pred"], average="macro")),
                "overall_roc_auc": float(roc_auc_score(oof_df["y_true"], oof_df["p_humorous"])),
            }

    # 4. Paired source-video cluster bootstrap against handcrafted baseline
    bootstrap_res = {}
    y_true_arr = base_oof["y_true"].to_numpy()
    vid_arr = base_oof["video_id"].to_numpy()

    for name, info in results.items():
        if name == "handcrafted":
            continue
        test_oof = pd.read_csv(info["oof_path"])
        b_res = bootstrap_cluster_delta(
            y_true=y_true_arr,
            baseline_oof=base_oof,
            test_oof=test_oof,
            video_ids=vid_arr,
            n_rep=BOOTSTRAP_REPLICATES,
            seed=BOOTSTRAP_SEED,
            expected_n_samples=len(label_df),
        )
        bootstrap_res[name] = b_res
        results[name]["bootstrap_comparison"] = b_res

    # 5. Pre-registered Primary Comparisons & Holm-Bonferroni Correction
    # Primary hypothesis family is strictly locked to m = 3: {vit_mean, siglip_mean, dinov2_mean}
    primary_candidates = [k for k in PRIMARY_HYPOTHESIS_FAMILY if k in bootstrap_res]
    primary_p_values = {
        k: bootstrap_res[k]["macro_f1"]["unadjusted_bootstrap_p"]
        for k in primary_candidates
    }

    if primary_p_values:
        holm_results = holm_bonferroni_correction(primary_p_values, alpha=PRIMARY_ALPHA)
    else:
        holm_results = {}

    summary = {
        "experiment": "EXP-P2-03 Vision Encoder Ablation",
        "pre_registered_primary_aggregation": PRIMARY_AGGREGATION,
        "pre_registered_primary_metric": PRIMARY_METRIC,
        "multiple_testing_control": {
            "method": "Holm-Bonferroni step-down correction",
            "family_size": len(PRIMARY_HYPOTHESIS_FAMILY),
            "evaluated_family_comparisons": primary_candidates,
            "locked_family_spec": [
                "1. ViT-base (mean) vs. Handcrafted baseline",
                "2. SigLIP-base (mean) vs. Handcrafted baseline",
                "3. DINOv2-small (mean) vs. Handcrafted baseline",
            ],
            "family_alpha": PRIMARY_ALPHA,
            "test_type": "approximate_null_centered_bootstrap",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "correction_results": holm_results,
            "decision_rule": (
                "A candidate encoder is declared statistically superior to the handcrafted baseline "
                "if and only if its Holm-adjusted bootstrap p-value <= 0.05 and its 95% paired cluster "
                "bootstrap CI strictly excludes zero."
            ),
        },
        "exploratory_aggregations": ["diff", "concat"],
        "results": results,
    }

    summary_path = Path(args.output_dir) / "evaluation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Evaluation completed. Summary written to {summary_path}")


if __name__ == "__main__":
    main()
