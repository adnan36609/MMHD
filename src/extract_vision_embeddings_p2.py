import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import pandas as pd

# ---------------------------------------------------------------------------
# Handcrafted Feature Extraction (Exact Phase-I Replication)
# ---------------------------------------------------------------------------

FRAME_FEATURE_NAMES = [
    "red_mean",
    "green_mean",
    "blue_mean",
    "red_std",
    "green_std",
    "blue_std",
    "brightness_mean",
    "brightness_std",
    "saturation_mean",
    "saturation_std",
    "horizontal_gradient",
    "vertical_gradient",
]

HANDCRAFTED_FEATURE_NAMES = [
    f"frame_mean_{name}" for name in FRAME_FEATURE_NAMES
] + [
    f"frame_std_{name}" for name in FRAME_FEATURE_NAMES
]


def extract_frame_features(path: Union[str, Path]) -> np.ndarray:
    from PIL import Image

    """Calculate simple visual descriptors for one keyframe.
    Matches src/compare_multimodal_540.py:extract_frame_features exactly.
    """
    path_obj = Path(path)
    if not path_obj.is_file():
        raise FileNotFoundError(f"Keyframe file not found: {path_obj}")
    with Image.open(path_obj) as image:
        image = image.convert("RGB").resize((96, 96))
        rgb = np.asarray(image, dtype=np.float32) / 255.0
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    brightness = 0.299 * red + 0.587 * green + 0.114 * blue
    maximum = np.max(rgb, axis=2)
    minimum = np.min(rgb, axis=2)
    saturation = (maximum - minimum) / (maximum + 1e-6)
    horizontal_gradient = np.abs(np.diff(brightness, axis=1))
    vertical_gradient = np.abs(np.diff(brightness, axis=0))
    descriptors = np.asarray([
        np.mean(red),
        np.mean(green),
        np.mean(blue),
        np.std(red),
        np.std(green),
        np.std(blue),
        np.mean(brightness),
        np.std(brightness),
        np.mean(saturation),
        np.std(saturation),
        np.mean(horizontal_gradient),
        np.mean(vertical_gradient),
    ], dtype=np.float64)
    if not np.all(np.isfinite(descriptors)):
        raise ValueError(f"Non-finite frame descriptors extracted from {path_obj}")
    return descriptors


def extract_handcrafted_features(image_paths: List[Union[str, Path]]) -> np.ndarray:
    """Aggregate visual descriptors over keyframes using mean and std.
    Returns exactly 24 finite dimensions.
    """
    if len(image_paths) != 2:
        raise ValueError(f"Expected exactly 2 keyframes, got {len(image_paths)}")
    frame_features = [extract_frame_features(p) for p in image_paths]
    matrix = np.vstack(frame_features)
    means = np.mean(matrix, axis=0)
    variations = np.std(matrix, axis=0)
    features = np.concatenate([means, variations])
    if len(features) != 24:
        raise ValueError(f"Expected 24 handcrafted features, got {len(features)}")
    if not np.all(np.isfinite(features)):
        raise ValueError("Non-finite values encountered in handcrafted visual features")
    return features

# ---------------------------------------------------------------------------
# Cohort & Metadata Loading
# ---------------------------------------------------------------------------

def load_samples(
    sample_json_path: Union[str, Path],
    cohort_csv_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Load and validate sample metadata with strict cohort filtering and asset checks.
    - Reads sample definitions from sample_json_path (supporting image_paths and keyframes).
    - If cohort_csv_path is provided, filters strictly to canonical sample IDs in exact order.
    - Validates presence of exactly 2 keyframes per sample.
    - Asserts that all keyframe files exist on disk and can be verified.
    - Preserves sample_id and video_id mappings.
    """
    sample_json_path = Path(sample_json_path)
    if not sample_json_path.is_file():
        raise FileNotFoundError(f"Sample JSON file not found: {sample_json_path}")
    with sample_json_path.open("r", encoding="utf-8-sig") as f:
        all_samples = json.load(f)
    # Detect duplicate sample_ids
    seen_ids = set()
    sample_by_id: Dict[str, Dict[str, Any]] = {}
    for s in all_samples:
        sid = s.get("sample_id")
        if not sid:
            raise ValueError("Sample record missing 'sample_id'")
        if sid in seen_ids:
            raise ValueError(f"Duplicate sample_id in sample JSON: {sid}")
        seen_ids.add(sid)
        sample_by_id[sid] = s
    # Cohort filtering
    if cohort_csv_path is not None:
        cohort_csv_path = Path(cohort_csv_path)
        if not cohort_csv_path.is_file():
            raise FileNotFoundError(f"Cohort CSV not found: {cohort_csv_path}")
        cohort_df = pd.read_csv(cohort_csv_path)
        if "sample_id" not in cohort_df.columns:
            raise ValueError("Cohort CSV missing required 'sample_id' column")
        if cohort_df["sample_id"].duplicated().any():
            dups = cohort_df["sample_id"][cohort_df["sample_id"].duplicated()].tolist()
            raise ValueError(f"Duplicate sample_ids in cohort CSV: {dups[:5]}")
        canonical_ids = cohort_df["sample_id"].tolist()
        missing_from_json = set(canonical_ids) - set(sample_by_id.keys())
        if missing_from_json:
            raise ValueError(
                f"Cohort samples missing from sample JSON ({len(missing_from_json)} total): "
                f"{sorted(list(missing_from_json))[:5]}"
            )
        # Validate video_id alignment if present
        if "video_id" in cohort_df.columns:
            cohort_vid_map = dict(zip(cohort_df["sample_id"], cohort_df["video_id"]))
            for sid in canonical_ids:
                json_vid = sample_by_id[sid].get("video_id")
                cohort_vid = cohort_vid_map[sid]
                if str(json_vid) != str(cohort_vid):
                    raise ValueError(
                        f"video_id mismatch for sample '{sid}': JSON='{json_vid}', cohort='{cohort_vid}'"
                    )
        target_samples = [sample_by_id[sid] for sid in canonical_ids]
    else:
        target_samples = all_samples
    # Asset existence and keyframe count validation
    validated_samples: List[Dict[str, Any]] = []
    for s in target_samples:
        sid = s["sample_id"]
        vid = s.get("video_id")
        if not vid:
            raise ValueError(f"Sample '{sid}' missing video_id")
        paths = s.get("image_paths") or s.get("keyframes")
        if not paths or not isinstance(paths, list):
            raise ValueError(f"Sample '{sid}' has missing or non-list keyframe paths")
        if len(paths) != 2:
            raise ValueError(f"Sample '{sid}' must have exactly 2 keyframe paths, found {len(paths)}")
        for fp in paths:
            path_obj = Path(fp)
            if not path_obj.is_file():
                raise FileNotFoundError(f"Keyframe file not found for sample '{sid}': {fp}")
        validated_samples.append({
            "sample_id": sid,
            "video_id": vid,
            "image_paths": [str(Path(p)) for p in paths],
        })
    return validated_samples

# ---------------------------------------------------------------------------
# Pretrained Model Processor & Embedding Extraction
# ---------------------------------------------------------------------------

def get_processor_and_model(model_name: str):
    """Return (processor, model) for pretrained vision backbones.
    Validation is performed before importing heavy dependencies so tests and
    CLI invocations fail quickly on bad arguments without importing torch.
    """
    if model_name not in {"siglip", "dinov2"}:
        raise ValueError(f"Unsupported model: '{model_name}'. Choose 'siglip' or 'dinov2'")
    from transformers import AutoImageProcessor, AutoModel
    if model_name == "siglip":
        processor = AutoImageProcessor.from_pretrained("google/siglip-base-patch16-224")
        model = AutoModel.from_pretrained("google/siglip-base-patch16-224")
    elif model_name == "dinov2":
        processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
        model = AutoModel.from_pretrained("facebook/dinov2-small")
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    model.eval()
    return processor, model


def extract_embeddings(
    samples: List[Dict[str, Any]],
    model_name: str,
    aggregation: str = "mean",
) -> pd.DataFrame:
    # Lazy import of Pillow – only needed for image loading in pretrained models
    from PIL import Image
    # Lazy import of torch – required for pretrained model inference
    import torch
    """Extract visual representations for all validated samples.
    - model_name == 'handcrafted': extracts 24-dim statistics, returns DataFrame.
    - model_name in {'siglip', 'dinov2'}: extracts pretrained embeddings with aggregation.
    """
    if model_name == "handcrafted":
        rows = []
        for s in samples:
            feats = extract_handcrafted_features(s["image_paths"])
            row_dict: Dict[str, Any] = {
                "sample_id": s["sample_id"],
                "video_id": s["video_id"],
            }
            for col_name, val in zip(HANDCRAFTED_FEATURE_NAMES, feats):
                row_dict[col_name] = float(val)
            rows.append(row_dict)
        return pd.DataFrame(rows)

    # Pretrained representations
    processor, model = get_processor_and_model(model_name)
    rows = []
    for s in samples:
        sample_id = s["sample_id"]
        video_id = s["video_id"]
        frame_paths = [Path(p) for p in s["image_paths"]]
        images = []
        for fp in frame_paths:
            if not fp.is_file():
                raise FileNotFoundError(f"Keyframe not found: {fp}")
            images.append(Image.open(fp).convert("RGB"))
        inputs = processor(images=images, return_tensors="pt")
        with torch.no_grad():
            if model_name == "siglip":
                vision_outputs = model.get_image_features(**inputs)
                vecs = vision_outputs.pooler_output  # (2, 768)
            elif model_name == "dinov2":
                outputs = model(**inputs)
                vecs = outputs.last_hidden_state[:, 0, :]  # (2, 384)
            else:
                raise ValueError(f"Unsupported model: {model_name}")
        vecs = vecs.cpu().numpy().astype(np.float32)
        if aggregation == "mean":
            agg_vec = (vecs[0] + vecs[1]) / 2.0
        elif aggregation == "diff":
            agg_vec = np.abs(vecs[1] - vecs[0])
        elif aggregation == "concat":
            agg_vec = np.concatenate([vecs[0], vecs[1]])
        else:
            raise ValueError(f"Unsupported aggregation: {aggregation}")
        if not np.all(np.isfinite(agg_vec)):
            raise ValueError(f"Non-finite embedding vector extracted for sample '{sample_id}'")
        rows.append({
            "sample_id": sample_id,
            "video_id": video_id,
            "embedding_0": json.dumps(vecs[0].tolist()),
            "embedding_1": json.dumps(vecs[1].tolist()),
            "embedding": json.dumps(agg_vec.tolist()),
        })
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract visual representations for EXP-P2-03 Vision Encoder Ablation"
    )
    parser.add_argument(
        "--samples_json",
        required=True,
        help="Path to sample definitions JSON (e.g., annotations/expanded_540/samples_540.json)",
    )
    parser.add_argument(
        "--cohort_csv",
        default=None,
        help="Path to canonical cohort OOF CSV (e.g., results/expanded_540/late_fusion/oof_predictions.csv)",
    )
    parser.add_argument(
        "--model",
        choices=["handcrafted", "siglip", "dinov2"],
        required=True,
        help="Model representation to extract",
    )
    parser.add_argument(
        "--aggregation",
        choices=["mean", "diff", "concat"],
        default="mean",
        help="Temporal keyframe aggregation strategy (default: mean)",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory where output CSV will be written",
    )
    args = parser.parse_args()

        # Validate the model before loading heavy dependencies.
    if args.model not in {"handcrafted", "siglip", "dinov2"}:
        parser.error(f"Unsupported model: {args.model}")

    # Initialize Torch before sample loading for pretrained models.
    # Handcrafted extraction remains independent of Torch.
    if args.model in {"siglip", "dinov2"}:
        import torch

    print(f"Loading and validating samples from {args.samples_json}...")
    samples = load_samples(args.samples_json, cohort_csv_path=args.cohort_csv)
    print(f"Validated {len(samples)} samples with 2 keyframes each.")
    print(f"Extracting features for model='{args.model}' (aggregation='{args.aggregation}')...")
    df = extract_embeddings(samples, model_name=args.model, aggregation=args.aggregation)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.model == "handcrafted":
        out_path = output_dir / "handcrafted.csv"
    else:
        out_path = output_dir / f"{args.model}_{args.aggregation}_embeddings.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} feature records to {out_path}")

if __name__ == "__main__":
    main()
