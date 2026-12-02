#!/usr/bin/env python3
"""
src/multimodal_scene_loader.py
Stages 1-3: Unified Multimodal Scene Loader & Modality Normalizer.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional, List

ANNOTATIONS_SAMPLES_FILE = Path("annotations/expanded_540/samples_540.json")

def load_all_annotated_samples() -> List[Dict[str, Any]]:
    if not ANNOTATIONS_SAMPLES_FILE.exists():
        raise FileNotFoundError(f"Annotated samples file not found at {ANNOTATIONS_SAMPLES_FILE}")
    with open(ANNOTATIONS_SAMPLES_FILE, "r", encoding="utf-8-sig") as f:
        return json.load(f)

def load_video_dataset_map(video_id: str) -> Dict[str, Any]:
    dataset_path = Path("sample_clips") / video_id / "dataset.json"
    if not dataset_path.exists():
        return {}
    with open(dataset_path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    scene_map = {}
    # dataset.json can be a dict with "scenes": [...] or directly a list of scenes
    scenes_list = data.get("scenes", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    for record in scenes_list:
        s_id = record.get("sample_id")
        src_scene = record.get("scene_id") or record.get("source_scene")
        if s_id: scene_map[s_id] = record
        if src_scene: scene_map[src_scene] = record
    return scene_map

class MultimodalSceneLoader:
    def __init__(self, samples_json_path: str = "annotations/expanded_540/samples_540.json"):
        self.samples_path = Path(samples_json_path)
        self.samples = load_all_annotated_samples() if self.samples_path.exists() else []
        self._video_cache: Dict[str, Dict[str, Any]] = {}

    def get_sample_by_id(self, sample_id: str) -> Optional[Dict[str, Any]]:
        for s in self.samples:
            if s.get("sample_id") == sample_id:
                return self.load_sample_modalities(s)
        return None

    def load_sample_modalities(self, sample_record: Dict[str, Any]) -> Dict[str, Any]:
        sample_id = sample_record.get("sample_id")
        video_id = sample_record.get("video_id")
        
        if video_id and video_id not in self._video_cache:
            self._video_cache[video_id] = load_video_dataset_map(video_id)
        
        video_map = self._video_cache.get(video_id, {})
        full_record = video_map.get(sample_id) or video_map.get(sample_record.get("source_scene"), {})

        text_val = sample_record.get("text") or full_record.get("text")
        if isinstance(text_val, dict):
            text_status = text_val.get("status", "success" if text_val.get("value") else "missing")
            text_content = text_val.get("value", "")
        else:
            text_content = str(text_val or "")
            text_status = "success" if text_content.strip() else "missing"

        image_paths = sample_record.get("image_paths") or full_record.get("image_paths") or []
        validated_images = []
        for img_p in image_paths:
            p = Path(img_p)
            if p.exists(): validated_images.append(str(p))
            else:
                alt_p = Path("c:/Users/adnan/Desktop/MMHD") / img_p
                if alt_p.exists(): validated_images.append(str(alt_p))

        image_status = "success" if len(validated_images) > 0 else "missing"

        audio_path = sample_record.get("audio_path") or full_record.get("audio_path")
        audio_validated, audio_status = None, "missing"
        if audio_path:
            ap = Path(audio_path)
            if ap.exists(): audio_validated, audio_status = str(ap), "success"
            else:
                alt_ap = Path("c:/Users/adnan/Desktop/MMHD") / audio_path
                if alt_ap.exists(): audio_validated, audio_status = str(alt_ap), "success"

        ocr_data = full_record.get("modalities", {}).get("ocr", {}) if isinstance(full_record, dict) else {}
        ocr_text = ocr_data.get("value", "") if isinstance(ocr_data, dict) else str(ocr_data or "")
        ocr_status = ocr_data.get("status", "success" if ocr_text.strip() else "missing") if isinstance(ocr_data, dict) else ("success" if ocr_text else "missing")

        emoji_data = full_record.get("modalities", {}).get("emoji", {}) if isinstance(full_record, dict) else {}
        emoji_value = emoji_data.get("value", []) if isinstance(emoji_data, dict) else []
        emoji_status = emoji_data.get("status", "success" if emoji_value else "missing") if isinstance(emoji_data, dict) else ("success" if emoji_value else "missing")

        return {
            "sample_id": sample_id,
            "video_id": video_id,
            "source_scene": sample_record.get("source_scene") or (full_record.get("source_scene") if isinstance(full_record, dict) else None),
            "start_seconds": sample_record.get("start_seconds") or (full_record.get("start_seconds", 0.0) if isinstance(full_record, dict) else 0.0),
            "end_seconds": sample_record.get("end_seconds") or (full_record.get("end_seconds", 0.0) if isinstance(full_record, dict) else 0.0),
            "modalities": {
                "text": {"status": text_status, "value": text_content},
                "image": {"status": image_status, "paths": validated_images, "count": len(validated_images)},
                "audio": {"status": audio_status, "path": audio_validated},
                "ocr": {"status": ocr_status, "value": ocr_text},
                "emoji": {"status": emoji_status, "value": emoji_value}
            },
            "availability": {
                "has_text": bool(text_content.strip()),
                "has_images": len(validated_images) > 0,
                "has_audio": audio_validated is not None,
                "has_ocr": bool(ocr_text.strip()),
                "has_emoji": bool(emoji_value)
            }
        }

