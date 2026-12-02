#!/usr/bin/env python3
"""
src/context_and_graph.py
Stages 4-6: Conversation Memory, Speaker-Listener Interaction Graph, and Cross-Image Reasoning.
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from src.multimodal_scene_loader import MultimodalSceneLoader

class ContextAndGraphAnalyzer:
    def __init__(self, loader: Optional[MultimodalSceneLoader] = None):
        self.loader = loader or MultimodalSceneLoader()

    def scene_number(self, value: str) -> int:
        if not value: return 0
        cleaned = "".join(filter(str.isdigit, str(value).split("-")[-1]))
        return int(cleaned) if cleaned else 0

    def get_conversation_memory(self, sample_record: Dict[str, Any], window: int = 3) -> List[Dict[str, Any]]:
        video_id = sample_record.get("video_id")
        source_scene = sample_record.get("source_scene") or sample_record.get("sample_id")
        if not video_id: return []

        dataset_path = Path("sample_clips") / video_id / "dataset.json"
        if not dataset_path.exists(): return []

        with open(dataset_path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)

        scenes_list = data.get("scenes", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
        scenes = sorted(scenes_list, key=lambda x: self.scene_number(x.get("scene_id") or x.get("source_scene")))
        target_num = self.scene_number(source_scene)
        preceding = [s for s in scenes if 0 < self.scene_number(s.get("scene_id") or s.get("source_scene")) < target_num]
        recent_preceding = preceding[-window:] if len(preceding) > window else preceding
        
        memory_records = []
        for p in recent_preceding:
            p_text = p.get("text", "")
            if isinstance(p_text, dict): p_text = p_text.get("value", "")
            memory_records.append({
                "scene_id": p.get("scene_id") or p.get("source_scene"),
                "sample_id": p.get("sample_id"),
                "text": p_text,
                "start_seconds": p.get("start_seconds"),
                "end_seconds": p.get("end_seconds")
            })
        return memory_records

    def build_speaker_listener_graph(self, sample_record: Dict[str, Any], memory_window: int = 3) -> Dict[str, Any]:
        memory = self.get_conversation_memory(sample_record, window=memory_window)
        current_scene_id = sample_record.get("source_scene") or sample_record.get("sample_id")
        current_text = sample_record.get("modalities", {}).get("text", {}).get("value") or sample_record.get("text", "")

        nodes, edges = [], []
        for idx, mem in enumerate(memory):
            node_id = f"turn_{mem.get('scene_id') or idx}"
            nodes.append({"id": node_id, "role": "speaker" if idx % 2 == 0 else "listener", "scene_id": mem.get("scene_id"), "text": mem.get("text", "")})
            if idx > 0:
                edges.append({"source": f"turn_{memory[idx-1].get('scene_id') or idx-1}", "target": node_id, "relation": "conversational_turn"})

        current_node_id = f"turn_{current_scene_id}"
        nodes.append({"id": current_node_id, "role": "speaker", "scene_id": current_scene_id, "text": current_text})
        if nodes and len(nodes) > 1:
            edges.append({"source": nodes[-2]["id"], "target": current_node_id, "relation": "speaker_listener_response"})

        return {"nodes": nodes, "edges": edges, "graph_summary": f"Constructed graph with {len(nodes)} nodes and {len(edges)} directed edges."}

    def cross_image_reasoning(self, sample_record: Dict[str, Any]) -> Dict[str, Any]:
        images = sample_record.get("modalities", {}).get("image", {}).get("paths", [])
        has_two_frames = len(images) >= 2
        return {
            "has_multiple_keyframes": has_two_frames,
            "keyframe_count": len(images),
            "keyframes": images,
            "reasoning_mode": "keyframe_pair_temporal_comparison" if has_two_frames else "single_keyframe_or_missing",
            "status": "success" if images else "missing"
        }

    def process_sample(self, sample_record: Dict[str, Any]) -> Dict[str, Any]:
        normalized = self.loader.load_sample_modalities(sample_record) if "modalities" not in sample_record else sample_record
        return {
            "sample_id": normalized.get("sample_id"),
            "conversation_memory": self.get_conversation_memory(normalized),
            "speaker_listener_graph": self.build_speaker_listener_graph(normalized),
            "cross_image_reasoning": self.cross_image_reasoning(normalized)
        }

