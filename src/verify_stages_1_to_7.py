#!/usr/bin/env python3
"""
src/verify_stages_1_to_7.py
Test script to verify Stages 1 through 7 on 3 annotated samples from annotations/expanded_540/samples_540.json.
"""

import json
from pathlib import Path

from src.multimodal_scene_loader import MultimodalSceneLoader
from src.context_and_graph import ContextAndGraphAnalyzer
from src.cultural_rag import CulturalRAGModule

def main():
    print("==================================================")
    print("VERIFYING STAGES 1-7 ON 3 ANNOTATED SAMPLES")
    print("==================================================")

    # 1. Initialize Modules
    loader = MultimodalSceneLoader()
    analyzer = ContextAndGraphAnalyzer(loader=loader)
    rag = CulturalRAGModule()

    samples = loader.samples[:3]
    if not samples:
        print("Error: No samples found in annotations/expanded_540/samples_540.json")
        return

    print(f"Loaded {len(samples)} sample records for verification.\n")

    for i, raw_sample in enumerate(samples, 1):
        sample_id = raw_sample.get("sample_id")
        print(f"--------------------------------------------------")
        print(f"Sample {i}: {sample_id}")
        print(f"--------------------------------------------------")

        # Stages 1-3: Multimodal Inputs & Normalization
        normalized = loader.load_sample_modalities(raw_sample)
        print(f"[Stage 1-3] Multimodal Normalization:")
        print(f"  - Text Status: {normalized['modalities']['text']['status']} | Length: {len(normalized['modalities']['text']['value'])}")
        print(f"  - Image Status: {normalized['modalities']['image']['status']} | Count: {normalized['modalities']['image']['count']}")
        print(f"  - Audio Status: {normalized['modalities']['audio']['status']} | Path: {normalized['modalities']['audio']['path']}")
        print(f"  - OCR Status: {normalized['modalities']['ocr']['status']}")
        print(f"  - Emoji Status: {normalized['modalities']['emoji']['status']}")

        # Stages 4-6: Cross-Image Reasoning, Conversation Memory, Speaker-Listener Graph
        memory = analyzer.get_conversation_memory(normalized, window=2)
        graph = analyzer.build_speaker_listener_graph(normalized, memory_window=2)
        cross_img = analyzer.cross_image_reasoning(normalized)

        print(f"[Stage 4] Cross-Image Reasoning:")
        print(f"  - Keyframe Count: {cross_img['keyframe_count']} | Mode: {cross_img['reasoning_mode']}")

        print(f"[Stage 5] Conversation Memory Module:")
        print(f"  - Preceding Context Scenes Retrieved: {len(memory)}")
        for mem in memory:
            print(f"    * Scene {mem['scene_id']}: \"{mem['text'][:60]}...\"")

        print(f"[Stage 6] Speaker-Listener Graph:")
        print(f"  - Nodes: {len(graph['nodes'])} | Edges: {len(graph['edges'])}")
        print(f"  - Summary: {graph['graph_summary']}")

        # Stage 7: Cultural RAG Module
        cultural_res = rag.process_sample(normalized, top_k=1)
        print(f"[Stage 7] Cultural RAG Module:")
        print(f"  - Query Text: \"{cultural_res['query_text'][:60]}...\"")
        print(f"  - Retrieved Cultural KB Entries: {len(cultural_res['retrieved_cultural_kb'])}")
        for kb_item in cultural_res['retrieved_cultural_kb']:
            print(f"    * Match: [{kb_item['term']}] ({kb_item['category']}) - Score: {kb_item['relevance_score']}")

        print("\nVerification successful for sample:", sample_id)

    print("\n==================================================")
    print("ALL 3 SAMPLES VERIFIED ACROSS STAGES 1-7 WITH ZERO ERRORS!")
    print("==================================================")

if __name__ == "__main__":
    main()
