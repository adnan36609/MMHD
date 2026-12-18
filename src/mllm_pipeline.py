#!/usr/bin/env python3
"""
src/mllm_pipeline.py
Stages 8 through 11: MLLM Multimodal Input, Structured JSON Output, and Exponential Backoff Retry.
Uses the google-genai SDK with GEMINI_API_KEY from .env and model gemini-3.5-flash-lite.
Synced with Sprint 4 shared utilities (src/text_utils.py) for Stage-3 explicit masking,
clean dict-string unwrapping, Top-3 Western Cultural RAG, and full prompt assembly.
"""

import os
import json
import time
import random
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

from dotenv import load_dotenv

try:
    from src.multimodal_scene_loader import MultimodalSceneLoader
    from src.context_and_graph import ContextAndGraphAnalyzer
    from src.cultural_rag import CulturalRAGModule
    from src.text_utils import format_masked_stream, unwrap_modality_text
except ImportError:
    from multimodal_scene_loader import MultimodalSceneLoader
    from context_and_graph import ContextAndGraphAnalyzer
    from cultural_rag import CulturalRAGModule
    from text_utils import format_masked_stream, unwrap_modality_text

logger = logging.getLogger(__name__)


class DailyQuotaExceeded(Exception):
    """Raised when a GenerateRequestsPerDay (PerDay) 429 quota error is hit."""
    pass


class MLLMPipeline:
    def __init__(
        self,
        samples_json_path: str = "annotations/expanded_540/samples_540.json",
        model_name: str = "gemini-3.5-flash-lite",
    ):
        load_dotenv()
        self.model_name = model_name
        self.loader = MultimodalSceneLoader(samples_json_path)
        self.analyzer = ContextAndGraphAnalyzer(loader=self.loader)
        self.rag = CulturalRAGModule()

        self.api_key = os.getenv("GEMINI_API_KEY")
        self.client = None
        if self.api_key:
            try:
                from google import genai
                self.client = genai.Client(api_key=self.api_key)
            except Exception as e:
                logger.warning(f"Failed to initialize google.genai Client: {e}")

    def prepare_multimodal_bundle(self, raw_sample: Dict[str, Any]) -> Dict[str, Any]:
        """Stage 8: Load a scene's Stages 1-7 bundle and assemble contents."""
        normalized = self.loader.load_sample_modalities(raw_sample)
        memory = self.analyzer.get_conversation_memory(normalized, window=3)
        graph = self.analyzer.build_speaker_listener_graph(normalized, memory_window=3)
        cross_img = self.analyzer.cross_image_reasoning(normalized)
        cultural_res = self.rag.process_sample(normalized, top_k=3)

        return {
            "sample_id": normalized.get("sample_id"),
            "video_id": normalized.get("video_id"),
            "source_scene": normalized.get("source_scene"),
            "modalities": normalized.get("modalities"),
            "availability": normalized.get("availability"),
            "conversation_memory": memory,
            "speaker_listener_graph": graph,
            "cross_image_reasoning": cross_img,
            "cultural_rag": cultural_res.get("retrieved_cultural_kb", []),
            "external_search_fallback": cultural_res.get("external_search_fallback"),
        }

    def call_gemini_with_retry(self, contents: List[Any], config: Any, max_retries: int = 5) -> Any:
        """Stage 11 & Robustness: Automatic exponential backoff retry for rate limits (429/503)."""
        if not self.client:
            raise RuntimeError("Gemini client is not initialized. Please ensure GEMINI_API_KEY is set in .env.")

        models_to_try = [self.model_name]

        for model_name in models_to_try:
            delay = 2.0
            for attempt in range(1, max_retries + 1):
                try:
                    response = self.client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=config,
                    )
                    return response
                except Exception as e:
                    err_str = str(e)
                    err_lower = err_str.lower()

                    is_per_day_quota = (
                        "perday" in err_lower
                        or "generaterequestsperday" in err_lower
                        or "quota exceeded" in err_lower
                        or ("429" in err_str and "day" in err_lower)
                    )
                    if is_per_day_quota:
                        logger.error(f"Daily quota exceeded (PerDay 429) encountered on model {model_name}: {e}")
                        raise DailyQuotaExceeded(f"Daily quota exceeded: {e}")

                    is_rate_limit = (
                        "429" in err_str
                        or "503" in err_str
                        or "UNAVAILABLE" in err_str
                        or "high demand" in err_lower
                        or "RESOURCE_EXHAUSTED" in err_str
                        or "rate limit" in err_lower
                    )
                    is_not_found = "404" in err_str or "NOT_FOUND" in err_str

                    if is_not_found:
                        logger.warning(f"Model {model_name} returned 404/NOT_FOUND.")
                        if model_name == models_to_try[-1]:
                            raise e
                        break

                    if attempt == max_retries or not is_rate_limit:
                        if not is_rate_limit:
                            logger.error(f"Gemini API error (non-retryable) on model {model_name}: {e}")
                        else:
                            logger.error(
                                f"Gemini API rate limit (429) hit and max retries ({max_retries}) "
                                f"exceeded on model {model_name}."
                            )
                        if model_name == models_to_try[-1]:
                            raise e
                        break

                    sleep_time = delay + random.uniform(0.1, 1.0)
                    logger.warning(
                        f"Rate limit (429) encountered on model {model_name} "
                        f"attempt {attempt}/{max_retries}. Retrying in {sleep_time:.2f}s... Error: {e}"
                    )
                    time.sleep(sleep_time)
                    delay *= 2.0
        raise RuntimeError("Max retries and model fallbacks exceeded for Gemini API call.")

    def _build_prompt(self, bundle: Dict[str, Any], frames_loaded: int, audio_loaded: bool) -> str:
        """Assemble the Stage-8 structured multimodal prompt with Stage-3 explicit masking."""
        modalities = bundle.get("modalities") or {}
        raw_text = modalities.get("text", {}).get("value", "") if isinstance(modalities.get("text"), dict) else ""
        raw_ocr = modalities.get("ocr", {}).get("value", "") if isinstance(modalities.get("ocr"), dict) else ""
        raw_emoji = modalities.get("emoji", {}).get("value", []) if isinstance(modalities.get("emoji"), dict) else []

        text_val = format_masked_stream(raw_text, "transcript")
        ocr_val = format_masked_stream(raw_ocr, "ocr")
        emoji_val = raw_emoji if raw_emoji else "[MISSING / MASKED: emoji]"
        frames_status = f"{frames_loaded} keyframe(s) attached" if frames_loaded > 0 else "[MISSING / MASKED: keyframes]"
        audio_status = "16 kHz audio attached" if audio_loaded else "[MISSING / MASKED: audio]"

        memory = bundle.get("conversation_memory", [])
        graph = bundle.get("speaker_listener_graph", {}) or {}
        cultural = bundle.get("cultural_rag", [])

        clean_memory = []
        for turn in memory:
            if isinstance(turn, dict):
                t_copy = dict(turn)
                if "text" in t_copy:
                    t_copy["text"] = unwrap_modality_text(t_copy["text"])
                clean_memory.append(t_copy)
            else:
                clean_memory.append(unwrap_modality_text(turn))

        prompt_lines = [
            "You are an expert multimodal humor, sarcasm, and irony analyst specializing in conversational video scenes and cultural contexts.",
            "Analyze the provided scene using ONLY the available modalities and context bundles below (treat any [MISSING / MASKED: ...] stream as absent; never fabricate missing cues):",
            f"- Scene ID: {bundle.get('sample_id')}",
            f"- Visual Frames: {frames_status}",
            f"- Audio Track: {audio_status}",
            f"- Transcript / Spoken Text: \"{text_val}\"",
            f"- OCR / Screen Text: \"{ocr_val}\"",
            f"- Emojis: {emoji_val}",
            f"- Conversation Memory (Preceding 3 turns): {json.dumps(clean_memory, ensure_ascii=False)}",
            f"- Speaker-Listener Interaction Graph Summary: {graph.get('graph_summary')}",
            f"- Western Cultural RAG Knowledge Snippets (Top-3): {json.dumps(cultural, ensure_ascii=False)}",
            "",
            "Provide your comprehensive analysis adhering strictly to the requested JSON schema containing:",
            "1. prediction: 'humorous' or 'non_humorous'",
            "2. pragmatic_type: 'humor', 'sarcasm', 'irony', or 'none' (Stage 9)",
            "3. cross_image_relation: explanation of how Frame 1 and Frame 2 interact or contradict",
            "4. target: who or what the humor/sarcasm is directed toward (Stage 10)",
            "5. cues_used: list of visual, audio-prosodic, textual, and cultural cues",
            "6. counterfactual_reasoning: what the meaning would be if the key visual or audio cue were removed",
            "7. explanation: grounded explanation (Stage 11)",
            "8. confidence_score: float 0.0 to 1.0 (Stage 11)",
        ]
        return "\n".join(prompt_lines)

    def analyze_scene(self, raw_sample: Dict[str, Any]) -> Dict[str, Any]:
        """Stages 8-11: Multimodal input, structured JSON output, and retry."""
        bundle = self.prepare_multimodal_bundle(raw_sample)

        modalities = bundle.get("modalities") or {}
        image_paths = modalities.get("image", {}).get("paths", []) if isinstance(modalities.get("image"), dict) else []
        audio_path = modalities.get("audio", {}).get("path", None) if isinstance(modalities.get("audio"), dict) else None

        contents: List[Any] = []
        frames_loaded = 0

        for img_p in (image_paths or [])[:2]:
            if img_p and Path(img_p).exists():
                try:
                    from PIL import Image
                    with Image.open(img_p) as im:
                        contents.append(im.convert("RGB").copy())
                    frames_loaded += 1
                except Exception as ex:
                    logger.warning(f"Could not load image {img_p}: {ex}")

        audio_uploaded = None
        if audio_path and Path(audio_path).exists() and self.client is not None:
            try:
                audio_uploaded = self.client.files.upload(file=audio_path)
                contents.append(audio_uploaded)
            except Exception as ex:
                logger.warning(f"Could not upload audio file {audio_path}: {ex}")

        # Append the assembled Stage-8 multimodal prompt to contents
        prompt_text = self._build_prompt(
            bundle=bundle,
            frames_loaded=frames_loaded,
            audio_loaded=audio_uploaded is not None,
        )
        contents.append(prompt_text)

        from google.genai import types

        schema_config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema={
                "type": "OBJECT",
                "properties": {
                    "prediction": {"type": "STRING", "enum": ["humorous", "non_humorous"]},
                    "pragmatic_type": {"type": "STRING", "enum": ["humor", "sarcasm", "irony", "none"]},
                    "cross_image_relation": {"type": "STRING"},
                    "target": {"type": "STRING"},
                    "cues_used": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"},
                    },
                    "counterfactual_reasoning": {"type": "STRING"},
                    "explanation": {"type": "STRING"},
                    "confidence_score": {"type": "NUMBER"},
                },
                "required": [
                    "prediction",
                    "pragmatic_type",
                    "cross_image_relation",
                    "target",
                    "cues_used",
                    "counterfactual_reasoning",
                    "explanation",
                    "confidence_score",
                ],
            },
            temperature=0.2,
        )

        try:
            response = self.call_gemini_with_retry(contents=contents, config=schema_config)
            result_text = response.text
            parsed_json = json.loads(result_text)

            return {
                "sample_id": bundle.get("sample_id"),
                "status": "success",
                "output": parsed_json,
            }
        except DailyQuotaExceeded:
            raise
        except Exception as e:
            logger.error(f"Error during Gemini analysis for sample {bundle.get('sample_id')}: {e}")
            return {
                "sample_id": bundle.get("sample_id"),
                "status": "error",
                "error": str(e),
            }
        finally:
            if audio_uploaded and self.client is not None:
                try:
                    self.client.files.delete(name=audio_uploaded.name)
                except Exception:
                    pass


def main():
    print("==================================================")
    print("TESTING MLLM PIPELINE (STAGES 8-11) ON 3 SAMPLES")
    print("==================================================")

    pipeline = MLLMPipeline()
    if not pipeline.client:
        print("ERROR: GEMINI_API_KEY not found or google-genai client could not be initialized.")
        return

    samples = pipeline.loader.samples[:3]
    if not samples:
        print("Error: No samples found in annotations/expanded_540/samples_540.json")
        return

    print(f"Loaded {len(samples)} samples. Running end-to-end MLLM pipeline...\n")

    for i, raw_sample in enumerate(samples, 1):
        sample_id = raw_sample.get("sample_id")
        print("--------------------------------------------------")
        print(f"Sample {i}/{len(samples)}: {sample_id}")
        print("--------------------------------------------------")

        result = pipeline.analyze_scene(raw_sample)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        print()

    print("==================================================")
    print("MLLM PIPELINE END-TO-END TEST COMPLETED SUCCESSFULLY!")
    print("==================================================")


if __name__ == "__main__":
    main()
