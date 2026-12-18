#!/usr/bin/env python3
"""
src/cultural_rag.py
Stage 7: Cultural RAG Module for MMHD.
Uses clean dict-string unwrapping (src/text_utils.py) and sublinear TF-IDF
cosine retrieval over the 5,125-entry Western Cultural Knowledge Base.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional

try:
    from src.text_utils import build_clean_rag_query, unwrap_modality_text
except ImportError:
    from text_utils import build_clean_rag_query, unwrap_modality_text

WESTERN_KB_PATH = Path("data/western_cultural_kb.json")
LEGACY_KB_PATH = Path("data/indian_cultural_kb.json")
KB_PATH = WESTERN_KB_PATH if WESTERN_KB_PATH.exists() else LEGACY_KB_PATH


class CulturalRAGModule:
    def __init__(self, kb_file: Optional[str] = None):
        if kb_file is not None:
            self.kb_path = Path(kb_file)
        else:
            self.kb_path = WESTERN_KB_PATH if WESTERN_KB_PATH.exists() else LEGACY_KB_PATH
        self.kb_data = self._load_kb()
        self.vectorizer = None
        self.tfidf_matrix = None
        self._init_retriever()

    def _load_kb(self) -> Dict[str, Any]:
        if not self.kb_path.exists():
            return {"entries": []}
        with open(self.kb_path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if isinstance(data, list):
            return {"entries": data}
        return data

    def _init_retriever(self):
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            entries = self.kb_data.get("entries", [])
            if entries:
                corpus = [
                    f"{e.get('term', '')} {e.get('category', '')} {e.get('explanation', '')}"
                    for e in entries
                ]
                self.vectorizer = TfidfVectorizer(
                    ngram_range=(1, 2),
                    stop_words="english",
                    sublinear_tf=True,
                )
                self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        except Exception:
            # Fallback pure python retriever if sklearn fails due to numpy version mismatch
            self.vectorizer = None
            self.tfidf_matrix = None

    def retrieve_context(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        clean_query = unwrap_modality_text(query)
        entries = self.kb_data.get("entries", [])
        if not entries or not clean_query:
            return []

        # If sklearn/numpy retriever is initialized, use it
        if self.vectorizer is not None and self.tfidf_matrix is not None:
            try:
                from sklearn.metrics.pairwise import cosine_similarity
                query_vec = self.vectorizer.transform([clean_query])
                scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
                ranked_indices = scores.argsort()[::-1]
                results = []
                for idx in ranked_indices[:top_k]:
                    score = float(scores[idx])
                    if score > 0.0:
                        entry = entries[idx].copy()
                        entry["relevance_score"] = round(score, 4)
                        results.append(entry)
                if results:
                    return results
            except Exception:
                pass

        # Fallback keyword overlap retriever (guaranteed zero dependency failure)
        query_words = set(clean_query.lower().split())
        scored_entries = []
        for e in entries:
            text_bag = f"{e.get('term', '')} {e.get('category', '')} {e.get('explanation', '')}".lower()
            overlap = sum(1 for w in query_words if w in text_bag)
            if overlap > 0:
                item = e.copy()
                item["relevance_score"] = round(float(overlap) / max(len(query_words), 1), 4)
                scored_entries.append(item)

        scored_entries.sort(key=lambda x: x["relevance_score"], reverse=True)
        return scored_entries[:top_k]

    def search_external_fallback(self, query: str) -> Optional[str]:
        clean_query = unwrap_modality_text(query)
        if not clean_query:
            return None
        try:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                results = [r for r in ddgs.text(clean_query, max_results=1)]
                if results:
                    return results[0].get("body")
        except Exception:
            pass
        return None

    def process_sample(self, sample_record: Dict[str, Any], top_k: int = 3) -> Dict[str, Any]:
        modalities = sample_record.get("modalities") or {}
        text = modalities.get("text", {}).get("value") if isinstance(modalities.get("text"), dict) else None
        if not text:
            text = sample_record.get("text", "")
        ocr = modalities.get("ocr", {}).get("value") if isinstance(modalities.get("ocr"), dict) else None
        if not ocr:
            ocr = sample_record.get("ocr_text", "") or sample_record.get("ocr", "")

        query_text = build_clean_rag_query(text, ocr)
        retrieved_kb = self.retrieve_context(query_text, top_k=top_k) if query_text else []

        external_result = None
        if not retrieved_kb and query_text and len(query_text) > 5:
            external_result = self.search_external_fallback(query_text[:100])

        return {
            "sample_id": sample_record.get("sample_id"),
            "query_text": query_text,
            "retrieved_cultural_kb": retrieved_kb,
            "external_search_fallback": external_result,
            "status": "success" if retrieved_kb or external_result else "no_cultural_match_needed_or_found",
        }
