#!/usr/bin/env python3
"""
src/cultural_rag.py
Stage 7: Cultural RAG Module for MMHD.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional

KB_PATH = Path("data/indian_cultural_kb.json")

class CulturalRAGModule:
    def __init__(self, kb_file: str = "data/indian_cultural_kb.json"):
        self.kb_path = Path(kb_file)
        self.kb_data = self._load_kb()
        self.vectorizer = None
        self.tfidf_matrix = None
        self._init_retriever()

    def _load_kb(self) -> Dict[str, Any]:
        if not self.kb_path.exists():
            return {"entries": []}
        with open(self.kb_path, "r", encoding="utf-8-sig") as f:
            return json.load(f)

    def _init_retriever(self):
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            entries = self.kb_data.get("entries", [])
            if entries:
                corpus = [f"{e.get('term', '')} {e.get('category', '')} {e.get('explanation', '')}" for e in entries]
                self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
                self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        except Exception as e:
            # Fallback pure python retriever if sklearn fails due to numpy version mismatch
            self.vectorizer = None
            self.tfidf_matrix = None

    def retrieve_context(self, query: str, top_k: int = 2) -> List[Dict[str, Any]]:
        entries = self.kb_data.get("entries", [])
        if not entries:
            return []

        # If sklearn/numpy retriever is initialized, use it
        if self.vectorizer is not None and self.tfidf_matrix is not None:
            try:
                from sklearn.metrics.pairwise import cosine_similarity
                query_vec = self.vectorizer.transform([query])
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
        query_words = set(query.lower().split())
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
        try:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                results = [r for r in ddgs.text(query, max_results=1)]
                if results:
                    return results[0].get("body")
        except Exception:
            pass
        return None

    def process_sample(self, sample_record: Dict[str, Any], top_k: int = 2) -> Dict[str, Any]:
        text = sample_record.get("modalities", {}).get("text", {}).get("value") or sample_record.get("text", "")
        ocr = sample_record.get("modalities", {}).get("ocr", {}).get("value", "")
        query_text = f"{text} {ocr}".strip()

        retrieved_kb = self.retrieve_context(query_text, top_k=top_k) if query_text else []
        
        external_result = None
        if not retrieved_kb and query_text and len(query_text) > 5:
            external_result = self.search_external_fallback(query_text[:100])

        return {
            "sample_id": sample_record.get("sample_id"),
            "query_text": query_text,
            "retrieved_cultural_kb": retrieved_kb,
            "external_search_fallback": external_result,
            "status": "success" if retrieved_kb or external_result else "no_cultural_match_needed_or_found"
        }

