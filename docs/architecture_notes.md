# 12-Stage Architecture Design Notes (v0.9)

## Relation to MMSD 3.0 / Cross-Image Reasoning (CIRM)
- MMHD does **not** directly reproduce the standalone MMSD 3.0 / CIRM tweet-sarcasm architecture, as our task targets multiparty conversational video scenes with speech audio and dialogue turns.
- Instead, MMHD adapts the **Cross-Image Reasoning** mechanism into **Stage 4** to model visual state deltas across consecutive keyframes (`Frame 1 -> Frame 2`), fused with sliding conversation memory (Stage 5), speaker-listener interaction graphs (Stage 6), Indian Cultural RAG (Stage 7), and multimodal audio/text/OCR cues.
