# Dataset Modality Availability & Empty-Scene Accounting

- **Total Accepted Corpus:** 7,289 scenes across 24 source videos.
- **Processable Multimodal Scenes:** 6,290 scenes containing at least one valid input stream (Faster-Whisper transcript, 16 kHz WAV audio, or extracted keyframes).
- **Empty-Modality Scenes:** 999 scenes with zero speech/audio/visual inputs, explicitly excluded from MLLM inference and marked `unavailable_no_modalities` in the master corpus output.
