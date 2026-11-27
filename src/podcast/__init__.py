"""
Podcast Summarizer Module.

Specialized for processing Arabic podcasts with:
- ASR transcription (pretrained Whisper)
- Summarization (pretrained AraT5)
- Keyword spotting
- Semantic search
"""

from src.podcast.podcast_summarizer import (
    PodcastSummarizer,
    PodcastResult,
    get_podcast_keywords,
)

__all__ = ["PodcastSummarizer", "PodcastResult", "get_podcast_keywords"]
