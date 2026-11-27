"""
API module for Arabic Audio Understanding System.

Provides REST endpoints for:
- ASR (Speech-to-Text)
- Summarization
- Embeddings
- Search
- Podcast processing
"""

from src.api.app import create_app

__all__ = ["create_app"]
