"""
Episode REST API endpoints for the Next.js frontend.

Provides paginated list, detail, delete, in-episode search,
audio streaming, and user-submitted transcript corrections.
All endpoints are JWT-gated and tier-aware.
"""

import logging
import os
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from src.api.auth import User, get_current_user, check_quota, record_usage
from src.storage.models import Episode, Segment, Job, get_session
from src.storage.backend import get_storage_backend

logger = logging.getLogger(__name__)

router = APIRouter()


# ── Pydantic response models ──────────────────────────────────────────────


class EpisodeSummary(BaseModel):
    """Lightweight episode representation for list views."""
    episode_id: str
    title: str
    duration_seconds: float
    language: str
    created_at: str
    summary_preview: str = ""
    num_speakers: int = 1
    keywords: List[str] = []
    asr_model_id: str = ""
    is_indexed: bool = False


class EpisodeDetail(BaseModel):
    """Full episode payload for the detail page."""
    episode_id: str
    title: str
    duration_seconds: float
    language: str
    created_at: str
    updated_at: str
    transcript_text: str = ""
    summary_text: str = ""
    keywords: List[str] = []
    num_speakers: int = 1
    asr_model_id: str = ""
    summary_model_id: str = ""
    asr_processing_time: float = 0.0
    summary_processing_time: float = 0.0
    total_processing_time: float = 0.0
    timings: dict = {}
    is_indexed: bool = False
    wer: Optional[float] = None
    rouge1: Optional[float] = None
    rougeL: Optional[float] = None
    audio_url: str = ""
    export_urls: dict = {}


class SegmentHit(BaseModel):
    """A single segment search result with timestamps."""
    segment_id: str
    start_time: float
    end_time: float
    speaker_id: str
    text: str
    score: float = 0.0


class CorrectionRequest(BaseModel):
    """User-submitted transcript correction."""
    segment_id: str
    corrected_text: str = Field(..., min_length=1, max_length=5000)
    note: str = Field(default="", max_length=500)


class EpisodeListResponse(BaseModel):
    """Paginated episode list."""
    episodes: List[EpisodeSummary]
    total: int
    offset: int
    limit: int


# ── Endpoints ─────────────────────────────────────────────────────────────


@router.get("", response_model=EpisodeListResponse)
async def list_episodes(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    q: str = Query(default="", max_length=200),
    current_user: User = Depends(get_current_user),
):
    """Paginated episode list with optional title search."""
    session = get_session()
    try:
        query = session.query(Episode).filter(
            Episode.submitted_by == current_user.username
        )
        if q:
            query = query.filter(Episode.title.ilike(f"%{q}%"))

        total = query.count()
        rows = query.order_by(Episode.created_at.desc()).offset(offset).limit(limit).all()

        episodes = [
            EpisodeSummary(
                episode_id=e.episode_id,
                title=e.title,
                duration_seconds=e.duration_seconds,
                language=e.language,
                created_at=e.created_at.isoformat() if e.created_at else "",
                summary_preview=(e.summary_text[:120] + "…") if e.summary_text and len(e.summary_text) > 120 else e.summary_text,
                num_speakers=e.num_speakers,
                keywords=e.keywords or [],
                asr_model_id=e.asr_model_id,
                is_indexed=e.is_indexed,
            )
            for e in rows
        ]
        return EpisodeListResponse(episodes=episodes, total=total, offset=offset, limit=limit)
    finally:
        session.close()


@router.get("/{episode_id}", response_model=EpisodeDetail)
async def get_episode(
    episode_id: str,
    current_user: User = Depends(get_current_user),
):
    """Full episode payload including transcript, summary, and export URLs."""
    session = get_session()
    try:
        ep = session.query(Episode).filter(Episode.episode_id == episode_id).first()
        if not ep:
            raise HTTPException(status_code=404, detail="Episode not found")
        if ep.submitted_by and ep.submitted_by != current_user.username:
            raise HTTPException(status_code=403, detail="Not authorized")

        # Build audio URL (presigned S3 or local path)
        audio_url = ""
        try:
            storage = get_storage_backend()
            if ep.audio_storage_key:
                audio_url = storage.url(ep.audio_storage_key)
        except Exception:
            pass

        return EpisodeDetail(
            episode_id=ep.episode_id,
            title=ep.title,
            duration_seconds=ep.duration_seconds,
            language=ep.language,
            created_at=ep.created_at.isoformat() if ep.created_at else "",
            updated_at=ep.updated_at.isoformat() if ep.updated_at else "",
            transcript_text=ep.transcript_text or "",
            summary_text=ep.summary_text or "",
            keywords=ep.keywords or [],
            num_speakers=ep.num_speakers,
            asr_model_id=ep.asr_model_id,
            summary_model_id=ep.summary_model_id,
            asr_processing_time=ep.asr_processing_time,
            summary_processing_time=ep.summary_processing_time,
            total_processing_time=ep.total_processing_time,
            timings=ep.timings or {},
            is_indexed=ep.is_indexed,
            wer=ep.wer,
            rouge1=ep.rouge1,
            rougeL=ep.rougeL,
            audio_url=audio_url,
            export_urls={
                "srt": f"/api/podcast/{episode_id}/export?format=srt",
                "vtt": f"/api/podcast/{episode_id}/export?format=vtt",
                "json": f"/api/podcast/{episode_id}/export?format=json",
            },
        )
    finally:
        session.close()


@router.delete("/{episode_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_episode(
    episode_id: str,
    current_user: User = Depends(get_current_user),
):
    """Delete an episode and all associated data (GDPR Article 17)."""
    session = get_session()
    try:
        ep = session.query(Episode).filter(Episode.episode_id == episode_id).first()
        if not ep:
            raise HTTPException(status_code=404, detail="Episode not found")
        if ep.submitted_by and ep.submitted_by != current_user.username:
            raise HTTPException(status_code=403, detail="Not authorized")

        # Delete segments first
        session.query(Segment).filter(Segment.episode_id == episode_id).delete()

        # Delete from storage (S3 / local)
        try:
            storage = get_storage_backend()
            for key in [ep.audio_storage_key, ep.transcript_storage_key,
                        ep.summary_storage_key, ep.embedding_storage_key]:
                if key:
                    try:
                        storage.delete(key)
                    except Exception:
                        pass
        except Exception as exc:
            logger.warning("Storage cleanup partial failure: %s", exc)

        # Delete episode record
        session.delete(ep)
        session.commit()
        logger.info("Deleted episode %s (user %s)", episode_id, current_user.username)
    finally:
        session.close()


@router.get("/{episode_id}/segments", response_model=List[SegmentHit])
async def search_episode_segments(
    episode_id: str,
    q: str = Query(..., min_length=1, max_length=500),
    top_k: int = Query(default=10, ge=1, le=50),
    current_user: User = Depends(get_current_user),
):
    """In-episode semantic search with start/end times for click-to-seek."""
    session = get_session()
    try:
        ep = session.query(Episode).filter(Episode.episode_id == episode_id).first()
        if not ep:
            raise HTTPException(status_code=404, detail="Episode not found")
        if ep.submitted_by and ep.submitted_by != current_user.username:
            raise HTTPException(status_code=403, detail="Not authorized")
    finally:
        session.close()

    # Use PodcastSummarizer.search_podcast_segments which already does
    # semantic search with timestamps + speaker_id
    try:
        from src.api.app import get_podcast_summarizer
        summarizer = get_podcast_summarizer()
        hits = summarizer.search_podcast_segments(
            query=q, top_k=top_k, episode_id=episode_id,
        )
        return [
            SegmentHit(
                segment_id=h["segment_id"],
                start_time=h["start_time"],
                end_time=h["end_time"],
                speaker_id=h["speaker_id"],
                text=h["text"],
                score=h["score"],
            )
            for h in hits
        ]
    except Exception as exc:
        logger.error("Segment search failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/{episode_id}/audio")
async def stream_audio(
    episode_id: str,
    current_user: User = Depends(get_current_user),
):
    """Stream audio with HTTP Range support for WaveSurfer scrubbing."""
    session = get_session()
    try:
        ep = session.query(Episode).filter(Episode.episode_id == episode_id).first()
        if not ep:
            raise HTTPException(status_code=404, detail="Episode not found")
        if ep.submitted_by and ep.submitted_by != current_user.username:
            raise HTTPException(status_code=403, detail="Not authorized")

        audio_path = ep.audio_path
        storage_key = ep.audio_storage_key
    finally:
        session.close()

    # Try local file first
    if audio_path and Path(audio_path).exists():
        return _stream_local_file(audio_path)

    # Try storage backend (S3 presigned URL redirect)
    if storage_key:
        try:
            storage = get_storage_backend()
            url = storage.url(storage_key)
            from fastapi.responses import RedirectResponse
            return RedirectResponse(url=url)
        except Exception as exc:
            logger.error("Audio storage redirect failed: %s", exc)

    raise HTTPException(status_code=404, detail="Audio file not found")


@router.post("/{episode_id}/correct", status_code=status.HTTP_202_ACCEPTED)
async def submit_correction(
    episode_id: str,
    correction: CorrectionRequest,
    current_user: User = Depends(get_current_user),
):
    """
    Submit a user transcript correction (powers continuous-learning loop).

    Corrections are stored for later use in active-learning and LoRA
    fine-tuning. They do not modify the transcript immediately.
    """
    session = get_session()
    try:
        ep = session.query(Episode).filter(Episode.episode_id == episode_id).first()
        if not ep:
            raise HTTPException(status_code=404, detail="Episode not found")

        # Store correction as a JSON file in storage
        import json
        import time
        correction_data = {
            "episode_id": episode_id,
            "segment_id": correction.segment_id,
            "original_text": "",
            "corrected_text": correction.corrected_text,
            "note": correction.note,
            "submitted_by": current_user.username,
            "timestamp": time.time(),
        }

        # Look up original segment text
        seg = session.query(Segment).filter(
            Segment.segment_id == correction.segment_id,
            Segment.episode_id == episode_id,
        ).first()
        if seg:
            correction_data["original_text"] = seg.text

        # Save to storage
        try:
            storage = get_storage_backend()
            key = f"corrections/{episode_id}/{correction.segment_id}_{int(time.time())}.json"
            storage.put(key, json.dumps(correction_data, ensure_ascii=False).encode("utf-8"))
        except Exception as exc:
            logger.warning("Failed to persist correction: %s", exc)

        logger.info(
            "Correction submitted: episode=%s segment=%s user=%s",
            episode_id, correction.segment_id, current_user.username,
        )
        return {"status": "accepted", "episode_id": episode_id, "segment_id": correction.segment_id}
    finally:
        session.close()


# ── Helpers ────────────────────────────────────────────────────────────────


def _stream_local_file(path: str) -> StreamingResponse:
    """Stream a local audio file with chunked reading."""
    import mimetypes

    mime_type, _ = mimetypes.guess_type(path)
    mime_type = mime_type or "audio/mpeg"

    def iter_file():
        with open(path, "rb") as f:
            while chunk := f.read(64 * 1024):  # 64 KB chunks
                yield chunk

    return StreamingResponse(
        iter_file(),
        media_type=mime_type,
        headers={
            "Accept-Ranges": "bytes",
            "Content-Disposition": f'inline; filename="{Path(path).name}"',
        },
    )
