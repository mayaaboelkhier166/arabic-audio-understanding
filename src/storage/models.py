"""
Database models for persistent metadata storage.

SQLAlchemy ORM models for episodes, segments, transcripts, jobs, and users.
Replaces the JSON state.json approach with a proper queryable store.
"""

import datetime
import logging
from typing import Optional

from sqlalchemy import (
    Column, String, Integer, Float, Text, DateTime, Boolean, JSON,
    create_engine, Index,
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session

from config.settings import DatabaseConfig, get_config

logger = logging.getLogger(__name__)

Base = declarative_base()


class Episode(Base):
    """A processed podcast episode."""
    __tablename__ = "episodes"

    episode_id = Column(String(64), primary_key=True)
    title = Column(String(512), default="")
    audio_path = Column(String(1024), default="")
    audio_storage_key = Column(String(512), default="")
    duration_seconds = Column(Float, default=0.0)
    language = Column(String(10), default="ar")
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)

    # Transcript
    transcript_text = Column(Text, default="")
    transcript_storage_key = Column(String(512), default="")
    asr_model_id = Column(String(256), default="")
    asr_processing_time = Column(Float, default=0.0)
    wer = Column(Float, nullable=True)

    # Summary
    summary_text = Column(Text, default="")
    summary_storage_key = Column(String(512), default="")
    summary_model_id = Column(String(256), default="")
    summary_processing_time = Column(Float, default=0.0)
    rouge1 = Column(Float, nullable=True)
    rouge2 = Column(Float, nullable=True)
    rougeL = Column(Float, nullable=True)

    # Keywords
    keywords = Column(JSON, default=list)

    # Embedding
    embedding_model_id = Column(String(256), default="")
    embedding_storage_key = Column(String(512), default="")

    # Diarization
    num_speakers = Column(Integer, default=1)
    diarization_model_id = Column(String(256), default="")

    # Indexing
    is_indexed = Column(Boolean, default=False)

    # Processing
    total_processing_time = Column(Float, default=0.0)
    timings = Column(JSON, default=dict)

    # User who submitted (for quota tracking)
    submitted_by = Column(String(128), nullable=True)

    Index("ix_episodes_created_at", "created_at")
    Index("ix_episodes_title", "title")

    def to_dict(self) -> dict:
        """Serialize episode to a dict suitable for JSON API responses."""
        return {
            "episode_id": self.episode_id,
            "title": self.title,
            "duration_seconds": self.duration_seconds,
            "language": self.language,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "transcript_text": self.transcript_text,
            "summary_text": self.summary_text,
            "keywords": self.keywords or [],
            "num_speakers": self.num_speakers,
            "asr_model_id": self.asr_model_id,
            "summary_model_id": self.summary_model_id,
            "asr_processing_time": self.asr_processing_time,
            "summary_processing_time": self.summary_processing_time,
            "total_processing_time": self.total_processing_time,
            "timings": self.timings or {},
            "is_indexed": self.is_indexed,
            "wer": self.wer,
            "rouge1": self.rouge1,
            "rouge2": self.rouge2,
            "rougeL": self.rougeL,
            "audio_storage_key": self.audio_storage_key,
            "submitted_by": self.submitted_by,
        }


class Segment(Base):
    """A timestamped segment within an episode."""
    __tablename__ = "segments"

    segment_id = Column(String(128), primary_key=True)
    episode_id = Column(String(64), nullable=False, index=True)
    speaker_id = Column(String(64), default="speaker_0")
    start_time = Column(Float, default=0.0)
    end_time = Column(Float, default=0.0)
    text = Column(Text, default="")
    embedding_storage_key = Column(String(512), default="")
    is_indexed = Column(Boolean, default=False)

    Index("ix_segments_episode_id", "episode_id")
    Index("ix_segments_start_time", "start_time")


class Job(Base):
    """An async processing job."""
    __tablename__ = "jobs"

    job_id = Column(String(64), primary_key=True)
    job_type = Column(String(64), default="podcast_process")  # podcast_process | podcast_url
    status = Column(String(32), default="pending")  # pending | started | completed | failed
    input_params = Column(JSON, default=dict)
    result_episode_id = Column(String(64), nullable=True)
    error = Column(Text, nullable=True)
    progress_pct = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    submitted_by = Column(String(128), nullable=True)

    Index("ix_jobs_status", "status")
    Index("ix_jobs_created_at", "created_at")


class UserQuota(Base):
    """Per-user daily quota tracking."""
    __tablename__ = "user_quotas"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(128), nullable=False)
    date = Column(String(10), nullable=False)  # YYYY-MM-DD
    episodes_processed = Column(Integer, default=0)
    audio_seconds_processed = Column(Float, default=0.0)
    tier = Column(String(32), default="free")  # free | pro | enterprise

    Index("ix_user_quotas_username_date", "username", "date", unique=True)


# ── Engine / Session helpers ──────────────────────────────────────────────────

_engine = None
_SessionLocal = None


def get_engine():
    global _engine
    if _engine is None:
        db_config: DatabaseConfig = get_config().database
        _engine = create_engine(
            db_config.url,
            echo=db_config.echo,
            pool_size=db_config.pool_size,
            max_overflow=db_config.max_overflow,
        )
    return _engine


def get_session() -> Session:
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=get_engine())
    return _SessionLocal()


def init_db() -> None:
    """Create all tables if they don't exist."""
    Base.metadata.create_all(bind=get_engine())
    logger.info("Database tables initialized")
