"""
Celery worker for async podcast processing.

Long podcast jobs (1h audio ≈ 18 min Whisper) must not block FastAPI
workers.  This module defines Celery tasks that run in a separate
worker process, with status tracked via the job store.

Usage:
    celery -A src.api.celery_worker worker --loglevel=info --concurrency=2
"""

import logging
from pathlib import Path

from config.settings import get_config

logger = logging.getLogger(__name__)

# Celery app — only importable if celery + redis are installed
_celery_app = None

try:
    from celery import Celery

    _queue_config = get_config().job_queue
    _celery_app = Celery(
        "arabic_audio_worker",
        broker=_queue_config.broker_url,
        backend=_queue_config.result_backend,
    )
    _celery_app.conf.update(
        task_serializer=_queue_config.task_serializer,
        result_serializer=_queue_config.result_serializer,
        task_track_started=_queue_config.task_track_started,
        task_time_limit=_queue_config.task_time_limit,
        task_soft_time_limit=_queue_config.task_soft_time_limit,
        worker_concurrency=_queue_config.worker_concurrency,
    )

    @_celery_app.task(bind=True, name="process_podcast_file")
    def process_podcast_file(self, audio_path: str, title: str = "", keywords: list | None = None):
        """Celery task: process a podcast file and update job status."""
        from src.api.jobs import update_job
        from src.podcast.podcast_summarizer import PodcastSummarizer

        job_id = self.request.id
        update_job(job_id, "started")

        try:
            summarizer = PodcastSummarizer()
            result = summarizer.process_podcast(
                audio_path,
                podcast_title=title,
                custom_keywords=keywords or [],
            )
            update_job(job_id, "completed", result={
                "episode_id": result.episode_id,
                "title": result.podcast_title,
                "transcription": result.transcript_text,
                "summary": result.summary_text,
                "keywords": result.keyword_list,
                "total_time": result.total_time,
                "timings": result.timings,
            })
            return {"episode_id": result.episode_id}
        except Exception as exc:
            update_job(job_id, "failed", error=str(exc))
            raise

    @_celery_app.task(bind=True, name="process_podcast_url")
    def process_podcast_url(self, url: str, title: str = "", keywords: list | None = None, max_duration: int = 3600):
        """Celery task: download and process a podcast from URL."""
        from src.api.jobs import update_job
        from src.podcast.podcast_summarizer import PodcastSummarizer

        job_id = self.request.id
        update_job(job_id, "started")

        try:
            summarizer = PodcastSummarizer()
            result = summarizer.process_podcast_from_url(
                url,
                podcast_title=title,
                custom_keywords=keywords or [],
                max_duration=max_duration,
            )
            update_job(job_id, "completed", result={
                "episode_id": result.episode_id,
                "title": result.podcast_title,
                "transcription": result.transcript_text,
                "summary": result.summary_text,
                "keywords": result.keyword_list,
                "total_time": result.total_time,
                "timings": result.timings,
            })
            return {"episode_id": result.episode_id}
        except Exception as exc:
            update_job(job_id, "failed", error=str(exc))
            raise

except ImportError:
    logger.info("Celery not installed; async job queue unavailable")


def submit_podcast_job(audio_path: str, title: str = "", keywords: list | None = None) -> str | None:
    """Submit a podcast file processing job. Returns job_id or None if Celery unavailable."""
    from src.api.jobs import create_job
    job_id = create_job()
    if _celery_app is not None:
        process_podcast_file.apply_async(
            args=[audio_path, title, keywords],
            task_id=job_id,
        )
        return job_id
    return None


def submit_podcast_url_job(url: str, title: str = "", keywords: list | None = None, max_duration: int = 3600) -> str | None:
    """Submit a podcast URL processing job. Returns job_id or None if Celery unavailable."""
    from src.api.jobs import create_job
    job_id = create_job()
    if _celery_app is not None:
        process_podcast_url.apply_async(
            args=[url, title, keywords, max_duration],
            task_id=job_id,
        )
        return job_id
    return None
