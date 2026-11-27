"""
Async job management for long-running podcast processing.

Provides an in-memory job store (backed by Redis when available) for
tracking Celery task status.  The /api/jobs/{id} endpoint polls this.
"""

import logging
import os
import time
import uuid
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# In-memory job store: {job_id: {status, result, error, created_at, updated_at}}
_jobs: Dict[str, Dict[str, Any]] = {}

# Try Redis backend
_redis = None
try:
    import redis  # type: ignore

    _redis_url = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/1")
    _redis = redis.from_url(_redis_url, decode_responses=True)
    _redis.ping()
    logger.info("Job store connected to Redis at %s", _redis_url)
except Exception:
    _redis = None
    logger.info("Redis unavailable; using in-memory job store")


def create_job() -> str:
    """Create a new job entry and return its ID."""
    job_id = str(uuid.uuid4())
    now = time.time()
    entry = {
        "status": "pending",
        "result": None,
        "error": None,
        "created_at": now,
        "updated_at": now,
    }
    if _redis:
        _redis.hset(f"job:{job_id}", mapping=entry)
    else:
        _jobs[job_id] = entry
    return job_id


def update_job(job_id: str, status: str, result: Any = None, error: Any = None) -> None:
    """Update job status."""
    now = time.time()
    entry = {
        "status": status,
        "result": result,
        "error": error,
        "updated_at": now,
    }
    if _redis:
        _redis.hset(f"job:{job_id}", mapping={k: str(v) for k, v in entry.items() if v is not None})
    else:
        if job_id in _jobs:
            _jobs[job_id].update(entry)


def get_job(job_id: str) -> Dict[str, Any]:
    """Get job status. Raises KeyError if not found."""
    if _redis:
        data = _redis.hgetall(f"job:{job_id}")
        if not data:
            raise KeyError(job_id)
        return data
    if job_id not in _jobs:
        raise KeyError(job_id)
    return _jobs[job_id]


def list_jobs(status: Optional[str] = None) -> list[Dict[str, Any]]:
    """List all jobs, optionally filtered by status."""
    if _redis:
        keys = _redis.keys("job:*")
        jobs = []
        for key in keys:
            data = _redis.hgetall(key)
            if status is None or data.get("status") == status:
                jobs.append(data)
        return jobs
    jobs = list(_jobs.values())
    if status:
        jobs = [j for j in jobs if j["status"] == status]
    return jobs
