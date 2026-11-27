"""
SSE (Server-Sent Events) helper for streaming job progress to the frontend.

Provides an async generator that yields SSE-formatted messages from
the job store, enabling real-time progress updates on /api/jobs/{id}/events.
"""

import asyncio
import json
import logging
from typing import Any, AsyncGenerator, Dict

from fastapi.responses import StreamingResponse

from src.api.jobs import get_job

logger = logging.getLogger(__name__)

# How often to poll the job store (seconds)
_POLL_INTERVAL = 0.8

# Maximum time to keep an SSE connection open (seconds)
_MAX_SSE_DURATION = 3600  # 1 hour


async def job_event_stream(job_id: str) -> AsyncGenerator[str, None]:
    """
    Yield SSE events for a job until it reaches a terminal state.

    Each event is a JSON payload with the full job status dict.
    Terminal states: "completed", "failed".
    """
    elapsed = 0.0

    while elapsed < _MAX_SSE_DURATION:
        try:
            job = get_job(job_id)
        except KeyError:
            yield _sse_event({"status": "not_found", "job_id": job_id})
            return

        yield _sse_event(job)

        if job.get("status") in ("completed", "failed"):
            return

        await asyncio.sleep(_POLL_INTERVAL)
        elapsed += _POLL_INTERVAL


def _sse_event(data: Dict[str, Any]) -> str:
    """Format a dict as an SSE ``data:`` line."""
    payload = json.dumps(data, ensure_ascii=False, default=str)
    return f"data: {payload}\n\n"


def sse_response(job_id: str) -> StreamingResponse:
    """Return a FastAPI StreamingResponse that pushes job events via SSE."""
    return StreamingResponse(
        job_event_stream(job_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # nginx: disable proxy buffering
        },
    )
