"""
Observability setup: structured JSON logging, Sentry, OpenTelemetry, Prometheus.

Call ``setup_observability()`` early in app startup to enable all configured
backends.  Each component is optional and degrades gracefully if its
dependency is not installed.
"""

import logging
import os
import time
from typing import Optional

logger = logging.getLogger(__name__)


def setup_observability() -> None:
    """Configure all observability backends from environment variables."""
    _setup_structured_logging()
    _setup_sentry()
    _setup_opentelemetry()
    logger.info("Observability configured")


def _setup_structured_logging() -> None:
    """Switch root logger to JSON-formatted output if STRUCTURED_LOGS=1."""
    if os.getenv("STRUCTURED_LOGS", "0") != "1":
        return

    try:
        import json_log_formatter  # type: ignore

        handler = logging.StreamHandler()
        handler.setFormatter(json_log_formatter.JSONFormatter())
        logging.root.handlers = [handler]
        logging.root.setLevel(os.getenv("LOG_LEVEL", "INFO"))
    except ImportError:
        # Fallback: use standard formatter with structured prefix
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter('{"time":"%(asctime)s","level":"%(levelname)s","name":"%(name)s","msg":"%(message)s"}')
        )
        logging.root.handlers = [handler]
        logging.root.setLevel(os.getenv("LOG_LEVEL", "INFO"))


def _setup_sentry() -> None:
    """Initialize Sentry SDK if SENTRY_DSN is set."""
    dsn = os.getenv("SENTRY_DSN")
    if not dsn:
        return
    try:
        import sentry_sdk  # type: ignore

        sentry_sdk.init(
            dsn=dsn,
            traces_sample_rate=float(os.getenv("SENTRY_TRACES_RATE", "0.1")),
            environment=os.getenv("SENTRY_ENVIRONMENT", "production"),
        )
        logger.info("Sentry initialized")
    except ImportError:
        logger.warning("sentry-sdk not installed; Sentry disabled")


def _setup_opentelemetry() -> None:
    """Initialize OpenTelemetry tracing if OTEL_EXPORTER_OTLP_ENDPOINT is set."""
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint:
        return
    try:
        from opentelemetry import trace  # type: ignore
        from opentelemetry.sdk.trace import TracerProvider  # type: ignore
        from opentelemetry.sdk.trace.export import BatchSpanProcessor  # type: ignore
        from opentelemetry.exporter.otlp.proto.grpc import OTLPSpanExporter  # type: ignore

        provider = TracerProvider()
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint))
        )
        trace.set_tracer_provider(provider)
        logger.info("OpenTelemetry tracing initialized → %s", endpoint)
    except ImportError:
        logger.warning("opentelemetry packages not installed; OTEL disabled")


# ── Prometheus metrics (lightweight, no prometheus_client required at import) ─

_metrics = None


def _get_metrics():
    """Lazy-init Prometheus metrics registry."""
    global _metrics
    if _metrics is not None:
        return _metrics
    try:
        from prometheus_client import Counter, Histogram, Gauge  # type: ignore

        _metrics = {
            "asr_duration": Histogram(
                "asr_transcription_seconds",
                "Time spent on ASR transcription",
                ["model_id"],
            ),
            "summarization_duration": Histogram(
                "summarization_seconds",
                "Time spent on summarization",
                ["model_id"],
            ),
            "embedding_duration": Histogram(
                "embedding_seconds",
                "Time spent on embedding generation",
                ["model_id"],
            ),
            "jobs_total": Counter(
                "jobs_submitted_total",
                "Total async jobs submitted",
                ["job_type"],
            ),
            "jobs_completed": Counter(
                "jobs_completed_total",
                "Total async jobs completed",
                ["job_type", "status"],
            ),
            "queue_depth": Gauge(
                "job_queue_depth",
                "Current job queue depth",
            ),
            "rtf": Histogram(
                "real_time_factor",
                "ASR real-time factor (processing_time / audio_duration)",
                ["model_id"],
            ),
            "vad_empty_fallback_total": Counter(
                "vad_empty_fallback_total",
                "Times VAD produced zero chunks and fell back to fixed chunking",
            ),
            "reranker_load_failed_total": Counter(
                "reranker_load_failed_total",
                "Times cross-encoder reranker failed to load or execute",
            ),
            "summarizer_truncation_total": Counter(
                "summarizer_truncation_total",
                "Times hierarchical reduce had to recursively re-reduce due to length overrun",
            ),
            "asr_streaming_first_token_ms": Histogram(
                "asr_streaming_first_token_ms",
                "Time from first chunk arrival to first partial emission (ms)",
                buckets=[1000, 2000, 4000, 6000, 10000, 20000],
            ),
            "asr_streaming_partial_ms": Histogram(
                "asr_streaming_partial_ms",
                "Time from chunk arrival to partial transcription in that chunk (ms)",
                buckets=[200, 500, 1000, 2000, 4000, 8000],
            ),
            "asr_streaming_finalize_ms": Histogram(
                "asr_streaming_finalize_ms",
                "Time from chunk arrival to stable confirmation (ms)",
                buckets=[1000, 3000, 6000, 10000, 20000],
            ),
            "asr_streaming_dropped_chunks_total": Counter(
                "asr_streaming_dropped_chunks_total",
                "Audio chunks dropped due to backpressure (client faster than ASR)",
            ),
        }
    except ImportError:
        _metrics = {}
        logger.debug("prometheus_client not installed; metrics disabled")
    return _metrics


def record_asr_metrics(model_id: str, processing_time: float, audio_duration: float) -> None:
    """Record ASR transcription metrics."""
    m = _get_metrics()
    if not m:
        return
    m["asr_duration"].labels(model_id=model_id).observe(processing_time)
    if audio_duration > 0:
        m["rtf"].labels(model_id=model_id).observe(processing_time / audio_duration)


def record_job_submitted(job_type: str) -> None:
    m = _get_metrics()
    if m:
        m["jobs_total"].labels(job_type=job_type).inc()


def record_job_completed(job_type: str, status: str) -> None:
    m = _get_metrics()
    if m:
        m["jobs_completed"].labels(job_type=job_type, status=status).inc()


def record_vad_empty_fallback() -> None:
    """Record a VAD zero-chunk fallback event."""
    m = _get_metrics()
    if m:
        m["vad_empty_fallback_total"].inc()


def record_reranker_load_failed() -> None:
    """Record a cross-encoder reranker load or execution failure."""
    m = _get_metrics()
    if m:
        m["reranker_load_failed_total"].inc()


def record_summarizer_truncation() -> None:
    """Record a hierarchical reduce length-overrun event."""
    m = _get_metrics()
    if m:
        m["summarizer_truncation_total"].inc()


def record_asr_streaming_dropped_chunks(count: int = 1) -> None:
    """Record audio chunks dropped due to backpressure."""
    m = _get_metrics()
    if m:
        m["asr_streaming_dropped_chunks_total"].inc(count)


# Module-level references for streaming latency (used by streaming.py)
ASR_STREAMING_FIRST_TOKEN_MS = None
ASR_STREAMING_PARTIAL_MS = None
ASR_STREAMING_FINALIZE_MS = None


def _init_streaming_histograms():
    """Initialize module-level streaming histogram references."""
    global ASR_STREAMING_FIRST_TOKEN_MS, ASR_STREAMING_PARTIAL_MS, ASR_STREAMING_FINALIZE_MS
    m = _get_metrics()
    if m:
        ASR_STREAMING_FIRST_TOKEN_MS = m["asr_streaming_first_token_ms"]
        ASR_STREAMING_PARTIAL_MS = m["asr_streaming_partial_ms"]
        ASR_STREAMING_FINALIZE_MS = m["asr_streaming_finalize_ms"]


_init_streaming_histograms()


def get_metrics_app():
    """Return a WSGI app for Prometheus metrics endpoint (for FastAPI mount)."""
    try:
        from prometheus_client import make_asgi_app  # type: ignore
        return make_asgi_app()
    except ImportError:
        return None
