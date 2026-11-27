"""
FastAPI application for Arabic Audio Understanding System.

Provides REST endpoints for:
- ASR (Speech-to-Text)
- Summarization
- Embeddings
- Search
- Podcast processing (file and URL)
"""

import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, Form, BackgroundTasks, WebSocket, WebSocketDisconnect, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from config.logging_config import setup_logging
from config.settings import FeatureFlagsConfig, AuthConfig, get_config
from src.asr.transcriber import Transcriber
from src.summarization.summarizer import Summarizer
from src.embeddings.encoder import SemanticEncoder
from src.search.retriever import SemanticRetriever
from src.search.hybrid_search import HybridSearcher
from src.podcast.podcast_summarizer import PodcastSummarizer
from src.advanced.ner import ArabicNER
from src.advanced.topic_modeling import TopicModeler
from src.advanced.sentiment import SentimentAnalyzer
from src.qa.qa_system import QASystem
from src.asr.streaming import StreamingASR
from src.utils.input_validation import validate_audio_upload, validate_url_input, MAX_AUDIO_DURATION_SECONDS
from src.api.auth import User, get_current_user

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)

# Load feature flags
_feature_flags = get_config().features
_auth_config = get_config().auth

# Setup observability (structured logs, Sentry, OTEL, Prometheus)
from src.utils.observability import setup_observability, get_metrics_app
setup_observability()

_metrics_app = get_metrics_app()

# ── Pydantic Models ────────────────────────────────────────────────────────────────

class TranscribeRequest(BaseModel):
    """Request model for ASR endpoint."""
    model_id: str = Field(default="ayoubkirouane/whisper-small-ar", description="ASR model ID")
    language: str = Field(default="ar", description="Language code")


class SummarizeRequest(BaseModel):
    """Request model for summarization endpoint."""
    text: str = Field(..., description="Text to summarize")
    model_id: str = Field(default="malmarjeh/t5-arabic-text-summarization", description="Summarization model ID")
    max_length: int = Field(default=200, description="Maximum summary length")
    min_length: int = Field(default=50, description="Minimum summary length")


class EmbedRequest(BaseModel):
    """Request model for embedding endpoint."""
    text: str = Field(..., description="Text to embed")
    model_id: str = Field(default="sentence-transformers/LaBSE", description="Embedding model ID")


class SearchRequest(BaseModel):
    """Request model for search endpoint."""
    query: str = Field(..., description="Search query")
    top_k: int = Field(default=5, description="Number of results to return")
    model_id: str = Field(default="sentence-transformers/LaBSE", description="Embedding model ID")


class PodcastProcessRequest(BaseModel):
    """Request model for podcast processing endpoint."""
    title: str = Field(default="", description="Podcast title")
    custom_keywords: List[str] = Field(default_factory=list, description="Custom keywords to spot")


class PodcastURLRequest(BaseModel):
    """Request model for podcast URL processing endpoint."""
    url: str = Field(..., description="Podcast URL")
    title: str = Field(default="", description="Podcast title")
    custom_keywords: List[str] = Field(default_factory=list, description="Custom keywords to spot")
    max_duration: int = Field(default=3600, description="Maximum audio duration in seconds")
    language: str = Field(default="auto", description='Language hint: "auto" / "ar" / "en" / ISO code')


class NERRequest(BaseModel):
    """Request model for NER endpoint."""
    text: str = Field(..., description="Text to extract entities from")
    model_name: str = Field(default="aubmindlab/bert-base-arabertv2", description="NER model name")


class TopicModelingRequest(BaseModel):
    """Request model for topic modeling endpoint."""
    documents: List[str] = Field(..., description="Documents to model topics for")
    n_topics: int = Field(default=5, description="Number of topics to extract")
    method: str = Field(default="lda", description="Method to use (lda, bertopic)")


class SentimentRequest(BaseModel):
    """Request model for sentiment analysis endpoint."""
    text: str = Field(..., description="Text to analyze")
    language: str = Field(
        default="auto",
        description='Language family: "auto" (auto-detect), "ar", or "en". '
                    'Auto-detect uses the script of the text to pick AR or EN model.',
    )
    # Deprecated — kept for backward compatibility; ignored for routing.
    model_name: str | None = Field(
        default=None,
        description="(deprecated) override model id. Routing now uses ``language``.",
    )


class QARequest(BaseModel):
    """Request model for Q&A endpoint."""
    query: str = Field(..., description="Question to answer")
    documents: List[str] = Field(default_factory=list, description="Documents to search")
    top_k: int = Field(default=3, description="Number of documents to retrieve")
    engine: str = Field(default="hybrid", description="QA engine: extractive|rag|hybrid")


# ── Response Models ──────────────────────────────────────────────────────────────────

class TranscribeResponse(BaseModel):
    """Response model for ASR endpoint."""
    success: bool
    text: str
    model_id: str
    duration: float
    processing_time: float


class SummarizeResponse(BaseModel):
    """Response model for summarization endpoint."""
    success: bool
    summary: str
    model_id: str
    original_length: int
    summary_length: int
    compression_ratio: float
    processing_time: float


class EmbedResponse(BaseModel):
    """Response model for embedding endpoint."""
    success: bool
    embedding: List[float]
    model_id: str
    dimension: int
    processing_time: float


class SearchResponse(BaseModel):
    """Response model for search endpoint."""
    success: bool
    results: List[Dict]
    query: str
    top_k: int
    processing_time: float


class PodcastProcessResponse(BaseModel):
    """Response model for podcast processing endpoint."""
    success: bool
    episode_id: str
    title: str
    transcription: str
    summary: str
    keywords: List[str]
    total_time: float
    timings: Dict[str, float]


class NERResponse(BaseModel):
    """Response model for NER endpoint."""
    success: bool
    entities: List[Dict]
    entity_counts: Dict[str, int]
    processing_time: float


class TopicModelingResponse(BaseModel):
    """Response model for topic modeling endpoint."""
    success: bool
    topics: List[Dict]
    document_topic_distribution: List[List[float]]
    dominant_topic: int
    processing_time: float


class SentimentResponse(BaseModel):
    """Response model for sentiment analysis endpoint."""
    success: bool
    sentiment: str
    confidence: float
    emotion_segments: List[Dict]
    processing_time: float
    # True when the keyword heuristic was used because the real model
    # couldn't load.  Frontend should grey out the confidence bar.
    used_fallback: bool = False


class QAResponse(BaseModel):
    """Response model for Q&A endpoint."""
    success: bool
    answer: str
    context: str
    confidence: float
    processing_time: float


class JobStatusResponse(BaseModel):
    """Response model for async job status polling."""
    job_id: str
    status: str  # pending | started | completed | failed
    result: Optional[Dict] = None
    error: Optional[str] = None


class TokenResponse(BaseModel):
    """Response model for JWT token endpoint."""
    access_token: str
    token_type: str = "bearer"


# ── FastAPI Application ────────────────────────────────────────────────────────────

# Initialize rate limiter
limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="Arabic Audio Understanding API",
    description="REST API for Arabic speech-to-text, summarization, embeddings, and search",
    version="1.0.0",
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Mount Prometheus metrics endpoint after the FastAPI app exists.
if _metrics_app is not None:
    from starlette.routing import Mount
    app.routes.insert(0, Mount("/metrics", app=_metrics_app))

# Validate auth config at import time — refuse to start with insecure defaults
if _auth_config.enabled:
    from src.api.auth import validate_auth_config
    validate_auth_config()

# Initialize database tables
from src.storage.models import init_db
init_db()


# ── Startup warmup ───────────────────────────────────────────────────
# When ``API_WARM_ON_STARTUP=1``, pre-load the default ASR + summarizer
# + encoder so the first user request doesn't pay the 3-15 s cold-start
# tax.  Off by default (dev iteration is faster without it).

@app.on_event("startup")
async def _warmup_models() -> None:
    if os.getenv("API_WARM_ON_STARTUP", "0") != "1":
        return
    import asyncio
    loop = asyncio.get_event_loop()
    logger.info("API warmup: pre-loading default models …")

    def _warm():
        try:
            get_transcriber()  # triggers Whisper load
        except Exception:
            logger.exception("Warmup: transcriber failed to load")
        try:
            get_summarizer()
        except Exception:
            logger.exception("Warmup: summarizer failed to load")
        try:
            get_encoder()
        except Exception:
            logger.exception("Warmup: encoder failed to load")

    await loop.run_in_executor(None, _warm)
    logger.info("API warmup: complete")

# CORS middleware
_frontend_origin = os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[_frontend_origin, "*"],  # production: restrict to FRONTEND_ORIGIN
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Lazy-loaded components ─────────────────────────────────────────────────────────

_transcriber: Optional[Transcriber] = None
_summarizer: Optional[Summarizer] = None
_encoder: Optional[SemanticEncoder] = None
_retriever: Optional[SemanticRetriever] = None
_hybrid_searcher: Optional[HybridSearcher] = None
_podcast_summarizer: Optional[PodcastSummarizer] = None
_ner: Optional[ArabicNER] = None
_topic_modeler: Optional[TopicModeler] = None
_sentiment_analyzer: Optional[SentimentAnalyzer] = None
_qa_system: Optional[QASystem] = None
_streaming_asr: Optional[StreamingASR] = None

# Thread pool executor for background tasks
executor = ThreadPoolExecutor(max_workers=4)

# WebSocket connection manager
class ConnectionManager:
    """Manage WebSocket connections for real-time streaming."""

    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        """Accept a new WebSocket connection."""
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        """Remove a WebSocket connection."""
        self.active_connections.remove(websocket)

    async def broadcast(self, message: str):
        """Broadcast a message to all connected clients."""
        for connection in self.active_connections:
            await connection.send_text(message)


manager = ConnectionManager()


def get_transcriber(model_id: str = "ayoubkirouane/whisper-small-ar") -> Transcriber:
    """Get or create transcriber instance."""
    global _transcriber
    if _transcriber is None or _transcriber.model_id != model_id:
        _transcriber = Transcriber(model_id=model_id)
    return _transcriber


def get_summarizer(model_id: str = "malmarjeh/t5-arabic-text-summarization") -> Summarizer:
    """Get or create summarizer instance."""
    global _summarizer
    if _summarizer is None or _summarizer.model_id != model_id:
        _summarizer = Summarizer(model_id=model_id)
    return _summarizer


def get_encoder(model_id: str = "sentence-transformers/LaBSE") -> SemanticEncoder:
    """Get or create encoder instance."""
    global _encoder
    if _encoder is None or _encoder.model_id != model_id:
        _encoder = SemanticEncoder(model_id=model_id)
    return _encoder


def get_hybrid_searcher() -> HybridSearcher:
    """Get or create hybrid searcher instance."""
    global _hybrid_searcher
    if _hybrid_searcher is None:
        encoder = get_encoder()
        _hybrid_searcher = HybridSearcher(encoder)
    return _hybrid_searcher


def get_podcast_summarizer() -> PodcastSummarizer:
    """Get or create podcast summarizer instance."""
    global _podcast_summarizer
    if _podcast_summarizer is None:
        _podcast_summarizer = PodcastSummarizer()
    return _podcast_summarizer


def get_ner(model_name: str = "aubmindlab/bert-base-arabertv2") -> ArabicNER:
    """Get or create NER instance."""
    global _ner
    if _ner is None or _ner.model_name != model_name:
        _ner = ArabicNER(model_name=model_name)
    return _ner


def get_topic_modeler(n_topics: int = 5, method: str = "lda") -> TopicModeler:
    """Get or create topic modeler instance."""
    global _topic_modeler
    if _topic_modeler is None:
        _topic_modeler = TopicModeler(n_topics=n_topics, method=method)
    return _topic_modeler


def get_sentiment_analyzer(
    model_name: str = "CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment",
) -> SentimentAnalyzer:
    """Get or create sentiment analyzer instance."""
    global _sentiment_analyzer
    if _sentiment_analyzer is None or _sentiment_analyzer.model_name != model_name:
        _sentiment_analyzer = SentimentAnalyzer(model_name=model_name)
    return _sentiment_analyzer


def get_qa_system() -> QASystem:
    """Get or create QA system instance."""
    global _qa_system
    if _qa_system is None:
        _qa_system = QASystem()
    return _qa_system


def get_streaming_asr() -> StreamingASR:
    """Get or create streaming ASR instance."""
    global _streaming_asr
    if _streaming_asr is None:
        _streaming_asr = StreamingASR()
    return _streaming_asr


# ── Endpoints ─────────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Arabic Audio Understanding API",
        "version": "1.0.0",
        "endpoints": {
            "transcribe": "/api/transcribe",
            "summarize": "/api/summarize",
            "embed": "/api/embed",
            "search": "/api/search",
            "podcast_process": "/api/podcast/process",
            "podcast_url": "/api/podcast/url",
            "ner": "/api/ner",
            "topics": "/api/topics",
            "sentiment": "/api/sentiment",
            "qa": "/api/qa",
        },
    }


@app.get("/health")
@limiter.limit("100/minute")
async def health(request: Request):
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/api/asr/warmup")
@limiter.limit("5/minute")
async def asr_warmup(request: Request):
    """
    Warm up the ASR model so the first real user request isn't slow.

    First call to a freshly loaded Whisper Large v3 takes 5–15 s
    (model load + CUDA kernel JIT).  This endpoint runs a 1-second
    dummy transcription so the model is hot when the first real
    request arrives.  Call it from the worker startup hook.
    """
    import numpy as np
    import time

    try:
        transcriber = get_transcriber()
        # Generate 1 second of silence at 16 kHz
        dummy_audio = np.zeros(16000, dtype=np.float32)
        start = time.time()
        transcriber.model.transcribe(dummy_audio, 16000)
        elapsed = time.time() - start
        return {"status": "warmed", "warmup_time_s": round(elapsed, 2)}
    except Exception as exc:
        logger.warning("ASR warmup failed: %s", exc)
        return {"status": "warmup_failed", "error": str(exc)}


@app.post("/api/transcribe", response_model=TranscribeResponse)
@limiter.limit("10/minute")
async def transcribe(
    request: Request,
    audio: UploadFile = File(...),
    model_id: str = Form("ayoubkirouane/whisper-small-ar"),
    engine: str = Form("single"),
):
    """
    Transcribe audio to text using ASR.

    Upload an audio file and get the Arabic transcription.
    Use engine="ensemble" (gated by FEATURE_ENSEMBLE) for medoid-WER
    ensemble across multiple models.  3× compute cost; intended for
    power users / eval-time quality ceiling.
    """
    try:
        # Ensemble engine gate
        if engine == "ensemble":
            _check_feature(_feature_flags.enable_ensemble, "ensemble")

        # Validate upload
        from src.utils.input_validation import validate_audio_upload, InputValidationError
        try:
            safe_filename = validate_audio_upload(
                audio.filename,
                content_type=audio.content_type,
                content_length=None,  # FastAPI doesn't expose Content-Length easily here
            )
        except InputValidationError as ive:
            raise HTTPException(status_code=400, detail=str(ive))

        # Save uploaded file
        temp_path = Path("data/temp") / safe_filename
        temp_path.parent.mkdir(parents=True, exist_ok=True)

        data = await audio.read()
        if len(data) > 500 * 1024 * 1024:  # 500 MB hard cap
            raise HTTPException(status_code=413, detail="File too large (max 500MB)")

        with open(temp_path, "wb") as f:
            f.write(data)

        # Transcribe
        if engine == "ensemble":
            from src.asr.ensemble import ASREnsemble
            ensemble = ASREnsemble(models=[
                "ayoubkirouane/whisper-small-ar",
                "openai/whisper-large-v3",
            ])
            result = ensemble.transcribe(str(temp_path))
            text = result.text
            used_model = f"ensemble({','.join(ensemble.models)})"
            duration = 0.0
            proc_time = result.processing_time
        else:
            transcriber = get_transcriber(model_id)
            result = transcriber.transcribe_file(temp_path)
            text = result.text
            used_model = result.model_id
            duration = result.audio_duration
            proc_time = result.processing_time

        # Clean up
        temp_path.unlink()

        return TranscribeResponse(
            success=True,
            text=text,
            model_id=used_model,
            duration=duration,
            processing_time=proc_time,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Transcription error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/summarize", response_model=SummarizeResponse)
@limiter.limit("20/minute")
async def summarize(request: Request, payload: SummarizeRequest):
    """
    Summarize Arabic text.

    Provide Arabic text and get a concise summary.
    """
    try:
        summarizer = get_summarizer(payload.model_id)
        # Run the blocking model call off the ASGI event loop so a slow
        # summarisation can't freeze concurrent requests.
        import asyncio
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: summarizer.summarize(
                payload.text,
                max_length=payload.max_length,
                min_length=payload.min_length,
            ),
        )

        return SummarizeResponse(
            success=True,
            summary=result.summary,
            model_id=result.model_id,
            original_length=len(payload.text),
            summary_length=result.summary_length,
            compression_ratio=result.compression_ratio,
            processing_time=result.processing_time,
        )
    except Exception as e:
        logger.error(f"Summarization error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/embed", response_model=EmbedResponse)
@limiter.limit("30/minute")
async def embed(request: Request, payload: EmbedRequest):
    """
    Generate semantic embeddings for text.

    Provide text and get vector embeddings for semantic search.
    """
    try:
        encoder = get_encoder(payload.model_id)
        import asyncio
        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            None, encoder.encode_text, payload.text,
        )

        return EmbedResponse(
            success=True,
            embedding=embedding.tolist(),
            model_id=payload.model_id,
            dimension=len(embedding),
            processing_time=0.0,  # Add timing if needed
        )
    except Exception as e:
        logger.error(f"Embedding error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/search", response_model=SearchResponse)
@limiter.limit("50/minute")
async def search(request: Request, payload: SearchRequest):
    """
    Search indexed documents using hybrid semantic + keyword search.

    Provide a query and get ranked results.
    """
    try:
        searcher = get_hybrid_searcher()

        # Note: This requires documents to be indexed first
        # For now, return a placeholder response
        if searcher.indexer is None:
            return SearchResponse(
                success=False,
                results=[],
                query=payload.query,
                top_k=payload.top_k,
                processing_time=0.0,
            )

        results = searcher.search(payload.query, top_k=payload.top_k)

        return SearchResponse(
            success=True,
            results=results,
            query=payload.query,
            top_k=payload.top_k,
            processing_time=0.0,
        )
    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/podcast/process")
@limiter.limit("5/minute")
async def process_podcast(
    request: Request,
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(...),
    title: str = Form(""),
    custom_keywords: str = Form(""),
    language: str = Form("auto"),
    current_user: User = Depends(get_current_user),
):
    """
    Process a podcast episode from uploaded file.

    Returns a job_id immediately. Use /api/jobs/{job_id}/events (SSE) to
    track progress and receive stage outputs in real time.

    ``language`` accepts ``"auto"`` (default — Whisper detects), ``"ar"``,
    ``"en"``, or any other Whisper-supported ISO code.  When set, both the
    ASR language and the summarizer model are routed accordingly.
    """
    try:
        # Parse custom keywords
        keywords = [k.strip() for k in custom_keywords.split(",")] if custom_keywords else []

        # Create a job for SSE progress tracking
        from src.api.jobs import create_job, update_job
        job_id = create_job()
        update_job(job_id, status="processing", result={"stage": "upload", "percent": 5, "detail": "رفع الملف"})

        # Save uploaded file
        temp_path = Path("data/temp") / audio.filename
        temp_path.parent.mkdir(parents=True, exist_ok=True)

        with open(temp_path, "wb") as f:
            f.write(await audio.read())

        # Always process in background so we can return job_id immediately
        background_tasks.add_task(
            process_podcast_background,
            temp_path,
            title,
            keywords,
            job_id,
            current_user.username,
            language,
        )

        return {"success": True, "job_id": job_id}
    except Exception as e:
        logger.error(f"Podcast processing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def process_podcast_background(
    audio_path: Path, title: str, keywords: List[str],
    job_id: str, submitted_by: str = "", language: str = "auto",
):
    """Process podcast in background task with job progress tracking."""
    from src.api.jobs import update_job
    try:
        summarizer = get_podcast_summarizer()
        result = summarizer.process_podcast(
            audio_path,
            podcast_title=title,
            custom_keywords=keywords,
            submitted_by=submitted_by,
            job_id=job_id,
            language=language,
        )

        # Save results
        output_file = Path("outputs/podcasts") / f"{job_id}_result.json"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        import json
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "episode_id": result.episode_id,
                    "title": result.podcast_title,
                    "transcription": result.transcript_text,
                    "summary": result.summary_text,
                    "keywords": result.keyword_list,
                    "total_time": result.total_time,
                    "timings": result.timings,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        # Clean up temp file
        try:
            audio_path.unlink()
        except Exception:
            pass

        # Mark job as completed with final outputs
        update_job(job_id, status="completed", result={
            "stage": "complete", "percent": 100,
            "episode_id": result.episode_id,
            "outputs": {
                "transcription": {"text": result.transcript_text},
                "summarization": {"text": result.summary_text},
                "keywords": {"matches": result.keyword_list},
            },
        })

        logger.info(f"Background job {job_id} completed: {result.episode_id}")
    except Exception as e:
        logger.error(f"Background job {job_id} failed: {e}")
        update_job(job_id, status="failed", error=str(e))


@app.post("/api/podcast/url")
@limiter.limit("5/minute")
async def process_podcast_url(
    request: Request,
    background_tasks: BackgroundTasks,
    payload: PodcastURLRequest,
    current_user: User = Depends(get_current_user),
):
    """
    Process a podcast episode from URL.

    Returns a job_id immediately. Use /api/jobs/{job_id}/events (SSE) to
    track progress and receive stage outputs in real time.
    """
    try:
        # Validate URL to prevent SSRF
        from src.utils.input_validation import validate_url_input, InputValidationError
        try:
            safe_url = validate_url_input(payload.url)
        except InputValidationError as ive:
            raise HTTPException(status_code=400, detail=str(ive))

        # Create a job for SSE progress tracking
        from src.api.jobs import create_job, update_job
        job_id = create_job()
        update_job(job_id, status="processing", result={"stage": "download", "percent": 5, "detail": "تحميل الصوت"})

        # Enforce max duration server-side
        max_dur = min(payload.max_duration, MAX_AUDIO_DURATION_SECONDS)

        background_tasks.add_task(
            process_podcast_url_background,
            safe_url,
            payload.title,
            payload.custom_keywords,
            max_dur,
            job_id,
            current_user.username,
            payload.language,
        )

        return {"success": True, "job_id": job_id}
    except Exception as e:
        logger.error(f"Podcast URL processing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def process_podcast_url_background(
    url: str, title: str, custom_keywords: List[str],
    max_duration: int, job_id: str, submitted_by: str = "",
    language: str = "auto",
):
    """Process podcast from URL in background with job progress tracking."""
    from src.api.jobs import update_job
    try:
        summarizer = get_podcast_summarizer()
        result = summarizer.process_podcast_from_url(
            url,
            podcast_title=title,
            custom_keywords=custom_keywords,
            max_duration=max_duration,
            submitted_by=submitted_by,
            job_id=job_id,
            language=language,
        )

        update_job(job_id, status="completed", result={
            "stage": "complete", "percent": 100,
            "episode_id": result.episode_id,
            "outputs": {
                "transcription": {"text": result.transcript_text},
                "summarization": {"text": result.summary_text},
                "keywords": {"matches": result.keyword_list},
            },
        })
        logger.info(f"Background URL job {job_id} completed: {result.episode_id}")
    except Exception as e:
        logger.error(f"Background URL job {job_id} failed: {e}")
        update_job(job_id, status="failed", error=str(e))


@app.post("/api/ner", response_model=NERResponse)
@limiter.limit("30/minute")
async def extract_entities(request: Request, payload: NERRequest):
    """
    Extract named entities from Arabic text.

    Extract people, organizations, locations, and other entities.
    """
    try:
        ner = get_ner(payload.model_name)
        result = ner.extract_entities(payload.text)

        return NERResponse(
            success=True,
            entities=[
                {
                    "text": e.text,
                    "label": e.label,
                    "start": e.start,
                    "end": e.end,
                    "confidence": e.confidence,
                }
                for e in result.entities
            ],
            entity_counts=result.entity_counts,
            processing_time=result.processing_time,
        )
    except Exception as e:
        logger.error(f"NER error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _check_feature(flag: bool, feature_name: str) -> None:
    """Raise 501 if a feature flag is disabled."""
    if not flag:
        raise HTTPException(
            status_code=501,
            detail=f"Feature '{feature_name}' is disabled. Enable it via the {feature_name.upper().replace(' ', '_')} env var.",
        )


@app.post("/api/topics", response_model=TopicModelingResponse)
@limiter.limit("20/minute")
async def extract_topics(request: Request, payload: TopicModelingRequest):
    """
    Extract topics from documents.

    Automatically detect topics and themes in content.
    """
    _check_feature(_feature_flags.enable_topic_modeling, "topic modeling")
    try:
        topic_modeler = get_topic_modeler(payload.n_topics, payload.method)
        result = topic_modeler.fit_transform(payload.documents)

        return TopicModelingResponse(
            success=True,
            topics=[
                {
                    "topic_id": t.topic_id,
                    "keywords": t.keywords,
                    "weight": t.weight,
                }
                for t in result.topics
            ],
            document_topic_distribution=result.document_topic_distribution,
            dominant_topic=result.dominant_topic,
            processing_time=result.processing_time,
        )
    except Exception as e:
        logger.error(f"Topic modeling error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/sentiment", response_model=SentimentResponse)
@limiter.limit("30/minute")
async def analyze_sentiment(request: Request, payload: SentimentRequest):
    """
    Analyze sentiment of Arabic text.

    Detect positive, negative, or neutral sentiment.
    """
    _check_feature(_feature_flags.enable_sentiment, "sentiment")
    try:
        # The language-routing analyzer ignores model_name; pass it
        # through only for back-compat with old callers that used the
        # deprecated single-model field.
        analyzer = get_sentiment_analyzer(payload.model_name)
        import asyncio
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: analyzer.analyze_sentiment(payload.text, language=payload.language),
        )

        return SentimentResponse(
            success=True,
            sentiment=result.sentiment,
            confidence=result.confidence,
            emotion_segments=[
                {
                    "start_time": s.start_time,
                    "end_time": s.end_time,
                    "emotion": s.emotion,
                    "confidence": s.confidence,
                }
                for s in result.emotion_segments
            ],
            processing_time=result.processing_time,
            used_fallback=getattr(result, "used_fallback", False),
        )
    except Exception as e:
        logger.error(f"Sentiment analysis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/qa", response_model=QAResponse)
@limiter.limit("20/minute")
async def answer_question(request: Request, payload: QARequest):
    """
    Answer a question over indexed documents.

    Extractive, RAG, or hybrid Q&A with context retrieval.
    """
    _check_feature(_feature_flags.enable_qa, "qa")
    try:
        qa_system = get_qa_system()

        # Index documents if provided
        if payload.documents:
            qa_system.index_documents(payload.documents)

        result = qa_system.answer(payload.query, top_k=payload.top_k, engine=payload.engine)

        return QAResponse(
            success=True,
            answer=result.answer.answer,
            context=result.answer.context,
            confidence=result.answer.confidence,
            processing_time=result.processing_time,
        )
    except Exception as e:
        logger.error(f"QA error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """
    WebSocket endpoint for real-time audio streaming.

    Accepts audio chunks and returns structured transcription messages:
    - {"type": "partial", "text": "...", "t_start": ..., "t_end": ...}
    - {"type": "stable", "text": "...", "t_start": ..., "t_end": ...}
    """
    if not _feature_flags.enable_streaming:
        await websocket.close(code=1001, reason="Streaming feature is disabled")
        return
    await manager.connect(websocket)
    streaming_asr = get_streaming_asr()
    streaming_asr.reset()
    chunk_id = 0
    try:
        while True:
            data = await websocket.receive_bytes()
            segment = streaming_asr.process_chunk(data, chunk_id)
            msg = {
                "type": segment.msg_type,
                "text": segment.text or "",
                "t_start": segment.start_time,
                "t_end": segment.end_time,
                "is_final": segment.is_final,
            }
            await websocket.send_json(msg)
            chunk_id += 1
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    finally:
        streaming_asr.reset()


# ── Knowledge Graph Endpoints ─────────────────────────────────────────────────

@app.post("/api/episodes/{episode_id}/build-kg")
@limiter.limit("2/minute")
async def build_knowledge_graph(request: Request, episode_id: str):
    """
    Build knowledge graph for an episode.

    Runs entity linking + REBEL relation extraction on the full transcript,
    persists to Neo4j if available.  Gated by FEATURE_KNOWLEDGE_GRAPH.
    """
    _check_feature(_feature_flags.enable_knowledge_graph, "knowledge_graph")
    try:
        from src.storage.models import get_session, Episode, Segment
        from src.knowledge.knowledge_graph import KnowledgeGraphBuilder

        session = get_session()
        episode = session.query(Episode).filter(Episode.id == episode_id).first()
        if not episode:
            raise HTTPException(status_code=404, detail=f"Episode {episode_id} not found")

        segments = session.query(Segment).filter(Segment.episode_id == episode_id).all()
        documents = [s.text for s in segments if s.text]

        neo4j_uri = os.getenv("NEO4J_URI", "")
        neo4j_user = os.getenv("NEO4J_USER", "neo4j")
        neo4j_password = os.getenv("NEO4J_PASSWORD", "")

        builder = KnowledgeGraphBuilder(
            neo4j_uri=neo4j_uri or None,
            neo4j_user=neo4j_user,
            neo4j_password=neo4j_password,
        )
        result = builder.build_graph(documents, episode_id=episode_id)
        builder.close()

        return {
            "success": True,
            "episode_id": episode_id,
            "num_entities": result.graph_metadata["num_entities"],
            "num_linked_entities": result.graph_metadata["num_linked_entities"],
            "num_relationships": result.graph_metadata["num_relationships"],
            "processing_time": result.processing_time,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"KG build error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/kg/entities/{qid}")
@limiter.limit("30/minute")
async def get_entity_card(request: Request, qid: str):
    """
    Get entity card with related entities.

    Gated by FEATURE_KNOWLEDGE_GRAPH.
    """
    _check_feature(_feature_flags.enable_knowledge_graph, "knowledge_graph")
    try:
        from src.knowledge.neo4j_store import Neo4jStore

        neo4j_uri = os.getenv("NEO4J_URI", "")
        if not neo4j_uri:
            raise HTTPException(status_code=501, detail="Neo4j not configured")

        store = Neo4jStore(
            uri=neo4j_uri,
            user=os.getenv("NEO4J_USER", "neo4j"),
            password=os.getenv("NEO4J_PASSWORD", ""),
        )
        card = store.query_entity_card(qid)
        store.close()
        return {"success": True, **card}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Entity card error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/kg/path")
@limiter.limit("30/minute")
async def query_kg_path(request: Request, from_qid: str, to_qid: str, max_depth: int = 4):
    """
    Find paths between two entities in the knowledge graph.

    Gated by FEATURE_KNOWLEDGE_GRAPH.
    """
    _check_feature(_feature_flags.enable_knowledge_graph, "knowledge_graph")
    try:
        from src.knowledge.neo4j_store import Neo4jStore

        neo4j_uri = os.getenv("NEO4J_URI", "")
        if not neo4j_uri:
            raise HTTPException(status_code=501, detail="Neo4j not configured")

        store = Neo4jStore(
            uri=neo4j_uri,
            user=os.getenv("NEO4J_USER", "neo4j"),
            password=os.getenv("NEO4J_PASSWORD", ""),
        )
        paths = store.query_path(from_qid, to_qid, max_depth)
        store.close()
        return {"success": True, "paths": paths}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"KG path query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── Transcript Export Endpoint ───────────────────────────────────────────────

@app.get("/api/podcast/{episode_id}/export")
@limiter.limit("20/minute")
async def export_transcript(
    request: Request,
    episode_id: str,
    format: str = "srt",
):
    """
    Export a processed episode's transcript in SRT, WebVTT, or JSON format.

    Parameters
    ----------
    episode_id : str
        Episode identifier.
    format : str
        Output format: ``srt``, ``vtt``, or ``json``.
    """
    from src.asr.formats import TimestampedSegment, export_transcript
    from src.podcast.podcast_summarizer import PodcastSummarizer

    try:
        summarizer = get_podcast_summarizer()
        # Load episode state
        state = summarizer.load_runtime_state(episode_id)
        if not state:
            raise HTTPException(status_code=404, detail=f"Episode {episode_id} not found")

        # Build segments from state
        segments = []
        for seg in state.get("segments", []):
            segments.append(TimestampedSegment(
                text=seg.get("text", ""),
                start=seg.get("start_time", 0.0),
                end=seg.get("end_time", 0.0),
                speaker=seg.get("speaker_id", ""),
            ))

        if not segments:
            # Fallback: create one segment from full transcript
            transcript = state.get("transcript_text", "")
            duration = state.get("duration_seconds", 0.0)
            if transcript:
                segments = [TimestampedSegment(text=transcript, start=0.0, end=duration)]

        content = export_transcript(segments, format=format)

        media_types = {"srt": "text/srt", "vtt": "text/vtt", "json": "application/json"}
        from fastapi.responses import Response
        return Response(
            content=content,
            media_type=media_types.get(format, "text/plain"),
            headers={"Content-Disposition": f'attachment; filename="{episode_id}.{format}"'},
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Export error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── Auth Endpoints ───────────────────────────────────────────────────────────

if _auth_config.enabled:
    from src.api.auth import router as auth_router
    app.include_router(auth_router, prefix="/api/auth", tags=["auth"])

# Episode endpoints for Next.js frontend
from src.api.routes.episodes import router as episodes_router
app.include_router(episodes_router, prefix="/api/episodes", tags=["episodes"])


# ── Async Job Endpoints ──────────────────────────────────────────────────────

@app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    """Poll async job status. Returns pending/started/completed/failed."""
    try:
        from src.api.jobs import get_job
        job = get_job(job_id)
        return JobStatusResponse(
            job_id=job_id,
            status=job["status"],
            result=job.get("result"),
            error=job.get("error"),
        )
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str):
    """Server-Sent Events stream for real-time job progress."""
    try:
        from src.api.jobs import get_job
        # Validate job exists before opening SSE stream
        get_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    from src.api.sse import sse_response
    return sse_response(job_id)


def create_app() -> FastAPI:
    """Create and return the FastAPI application."""
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
