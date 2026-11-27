# Feature Flags

Every experimental or expensive feature in the system is gated behind a `FEATURE_*` env var. Disabled features either return `501 Not Implemented` from the REST API or skip themselves silently in the pipeline (with a logged warning). This doc is the canonical reference.

## How Gating Works

- All flags are defined on `FeatureFlagsConfig` in [`config/settings.py`](../config/settings.py).
- Each flag reads from an env var; default is set in code.
- The helper `_check_feature(name)` in [`src/api/app.py`](../src/api/app.py) raises `HTTPException(501, ...)` when the flag is off, so disabled endpoints never expose stale or stubbed behavior to clients.
- The pipeline modules also call `_check_feature` so disabling a flag cleanly removes its overhead (no model load, no extra request latency).

## The Flags

| Flag | Default | What it gates | Latency cost (per request) | Extra deps | When to enable |
|---|---|---|---|---|---|
| `FEATURE_SENTIMENT` | `1` | `/api/sentiment` (AraBERT classifier) | +0.2–0.5 s | none — model included | Always — production-grade |
| `FEATURE_TOPIC_MODELING` | `1` | `/api/topics` (BERTopic + LDA fallback) | +1–3 s on first call (clustering); cached after | sentence-transformers, hdbscan (BERTopic optional) | Always — production-grade |
| `FEATURE_QA` | `1` | `/api/qa` (extractive AraElectra; RAG via `engine=rag`) | +0.5–2 s extractive; +3–8 s RAG | LLM via `LLM_API_KEY` if `engine=rag` | Always; switch to `engine=hybrid` for best quality |
| `FEATURE_STREAMING` | `0` | `/ws/stream` (faster-whisper sliding-window) | continuous; first-token p50 ~5 s | `faster-whisper` (already required) | Enable when shipping live transcription |
| `FEATURE_DIARIZATION` | `0` | `/api/diarize`, diarization step in `process_podcast` | +30–90 s for a 60-min episode | `pyannote.audio>=3`, **`HF_TOKEN`** with [pyannote license](https://huggingface.co/pyannote/speaker-diarization-3.1) accepted | Enable for multi-speaker shows (interviews, panels) |
| `FEATURE_KG` | `0` | `POST /api/episodes/{id}/build-kg`, `GET /api/kg/*` | +5–15 min per 60-min episode (REBEL is slow) | `pyannote.metrics`, REBEL + mGENRE downloads (~3 GB), **Neo4j running** | Only when graph queries are an actual product need |
| `FEATURE_ENSEMBLE` | `0` | `/api/transcribe?engine=ensemble`, eval-time `--engine ensemble` | 3× normal ASR cost | none | **Eval time only** — not for production runtime |
| `FEATURE_CHAPTERS` | `0` | Chapter detection during podcast processing | +10–30 s per episode | none — uses existing `Summarizer` + `SemanticEncoder` | Enable for episodes >20 min |
| `FEATURE_FAITHFULNESS` | `0` | NLI faithfulness check on summaries / RAG answers | +2–5 s per summary | mDeBERTa-XNLI download (~600 MB) | Enable in production for hallucination detection |
| `FEATURE_FEEDS` | `0` | RSS auto-ingest Celery beat task | continuous (every 30 min) | `feedparser`, Celery beat | Enable for podcast subscription product |
| `FEATURE_DIALECT` | `0` | Dialect classification + dialect-specific Whisper routing | +1–2 s per episode (LID pass) | MMS-LID-256 download (~1 GB) | Enable when serving dialectal podcasts |

## Adding a New Flag

1. Add field to `FeatureFlagsConfig` in `config/settings.py`:
   ```python
   enable_my_feature: bool = os.getenv("FEATURE_MY_FEATURE", "0") == "1"
   ```
2. Add to `.env.example` with a comment.
3. In your code (typically a FastAPI route or a pipeline stage):
   ```python
   _check_feature("my_feature", "MyFeature")
   ```
4. Add a row to the table above. Include latency cost, deps, and when-to-enable guidance.
5. Add a smoke test in `tests/` that hits the endpoint with the flag both off (expects 501) and on (expects success).

## Operational Notes

- `_check_feature` raises **501** specifically (not 403/404) so clients can distinguish "feature exists but disabled here" from "feature doesn't exist."
- Flipping a flag from `1` → `0` does **not** require a code change, only a server restart.
- Flags are read at process start; do not toggle them mid-flight.
- For multi-instance deployments, all instances must share flag state (set the env var in your orchestration layer, not per-pod).
- Latency costs above assume warm models. Cold-start adds 5–30 s on first call per model.

## See Also

- [LOCAL_SETUP_GUIDE.md](LOCAL_SETUP_GUIDE.md) — how to set the flags locally
- [API_REFERENCE.md](API_REFERENCE.md) — which endpoints each flag controls
- [RUNBOOK.md](RUNBOOK.md) — what to do when a feature misbehaves in production
