# API Reference

Quick-start cURL recipes for every endpoint. The canonical, auto-generated reference lives at **`http://localhost:8000/docs`** (Swagger / OpenAPI). This doc is the hand-curated companion: copy-paste examples, expected response shapes, and the most common error codes per endpoint.

> See [LOCAL_SETUP_GUIDE.md](LOCAL_SETUP_GUIDE.md) for booting the API. See [FEATURE_FLAGS.md](FEATURE_FLAGS.md) for which `FEATURE_*` env var must be on for which endpoint.

## Conventions

- Base URL: `http://localhost:8000` (local) — set `BASE_URL` env var in your shell to avoid repeating.
- Auth: when `AUTH_ENABLED=1`, every endpoint except `/api/auth/token` and `/healthz` requires `Authorization: Bearer <jwt>`. Get a token from `/api/auth/token`.
- Common error codes:
  - `401` — missing or invalid JWT
  - `429` — quota exceeded (per `User.tier` daily limits)
  - `501` — feature flag disabled (the feature exists but is off — flip the corresponding `FEATURE_*`)
  - `503` — downstream model / service failure (e.g. reranker model load failed, Neo4j unavailable)

## Auth

### `POST /api/auth/token`
Get a JWT.

```bash
curl -X POST -F username=admin -F password=$ADMIN_PASSWORD \
  $BASE_URL/api/auth/token
# → { "access_token": "...", "token_type": "bearer" }
```

### `GET /api/auth/me`
Inspect the calling user + tier + quotas.

```bash
curl -H "Authorization: Bearer $TOKEN" $BASE_URL/api/auth/me
```

### `GET /api/auth/quota`
Current daily usage.

## ASR

### `POST /api/transcribe`
Synchronous transcription of one audio file.

```bash
curl -F "file=@data/samples/example.wav" \
  -F "engine=transformers" \
  $BASE_URL/api/transcribe
# → { "text": "...", "language": "ar", "duration": 12.3, "rtf": 0.18, "segments": [...] }
```

Optional form fields: `engine` ∈ `{transformers, faster-whisper, ensemble}` (ensemble requires `FEATURE_ENSEMBLE=1`); `language` (defaults to `ar`); `return_timestamps` (`word` for word-level).

### `POST /api/asr/warmup`
Pre-load the ASR model (cold-start mitigation). Idempotent.

```bash
curl -X POST $BASE_URL/api/asr/warmup
# → { "warmed": true, "model": "openai/whisper-large-v3", "warmup_ms": 8420 }
```

### `WS /ws/stream`
Real-time streaming ASR (gated by `FEATURE_STREAMING=1`). Send raw 16-bit PCM mono 16 kHz audio chunks. Receive structured JSON messages.

```bash
wscat -c ws://localhost:8000/ws/stream
> <send 1-second WAV chunks as binary frames>
< {"type":"partial","text":"...","t_start":0.0,"t_end":1.2}
< {"type":"stable","text":"...","t_start":0.0,"t_end":5.0,"is_final":false}
```

Backpressure: oldest chunks dropped at 2× buffer. See `/metrics` for `asr_streaming_dropped_chunks_total`.

## Summarization

### `POST /api/summarize`

```bash
curl -X POST -H "Content-Type: application/json" \
  -d '{"text":"<long Arabic article>"}' \
  $BASE_URL/api/summarize
# → { "summary": "...", "compression_ratio": 0.18, "model": "...", "processing_time": 4.2 }
```

Optional: `model` (override default), `max_length`, `min_length`.

## Embeddings & Search

### `POST /api/embed`

```bash
curl -X POST -H "Content-Type: application/json" \
  -d '{"texts":["مرحبا","العالم"]}' \
  $BASE_URL/api/embed
# → { "embeddings": [[...], [...]], "model": "intfloat/multilingual-e5-large", "dim": 1024 }
```

### `GET /api/search`

```bash
curl "$BASE_URL/api/search?q=الذكاء+الاصطناعي&top_k=5&engine=hybrid"
# → { "query": "...", "engine": "hybrid", "results": [ { "rank": 1, "score": 0.91, "doc_id": "...", "text": "..." }, ... ] }
```

`engine` ∈ `{semantic, hybrid, rerank}`. `hybrid` blends BM25 + semantic; `rerank` adds the BGE cross-encoder.

## Podcast Pipeline

### `POST /api/podcast/process`
Async — enqueues a Celery job; returns a `job_id`.

```bash
curl -F "file=@podcast.mp3" -F "title=Episode 1" \
  $BASE_URL/api/podcast/process
# → { "job_id": "8f4...", "status": "pending" }
```

### `POST /api/podcast/url`
Same, but ingest from URL (yt-dlp).

```bash
curl -X POST -H "Content-Type: application/json" \
  -d '{"url":"https://www.youtube.com/watch?v=...","title":"Episode 2"}' \
  $BASE_URL/api/podcast/url
```

URL validator blocks private IPs, cloud-metadata endpoints, and non-http(s) schemes.

### `GET /api/jobs/{id}`

```bash
curl $BASE_URL/api/jobs/8f4...
# → { "job_id": "...", "status": "completed", "result": { "transcript": "...", "summary": "...", "episode_id": "ep_0001" } }
```

Statuses: `pending` → `started` → `completed | failed`.

### `GET /api/podcast/{id}/export?format=srt|vtt|json`

```bash
curl "$BASE_URL/api/podcast/ep_0001/export?format=srt" -o transcript.srt
```

## Question Answering

### `POST /api/qa`
Three engines.

```bash
# Extractive — fast, span-based
curl -X POST -H "Content-Type: application/json" \
  -d '{"question":"ما هو موضوع الحلقة؟","engine":"extractive"}' \
  $BASE_URL/api/qa
# → { "answer": "...", "score": 0.83, "engine": "extractive" }

# RAG — slower, abstractive, with citations + faithfulness score
curl -X POST -H "Content-Type: application/json" \
  -d '{"question":"...","engine":"rag"}' \
  $BASE_URL/api/qa
# → { "answer": "...", "engine": "rag", "citations": [...], "faithfulness_score": 0.81 }

# Hybrid — extractive first, RAG fallback when extractive confidence < 0.3
curl -X POST -H "Content-Type: application/json" \
  -d '{"question":"...","engine":"hybrid"}' \
  $BASE_URL/api/qa
```

Gated by `FEATURE_QA=1`.

## Knowledge Graph

(Gated by `FEATURE_KG=1`; requires Neo4j running.)

### `POST /api/episodes/{id}/build-kg`
Async — enqueues entity linking + REBEL relation extraction.

```bash
curl -X POST $BASE_URL/api/episodes/ep_0001/build-kg
# → { "job_id": "...", "status": "pending" }
```

### `GET /api/kg/entities/{qid}`

```bash
curl $BASE_URL/api/kg/entities/Q42
# → { "qid": "Q42", "name": "...", "related": [ { "qid": "Q...", "predicate": "...", "confidence": 0.78 } ] }
```

### `GET /api/kg/path?from={qid}&to={qid}`
Path query between two entities.

## Advanced NLP

### `POST /api/sentiment` (gated by `FEATURE_SENTIMENT=1`)
### `POST /api/topics` (gated by `FEATURE_TOPIC_MODELING=1`)
### `POST /api/ner`
### `POST /api/diarize` (gated by `FEATURE_DIARIZATION=1`; requires `HF_TOKEN`)

All take `{"text": "..."}` or `{"file": ...}` (diarize only takes audio). See Swagger for exact request shape.

## Health / Metrics

### `GET /healthz`
Liveness check. Always returns 200 with `{"status":"ok"}`.

### `GET /metrics`
Prometheus exposition. Includes:
- `asr_request_seconds`, `asr_real_time_factor`
- `summarization_request_seconds`
- `search_request_seconds`
- `celery_queue_depth`
- `vad_empty_fallback_total`, `reranker_load_failed_total`, `summarizer_truncation_total`
- `asr_streaming_first_token_ms`, `asr_streaming_partial_ms`, `asr_streaming_finalize_ms`, `asr_streaming_dropped_chunks_total`

## Quick Recipes

### Process a podcast end-to-end and watch progress

```bash
# 1. Submit
JOB=$(curl -s -F "file=@podcast.mp3" -F "title=Test" $BASE_URL/api/podcast/process | jq -r .job_id)

# 2. Poll
while true; do
  STATUS=$(curl -s $BASE_URL/api/jobs/$JOB | jq -r .status)
  echo "$STATUS"
  [ "$STATUS" = "completed" ] || [ "$STATUS" = "failed" ] && break
  sleep 3
done

# 3. Get the SRT
EP_ID=$(curl -s $BASE_URL/api/jobs/$JOB | jq -r .result.episode_id)
curl -s "$BASE_URL/api/podcast/$EP_ID/export?format=srt" -o transcript.srt
```

### Authenticated request

```bash
TOKEN=$(curl -s -F username=admin -F password=$ADMIN_PASSWORD $BASE_URL/api/auth/token | jq -r .access_token)
curl -H "Authorization: Bearer $TOKEN" $BASE_URL/api/auth/me
```
