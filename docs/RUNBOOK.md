# Runbook — Operating the Arabic Podcast Summarizer

On-call playbook for production incidents. Each entry: **symptom → diagnosis → action**. Keep this doc lean — when you fix a new failure mode, add a row.

> Prerequisites for on-call: read access to Sentry, Prometheus/Grafana, Postgres, Redis, S3, FastAPI logs, Celery worker logs, Neo4j (if `FEATURE_KG=1`).

---

## Quick Triage

1. Is the API responding? — `curl http://api/healthz` → 200 expected.
2. Is the Celery worker draining? — Prometheus `celery_queue_depth` should trend down, not up.
3. Are model loads succeeding? — search FastAPI logs for `loaded model` lines after the last restart.
4. Has WER / ROUGE / MRR drifted? — check the latest `outputs/results/baselines/` against the regression gate from `scripts/check_regression.py`.

---

## Symptom → Action

### Compute / Capacity

| Symptom | Diagnosis | Action |
|---|---|---|
| `CUDA out of memory` in worker logs | Concurrent jobs exceeded GPU VRAM (Whisper Large v3 ≈ 6 GB) | Reduce `CELERY_CONCURRENCY` or move some workers to `ASR_BACKEND=faster-whisper` (int8 ≈ 2 GB). Consider routing to a CPU worker tier for non-urgent jobs. |
| Celery queue grows unbounded | Workers crashed or are hanging on a single big job | `celery -A src.api.celery_worker inspect active`; restart workers; check Sentry for the offending job; cap per-job duration via `max_audio_duration` config. |
| FastAPI p99 latency spike, no GPU pressure | Cold model load (5–30 s per model) | Hit `POST /api/asr/warmup` after every deploy; pre-load embeddings on worker startup; raise `KEEPALIVE` on the load balancer. |
| Streaming first-token latency >10 s | faster-whisper backend missing or running on CPU when GPU expected | Check `/metrics` `asr_streaming_first_token_ms`; verify `ASR_BACKEND=faster-whisper` and CUDA visible inside the container. |

### Data / Storage

| Symptom | Diagnosis | Action |
|---|---|---|
| `psycopg2.OperationalError: too many connections` | Each worker opens its own pool; under load the total exceeds `max_connections` | Lower SQLAlchemy `pool_size` per worker, raise Postgres `max_connections`, or front Postgres with PgBouncer. |
| Postgres CPU pegged | Missing index or long-running query on `episodes` | `pg_stat_activity`; explain the slow query; add the missing index in a migration. |
| Redis OOM (`OOM command not allowed when used memory > maxmemory`) | Job results accumulating in `CELERY_RESULT_BACKEND` | Set `result_expires` on Celery (default 24h is too long for some workloads); raise Redis `maxmemory` and set `maxmemory-policy allkeys-lru`. |
| S3 throttle (`SlowDown`, `503 Service Unavailable`) | Burst writes during batch processing | Add jittered exponential backoff in `S3StorageBackend.put_file`; pre-warm partitions with random key prefixes. |
| FAISS index corruption (search returns garbage / 500) | Index file truncated mid-write or version mismatch | Stop the API; restore the last known-good index from S3; rebuild from Postgres if no backup: `python scripts/build_search_index.py --source episodes`. |

### Models / Tokens

| Symptom | Diagnosis | Action |
|---|---|---|
| `pyannote 401 Unauthorized` | `HF_TOKEN` missing or license not accepted | On the HF account that owns the token, accept terms at [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1); rotate `HF_TOKEN` in the env and restart workers. |
| HF model download timeout | HF Hub throttling or large file | Set `HF_HUB_ENABLE_HF_TRANSFER=1`; cache to S3 and serve via `HF_HOME` pointing to a shared volume. |
| LLM API rate-limit / cost spike (`SUMMARIZER_BACKEND=llm` or RAG QA) | Burst traffic | Drop to local `SUMMARIZER_BACKEND=arat5`; route RAG to extractive QA via `engine=hybrid` while you investigate. |
| Neo4j connection refused | Container down or wrong host | `docker compose ps neo4j`; restart with `docker compose --profile knowledge-graph up -d neo4j`; check `NEO4J_URI` in env. |

### Quality / Regressions

| Symptom | Diagnosis | Action |
|---|---|---|
| `check_regression.py` fails CI | A model swap or library update degraded WER / ROUGE / MRR beyond tolerance | Compare against `outputs/results/baselines/`; if intentional, update baselines and document in `CHANGELOG.md`; if not, revert. |
| `hallucination_rate` Prometheus alert fires | Whisper hallucinating on silence/music; gates not firing | Confirm `no_speech_threshold`, `logprob_threshold`, `compression_ratio_threshold` are set; check VAD model loaded (`vad_empty_fallback_total` rising = bad sign). |
| RAG faithfulness < 0.5 on average | Retriever returning weak passages, or LLM hallucinating | Check `/api/qa?engine=hybrid` — should fall back to extractive when faithfulness is low. Inspect retrieved passages: are they topically relevant? If not, rebuild the search index with `engine=hybrid`. |
| Per-speaker WER spikes for one speaker | Mic / SNR issue with that speaker, not a system bug | Surface in the UI; suggest a mic check to the user; ensure RMS normalization fired for the episode. |

### Auth / Security

| Symptom | Diagnosis | Action |
|---|---|---|
| Server refuses to boot with "default password" error | `AUTH_ENABLED=1` but `JWT_SECRET` / `ADMIN_PASSWORD` / `USER_PASSWORD` are defaults | Set non-default values in env; restart. **Never** disable the validator. |
| Spike in 401s | JWT secret rotated without rolling tokens | Communicate the rotation; users must re-login; consider grace period with two valid secrets. |
| Spike in 429s on a single user | Quota exhausted (per `User.tier`) | Confirm via `/api/auth/quota`; if legitimate burst, temporarily raise via `UserQuota` row update; if abuse, leave as-is. |
| SSRF attempt in logs (`/api/podcast/url` with private IP) | Validator working — no action needed | Confirm `validate_url_input` rejected; document in incident log if pattern continues. |

---

## Where to Look

| What | Where |
|---|---|
| Sentry | (set the team URL here) |
| Prometheus | `http://<api-host>:8000/metrics` per instance; Grafana dashboards in `ops/grafana/` (todo) |
| FastAPI logs | `outputs/logs/api.log` or container stdout |
| Celery logs | `outputs/logs/celery.log` or container stdout |
| Postgres | `psql $DATABASE_URL` |
| Redis | `redis-cli -u $REDIS_URL` |
| Neo4j | `cypher-shell -a $NEO4J_URI` |
| Eval baselines | `outputs/results/baselines/*.json` |

## Scaling Knobs

- **More throughput on async jobs**: increase Celery worker replicas (`docker compose up -d --scale celery=4`); monitor GPU contention.
- **Lower latency on sync transcribe**: switch backend to `faster-whisper` (`ASR_BACKEND=faster-whisper`).
- **Lower latency on search**: enable hybrid only when needed; cache reranker outputs by `(query_hash, top_k)`.
- **Cost reduction**: route free-tier users to Whisper Small; paid tier to Whisper Large v3 + WhisperX alignment + ITN; configure via `User.tier`.

## Incident Hygiene

- File an entry in `docs/CHANGELOG.md` under "Unreleased / Fixed" for any code change made during an incident.
- If you discover a new failure mode, add a row above before closing the incident.
- Rotate any secrets exposed in logs (HF_TOKEN, JWT_SECRET, S3 keys).

## Escalation

- **Primary on-call**: (set rotation here)
- **Secondary on-call**: (set rotation here)
- **Domain experts**: ASR — (name); Search — (name); Ops — (name)
