# Troubleshooting

Common failures encountered while running the system locally or debugging production issues. Each entry lists the symptom (often the exact error string), the cause, and the fix. For production-incident playbooks see [RUNBOOK.md](RUNBOOK.md).

## Setup & Install

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | Running script from wrong directory | `cd` to repo root and run `python -m <package>...` or use absolute imports already present in scripts |
| `pip install` fails on `torch` (Windows) | Wrong wheel for OS/Python combo | Install from `https://pytorch.org/get-started/locally/` selecting your OS and CUDA version |
| `pip install` fails on `faiss-cpu` | Python 3.13+ not yet supported | Use Python 3.10–3.12 |
| `validate_startup.py` warns about missing models | Models not yet downloaded | Run `python scripts/download_models.py --models whisper-small-ar labse arat5` |
| `ffmpeg not found` from yt-dlp | ffmpeg not on `PATH` | Install ffmpeg system-wide: `winget install Gyan.FFmpeg` (Windows) or `brew install ffmpeg` (mac) |

## Models & Datasets

| Symptom | Cause | Fix |
|---|---|---|
| `OSError: Can't load tokenizer` for an Arabic model | Tokenizer files missing or `use_fast=True` incompatible | Code already falls back to `use_fast=False`. If still failing, delete the cached model (`~/.cache/huggingface/hub/`) and retry |
| `pyannote 401 Unauthorized` | `HF_TOKEN` missing or pyannote license not accepted | Visit `huggingface.co/pyannote/speaker-diarization-3.1`, click "Agree and access repository", regenerate token, set `HF_TOKEN` in `.env`, restart |
| `Model download timeout` / `Connection broken` | Hub rate-limit or large file | `export HF_HUB_ENABLE_HF_TRANSFER=1` and retry; or pre-download to a shared `HF_HOME` |
| `Dataset scripts are no longer supported` | Old `load_dataset` API | All eval scripts pass `trust_remote_code=True`; if you see this, you're on an old branch — pull latest |
| Common Voice Arabic loader fails | `mozilla-foundation/common_voice` requires HF token + license | Set `HF_TOKEN` and accept the dataset terms; or use MASC: `python -m src.asr.evaluate_asr --dataset masc` |

## Services / Stack

| Symptom | Cause | Fix |
|---|---|---|
| `psycopg2.OperationalError: could not connect to server` | Postgres not running or wrong port | `docker ps` to confirm; `docker run -d --name pg-local -p 5432:5432 -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=podcasts postgres:16-alpine` |
| `redis.exceptions.ConnectionError: Error 111` | Redis not running | `docker run -d --name redis-local -p 6379:6379 redis:7-alpine` |
| Celery worker doesn't pick up jobs | Worker started before Redis was ready, or wrong broker URL | Restart worker; verify `CELERY_BROKER_URL` matches the Redis URL |
| `database "podcasts" does not exist` | Postgres container created without `POSTGRES_DB` env var | Recreate the container with `-e POSTGRES_DB=podcasts` |
| `relation "episodes" does not exist` | Schema not initialized | `python -c "from src.storage.models import init_db; init_db()"` |
| `Neo4j connection refused` | Container not started or `NEO4J_URI` wrong | `docker compose --profile knowledge-graph up -d neo4j`; verify `NEO4J_URI=bolt://localhost:7687` |

## API & Auth

| Symptom | Cause | Fix |
|---|---|---|
| Server refuses to boot: "default password detected" | `AUTH_ENABLED=1` with default `JWT_SECRET` / `ADMIN_PASSWORD` / `USER_PASSWORD` | Set non-default values in `.env`. **Never** disable the validator — this guard exists for a reason |
| `401 Unauthorized` on every request | Missing `Authorization: Bearer <jwt>` header | Get a token from `/api/auth/token` first |
| `429 Too Many Requests` | Quota exhausted (per `User.tier`) | Wait for quota reset (daily) or raise the user's tier |
| `501 Not Implemented` from a feature endpoint | Feature flag is off | Flip the corresponding `FEATURE_*` env var in `.env` and restart the API. See [FEATURE_FLAGS.md](FEATURE_FLAGS.md) |
| `503 Service Unavailable` from `/api/search?engine=rerank` | Reranker model failed to load | Check `reranker_load_failed_total` in `/metrics`; check FastAPI logs for the load error; ensure the model name in `SearchConfig.reranker_model` is reachable |
| `502 Bad Gateway` behind a proxy | API not running or crashed | Check container logs; the API doesn't run a fixed port if you've overridden `--port` |
| WebSocket closes immediately | `FEATURE_STREAMING=0` | Flip it on, restart the API |

## ASR-Specific

| Symptom | Cause | Fix |
|---|---|---|
| Streaming returns nothing | `FEATURE_STREAMING=0` or wrong audio format | Audio must be 16-bit PCM mono 16 kHz; flip `FEATURE_STREAMING=1` |
| Whisper outputs English on an Arabic clip | Language detection slipped (rare with `language="ar"` forced) | Confirm you're not calling the raw Whisper pipeline directly; the Transcriber wrapper forces `language="ar"` |
| `CUDA out of memory` on Whisper Large v3 | Concurrent jobs exceed GPU VRAM | Lower `CELERY_CONCURRENCY` or switch worker to `ASR_BACKEND=faster-whisper` (int8 ≈ 2 GB) |
| Transcript has long repetitive runs ("بوس بوس بوس...") | Whisper hallucinated; gates not firing | Confirm `compression_ratio_threshold=2.4`, `no_speech_threshold=0.6`, `logprob_threshold=-1.0` are set; check VAD is active (`vad_empty_fallback_total` should be near zero) |
| Word timestamps off by 100–300 ms | Using Whisper's native timestamps without alignment | Call `transcribe_file_timestamped` and ensure the aligner ran (`stable-ts` available); check logs for "stable_whisper unavailable" warning |
| `FasterWhisper` complains about CUDA | `ASR_BACKEND=faster-whisper` set but no CUDA | Either install CUDA-compatible CTranslate2 or set `ASR_BACKEND=transformers` |

## Search / Embeddings

| Symptom | Cause | Fix |
|---|---|---|
| Search returns garbage rankings | FAISS index corrupted or built with different model than current | Rebuild: `python scripts/build_search_index.py --source arcd` (or whichever source) |
| `dimension mismatch` on FAISS query | Index built with one embedding model, query encoded with another | Rebuild index with the current embedding model |
| Hybrid search slower than expected | Cross-encoder reranker is the bottleneck (~50 ms per pair) | Cap `top_k_for_rerank`; cache reranker outputs by `(query_hash, doc_ids)`; or switch to `engine=hybrid` (no rerank) |

## Summarization / QA

| Symptom | Cause | Fix |
|---|---|---|
| ROUGE looks unchanged after a model swap | Tokenization not Arabic-aware | `compute_rouge` accepts `tokenizer="pyarabic"`; ensure it's passed at the eval call site |
| RAG QA returns "I don't know" too often | Faithfulness threshold too strict OR retriever returning weak passages | Lower `faithfulness_threshold` in `QAConfig`; switch retriever to `engine=hybrid` |
| Long summary gets silently truncated | Hierarchical reduce step exceeded `max_input_length` | Confirm you're on the latest code (`summarizer.py:196-224` should recurse); if still happening, file a bug |

## Eval / CI

| Symptom | Cause | Fix |
|---|---|---|
| `check_regression.py` fails CI | A change moved a metric beyond tolerance | Compare against `outputs/results/baselines/`; if intentional, regenerate baselines and commit; if not, revert |
| Bootstrap CI very wide | Sample size too small (`n < 30`) | Run with `--max-samples 200` minimum; the metric helper warns at `n < 30` |
| `pytest` skips many tests | GPU-required tests skipped on CPU machines | Expected; run on a GPU machine for full coverage |

## Logs & Diagnostics

```powershell
# Enable verbose logs
$env:LOG_LEVEL="DEBUG"; python scripts/run_api.py

# Inspect the last failed job
psql $env:DATABASE_URL -c "SELECT id, status, error FROM jobs ORDER BY created_at DESC LIMIT 5;"

# Inspect Celery worker state
celery -A src.api.celery_worker inspect active
celery -A src.api.celery_worker inspect reserved

# Check Prometheus metrics for hot signals
curl -s http://localhost:8000/metrics | Select-String "vad_empty_fallback_total|reranker_load_failed_total|summarizer_truncation_total|asr_streaming_dropped_chunks_total"
```

## Reproducing a Customer Report

1. Get the `episode_id` and timestamp from the report.
2. Pull the audio: `curl "$BASE_URL/api/audio/$EPISODE_ID" -o repro.wav`.
3. Run with verbose logs: `LOG_LEVEL=DEBUG python -m src.podcast.podcast_summarizer process repro.wav`.
4. Compare the generated transcript / summary against the reported issue. Capture the relevant log lines.
5. If WER-related, run the same audio through `evaluate_asr.py --max-samples 1` against the customer's claimed transcription.

## Diffing a Regression Baseline

```bash
# What changed since last green build?
python scripts/check_regression.py \
  --baseline outputs/results/baselines/main.json \
  --current  outputs/results/full_evaluation.json \
  --verbose
```

If you need to update the baseline (intentional change):

```bash
cp outputs/results/full_evaluation.json outputs/results/baselines/main.json
git add outputs/results/baselines/main.json
git commit -m "chore(baselines): update after <reason>"
```

## Still Stuck?

- Run `python scripts/validate_startup.py` — it catches 80% of setup issues.
- Check `outputs/logs/` and the relevant container's stdout.
- Re-read [LOCAL_SETUP_GUIDE.md](LOCAL_SETUP_GUIDE.md) — make sure you didn't skip a step.
- File an issue with: command run, full traceback, environment (OS, Python, GPU), and `pip freeze | grep -i -E 'torch|whisper|pyannote|transformers|faiss'`.
