# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to semantic versioning.

Every PR adds an entry under **Unreleased**; release tags move entries to a versioned section.

---

## Unreleased

### Added
- *(start adding entries here)*

---

## 2026-05 — Experimental Module Upgrade Sprint

### Added
- **Knowledge Graph (real)**: `src/knowledge/{entity_linker,relation_extractor,neo4j_store}.py` — mGENRE entity linking, REBEL-large relation extraction, typed Neo4j schema. Endpoints: `POST /api/episodes/{id}/build-kg`, `GET /api/kg/entities/{qid}`, `GET /api/kg/path`. Gated by `FEATURE_KG`.
- **RAG QA**: `RAGQAEngine` in `src/qa/qa_system.py` — hybrid retrieval → LLM generation → faithfulness gate. `/api/qa?engine=extractive|rag|hybrid`.
- **Real question generation**: `src/qa/question_generator.py` — AraT5v2 + LLM prompt + heuristic fallback.
- **Streaming ASR (real)**: `src/asr/streaming.py` rewritten with faster-whisper sliding-window, partial/stable message types, backpressure (drops oldest chunks at 2× buffer), latency tracking. Prometheus metrics `asr_streaming_{first_token,partial,finalize}_ms`, `asr_streaming_dropped_chunks_total`.
- **Model Ensemble (eval-time)**: `--engine ensemble` flag in `src/asr/evaluate_asr.py`; medoid-WER selection across configured models.
- **Neo4j 5 service** in `docker-compose.yml` (gated by `knowledge-graph` profile).
- **Tests**: `tests/test_streaming.py`, `tests/test_qa_rag.py`, `tests/test_kg_integration.py`.
- **Configs**: `QAConfig` (qa_backend, faithfulness_threshold), `StreamingConfig` (buffer_seconds, step_seconds) with `__post_init__` validation.

### Changed
- README "Advanced NLP" section refreshed: 4 modules (Sentiment, Topic Modeling, Diarization, Ensemble) corrected from ⚠️ to ✅; 3 in-progress modules updated; 1 planned (KG) now ✅.
- `docs/MODEL_CARD.md` — full refresh with shipped models (REBEL, mGENRE, AraT5v2, mDeBERTa-XNLI, BGE-reranker-v2-m3, etc.).

### Fixed
- Inverted `enable_ensemble` and `enable_streaming` defaults in `FeatureFlagsConfig`.
- `/ws/stream` echoed placeholder text — now wired to real `StreamingASR.process_chunk`.

---

## 2026-05 — Top-10 Defect & Critical Fix Sprint

### Fixed
- **`src/asr/streaming.py`** — `process_chunk` no longer returns hardcoded `[Chunk N]`; real transcription via Transcriber.
- **`src/knowledge/knowledge_graph.py`** — `FEATURE_KG` flag wiring corrected (was inverted `"0"=="0"`).
- **`src/qa/qa_system.py`** — `generate_questions` now gated by `FEATURE_QA`.
- **`src/api/auth.py`** — startup validation refuses to boot with default passwords when `AUTH_ENABLED=1`.
- **`src/search/hybrid_search.py`** — reranker load failure now logs ERROR + increments `reranker_load_failed_total` Prometheus counter (no more silent identity ranking).
- **`src/asr/preprocessor.py`** — VAD empty-result fallback now warns and increments `vad_empty_fallback_total`.
- **`src/search/hybrid_search.py`** — return type unified to `SearchResults` (parity with `SemanticRetriever`).
- **`src/summarization/summarizer.py`** — hierarchical reduce step now recursively re-reduces when merged text exceeds `max_input_length` (no more silent truncation).
- **`src/podcast/podcast_summarizer.py`** — `save_runtime_state` / `load_runtime_state` migrated from JSON to SQLAlchemy `Episode` / `Segment` ORM (with JSON fallback).

### Added
- **Speaker ID integration** — `SpeakerIdentifier` wired into `PodcastSummarizer` with `enroll_speaker()` and `_identify_speakers()`.
- **Config bounds validation** — `__post_init__` on `SummarizationConfig`, `EmbeddingConfig`, `SearchConfig`.
- **Prometheus counters** — `vad_empty_fallback_total`, `reranker_load_failed_total`, `summarizer_truncation_total`.

---

## 2026-04 — Defect-Fix Sprint (Forced Alignment / ITN / SNR / DER)

### Fixed
- **`src/asr/aligner.py`** — replaced naive char-matching with real `stable-ts` alignment; `normalize_arabic_for_wer` applied pre-alignment; graceful fallback if `stable-ts` unavailable.
- **`src/asr/itn.py`** — recursive-descent number parser; correctly handles compound thousands/hundreds, dual forms, fractions; 21 unit tests in `tests/test_itn.py`.
- **`src/asr/evaluate_asr.py`** — `import numpy as np` hoisted to module scope; SNR signal-power formula DC-corrected (`np.mean((waveform - np.mean(waveform)) ** 2)`).
- **`src/advanced/evaluate_diarization.py`** — replaced placeholder `der_values.append(1.0)` with real `pyannote.metrics.DiarizationErrorRate` against AMI / RTTM directory (`--rttm-dir` CLI flag).
- **`src/utils/metrics.py`** — `compute_bootstrap_ci` warns when `n < 30`.
- **`src/summarization/evaluate_summarization.py`** — catches `(OSError, ValueError)` on tokenizer load failure.
- **`requirements.txt`** — `stable-ts>=2.0`, `pyannote.metrics>=3.2,<5` promoted to hard deps.

---

## 2026-04 — ASR Specialist Sprint

### Added
- **Acoustic preprocessing**: `RMSNormalizer` (EBU R128 via pyloudnorm), DC-offset removal, clipping detection, bandwidth tagging, optional DeepFilterNet/Demucs denoising in `src/asr/preprocessor.py`.
- **Whisper decoding gates**: `avg_logprob`, `no_speech_prob`, `compression_ratio` filtering; temperature ladder `[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]`; `initial_prompt` biasing across chunks; `hotwords` support.
- **Long-form alignment**: `src/asr/aligner.py` (WhisperX-style), `src/asr/itn.py` (Arabic ITN), cross-chunk fuzzy-match dedup via `difflib.SequenceMatcher`.
- **Evaluation rigor**: `compute_bootstrap_ci`, `compute_wer_by_length_bucket`, `compute_confusion_matrix`, `compute_hallucination_rate`, `compute_wer_by_speaker`, `evaluate_snr_robustness` (white noise injection at SNR ∈ {5, 10, 20} dB), `src/advanced/evaluate_diarization.py` (DER).
- **Production**: `POST /api/asr/warmup`, language-detection sanity test.

---

## 2026-04 — Metric Improvement Sprint

### Added
- **Metrics rewrite** (`src/utils/metrics.py`): `compute_cer`, `compute_wer_detailed` (sub/ins/del/hits), `compute_rouge` with optional Arabic tokenization + `rougeLsum`, `compute_bertscore`, `compute_bleu`, `compute_hit_at_k`, `compute_ndcg_at_k`, `compute_map`, `compute_ranking_metrics_curve` (P/R/Hit/nDCG@K=[1,3,5,10] + MRR + MAP).
- **Eval drivers** (`evaluate_asr.py`, `evaluate_summarization.py`, `evaluate_search.py`, `evaluate_embeddings.py`): `trust_remote_code=True`, baseline saving to `outputs/results/baselines/`, `--engine semantic|hybrid|rerank` flag for search.
- **Models**: `FasterWhisperASR` (CTranslate2 backend); `src/asr/postprocess.py` (punctuation restoration); `src/asr/dialect_router.py` (keyword-based dialect detection); `src/summarization/llm_summarizer.py` (Jais/AceGPT/API adapter); E5-style `query: ` / `passage: ` prefixes auto-applied in `src/embeddings/encoder.py`; `chunk_texts()` in `src/search/indexer.py` (~256 words, 50 overlap); `bge-reranker-v2-m3` recommended.
- **Tests**: `TestASRE2E` (WER ≤ 0.40, CER ≤ 0.25), `TestSegmentLevelWER`, `TestSummarizationE2E` (ROUGE-1 ≥ 0.20), `TestSearchE2E` (MRR ≥ 0.50).
- **CI regression gate**: `scripts/check_regression.py` (CI-aware: requires non-overlapping bootstrap CIs); GitHub Actions `metric-regression` job.

### Changed
- Default ASR model: GPU → Whisper Large v3, CPU → Whisper Small AR (auto-selected in `__post_init__`).
- Default embedding: `intfloat/multilingual-e5-large` (LaBSE retained as fallback).
- Summarization defaults: `length_penalty 2.0 → 1.0`, `num_beams 4 → 5`, `no_repeat_ngram_size 3 → 4`.

---

## 2026-03 — Production Readiness Sprint (P0 / P1 / P2)

### Added
- **Feature flags**: `FeatureFlagsConfig` + `_check_feature` helper; experimental endpoints return 501 when disabled.
- **Real diarization**: `src/advanced/diarization.py` rewritten — `pyannote.audio` 3.x primary + SpeechBrain ECAPA-TDNN fallback. Replaces text-length clustering placeholder.
- **VAD chunking**: Silero VAD lazy-loaded in `src/asr/preprocessor.py`; chunks on speech boundaries with fixed-chunk fallback.
- **Async jobs**: `src/api/jobs.py` (in-memory + Redis) and `src/api/celery_worker.py` (Celery tasks `process_podcast_file`, `process_podcast_url`); `GET /api/jobs/{id}` polling.
- **Persistent metadata**: SQLAlchemy ORM (`src/storage/models.py`) — `Episode`, `Segment`, `Job`, `UserQuota`; SQLite (dev) / Postgres (prod).
- **Object storage**: `src/storage/backend.py` — `StorageBackend` ABC, `LocalStorageBackend`, `S3StorageBackend`; factory routes via `STORAGE_BACKEND`.
- **Auth**: `src/api/auth.py` — JWT + OAuth2 with per-user daily quotas; `/api/auth/{token,me,quota}`; gated by `AUTH_ENABLED`.
- **Input validation**: `src/utils/input_validation.py` — `validate_audio_upload` (extension, MIME, 500 MB cap), `validate_url_input` (SSRF protection — blocks private IPs, cloud metadata endpoints, enforces http/https).
- **QA**: real extractive QA via `ZeyadAhmed/AraElectra-Arabic-SQuADv2-QA`; Arabic interrogative-prefix question generation.
- **Output formats**: `src/asr/formats.py` — SRT, WebVTT, JSON exporters; `transcribe_file_timestamped` surfaces word-level timestamps; `GET /api/podcast/{id}/export?format=...`.
- **CI/CD**: `.github/workflows/ci.yml` — ruff + mypy lint; pytest matrix (3.10 / 3.11 / 3.12); pip-audit + Trivy; Docker build on tag.
- **Observability**: `src/utils/observability.py` — structured JSON logs, Sentry, OpenTelemetry tracing, Prometheus metrics; `/metrics` endpoint.
- **Test coverage**: `setup.cfg` with `pytest-cov`; deterministic seeds via `DETERMINISTIC=1`.
- **UX**: search results in Gradio Search tab linked to playable audio segment.
- **Pre-commit hooks**: ruff + detect-secrets.
- **Model card**: `docs/MODEL_CARD.md`.
- **Infra**: Redis 7-alpine, Postgres 16-alpine, Celery worker service in `docker-compose.yml`; new deps for `pyannote.audio`, `celery`, `redis`, `sqlalchemy`, `psycopg2-binary`, `boto3`, `python-jose`, `passlib`.
- **`.env.example`** — comprehensive env var documentation.

---

## Earlier — Initial Build

The initial implementation covered the project brief: ASR (Whisper Small AR + Large v3 + Wav2Vec2 XLSR-53 AR), summarization (AraT5 + mT5 + AraBART), embeddings (LaBSE + AraGemma + MPNet), FAISS search + BM25 hybrid, podcast pipeline, Gradio demo, FastAPI surface, evaluation scripts (WER, ROUGE, P@K, R@K, MRR), and dataset auto-download for Common Voice Arabic, MASC, XL-Sum Arabic, ARCD.
