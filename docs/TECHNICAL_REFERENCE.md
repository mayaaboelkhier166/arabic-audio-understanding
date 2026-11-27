# Technical Reference

A single reference for everything the Arabic Audio Understanding & Podcast Summarizer project depends on, **why** that specific choice was made (vs. alternatives), how the pieces fit together, and what every evaluation metric actually measures.

This is the document to send a new engineer, a reviewer, or a graduate-thesis examiner — it explains both the **what** and the **why**.

---

## 1. System Overview

The system converts Arabic (or English) audio into structured, searchable knowledge. Given a podcast file or URL, it:

1. **Transcribes** the audio with an ASR model (speech → text).
2. **Cleans** the transcript (collapses Whisper hallucination loops, restores punctuation, removes silence chunks).
3. **Summarizes** the transcript with a language-routed neural summarizer.
4. **Diarizes** (optional) — separates speakers across the timeline.
5. **Embeds** the transcript and per-segment chunks into a dense vector space.
6. **Indexes** them in FAISS for semantic + keyword + reranked search.
7. **Spots keywords**, runs **NER**, **sentiment**, **topic modeling**, optionally builds a **knowledge graph**.
8. **Serves** the result via a FastAPI REST/WebSocket backend, persists it in Postgres, exposes it through a Next.js UI.

The brief that motivated this codebase (Mozilla Common Voice Arabic + ARCD + XL-Sum) became the v1 evaluation harness; the current system extends it to a podcast product with auth, async jobs, and language-aware routing.

---

## 2. Architecture

### 2.1 Block diagram

```
                ┌────────────────────────────────────────┐
   Audio file  →│  Pre-conversion  (ffmpeg → mono 16k)   │  Frontend
   YouTube URL  │   src/podcast/podcast_summarizer.py    │  (Next.js
   Voice memo  →│   src/utils/audio_downloader.py        │   on :3001)
                └─────────────────┬──────────────────────┘     │
                                  ▼                            ▼
                ┌────────────────────────────────────────┐  ┌──────────┐
                │  AudioPreprocessor                     │  │ Browser  │
                │  src/asr/preprocessor.py               │  │  audio   │
                │   • Silero VAD chunking                │  │  player  │
                │   • RMS / peak normalisation           │  │  ⌘K      │
                │   • DC offset, clipping, bandwidth     │  │  search  │
                │   • Optional DeepFilterNet denoise     │  └──────────┘
                └─────────────────┬──────────────────────┘
                                  ▼
                ┌────────────────────────────────────────┐
                │  ASR  (language-routed)                │
                │  src/asr/{models,transcriber}.py       │
                │   ar  →  OmniASR  (or Whisper Small AR)│
                │   en  →  Whisper                        │
                │  + per-chunk hallucination filter      │
                │  + initial_prompt threading            │
                │  + stable-ts forced word alignment     │
                │  + Arabic ITN (numbers → digits)       │
                │  + punctuation restoration             │
                └─────────────────┬──────────────────────┘
                                  ▼
              ┌─────────┐  ┌────────────┐  ┌────────────────┐
              │Diarize  │  │ Summarize  │  │ Keyword spot   │
              │pyannote │  │ (routed)   │  │ substring +    │
              │ECAPA-FB │  │ ar→AraBART │  │ semantic       │
              └─────────┘  │ en→BART-CNN│  └────────────────┘
                           │ x →mT5     │
                           └─────┬──────┘
                                 ▼
                       ┌──────────────────┐
                       │ Quality gate     │
                       │ (drop garbage)   │
                       └────────┬─────────┘
                                ▼
                ┌──────────────────────────────────┐
                │  Embeddings  (E5-large/LaBSE)    │
                │  src/embeddings/encoder.py       │
                └──────────────┬───────────────────┘
                               ▼
                ┌──────────────────────────────────┐
                │  FAISS (IndexFlatIP) + BM25 +     │
                │  bge-reranker-v2-m3  (optional)  │
                │  src/search/{indexer,retriever,  │
                │              hybrid_search}.py   │
                └──────────────┬───────────────────┘
                               ▼
                ┌──────────────────────────────────┐
                │  REST + WS API  (FastAPI)        │
                │  src/api/app.py                  │
                │   • JWT auth + per-user quotas   │
                │   • Celery async jobs            │
                │   • SSE progress for UI          │
                │   • Prometheus + Sentry + OTel   │
                └──────────────────────────────────┘
```

### 2.2 Process model

| Process | Purpose | Default port |
|---|---|---|
| `python scripts/run_api.py` (uvicorn) | FastAPI HTTP/WebSocket | 8080 |
| `celery -A src.api.celery_worker worker` | Background podcast jobs | — |
| `redis-server` (Docker) | Celery broker + job-state store | 6379 |
| `postgres` (Docker) | Persistent episode/segment/user metadata | 5432 |
| `npm run dev` in `frontend/` | Next.js production UI | 3001 |
| `python demo/app.py` | Internal Gradio demo | 7860 |
| Optional: `neo4j` (Docker, profile-gated) | Knowledge-graph store | 7474 / 7687 |

### 2.3 Data lifecycle

1. Upload / URL → temp file in `data/temp/`
2. ffmpeg pre-conversion → mono 16 kHz WAV in `outputs/converted/`
3. `process_podcast` orchestrator runs all stages, calling `update_job(job_id, ...)` after each — the SSE endpoint streams those updates to the frontend.
4. Final transcript + summary + segments persisted via SQLAlchemy to Postgres.
5. Audio file uploaded to `StorageBackend` (`local/` or S3).
6. FAISS index updated on disk under `outputs/indexes/`.
7. Result returned to caller; frontend redirects to `/episodes/<id>`.

### 2.4 Design principles

- **Factory pattern** everywhere — swap a model by changing one config string.
- **Lazy-loaded models** — nothing loads until first use; aggressive `gc.collect()` between models on CPU.
- **Dataclass results** (`TranscriptionResult`, `SummaryResult`, `SearchResults`, `PodcastResult`, `DiarizationResult`) — typed, self-documenting outputs from every stage.
- **Defense in depth** — `to_mono_1d()` is called at every model boundary even though `load_audio` already enforces it; hallucination filter runs per-chunk AND at the summarizer's input gate.
- **Feature flags** for everything experimental — disabled features return HTTP 501 instead of pretending to work.
- **Local-first datasets** — `data/raw/<name>/<split>/` Arrow snapshots are loaded before HF Hub is contacted.

---

## 3. Models — what we use and why

### 3.1 Speech Recognition (ASR)

| Model | Repo ID | Why we picked it | When it runs |
|---|---|---|---|
| **OmniASR LLM 1B** | `omniASR_LLM_Unlimited_1B_v2` (Meta) | SOTA on 1 600+ languages including Arabic (`arb_Arab`); unlimited audio length; W2V2 encoder + LLM decoder gives noticeably better dialectal Arabic transcription than Whisper Small AR | Default for `language=ar` (falls back to Whisper if WSL/`fairseq2` unavailable) |
| **Whisper Large v3** | `openai/whisper-large-v3` | Best Whisper accuracy; multilingual; 30-s window with the standard inference recipe | GPU default; English/auto-detect |
| **Whisper Small Arabic** | `ayoubkirouane/whisper-small-ar` | Small (244 M params) → fast on CPU; community fine-tune on Arabic | CPU default; Arabic fallback when OmniASR fails |
| **Wav2Vec2 XLSR-53 Arabic** | `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` | Different architecture family (CTC vs encoder-decoder) — useful for ensemble diversity | Eval comparison; not the default |
| **faster-whisper** | `faster-whisper>=1.0` (CTranslate2) | 2–4× speedup at the same WER, int8 quantization optional. Used in production when latency matters | Streaming endpoint; optional via `ASR_BACKEND=faster-whisper` |
| **stable-ts** | `stable-whisper>=2.0` | Refines Whisper's notoriously imprecise word timestamps via cross-attention re-alignment without needing a second CTC model | Always for word-level timestamp export (SRT/VTT) |

**Why not the obvious alternatives:**
- **DeepSpeech** — no maintained Arabic checkpoints; weak diacritic handling. Documented in `docs/ASR_MODEL_RECOMMENDATIONS.md`.
- **Whisper Large v3 always** — 1.5 GB model, 6 GB VRAM at runtime. Overkill for short MSA clips on CPU; we route by GPU availability.

### 3.2 Summarization

| Model | Repo ID | Why we picked it | Routed for |
|---|---|---|---|
| **AraBART** | `abdalrahmanshahrour/arabartsummarization` | Generates more coherent multi-sentence Arabic summaries than AraT5 in our podcast tests; fine-tuned on Arabic news | **Default** for `language=ar` (override via `SUMMARIZER_AR`) |
| **AraT5** | `malmarjeh/t5-arabic-text-summarization` | Lighter; reliable on news-style text; the original brief default | Available in registry; secondary |
| **mT5 Arabic** | `ahmed0189/mT5-Arabic-text-summarization` | Multilingual T5 — handles `multi`/unknown languages | Routed when `language ∉ {ar, en}` |
| **BART-CNN** | `facebook/bart-large-cnn` | The reference English news summarizer; strong on monologue / podcast content | **Default** for `language=en` (override via `SUMMARIZER_EN`) |
| **distilbart-cnn** | `sshleifer/distilbart-cnn-12-6` | 60 % the size of BART-CNN at ≈95 % the ROUGE | Memory-constrained English fallback |
| **Jais-13B / AceGPT / API** | configurable via `SUMMARIZER_BACKEND=llm` | Instruction-tuned Arabic LLM — generates higher-quality structured show notes when latency permits | Optional via env var |
| **Fast extractive** | `fast-extractive-ar` (in-house) | TF-IDF sentence ranker; CPU-only fallback | When all neural backends fail |

### 3.3 Embeddings (semantic search)

| Model | Repo ID | Dim | Why |
|---|---|---|---|
| **multilingual-e5-large** | `intfloat/multilingual-e5-large` | 1024 | **Default**. Best Arabic IR scores in our tests; uses `query: ` / `passage: ` prefix convention |
| **LaBSE** | `sentence-transformers/LaBSE` | 768 | Robust legacy default; covers 100+ languages; smaller |
| **BGE-M3** | `BAAI/bge-m3` | 1024 | Multilingual; strong reranker pairing |
| **AraGemma** | `Omartificial-Intelligence-Space/AraGemma-Embedding-300m` | 300 | Tiny, Arabic-specialized; useful when memory is tight |

**Reranker:** `BAAI/bge-reranker-v2-m3` — Arabic-aware cross-encoder, runs on top-50 from the bi-encoder to push the right answer to rank 1.

### 3.4 Advanced NLP

| Capability | Model | Why |
|---|---|---|
| **Speaker Diarization** | `pyannote/speaker-diarization-3.1` (primary), SpeechBrain ECAPA-TDNN (fallback) | pyannote 3.1 is SOTA on benchmarks; ECAPA fallback works without HF gated access |
| **Emotion Detection** | `CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment` | One of the few Arabic-specific sentiment/emotion classifiers with documented performance |
| **NER** | `aubmindlab/bert-base-arabertv02` | Standard AraBERT — most-cited Arabic BERT; good NER tagger |
| **Sentiment Analysis** | AraBERT classifier with keyword fallback | Real classifier when model loads; rules only when offline |
| **Topic Modeling** | BERTopic + LDA fallback | BERTopic gives semantic clusters on top of LaBSE embeddings; LDA for when BERTopic deps aren't available |
| **VAD** | `snakers4/silero-vad` | Tiny (~1 MB), CPU-fast, no torchcodec dependency, strong recall on speech segments |
| **Question Generation** | `UBC-NLP/AraT5v2-msa-base` | Arabic-tuned T5 fine-tuned for QG; better than heuristic templates |
| **QA (extractive)** | `ZeyadAhmed/AraElectra-Arabic-SQuADv2-QA` | The strongest open Arabic SQuAD model |
| **QA (generative / RAG)** | LLM via `LLMSummarizer` adapter | When extractive confidence < 0.3, fall back to RAG (retrieval + LLM generation + faithfulness check) |
| **Faithfulness NLI** | `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` | Multilingual entailment — used to flag summary sentences not supported by the transcript |
| **Entity Linking (KG)** | `facebook/mgenre-wiki` + Wikidata Arabic alias dump | mGENRE supports Arabic mention → QID disambiguation |
| **Relation Extraction (KG)** | `Babelscape/rebel-large` | Multilingual end-to-end relation extraction (subject, predicate, object triples) |
| **Punctuation Restoration** | `oliverguhr/fullstop-punctuation-multilingual-base` via `deepmultilingualpunctuation` | Whisper Small AR drops punctuation; this restores it cleanly |

---

## 4. Libraries — every dependency and why

Grouped by purpose. Versions live in `requirements.txt`.

### 4.1 Core ML stack

| Package | Why |
|---|---|
| `torch>=2.0` | PyTorch — required by every model (Whisper, BART, BERT, pyannote, …) |
| `torchaudio>=2.0` | Audio resampling + spectrogram features used by ASR preprocessing |
| `transformers>=4.36` | Loads every HF model (Whisper, AraT5, AraBART, AraBERT, …); generation API for ASR + summarization |
| `sentence-transformers>=2.2,<5` | High-level wrapper for embedding models (LaBSE, E5, BGE). Pinned `<5` to avoid the `torchcodec` dependency in 5.x which doesn't ship FFmpeg DLLs on Windows |
| `accelerate>=0.25` | HF's device-placement helper — keeps `model.to(device)` clean across CPU/CUDA/MPS |
| `peft>=0.7` | Parameter-Efficient Fine-Tuning (LoRA) — the only way to fine-tune Whisper / AraT5 on a CPU/T4 budget |
| `datasets==2.16` | Pinned version because 4.x removed `trust_remote_code` and broke many script-based datasets we still use |
| `huggingface-hub>=0.19` | Programmatic model + dataset download |
| `dill<0.3.8` | Required by `datasets` for caching; newer dill breaks compatibility |

### 4.2 Tokenization

| Package | Why |
|---|---|
| `sentencepiece>=0.1.99` | Required by all T5 / mT5 / AraT5 tokenizers |
| `tiktoken>=0.7` | Used by some HF tokenizers (T5 fast variants); fixes obscure load errors |
| `protobuf>=5` | sentencepiece serialization backend |

### 4.3 Audio processing

| Package | Why |
|---|---|
| `librosa>=0.10` | Audio loading fallback when soundfile can't decode (e.g. MP3); resampling utilities |
| `soundfile>=0.12` | Primary audio reader (libsndfile) — handles WAV/FLAC/OGG natively, faster than librosa |
| `scipy>=1.11` | Distance metrics for diarization clustering (`scipy.spatial.distance`); signal helpers |
| `speechbrain>=0.5.16` | ECAPA-TDNN speaker-embedding backbone; diarization fallback when pyannote unavailable |
| `pyannote.audio>=3.0` | Production speaker diarization (SOTA pipeline 3.1) |
| `ffmpeg` (system binary, not pip) | Demuxes any audio/video container; downmixes multi-channel to mono 16 kHz |
| `pyloudnorm>=0.1` | EBU R128 loudness normalization (`-23 LUFS`, peak `-1 dBFS`); fixes podcast volume variance |
| `audiomentations>=0.30` | SNR-bucket WER eval — clean signal + injected white noise at controlled SNR |
| `stable-ts>=2.0` | Forced-alignment refinement of Whisper word timestamps |
| `faster-whisper>=1.0` | CTranslate2 backend — 2-4× speed at same WER |
| `deepmultilingualpunctuation>=1.0` | Restores punctuation to ASR output |

### 4.4 Search & retrieval

| Package | Why |
|---|---|
| `faiss-cpu>=1.7.4` | Vector index. `IndexFlatIP` (exact inner-product on L2-normalized vectors == cosine) — no approximation error, fine up to ~1 M vectors |
| `rank-bm25>=0.2.2` | Classical BM25 keyword search; combined with semantic via `HybridSearcher` |
| `pyarabic>=0.6` | Arabic tokenization (handles clitics: و-, ال-, -ك, -ها); used by ROUGE evaluator and BM25 normalizer |

### 4.5 Evaluation

| Package | Why |
|---|---|
| `evaluate>=0.4` | HF metrics framework — wraps ROUGE, BLEU, etc. |
| `jiwer>=3.0` | WER + CER computation; supports `compute_measures` (substitutions/insertions/deletions/hits) |
| `rouge-score>=0.1` | Direct ROUGE computation (used as backup when `evaluate` lib has issues) |
| `bert-score>=0.3.13` | BERTScore — semantic similarity metric for abstractive summaries (catches "ROUGE looks bad but the summary is actually fine" cases) |
| `pyannote.metrics>=3.2,<5` | DER (Diarization Error Rate) computation; required for diarization eval |

### 4.6 API + Auth + Async

| Package | Why |
|---|---|
| `fastapi>=0.100` | Modern Python web framework — automatic OpenAPI docs, native async, Pydantic validation |
| `uvicorn[standard]>=0.20` | ASGI server — runs FastAPI; `[standard]` adds httptools (faster) |
| `python-multipart>=0.0.6` | File upload form parsing |
| `slowapi>=0.1.9` | Per-route rate limiting in FastAPI; prevents abuse |
| `websockets>=12` | Real-time streaming transcription endpoint |
| `celery>=5.3` | Distributed task queue for async podcast jobs (1+ hour processing can't block an HTTP request) |
| `redis>=5` | Celery broker + job-state store |
| `python-jose[cryptography]>=3.3` | JWT encoding/decoding for OAuth2 flow |
| `passlib[bcrypt]>=1.7.4` | Password hashing (bcrypt) |

### 4.7 Storage

| Package | Why |
|---|---|
| `sqlalchemy>=2.0` | ORM — typed Episode/Segment/User/Job tables; SQLite for dev, Postgres for prod |
| `psycopg2-binary>=2.9` | Postgres driver |
| `boto3>=1.34` | S3 (and S3-compatible like Minio/GCS) storage backend for audio files + FAISS snapshots |
| `neo4j>=5` | Graph DB driver (only used when `FEATURE_KG=1`) |

### 4.8 Audio download / ingest

| Package | Why |
|---|---|
| `yt-dlp>=2023.12` | Downloads from YouTube, Anghami, Apple Podcasts, SoundCloud, Spotify, etc. — single API for ~1000 sites |

### 4.9 Observability

| Package | Why |
|---|---|
| Sentry SDK (env-gated) | Production error tracking; never enabled in dev |
| OpenTelemetry (env-gated) | Distributed tracing — every pipeline stage becomes a span |
| Prometheus client | RTF, queue depth, hallucination rate, model-load times exposed at `/metrics` |

### 4.10 General utilities

| Package | Why |
|---|---|
| `numpy>=1.24` | Array math everywhere |
| `pandas>=2.0` | Eval-result tables, dataset manipulation |
| `scikit-learn>=1.3` | Classical ML utilities (clustering for diarization fallback, IDF for topic modeling) |
| `tqdm>=4.65` | Progress bars in eval scripts |
| `python-dotenv>=1.0` | `.env` loading at process start |

### 4.11 Demo + frontend

| Package | Why |
|---|---|
| `gradio>=4` | Internal demo UI on port 7860 — fast iteration, doesn't need a Node toolchain |
| `next@15` (frontend) | Production UI — App Router, RSC, server actions, Turbopack dev server |
| `react@19`, `react-dom@19` | UI framework |
| `@tanstack/react-query@5` | Data fetching + caching on the client |
| `next-auth@5` | Auth flow that wraps `/api/auth/token` |
| `next-intl@3` | Arabic/English UI with `dir="rtl"` per locale |
| `wavesurfer.js@7` | Audio waveform visualization with chapter markers |
| `tailwindcss@4` + `@tailwindcss/typography` | Utility-first styling with RTL plugin |
| shadcn/ui + Radix primitives | Headless accessible components (button, dialog, sheet, command, …) |
| `openapi-typescript@7` | Codegen TypeScript types from FastAPI's `/openapi.json` |
| `lucide-react` | Icon set |

---

## 5. Datasets

| Dataset | Repo ID | Size used | Purpose | Why this one |
|---|---|---|---|---|
| **Common Voice Arabic** | `mozilla-foundation/common_voice_17_0` (gated) | ~5 k test | ASR WER eval | Mozilla CV is the de-facto Arabic ASR benchmark; v17 is the current name (older `common_voice_*_*` names were renamed) |
| **Google FLEURS Arabic** | `google/fleurs` (`ar_eg`) | ~894 test | ASR WER fallback | Non-gated, has both audio + transcripts, widely used in published numbers |
| **MASC** | `hirundo-io/MASC` | varies | ASR (audio only — no text) | Arabic Speech Corpus; the HF copy ships audio without transcriptions, so we use it for inference smoke tests rather than WER |
| **XL-Sum Arabic** | `csebuetnlp/xlsum` (`arabic`) | ~5 k test | Summarization ROUGE eval | Open replacement for "Arabic News Summary"; BBC Arabic news with reference summaries |
| **ARCD** | `hsseinmz/arcd` | ~700 val | Search Precision@K / Recall@K, QA | Arabic Reading Comprehension Dataset — question/context pairs perfect for retrieval eval |
| **AMI / VoxConverse** | `pyannote/database` AMI protocol | as labeled | Diarization DER | Standard public diarization benchmark with hand-labeled RTTM |
| **Arabic Gigaword** | LDC | — | (Documented; not bundled) | Reference for summarization training; license-gated, not auto-downloadable |

All four auto-downloadable datasets are saved to `data/raw/<name>/<split>/` as HuggingFace Arrow snapshots via `Dataset.save_to_disk`, so they load offline via `load_from_disk` (`src/utils/eval_dataset_loader.py`).

---

## 6. Evaluation Metrics — definitions and what they tell you

Every metric here is implemented in `src/utils/metrics.py` and produced by the eval scripts under `src/{asr,summarization,search,embeddings,advanced}/evaluate_*.py`.

### 6.1 Speech Recognition

#### Word Error Rate (WER)
- **Definition**: `(substitutions + insertions + deletions) / words_in_reference`
- **Formula**: edit distance (Levenshtein) at the word level, normalized by reference length
- **Range**: 0 (perfect) to >1 (more errors than there are reference words — possible with many insertions)
- **Lower is better**. State of the art for Arabic ASR sits around 8–18 %; Whisper Small AR on Common Voice usually lands 25–40 %.
- **Caveats**: counts diacritic differences and morphological variants as full errors. We pre-normalize via `normalize_arabic_for_wer` (strip diacritics, alef variants, taa-marbuta) before computing.

#### Character Error Rate (CER)
- **Definition**: same as WER but at the character level.
- **Why we report both**: Arabic words are highly morphological (clitics, prefixes). CER is more forgiving and a better signal when only one or two characters are wrong (alef → alef-hamza, ya → alef-maksura). A model with 30 % WER but 12 % CER is making "spelling-style" errors; a model with 30 % WER and 25 % CER is hallucinating whole words.

#### Detailed WER breakdown
- `substitutions`, `insertions`, `deletions`, `hits` per sample, then averaged.
- **Why**: the same WER can come from very different error profiles. High insertions = hallucinations; high deletions = under-transcribing (skipping speech); high substitutions = systematic spelling/diacritic errors.

#### WER by length bucket
- Reports WER separately for short (<10 s), medium (10–60 s), long (>60 s) audio.
- **Why**: Whisper's quality drops sharply on long-form input due to chunking artifacts and decoder drift. Single aggregate WER hides this.

#### Bootstrap confidence interval
- 1000-resample bootstrap of WER → 95 % CI lower/upper bounds.
- **Why**: a 1-pt WER difference at n=50 samples is rarely statistically significant. The CI tells you whether a model improvement is real.

#### Hallucination rate
- Fraction of chunks dropped by the per-chunk quality gate (`looks_repetitive_or_low_information`).
- **Why**: Whisper falls into degenerate loops on silence/music. A spike in hallucination_rate at constant WER means the gate is doing its job; without the metric, we wouldn't know.

#### Real-Time Factor (RTF)
- `processing_time / audio_duration`
- < 1.0 = faster than real time (good); >> 1.0 = slow.
- **Why**: production latency budget. Whisper Small AR on CPU ≈ 0.3× RTF; Whisper Large v3 on CPU ≈ 1.5× RTF.

#### Diarization Error Rate (DER)
- **Definition**: `(false_alarm + missed_speech + speaker_confusion) / total_speech_time`
- Computed via `pyannote.metrics.diarization.DiarizationErrorRate`.
- **Range**: 0 = perfect; typical pyannote-3.1 scores 12–25 % on AMI.
- **Why**: WER doesn't say anything about who-spoke-when. DER measures it.

#### Per-speaker WER (after diarization)
- WER aggregated per speaker label.
- **Why**: in podcasts, the host's mic is usually clean and the guest's is noisy → guest WER may be 2× the host's. Useful for "your guest's audio quality is the bottleneck" feedback.

### 6.2 Summarization

#### ROUGE-1 / ROUGE-2 / ROUGE-L / ROUGE-Lsum
- **ROUGE-N**: n-gram overlap between summary and reference, F1 score.
  - `R-1` = unigrams (rough lexical match)
  - `R-2` = bigrams (phrase match, harder)
- **ROUGE-L**: Longest Common Subsequence based F1 — captures sequence ordering without requiring contiguity.
- **ROUGE-Lsum**: ROUGE-L computed sentence-by-sentence, then averaged. Better for multi-sentence summaries.
- **Range**: 0–1; higher is better. Published Arabic news baselines: R-1 ~25–32, R-2 ~10–15, R-L ~22–28.
- **Caveats**: ROUGE rewards lexical overlap, not meaning. A summary that paraphrases correctly but uses synonyms will get a low ROUGE despite being good. Always pair with BERTScore.
- **Arabic-aware tokenization**: by default ROUGE whitespace-tokenizes, which is wrong for Arabic clitics. Our `compute_rouge` accepts `tokenizer="pyarabic"`.

#### BERTScore
- Uses contextual embeddings (multilingual XLM-R) to compute Precision/Recall/F1 between summary and reference at the token level via cosine similarity of embeddings (rather than exact lexical match).
- **Range**: typically 0.70–0.95 for reasonable Arabic summaries.
- **Why**: catches good paraphrases that ROUGE misses. If ROUGE drops but BERTScore stays high, your summary is semantically equivalent — not a regression.

#### BLEU
- Originally an MT metric; n-gram precision with brevity penalty.
- **Range**: 0–100 (we report 0–1).
- **Why**: included for parity with published baselines; less informative than ROUGE/BERTScore for summarization.

#### Faithfulness (NLI-based)
- For each sentence in the summary, retrieve the top-3 most similar transcript spans, run an NLI model on `(premise=transcript, hypothesis=summary_sentence)`. If max entailment probability < 0.5, mark unsupported.
- `faithfulness_score = 1 - unsupported_sentences / total_sentences`
- **Why**: ROUGE measures overlap; BERTScore measures similarity; neither catches hallucinations. Faithfulness directly measures "is everything in the summary actually said in the source".
- **Threshold**: production gates ≥ 0.85.

### 6.3 Search & retrieval

These are computed by `compute_ranking_metrics_curve` for K ∈ {1, 3, 5, 10}.

#### Precision@K
- **Definition**: of the top-K returned documents, what fraction are relevant?
- **Formula**: `(relevant docs in top K) / K`
- For datasets with exactly one relevant doc per query (like ARCD), max P@5 = 0.20. So a P@5 of 0.18 sounds bad but is actually 90 % of ceiling — always interpret in light of relevance density.

#### Recall@K
- **Definition**: of all relevant documents, what fraction appear in the top-K?
- **Formula**: `(relevant docs in top K) / total relevant docs`
- For single-relevant-doc datasets, R@K is binary per query (1 if found, 0 if not), then averaged.
- **Why both**: P@K and R@K diverge interestingly. P@1 high + R@5 high = "the right answer is usually rank 1." P@5 low + R@5 high = "the right answer is somewhere in the top 5 but rarely first" — that's the case for fixing with a reranker.

#### Hit@K
- Binary per-query: 1 if any relevant doc is in top K, 0 otherwise. Averaged over queries.
- For single-relevant-doc datasets, Hit@K == Recall@K. We report it explicitly because the metric label is more intuitive than R@K when there's only one right answer.

#### Mean Reciprocal Rank (MRR)
- For each query, take `1 / rank_of_first_relevant_result` (0 if not in top-K).
- Average across queries.
- **Range**: 0 (no relevant in any ranking) to 1 (always rank 1).
- **Why**: one number that captures both "did we find it" and "was it ranked highly". The most common single-number IR metric.

#### Normalized Discounted Cumulative Gain (nDCG@K)
- Cumulative gain (1 if relevant, 0 otherwise) discounted logarithmically by rank, normalized by the ideal ranking.
- **Range**: 0–1.
- **Why**: handles graded relevance better than P@K (when relevance is multi-level, not just binary). For ARCD it's basically a smoothed Hit@K.

#### Mean Average Precision (MAP)
- For each query: average the precision values at every rank where a relevant doc appears.
- Average across queries.
- **Range**: 0–1.
- **Why**: more sensitive than P@K when there are multiple relevant docs per query. For ARCD with one relevant each, MAP ≈ MRR.

### 6.4 Cross-cutting

#### Bootstrap Confidence Interval
- 1000 resamples with replacement → 95 % percentile interval (`ci_lower`, `ci_upper`).
- Applied to every aggregate metric.
- **Why**: a model's WER going from 25 % → 24 % at n=50 is within sampling noise. The CI tells you whether the change is real. Our regression gate (`scripts/check_regression.py`) only fires when CIs **don't overlap** — so we don't get woken up at 3 AM by metric flicker.

#### Real-Time Factor (RTF) — already in §6.1
#### First-token latency
- For streaming ASR: time from first audio chunk to first emitted partial.
- p50 budget: < 6 s.

---

## 7. Infrastructure choices

| Choice | Why |
|---|---|
| **FastAPI** (vs Flask, Django) | Built-in async; auto-generates OpenAPI from Pydantic types; modern type-safety story. Flask requires manual schema docs; Django is overkill for a JSON API |
| **Postgres** (vs SQLite in prod) | Concurrent writes from multiple Celery workers; mature tooling. SQLite stays fine for local dev |
| **Redis** (vs RabbitMQ) | Celery's most-used broker; doubles as result backend; one process to operate. RabbitMQ is more reliable at huge scale but adds ops overhead |
| **Celery** (vs FastAPI BackgroundTasks) | Long jobs (60+ min podcasts) can't block ASGI workers; Celery gives durable retries, prefetch control, beat scheduler |
| **JWT** (vs sessions) | Stateless — works across multiple FastAPI replicas without sticky sessions. The `python-jose` lib is the standard pick |
| **bcrypt** (vs argon2) | bcrypt is universally supported; argon2 is theoretically better but adds a dependency without meaningful benefit at our threat model |
| **FAISS IndexFlatIP** (vs HNSW, IVF) | Exact search up to ~1 M vectors is fine on CPU; no recall@K loss; no index-build tuning. We can swap to IVF when corpus grows |
| **Local FS / S3 abstraction** (`StorageBackend`) | Local for dev, S3 for prod, both behind one interface. Switch via `STORAGE_BACKEND` env var |
| **Docker Compose** (vs k8s) | One-machine dev/staging is the target; full k8s is unwarranted complexity for v1 |
| **Next.js 15 App Router** (vs Vite SPA) | SSR for podcast SEO; React 19 server components reduce client JS; native i18n routing for Arabic/English |
| **shadcn/ui** (vs Material UI, Ant Design) | Owned components (copied into repo, not vendored) — full styling control; built on Radix for accessibility |
| **wavesurfer.js** (vs HTML5 `<audio>`) | Need waveform visualization + chapter markers + click-to-seek on the timeline |
| **TanStack Query** (vs SWR, plain fetch) | Caching, refetching, mutation tracking out of the box; Next.js-friendly |
| **Tailwind v4** (vs CSS modules, styled-components) | Utility-first scales to many small components; v4 ships PostCSS-free with `@tailwindcss/postcss` |

---

## 8. Feature flags

Every experimental capability is gated by a `FEATURE_*` env var. Disabled features return HTTP 501 instead of pretending to work. Full list in `docs/FEATURE_FLAGS.md`. Quick summary:

| Flag | Default | What it controls |
|---|---|---|
| `FEATURE_DIARIZATION` | 0 | pyannote diarization + speaker IDs |
| `FEATURE_SENTIMENT` | 1 | AraBERT sentiment endpoint |
| `FEATURE_TOPIC_MODELING` | 1 | BERTopic / LDA |
| `FEATURE_QA` | 1 | Extractive + RAG QA |
| `FEATURE_KG` | 0 | Knowledge graph (needs Neo4j) |
| `FEATURE_ENSEMBLE` | 0 | Multi-model ASR ensemble (eval-time only) |
| `FEATURE_STREAMING` | 0 | WebSocket streaming ASR |
| `FEATURE_CHAPTERS` | 0 | Auto-chapter detection |
| `FEATURE_FAITHFULNESS` | 0 | NLI hallucination check on summaries |
| `FEATURE_FEEDS` | 0 | RSS auto-ingest |
| `FEATURE_DIALECT` | 0 | Dialect-specific Whisper routing |

---

## 9. Glossary

| Term | Meaning |
|---|---|
| **ASR** | Automatic Speech Recognition |
| **NER** | Named Entity Recognition |
| **MSA** | Modern Standard Arabic |
| **LUFS** | Loudness Units Full Scale (broadcast loudness standard EBU R128) |
| **VAD** | Voice Activity Detection |
| **CTC** | Connectionist Temporal Classification (Wav2Vec2's decoding objective) |
| **LoRA** | Low-Rank Adaptation — efficient fine-tuning |
| **RTF** | Real-Time Factor (processing time ÷ audio duration) |
| **ITN** | Inverse Text Normalization (numbers/dates spoken → digits) |
| **WER / CER** | Word / Character Error Rate |
| **DER** | Diarization Error Rate |
| **ROUGE** | Recall-Oriented Understudy for Gisting Evaluation |
| **BLEU** | Bilingual Evaluation Understudy |
| **MRR** | Mean Reciprocal Rank |
| **nDCG** | Normalized Discounted Cumulative Gain |
| **MAP** | Mean Average Precision |
| **BM25** | Best Matching 25 — classical IR ranking function |
| **FAISS** | Facebook AI Similarity Search (vector index library) |
| **IndexFlatIP** | FAISS exact inner-product index (cosine similarity on L2-normalized vectors) |
| **JWT** | JSON Web Token — stateless auth |
| **OAuth2** | Open Authorization protocol; we use the password grant for the FastAPI flow |
| **SSE** | Server-Sent Events (one-way streaming over HTTP) |
| **RTL / LTR** | Right-to-left / Left-to-right text direction |

---

## 10. Where to look next

- **Run it** → [LOCAL_SETUP_GUIDE.md](LOCAL_SETUP_GUIDE.md)
- **Brief compliance** → [PROJECT_REQUIREMENTS_CHECKLIST.md](PROJECT_REQUIREMENTS_CHECKLIST.md)
- **Models in detail** → [MODEL_CARD.md](MODEL_CARD.md)
- **API surface** → [API_REFERENCE.md](API_REFERENCE.md) and `http://localhost:8080/docs`
- **Operations** → [RUNBOOK.md](RUNBOOK.md) + [TROUBLESHOOTING.md](TROUBLESHOOTING.md)
- **What shipped when** → [CHANGELOG.md](CHANGELOG.md)
