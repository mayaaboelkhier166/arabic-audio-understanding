# System Architecture

## Overview

The Arabic Audio Understanding and Retrieval System is an end-to-end deep learning pipeline that processes Arabic speech recordings through four stages: speech recognition, summarization, semantic embedding, and search/retrieval. The system supports real-time podcast processing, lecture transcription, meeting analysis, and voice-query search.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                         ARABIC AUDIO UNDERSTANDING SYSTEM                       │
│                   Speech → Text → Summary → Embeddings → Search                 │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│   ┌──────────────┐    ┌───────────────────────────────────────────────────────┐ │
│   │              │    │              ASR MODULE  (src/asr/)                   │ │
│   │  Audio Input │───▶│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐  │ │
│   │  ┌────────┐  │    │  │   Whisper    │ │  Wav2Vec2    │ │   OmniASR    │  │ │
│   │  │WAV/MP3 │  │    │  │ Small / V3   │ │  XLSR-53 AR  │ │   LLM 1B    │  │ │
│   │  │M4A/FLAC│  │    │  │ Enc-Decoder  │ │     CTC      │ │  W2V + LLM  │  │ │
│   │  └────────┘  │    │  └──────┬───────┘ └──────┬───────┘ └──────┬───────┘  │ │
│   │  Preprocessor│    │         └────────────────┬────────────────┘           │ │
│   │  16kHz mono  │    │                          ▼                            │ │
│   │  RMS norm    │    │              Hallucination Filter                     │ │
│   │  Chunking    │    │              + Arabic Normalisation                   │ │
│   └──────────────┘    └──────────────────────┬───────────────────────────────┘ │
│                                              │                                 │
│                                              ▼                                 │
│   ┌──────────────────────────────────────────────────────────────────────────┐ │
│   │              TRANSCRIPT  (TranscriptionResult dataclass)                 │ │
│   │  Fields: text, segments[], audio_duration, model_id, language,           │ │
│   │          processing_time, rtf, quality_score                             │ │
│   └──────────────────────┬───────────────────────────────────────────────────┘ │
│                          │                                                     │
│              ┌───────────┼───────────┐                                         │
│              ▼           ▼           ▼                                         │
│   ┌─────────────┐ ┌────────────┐ ┌─────────────────────────────────────────┐  │
│   │ SUMMARIZER  │ │ ADVANCED   │ │        EMBEDDING MODULE                 │  │
│   │(src/summ/)  │ │(src/adv/)  │ │       (src/embeddings/)                 │  │
│   │             │ │            │ │                                         │  │
│   │ ┌─────────┐│ │ Emotion    │ │  ┌────────┐ ┌────────┐ ┌────────────┐  │  │
│   │ │  AraT5  ││ │ Detection  │ │  │ LaBSE  │ │ MPNet  │ │ AraGemma   │  │  │
│   │ │  mT5    ││ │ Speaker    │ │  │  768d   │ │  768d  │ │    300d    │  │  │
│   │ │ AraBART ││ │ Diarize    │ │  └───┬────┘ └───┬────┘ └─────┬──────┘  │  │
│   │ └────┬────┘│ │ NER        │ │      └──────────┼────────────┘         │  │
│   │      │     │ │ Keywords   │ │                  ▼                      │  │
│   │ Hierarchic.│ │ Sentiment  │ │    L2-normalised numpy vectors         │  │
│   │ Map-Reduce │ │ Topics     │ │    DocumentEmbedding dataclass         │  │
│   └──────┬─────┘ └──────┬─────┘ └────────────────┬───────────────────────┘  │
│          │               │                        │                          │
│          ▼               ▼                        ▼                          │
│   ┌────────────┐  ┌────────────┐   ┌──────────────────────────────────────┐  │
│   │  Summary   │  │  Analysis  │   │       SEARCH MODULE (src/search/)    │  │
│   │   (.txt)   │  │  Metadata  │   │                                      │  │
│   └────────────┘  └────────────┘   │  ┌─────────────────┐ ┌───────────┐  │  │
│                                     │  │  FAISS Index    │ │   BM25    │  │  │
│                                     │  │  (Semantic)     │ │ (Keyword) │  │  │
│                                     │  └────────┬────────┘ └─────┬─────┘  │  │
│                                     │           └───────┬────────┘        │  │
│                                     │                   ▼                 │  │
│                                     │         Hybrid Fusion (α=0.7)      │  │
│                                     │                   ▼                 │  │
│                                     │     Cross-Encoder Reranker         │  │
│                                     │     (BGE / mMiniLM multilingual)   │  │
│                                     │                   ▼                 │  │
│                                     │         SearchResults              │  │
│                                     └──────────────────────────────────────┘  │
│                                                                               │
├───────────────────────────────────────────────────────────────────────────────┤
│                              INTERFACES                                       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │ Gradio Demo  │  │ Podcast App  │  │  FastAPI     │  │  Next.js 15     │  │
│  │ (demo/app.py)│  │ (demo/pod*)  │  │  (src/api/) │  │  (frontend/)    │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────────┘  │
└───────────────────────────────────────────────────────────────────────────────┘
```

## Data Flow Diagram

```
Audio File (.wav/.mp3)
    │
    ├──▶ Preprocessor ──▶ 16kHz mono waveform
    │                         │
    │                         ▼
    │                   ASR Model (factory pattern)
    │                         │
    │                         ▼
    │                   TranscriptionResult
    │                    ┌─────┴──────┐
    │                    ▼            ▼
    │              Summarizer    SemanticEncoder
    │                    │            │
    │                    ▼            ▼
    │              SummaryResult  DocumentEmbedding
    │                    │            │
    │                    ▼            ▼
    │              Saved to       FAISS Index
    │              outputs/          │
    │                                ▼
    │                          Query → Search → SearchResults
    │
    └──▶ Advanced (parallel):
         ├── Speaker Diarization → SpeakerSegment[]
         ├── Emotion Detection → EmotionResult
         ├── Keyword Spotting → KeywordSpottingResult
         ├── NER → NERResult
         └── Sentiment Timeline → SentimentResult
```

## Module Design

### Factory Pattern
All model modules (ASR, Summarization, Embeddings) use the **factory pattern**:
- Abstract base class defines the interface (`BaseASRModel`, `BaseSummarizer`, etc.)
- Concrete classes wrap specific HuggingFace models
- A `create_*()` factory function instantiates the right wrapper from a model ID
- Models can be swapped by changing a single config string — zero code changes

```python
# Example: swap ASR model via config
model = create_asr_model("ayoubkirouane/whisper-small-ar")   # Whisper
model = create_asr_model("jonatasgrosman/wav2vec2-large-xlsr-53-arabic")  # Wav2Vec2
model = create_asr_model("omniASR_LLM_Unlimited_1B_v2")     # OmniASR
```

### Dataclass Results
Every module returns typed dataclass results:
- `TranscriptionResult` — ASR output with timing metadata, segments, quality score
- `SummaryResult` — Summary with compression ratio, hierarchical flag
- `DocumentEmbedding` — Vector with dimension and model metadata
- `SearchResult` / `SearchResults` — Ranked retrieval hits with scores
- `PipelineResult` — Full pipeline output with per-stage timings

### Lazy Loading
All heavy model loading is deferred until first use via Python properties:
```python
@property
def model(self) -> BaseASRModel:
    if self._model is None:
        self._model = create_asr_model(self._model_id)
        self._model.load()
    return self._model
```
This is critical for:
- Memory efficiency: models only load when needed (~2-4 GB per model)
- Fast startup: the demo launches instantly, models load on first request
- Graceful degradation: missing optional models don't crash the system

## Component Details

### 1. ASR Module (`src/asr/`)
- **Preprocessor**: Loads audio, resamples to 16kHz, peak-normalises, chunks long audio (>30s)
- **Models**: 5 model wrappers across 3 architecture families:
  - **WhisperASR** — Encoder-decoder (Whisper Small Arabic, Whisper Large V3)
  - **Wav2Vec2ASR** — CTC greedy decoding (XLSR-53 Arabic)
  - **OmniASRModel** — W2V encoder + LLaMA LLM decoder (Meta AI, 1600+ langs, unlimited audio length, inference-only)
  - **FasterWhisperASR** — CTranslate2 quantised Whisper (2-4x faster)
- **Transcriber**: High-level API combining preprocessing + inference + chunk merging + hallucination filtering
- **Ensemble**: Medoid-WER ensemble combining multiple ASR outputs
- **Fine-tuning**: LoRA on Whisper using PEFT (r=16, ~5M trainable params vs 242M total)

### 2. Summarization Module (`src/summarization/`)
- **Preprocessor**: Arabic text cleaning + chunking for hierarchical summarization
- **Models**: AraT5, mT5, AraBART — all Seq2Seq with beam-search generation
- **Summarizer**: Automatic hierarchical summarization for texts exceeding max_input_length
  - **Map step**: Summarise each chunk independently
  - **Reduce step**: Combine chunk summaries into a final coherent summary
- **Fine-tuning**: LoRA on AraT5 using PEFT

### 3. Embeddings Module (`src/embeddings/`)
- **Models**: LaBSE (768d), AraGemma (300d), MPNet (768d) via sentence-transformers
- **Encoder**: Returns L2-normalised numpy arrays as `DocumentEmbedding` dataclasses
- Model-specific prefixes applied automatically during encoding

### 4. Search Module (`src/search/`)
- **Semantic Search**: FAISS IndexFlatIP with parallel metadata JSON storage
- **BM25 Keyword Search**: Arabic-tokenised BM25 for exact keyword matching
- **Hybrid Search**: α-weighted fusion of semantic + keyword scores
- **Reranker**: Cross-encoder reranking using multilingual models (BGE, mMiniLM)
- Supports both text queries and audio queries (transcribe → search)

### 5. Pipeline (`src/pipeline/`)
- **ArabicAudioPipeline**: Orchestrates all stages with per-stage timing
- **BatchProcessor**: Process directories of audio with progress tracking

### 6. Advanced (`src/advanced/`)
- **Keyword Spotting**: Substring + semantic similarity matching
- **Emotion Detection**: CAMeL-Lab BERT Arabic sentiment classifier (positive/negative/neutral → happy/angry-sad/neutral)
- **Speaker Diarization**: pyannote.audio 3.x neural pipeline (primary) + SpeechBrain ECAPA-TDNN (fallback)
- **NER**: AraBERT-based token classification for person/org/location entities
- **Sentiment**: Timeline sentiment analysis with keyword fallback
- **Topic Modeling**: BERTopic with LaBSE embeddings (fallback: sklearn LDA)

## Configuration

All hyperparameters are centralized in `config/settings.py` as frozen dataclasses:
- `ASRConfig`, `SummarizationConfig`, `EmbeddingConfig`, `SearchConfig`
- `PipelineConfig` composes all sub-configs

## Training Architecture

Both ASR and summarization fine-tuning use **LoRA (Low-Rank Adaptation)**:
- Injects small trainable matrices into attention layers (q_proj, v_proj)
- Reduces trainable parameters by ~98%
- Essential for CPU-only training feasibility

```
Original weights (frozen): ~242M parameters (Whisper Small)
LoRA adapters (trainable):  ~5M parameters (r=16)
Training time:              ~15 min for 50 samples × 3 epochs (CPU)
```
