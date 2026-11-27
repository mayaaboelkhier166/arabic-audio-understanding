# 🎙️ Deep Learning Based Arabic Audio Understanding and Retrieval System

An end-to-end pipeline that converts Arabic speech to text, summarizes it, generates semantic embeddings, and enables search across audio recordings.

## Features

- **ASR (Speech-to-Text)**: Arabic speech recognition with Whisper and Wav2Vec2
- **Summarization**: Arabic text summarization with AraT5 and mT5
- **Embeddings**: Semantic embeddings for search and retrieval
- **Search**: Hybrid semantic + keyword search with BM25
- **Keyword Spotting**: Substring and semantic-based keyword detection in audio
- **Podcast Processing**: Full pipeline for Arabic podcasts with URL support (YouTube, Spotify, etc.)
- **REST API**: Comprehensive API with rate limiting and async processing
- **Gradio Demo**: 5-tab interactive interface with RTL Arabic support
- **Advanced NLP** (production-grade unless noted):
  - **Emotion Detection** ✅: CAMeL BERT
  - **Named Entity Recognition** ✅: AraBERT with graceful fallback
  - **Sentiment Analysis** ✅: AraBERT classifier (keyword fallback only when model unavailable)
  - **Topic Modeling** ✅: BERTopic + LDA fallback
  - **Speaker Diarization** ✅: pyannote.audio 3.x + SpeechBrain ECAPA fallback (gated by `FEATURE_DIARIZATION`; requires `HF_TOKEN`)
  - **Model Ensemble** ✅: Medoid-WER ensemble (eval-time quality ceiling; gated by `FEATURE_ENSEMBLE`; not enabled in production due to 3× compute cost)
  - **Question Answering** ⚠️: Extractive QA (AraElectra-Arabic-SQuADv2) is solid; generative RAG + real question generation in progress (gated by `FEATURE_QA`)
  - **Real-Time Streaming** ⚠️: Per-chunk transcription works; buffering + partial-result emission + latency tracking in progress (gated by `FEATURE_STREAMING`)
  - **Knowledge Graph** 🚧: Co-occurrence placeholder; entity linking + REBEL relation extraction planned (gated by `FEATURE_KNOWLEDGE_GRAPH`; default off)
- **Real-Time Processing**: WebSocket support for streaming audio (gated by `FEATURE_STREAMING`)

## Project Structure

```
nlp_project2/
├── config/                  # Configuration (settings, logging)
├── data/                    # Datasets (download script included)
├── src/
│   ├── asr/                 # Speech-to-Text module (streaming, ensemble, dialect)
│   ├── summarization/       # Text summarization module (faithfulness check)
│   ├── embeddings/          # Semantic embeddings module
│   ├── search/              # FAISS search engine (hybrid BM25 + semantic)
│   ├── pipeline/            # End-to-end orchestrator
│   ├── podcast/             # Podcast summarizer (chapters, feeds)
│   ├── qa/                  # Question answering (extractive + RAG)
│   ├── knowledge/           # Knowledge graph (entity linking, REBEL)
│   ├── advanced/            # Emotion, keywords, speaker ID, NER, sentiment, topics
│   ├── storage/             # SQLAlchemy models + object storage
│   └── utils/               # Shared utilities (observability, metrics)
├── scripts/                 # CLI scripts for training/evaluation
├── tests/                   # Unit tests
├── demo/                    # Gradio web interface (internal ML demo)
├── frontend/                # Next.js 15 + shadcn/ui product frontend
├── nginx/                   # Reverse proxy config for production
├── docs/                    # Documentation
└── outputs/                 # Generated outputs (gitignored)
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Models (Optional — models auto-download on first use)

```bash
python scripts/download_models.py --models whisper-small-ar labse arat5
```

### 3. Run the Demo

**Product Frontend (Next.js)**
```bash
cd frontend && npm install && npm run dev
# Open http://localhost:3000
```

**Internal ML Demo (Gradio)**
```bash
python demo/app.py
```

**Podcast Summarizer Demo**
```bash
python demo/podcast_app.py
```

### 4. Process Audio via CLI

**Full Pipeline**
```bash
# Single file
python scripts/run_pipeline_demo.py --audio data/samples/example.wav

# Batch directory
python scripts/run_pipeline_demo.py --directory data/samples/
```

**Podcast Summarizer**
```bash
# Single podcast
python scripts/run_podcast_summarizer.py --audio podcast.mp3 --title "My Podcast"

# Batch processing
python scripts/run_podcast_summarizer.py --directory ./podcasts/
```

## API Documentation

### Prerequisites

- Python 3.10 or higher
- CUDA-capable GPU (recommended for faster inference)
- 16GB+ RAM (for model loading)

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd nlp_project2

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the startup validation
python scripts/validate_startup.py
```

### Running the API

```bash
# Start the FastAPI server
python scripts/run_api.py

# Access API documentation
# http://localhost:8000/docs
```

### API Endpoints

The REST API provides the following endpoints:

- `POST /api/transcribe` - ASR transcription (supports `?engine=ensemble` behind `FEATURE_ENSEMBLE`)
- `POST /api/summarize` - Text summarization
- `POST /api/embed` - Semantic embeddings
- `POST /api/search` - Hybrid search (semantic + keyword)
- `POST /api/podcast/process` - Podcast processing from file
- `POST /api/podcast/url` - Podcast processing from URL
- `POST /api/ner` - Named Entity Recognition
- `POST /api/topics` - Topic modeling
- `POST /api/sentiment` - Sentiment analysis
- `POST /api/qa` - Question Answering (supports `?engine=extractive|rag|hybrid`)
- `POST /api/episodes/{id}/build-kg` - Build knowledge graph for episode (gated by `FEATURE_KNOWLEDGE_GRAPH`)
- `GET /api/kg/entities/{qid}` - Entity card with related entities (gated by `FEATURE_KNOWLEDGE_GRAPH`)
- `GET /api/kg/path` - Path query between entities (gated by `FEATURE_KNOWLEDGE_GRAPH`)
- `WS /ws/stream` - Real-time audio streaming with partial/stable messages (gated by `FEATURE_STREAMING`)

See `/docs` for full OpenAPI/Swagger documentation.

## Models

Arabic ASR model-selection rationale (including DeepSpeech suitability note): [docs/ASR_MODEL_RECOMMENDATIONS.md](docs/ASR_MODEL_RECOMMENDATIONS.md).

### ASR (Speech-to-Text)
| Model | ID | Architecture | Use Case |
|-------|----------------|--------------|----------|
| Whisper Small Arabic | `ayoubkirouane/whisper-small-ar` | Encoder-Decoder | Fine-tuning + fast inference |
| Whisper Large V3 | `openai/whisper-large-v3` | Encoder-Decoder | Best Whisper accuracy (inference only) |
| Wav2Vec2 XLSR Arabic | `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` | CTC | CTC-based alternative |
| OmniASR LLM 1B | `omniASR_LLM_Unlimited_1B_v2` | W2V + LLM Decoder | SOTA multilingual (Meta AI, 1600+ langs) |

### OmniASR on Windows (via WSL)

OmniASR requires Linux/macOS because `fairseq2` is not supported on native Windows.

- Full guide: [docs/WSL_OMNIASR_SETUP.md](docs/WSL_OMNIASR_SETUP.md)
- One-time setup from Windows PowerShell:
```powershell
.\scripts\setup_omniasr_wsl.ps1
```
- Run OmniASR ASR evaluation in WSL:
```powershell
.\scripts\run_omniasr_eval_wsl.ps1 -MaxSamples 20
```

### Summarization
| Model | HuggingFace ID |
|-------|----------------|
| Fast Extractive (CPU-efficient) | `fast-extractive-ar` |
| AraT5 | `malmarjeh/t5-arabic-text-summarization` |
| mT5 Arabic | `ahmed0189/mT5-Arabic-text-summarization` |
| AraBART | `abdalrahmanshahrour/arabartsummarization` |

### Embeddings
| Model | HuggingFace ID | Dim |
|-------|----------------|-----|
| LaBSE | `sentence-transformers/LaBSE` | 768 |
| AraGemma | `Omartificial-Intelligence-Space/AraGemma-Embedding-300m` | 300 |
| MPNet | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | 768 |

## Training

### Fine-tune ASR (LoRA)
```bash
python scripts/run_asr_training.py --max-train-samples 50 --epochs 3
```

### Fine-tune Summarization (LoRA)
```bash
python scripts/run_summarization_training.py --max-train-samples 50 --epochs 3
```

## Evaluation

```bash
# Full evaluation across all modules
python scripts/run_full_evaluation.py --max-samples 50

# Build search index
python scripts/build_search_index.py --source arcd
```

### Metrics
| Component | Metric | Library |
|-----------|--------|---------|
| ASR | Word Error Rate (WER) | `jiwer` |
| Summarization | ROUGE-1, ROUGE-2, ROUGE-L | `evaluate` |
| Search | Precision@K, Recall@K, MRR | Custom |

## Testing

```bash
pytest tests/ -v
```

## Datasets

| Dataset | HuggingFace ID | Task |
|---------|----------------|------|
| Common Voice Arabic | `mozilla-foundation/common_voice_14_0` | ASR |
| XL-Sum Arabic | `csebuetnlp/xlsum` | Summarization |
| ARCD | `hsseinmz/arcd` | Search evaluation |

```bash
python data/download_datasets.py --datasets all --max-samples 100
```

## Example Applications

This pipeline can be directly applied to build the following intelligent audio analysis tools:
- **Lecture Search Engine**: Index university lectures to find exactly when a professor mentioned a specific topic.
- **Podcast Summarizer**: Generate concise summaries of long-form Arabic podcasts.
- **Meeting Assistant**: Automatically transcribe and summarize professional meetings.
- **Call Center Analysis**: Transcribe customer service calls, detect customer emotions, and spot alert keywords.

## Architecture

See [docs/architecture.md](docs/architecture.md) for detailed system design.
Project requirement mapping checklist: [docs/PROJECT_REQUIREMENTS_CHECKLIST.md](docs/PROJECT_REQUIREMENTS_CHECKLIST.md).

### Key Design Decisions
- **Factory pattern** for all model modules — swap models by changing one config string
- **4 ASR models across 3 architecture families** — Encoder-Decoder (Whisper), CTC (Wav2Vec2), LLM-Decoder (OmniASR)
- **Dataclass results** — typed, self-documenting outputs from every stage
- **LoRA/PEFT** for fine-tuning — reduces trainable params by 99%+
- **FAISS IndexFlatIP** — exact cosine search, no approximation error
- **Hierarchical summarization** — chunk → summarize → merge for long texts
- **Lazy model loading** — models are only loaded when first accessed

## Requirements

- Python 3.10+
- Recommended runtime for best compatibility: Python 3.10-3.12
- PyTorch 2.0+
- See `requirements.txt` for full dependency list

## Documentation

Detailed docs live under [docs/](docs/):

- **Setup & operations**
  - [Local Setup Guide](docs/LOCAL_SETUP_GUIDE.md) — fresh clone → all 15 smoke tests passing
  - [Troubleshooting](docs/TROUBLESHOOTING.md) — common errors and fixes
  - [Runbook](docs/RUNBOOK.md) — production-incident playbook
  - [Deployment Guide](docs/DEPLOYMENT.md) — Docker / production setup
- **Reference**
  - [API Reference](docs/API_REFERENCE.md) — cURL recipes for every endpoint
  - [Feature Flags](docs/FEATURE_FLAGS.md) — what each `FEATURE_*` env var does
  - [Model Card](docs/MODEL_CARD.md) — every model in use, training data, limitations
  - [Architecture](docs/architecture.md) — system design
- **Project**
  - [Project Requirements Checklist](docs/PROJECT_REQUIREMENTS_CHECKLIST.md) — brief compliance
  - [Improvement Roadmap](docs/IMPROVEMENT_ROADMAP.md) — what shipped + what's next
  - [Real-World Eval](docs/REAL_WORLD_EVAL.md) — end-to-end podcast-grade evaluation template
  - [Evaluation Results](docs/evaluation_results.md) — benchmark numbers
- **Contributing**
  - [CONTRIBUTING.md](CONTRIBUTING.md) — branch model, commit convention, pre-merge checks
  - [CHANGELOG.md](docs/CHANGELOG.md) — sprint-by-sprint history

## License

Academic project — for educational purposes.
