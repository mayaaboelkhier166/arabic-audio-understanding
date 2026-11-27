# Future Roadmap

> **Last updated: 2026-05-11** | **Status: Post-submission improvements**
> 
> Items marked ✅ are now implemented in the codebase.
> Items marked 🔲 are documented for future work.

---

## 1. Streaming ASR (Real-Time Processing) — 🔲 Production Hardening

**Current state**: ✅ The WebSocket streaming module (`src/asr/streaming.py`) implements
a sliding-window buffered ASR pipeline with faster-whisper backend and partial/stable
segment emission. It is functional.

### Production improvements needed:

#### 1.1 Chunked Streaming with Overlapping Windows
```
Current:  [chunk1][chunk2][chunk3]  ← hard boundaries cause word splits
Target:   [chunk1    ]
              [chunk2    ]         ← 50% overlap prevents word boundary losses
                  [chunk3    ]
```
- Implement 50% overlap between consecutive decode windows
- Use stable/partial segment diffing to deduplicate overlapping text
- Expected: eliminates ~5% of word-boundary truncation errors

#### 1.2 Voice Activity Detection (VAD)
- **Current**: `vad_filter=True` in faster-whisper (basic energy-based)
- **Target**: Integrate Silero VAD or pyannote VAD for robust silence detection
- Skip silence segments entirely (saves 20-40% of compute on typical meeting audio)
- Emit `<silence>` markers in transcript for downstream summarization context

#### 1.3 Latency Targets
| Metric | Current | Target | How |
|--------|---------|--------|-----|
| First partial | ~800ms | <500ms | Reduce initial buffer from 2s to 1s |
| Stable confirmation | ~3s | <2s | Smaller step_seconds (0.5s → 0.3s) |
| End-to-end RTF | 0.21 | <0.15 | int8 quantisation + CUDA batching |

#### 1.4 WebSocket Protocol Hardening
- Add heartbeat/keepalive messages
- Handle client disconnection gracefully (persist partial transcript)
- Add backpressure signalling to slow down audio producers when decoding lags
- Rate-limit concurrent WebSocket connections per user

**Implementation file**: `src/asr/streaming.py` (378 lines, already implemented)

---

## 2. Arabic Dialect Handling — 🔲 LoRA Fine-Tuning

**Current state**: ✅ The dialect classifier (`src/asr/dialect_classifier.py`) and
dialect router (`src/asr/dialect_router.py`) are implemented with full classification
→ model routing logic using Facebook MMS-LID-256.

### Production improvements needed:

#### 2.1 Dialect-Specific LoRA Adapters
Currently all dialects route to either Whisper Large V3 (dialectal) or Whisper Small Arabic (MSA).
For production:

```
Audio → Dialect Classifier → {egyptian, gulf, levantine, maghrebi, msa}
                                    │
                                    ▼
                              Whisper Base + LoRA adapter for dialect
                              ├── whisper-lora-egyptian
                              ├── whisper-lora-gulf
                              ├── whisper-lora-levantine
                              ├── whisper-lora-maghrebi
                              └── whisper-base (MSA, no adapter)
```

- Fine-tune 5 separate LoRA adapters on dialect-specific Common Voice subsets
- Adapters are ~20MB each — can hot-swap without reloading the base model
- Expected WER improvement: **5-15% on dialectal audio**

#### 2.2 Dialect-Specific Training Data
| Dialect | Recommended Dataset | Size |
|---------|-------------------|------|
| Egyptian | MGB-3, MASC (Egyptian subset) | ~50h |
| Gulf | Common Voice (Saudi Arabia subset) | ~20h |
| Levantine | MASC (Levantine subset) | ~30h |
| Maghrebi | Mozilla Common Voice Darija | ~15h |
| MSA | Common Voice Arabic (full) | ~200h |

#### 2.3 Dialect Confidence Routing
- If dialect confidence < 0.3, use ensemble of MSA + dialect model
- Log dialect distribution per audio file for analytics
- Enable user override: "I'm speaking Egyptian Arabic"

**Implementation files**:
- `src/asr/dialect_classifier.py` (253 lines, implemented)
- `src/asr/dialect_router.py` (implemented)

---

## 3. Retrieval-Augmented Generation (RAG) — ✅ Implemented

**Current state**: ✅ `src/qa/qa_system.py` now implements full RAG pipeline with:
- Multiple Arabic LLM backend support (Jais-13B, AceGPT-v2, ALLaM-7B, Qwen2-7B)
- Automatic LLM fallback chain
- Faithfulness checking via `src/summarization/faithfulness.py`
- Timestamp-aware "Ask Your Podcast" feature

### 3.1 Full RAG Pipeline Integration ✅
```
User Question
      │
      ▼
Search Pipeline (FAISS + BM25)  →  Top-K relevant passages
      │
      ▼
RAG Prompt Template (Arabic):
  "بناءً على السياق التالي، أجب عن السؤال باللغة العربية بشكل مختصر ودقيق."
      │
      ▼
Arabic LLM Generator  →  Faithfulness Check  →  Answer
```

### 3.2 Arabic LLM Options for Generation ✅
| Model | Parameters | Arabic Quality | Config Key |
|-------|-----------|----------------|------------|
| Jais-13B | 13B | Excellent | `jais-13b` (default) |
| AceGPT-v2 | 13B | Very good | `acegpt-13b` |
| ALLaM | 7B | Good | `allam-7b` |
| Qwen2-7B | 7B | Good | `qwen2-7b` |

### 3.3 Faithfulness Checking ✅
- Uses `src/summarization/faithfulness.py` to verify RAG answers
- Flags hallucinated answers before returning to user (configurable threshold)
- Prevents the common RAG failure mode of plausible-but-wrong answers

### 3.4 "Ask Your Podcast" Feature ✅
End-to-end flow implemented in `RAGQAEngine.ask_podcast()`:
1. User uploads podcast → ASR → transcript segments with timestamps
2. User asks question (e.g. "ما هي النقاط الرئيسية التي ناقشها الضيف؟")
3. RAG retrieves relevant transcript segments via semantic similarity
4. LLM generates answer with timestamp references
5. Response includes `cited_timestamps` for playback jumping

**Implementation file**: `src/qa/qa_system.py` — `RAGQAEngine` class

---

## 4. Deployment Hardening — 🔲 Production Configuration

### 4.1 Docker Production Configuration
```yaml
# docker-compose.prod.yml (additions needed)
services:
  app:
    build: .
    volumes:
      - model-cache:/app/outputs/models  # Persistent model cache
    deploy:
      resources:
        limits:
          memory: 16G    # Enforce memory ceiling
        reservations:
          devices:
            - capabilities: [gpu]
              count: 1
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
```

### 4.2 Model Caching Strategy
```bash
# Pre-download all models into Docker image at build time
# Add to Dockerfile:
RUN python -c "
from transformers import WhisperForConditionalGeneration, WhisperProcessor
WhisperProcessor.from_pretrained('ayoubkirouane/whisper-small-ar')
WhisperForConditionalGeneration.from_pretrained('ayoubkirouane/whisper-small-ar')
"
```

- Models should be baked into the Docker image (~4GB per model)
- Use `HF_HOME=/app/cache` to centralize HuggingFace cache
- For multi-model deployments, use volume mounts shared across containers

### 4.3 Load Testing Targets
| Endpoint | Target | Concurrency | Latency P95 |
|----------|--------|-------------|-------------|
| POST /transcribe | 10 req/min | 3 concurrent | <30s (5min audio) |
| POST /summarize | 20 req/min | 5 concurrent | <10s |
| POST /search | 100 req/min | 20 concurrent | <500ms |
| WS /stream | 5 sessions | 5 concurrent | <500ms first partial |

### 4.4 Monitoring & Observability
- Prometheus metrics already scaffolded in `src/utils/observability.py`
- Add Grafana dashboards for:
  - Model inference latency (P50, P95, P99)
  - GPU memory utilization
  - Request throughput by endpoint
  - Error rate by model type

### 4.5 Security
- Add input validation for audio file uploads (max size, format whitelist)
- Sanitize text inputs to search and summarization endpoints
- Add API key authentication for production deployments
- Rate limiting per API key (already scaffolded in FastAPI backend)

**Implementation files**:
- `Dockerfile` (existing)
- `docker-compose.yml` (existing)
- `src/api/` (existing FastAPI backend)

---

## 5. Language-Based ASR Routing — ✅ Implemented

**New feature**: The system now auto-selects the best ASR model based on language:

| Language | Model | WER | Module |
|----------|-------|-----|--------|
| Arabic | OmniASR LLM 1B | ~11% | `src/asr/models.py` (OmniASRModel) |
| English | Granite Speech 4.1 2B | ~5.3% | `src/asr/models.py` (GraniteSpeechASR) |
| Other | Whisper Large V3 | ~12% | `src/asr/models.py` (WhisperASR) |

Routing logic:
- `src/asr/models.py` → `LANGUAGE_MODEL_MAP` + `get_model_for_language()`
- `src/asr/transcriber.py` → auto-routing in `Transcriber.__init__()` when `language_routing_enabled=True`
- Toggle: `ASR_LANGUAGE_ROUTING=1` (default) or `=0` to disable

---

## 6. Additional Future Work — 🔲

### 6.1 Fine-Tuning at Scale
| Task | Current | Target | Expected Improvement |
|------|---------|--------|---------------------|
| ASR | 50 samples, 3 epochs | 20K samples, 10 epochs | WER -15 to -25% relative |
| Summarization | 50 samples, 3 epochs | 37K samples, 5 epochs | ROUGE-L +8 to +12% relative |
| Embeddings | No fine-tuning | Contrastive learning on ARCD | MRR +10 to +15% relative |

### 6.2 Multi-Modal Understanding
- Add OCR for Arabic document images (complement audio with visual)
- Video understanding: extract key frames + transcribe audio track
- Slides detection for lecture recordings

### 6.3 Model Compression
- Quantize Whisper to INT4 for edge deployment (~75% smaller)
- Distill AraBART to a smaller summarization model (~3x faster)
- Use ONNX Runtime for embedding model inference (~2x faster)

---

## Timeline (Suggested)

| Phase | Duration | Deliverable |
|-------|----------|-------------|
| Phase 1 (Immediate) | 1-2 weeks | Streaming hardening + VAD + latency optimization |
| Phase 2 (Short-term) | 2-4 weeks | Dialect LoRA adapters + deployment Docker hardening |
| Phase 3 (Medium-term) | 1-2 months | Load testing + monitoring + model compression |
| Phase 4 (Long-term) | 3-6 months | Scale fine-tuning + multi-modal |
