# Model Card — Arabic Podcast Summarizer

## Model Details

- **System**: Deep Learning Based Arabic Audio Understanding and Retrieval System
- **Primary Use Case**: Arabic podcast summarization
- **Default ASR**: `ayoubkirouane/whisper-small-ar` (Arabic-tuned Whisper Small)
- **Default Summarizer**: `malmarjeh/t5-arabic-text-summarization` (AraT5)
- **Default Embeddings**: `intfloat/multilingual-e5-large` (multilingual E5)
- **Default QA**: `ZeyadAhmed/AraElectra-Arabic-SQuADv2-QA` (extractive)

## Models by Module

### ASR (Speech-to-Text)
| Model | ID | Architecture | Use Case |
|-------|----|--------------|----------|
| Whisper Small Arabic | `ayoubkirouane/whisper-small-ar` | Encoder-Decoder | Fine-tuning + fast inference |
| Whisper Large V3 | `openai/whisper-large-v3` | Encoder-Decoder | Best Whisper accuracy (inference only) |
| Wav2Vec2 XLSR Arabic | `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` | CTC | CTC-based alternative |
| OmniASR LLM 1B | `omniASR_LLM_Unlimited_1B_v2` | W2V + LLM Decoder | SOTA multilingual (Linux/macOS only) |

### Summarization
| Model | ID | Notes |
|-------|----|-------|
| AraT5 | `malmarjeh/t5-arabic-text-summarization` | Default; XL-Sum Arabic |
| mT5 Arabic | `ahmed0189/mT5-Arabic-text-summarization` | mC4 multilingual |
| AraBART | `abdalrahmanshahrour/arabartsummarization` | Alternative |
| Jais-13B-chat | `inception-mbzuai/jais-13b-chat` | LLM backend (gated by `SUMMARIZER_BACKEND=llm`) |

### Embeddings
| Model | ID | Dim | Notes |
|-------|----|-----|-------|
| E5 Large | `intfloat/multilingual-e5-large` | 1024 | Default; best Arabic IR |
| LaBSE | `sentence-transformers/LaBSE` | 768 | Legacy default |
| BGE-M3 | `BAAI/bge-m3` | 1024 | Multilingual |

### QA (Question Answering)
| Model | ID | Type | Notes |
|-------|----|------|-------|
| AraElectra SQuADv2 | `ZeyadAhmed/AraElectra-Arabic-SQuADv2-QA` | Extractive | Default; solid for "what was said" |
| Jais/AceGPT/API | Configurable via `QA_BACKEND` | Generative RAG | For abstract/multi-doc questions |

### Advanced NLP
| Module | Model | Status |
|--------|-------|--------|
| Emotion Detection | CAMeL BERT | ✅ Production |
| NER | AraBERT | ✅ Production |
| Sentiment Analysis | AraBERT classifier | ✅ Production (keyword fallback when model unavailable) |
| Topic Modeling | BERTopic + LDA fallback | ✅ Production |
| Speaker Diarization | pyannote.audio 3.x + SpeechBrain ECAPA | ✅ Production (gated by `FEATURE_DIARIZATION`) |
| Speaker Identification | SpeechBrain ECAPA-TDNN | ✅ Integrated into podcast pipeline |
| Model Ensemble | Medoid-WER (jiwer) | ✅ Eval-time quality ceiling (gated by `FEATURE_ENSEMBLE`) |
| Chapter Detection | Semantic coherence + valley detection | ✅ Production (gated by `FEATURE_CHAPTERS`) |
| Faithfulness Check | Cross-encoder NLI (`nli-deberta-v3-xsmall`) | ✅ Production (gated by `FEATURE_FAITHFULNESS`) |
| RSS Feed Ingest | feedparser + stdlib XML | ✅ Production (gated by `FEATURE_FEEDS`) |
| Dialect Classification | MMS-LID-256 | ✅ Production (gated by `FEATURE_DIALECT`) |
| Knowledge Graph | NER + REBEL-large + mGENRE entity linking + Neo4j | ✅ Production (gated by `FEATURE_KG`; requires Neo4j) |
| Real-Time Streaming | faster-whisper sliding-window + partial/stable emission | ✅ Production (gated by `FEATURE_STREAMING`) |
| RAG QA | Hybrid retrieval + Jais/AceGPT/API generation + faithfulness gate | ✅ Production (gated by `FEATURE_QA`; backends via `QA_BACKEND`) |
| Question Generation | AraT5v2 + LLM prompt + heuristic fallback | ✅ Production |

## Training Data Composition

### ASR Models
| Model | Training Data | Arabic Coverage |
|-------|---------------|----------------|
| whisper-small-ar | Whisper multilingual (680k hours), fine-tuned on Arabic | MSA, limited dialectal |
| whisper-large-v3 | Whisper multilingual (680k hours) | MSA, limited dialectal |
| wav2vec2-xlsr-53-arabic | XLSR-53 + Common Voice Arabic | MSA |

### Summarization Models
| Model | Training Data |
|-------|---------------|
| t5-arabic-text-summarization | XL-Sum Arabic (BBC Arabic news) |
| mT5-base | mC4 multilingual |

### Embedding Models
| Model | Training Data |
|-------|---------------|
| multilingual-e5-large | MS MARCO + multilingual NQ |
| LaBSE | Parallel corpora across 100+ languages |

## Known Limitations & Failure Modes

1. **Dialectal Arabic**: Models are trained primarily on Modern Standard Arabic (MSA). Egyptian, Levantine, Gulf, and Maghrebi dialects will have higher WER and lower summary quality.
2. **Code-switching**: Arabic text mixed with English/French terms (common in Lebanese and Moroccan podcasts) may be misrecognized or dropped.
3. **Classical/Quranic Arabic**: Specialized vocabulary and diacritics are poorly handled.
4. **Gender/Age bias**: Common Voice Arabic training data skews male and younger; older speakers and female speakers may see higher WER.
5. **Long silence / music**: Without VAD, fixed-chunk ASR wastes compute on non-speech segments and may hallucinate text during silence.
6. **Unpunctuated output**: Whisper Small Arabic often produces unpunctuated text, reducing readability and downstream summary quality.
7. **Ensemble cost**: Medoid-WER ensemble triples GPU cost for ~1-3 WER pts improvement; not recommended for production runtime.
8. **KG hallucination**: REBEL relation extraction may produce spurious triples; confidence filtering and faithfulness checks are essential.

## Evaluation Results

| Metric | Dataset | Score |
|--------|---------|-------|
| WER | Common Voice Arabic (test) | See `outputs/results/` |
| ROUGE-1/2/L | XL-Sum Arabic (test) | See `outputs/results/` |
| P@5 / R@5 / MRR | ARCD | See `outputs/results/` |

## Ethical Considerations

- This system processes user-uploaded audio. Audio data must not be stored longer than necessary and should be encrypted at rest.
- Summarization may lose nuance, misattribute speakers, or omit minority viewpoints in multi-speaker podcasts.
- Sentiment analysis on Arabic text may reflect biases in the training data.
- Generative QA (RAG) may produce plausible but incorrect answers; faithfulness NLI checking mitigates but does not eliminate this risk.
- Knowledge graph entity linking may incorrectly associate entities, especially for common Arabic names.

## Models Now Shipped (Reference)

The following models / techniques are integrated and live behind their feature flags:

- **VAD**: Silero VAD via `torch.hub` (`src/asr/preprocessor.py`)
- **Forced alignment**: `stable-ts` (refines Whisper word timestamps)
- **Punctuation**: `oliverguhr/fullstop-punctuation-multilingual-base` via `deepmultilingualpunctuation`
- **Inverse Text Normalization**: rule-based Arabic ITN (`src/asr/itn.py`)
- **ASR Streaming**: `faster-whisper` with sliding-window buffering + partial/stable emission
- **Speaker Diarization**: `pyannote/speaker-diarization-3.1` (primary) + SpeechBrain ECAPA-TDNN (fallback)
- **Reranker**: `BAAI/bge-reranker-v2-m3` (Arabic-aware cross-encoder)
- **NLI Faithfulness**: `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`
- **Question Generation**: `UBC-NLP/AraT5v2-msa-base` (preferred) + LLM-prompt fallback
- **Entity Linking**: `facebook/mgenre-wiki` + Wikidata Arabic alias dump (fallback)
- **Relation Extraction**: `Babelscape/rebel-large` (multilingual REBEL)

## Future Improvements

- Train dialect-specific Whisper LoRAs on MGB-3 (Levantine), MGB-5 (Maghrebi)
- Fine-tune REBEL on Arabic relation extraction data (currently relies on multilingual transfer)
- Replace heuristic punctuation fallback with a fine-tuned Arabic punctuation classifier
- Self-training loop: pseudo-label high-confidence Whisper Large v3 outputs to fine-tune the deployed Whisper Small variant
