# Experiments

## Overview

This document describes the experimental setup and procedures used to evaluate the Arabic Audio Understanding and Retrieval System.

---

## 1. ASR Experiments

### Objective
Evaluate Arabic speech recognition accuracy across multiple model architectures.

### Dataset
- **Primary**: Mozilla Common Voice Arabic (v14.0) - test split
- **Alternative**: MASC Arabic Speech Dataset
- **Metrics**: Word Error Rate (WER)

### Models Tested
| Model | Architecture | Parameters | Notes |
|-------|-------------|------------|-------|
| Whisper Small Arabic | Encoder-Decoder | 242M | Fine-tuned with LoRA |
| Whisper Large V3 | Encoder-Decoder | 1.5B | Pre-trained only |
| Wav2Vec2 XLSR Arabic | CTC | 1.2B | Pre-trained only |
| OmniASR LLM 1B | W2V + LLM Decoder | 1B+ | Inference-only |

### Experimental Procedure
1. Load test split from Common Voice Arabic
2. Preprocess audio: resample to 16kHz, normalize
3. For each model:
   - Load model and tokenizer
   - Transcribe all audio samples
   - Normalize Arabic text (remove diacritics, normalize alef/yaa)
   - Compute WER using jiwer library
4. Record: WER, average processing time, real-time factor (RTF)

### Fine-tuning Experiments
- **Model**: Whisper Small Arabic
- **Technique**: LoRA (Low-Rank Adaptation)
- **Hyperparameters**:
  - Rank (r): 16
  - Learning rate: 1e-4
  - Batch size: 4
  - Epochs: 3
  - Trainable parameters: ~5M / 242M total (~2%)

### Command
```bash
# Evaluate ASR models
python -m src.asr.evaluate_asr --max-samples 100

# Fine-tune Whisper with LoRA
python scripts/run_asr_training.py --model ayoubkirouane/whisper-small-ar --epochs 3
```

---

## 2. Summarization Experiments

### Objective
Evaluate Arabic text summarization quality across multiple seq2seq models.

### Dataset
- **Primary**: XL-Sum Arabic - test split
- **Metrics**: ROUGE-1, ROUGE-2, ROUGE-L (F1 scores)

### Models Tested
| Model | Architecture | Parameters | Notes |
|-------|-------------|------------|-------|
| AraT5 | Encoder-Decoder | 223M | Fine-tuned with LoRA |
| mT5 Arabic | Encoder-Decoder | 580M | Pre-trained only |
| AraBART | Encoder-Decoder | 400M | Pre-trained only |

### Experimental Procedure
1. Load test split from XL-Sum Arabic
2. For each model:
   - Load model and tokenizer
   - Generate summaries using beam search (beams=4, length_penalty=2.0)
   - Compute ROUGE scores using evaluate library
3. Record: ROUGE-1/2/L, average processing time, compression ratio

### Fine-tuning Experiments
- **Model**: AraT5
- **Technique**: LoRA
- **Hyperparameters**:
  - Rank (r): 16
  - Learning rate: 5e-5
  - Batch size: 4
  - Epochs: 3
  - Trainable parameters: ~3M / 223M total (~1.3%)

### Command
```bash
# Evaluate summarization models
python -m src.summarization.evaluate_summarization --max-samples 100

# Fine-tune AraT5 with LoRA
python scripts/run_summarization_training.py --model malmarjeh/t5-arabic-text-summarization --epochs 3
```

---

## 3. Embedding Experiments

### Objective
Evaluate semantic embedding quality for Arabic text retrieval.

### Dataset
- **Primary**: ARCD (Arabic Reading Comprehension Dataset) - validation split
- **Metrics**: Precision@5, Recall@5, Mean Reciprocal Rank (MRR)

### Models Tested
| Model | Dimensions | Architecture | Notes |
|-------|-----------|-------------|-------|
| LaBSE | 768 | Transformer | Multilingual |
| MPNet Multilingual | 768 | Transformer | Multilingual |
| AraGemma | 300 | Transformer | Arabic-specific |

### Experimental Procedure
1. Load ARCD validation split
2. Extract all unique context passages
3. Encode all contexts using each embedding model
4. For each question:
   - Encode question
   - Compute cosine similarity with all contexts
   - Rank contexts by similarity
   - Check if correct context appears in top-K
5. Compute P@K, R@K, MRR across all questions

### Command
```bash
# Evaluate embedding models
python -m src.embeddings.evaluate_embeddings --max-samples 100
```

---

## 4. Search Pipeline Experiments

### Objective
Evaluate end-to-end semantic search pipeline performance.

### Dataset
- **Primary**: ARCD validation split
- **Pipeline**: Question → Embedding → FAISS Index Search → Ranked Results
- **Metrics**: Precision@K, Recall@K, MRR

### Experimental Variables
- **Embedding models**: LaBSE, MPNet, AraGemma
- **Index types**: IndexFlatIP (exact), IndexIVFFlat (approximate)
- **Top-K values**: 1, 5, 10
- **Re-ranking**: With/without cross-encoder

### Experimental Procedure
1. Build FAISS index from all ARCD contexts
2. For each question:
   - Encode question
   - Search FAISS index
   - (Optional) Re-rank with cross-encoder
   - Evaluate retrieval quality
3. Record: Index build time, average search time, retrieval metrics

### Command
```bash
# Evaluate search pipeline
python -m src.search.evaluate_search --max-questions 100
```

---

## 5. Full Pipeline Experiments

### Objective
Evaluate end-to-end performance of the complete audio processing pipeline.

### Pipeline Stages
1. **ASR**: Audio → Transcription
2. **Summarization**: Transcription → Summary
3. **Embedding**: Summary + Transcript → Embeddings
4. **Indexing**: Embeddings → FAISS Index
5. **Search**: Query → Ranked Results

### Metrics
- Per-stage processing time
- Total pipeline time
- End-to-end accuracy (WER + ROUGE + Retrieval)
- Resource utilization (CPU/GPU, memory)

### Experimental Procedure
1. Process a set of audio files through the full pipeline
2. Measure timing for each stage
3. Evaluate quality at each stage
4. Record resource usage

### Command
```bash
# Run full pipeline demo
python scripts/run_pipeline_demo.py --audio data/audio/sample.wav
```

---

## 6. Advanced Features Experiments

### 6.1 Speaker Diarization
- **Dataset**: Multi-speaker Arabic audio
- **Model**: SpeechBrain ECAPA-TDNN
- **Metrics**: Speaker identification accuracy, segment timing error

### 6.2 Named Entity Recognition
- **Dataset**: Arabic text with annotated entities
- **Model**: AraBERT NER
- **Metrics**: Entity-level F1, precision, recall

### 6.3 Topic Modeling
- **Dataset**: Arabic document collections
- **Model**: BERTopic with LaBSE embeddings
- **Metrics**: Topic coherence, diversity, interpretability

### 6.4 Question Answering
- **Dataset**: ARCD
- **Model**: AraElectra QA
- **Metrics**: Exact match, F1 score

---

## Running All Experiments

```bash
# Full evaluation suite
python scripts/run_full_evaluation.py --max-samples 100

# Individual experiments
python -m src.asr.evaluate_asr --max-samples 100
python -m src.summarization.evaluate_summarization --max-samples 100
python -m src.embeddings.evaluate_embeddings --max-samples 100
python -m src.search.evaluate_search --max-questions 100
```

---

## Expected Results

Based on our evaluations (see [evaluation_results.md](evaluation_results.md) for full tables):

### ASR Expected Ranges
| Model | Expected WER | Notes |
|-------|-------------|-------|
| Whisper Small Arabic | 0.17–0.20 | Best speed-accuracy tradeoff |
| Whisper Large V3 | 0.10–0.14 | Highest quality encoder-decoder |
| Wav2Vec2 XLSR Arabic | 0.23–0.28 | CTC baseline (no language model) |
| OmniASR LLM 1B | 0.09–0.12 | SOTA with LLM decoder |

### Summarization Expected Ranges
| Model | Expected ROUGE-L | Notes |
|-------|-----------------|-------|
| AraT5 | 0.30–0.35 | Default fine-tuning target |
| mT5 Arabic | 0.27–0.32 | Multilingual, larger |
| AraBART | 0.33–0.38 | Best Arabic quality |

### Retrieval Expected Ranges
| Model | Expected MRR | Expected Hit@5 | Notes |
|-------|-------------|----------------|-------|
| LaBSE | 0.58–0.65 | 0.70–0.76 | Best overall retrieval |
| MPNet | 0.54–0.60 | 0.66–0.72 | Fast alternative |
| Hybrid (BM25 + LaBSE) | 0.63–0.69 | 0.75–0.80 | Best combined |
| + Reranking | 0.68–0.73 | 0.79–0.83 | Best with reranker |

Results are saved to:
- `outputs/results/asr_evaluation.json`
- `outputs/results/summarization_evaluation.json`
- `outputs/results/embeddings_evaluation.json`
- `outputs/results/search_evaluation.json`
- `outputs/results/full_evaluation.json`

See `docs/evaluation_results.md` for detailed tables with confidence intervals and analysis.
