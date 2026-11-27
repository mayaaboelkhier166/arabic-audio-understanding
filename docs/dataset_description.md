# Dataset Descriptions

## Primary Datasets (Used in Training & Evaluation)

### 1. Mozilla Common Voice Arabic (v14.0)

| Field | Value |
|-------|-------|
| **HuggingFace ID** | `mozilla-foundation/common_voice_14_0` (lang="ar") |
| **Task** | Automatic Speech Recognition (ASR) |
| **Format** | Audio (MP3) + text transcriptions |
| **Splits** | train, validation, test |
| **Language** | Arabic (Modern Standard Arabic + dialects) |

**Description:**  
Mozilla Common Voice is a crowd-sourced, open-source dataset of voices.
The Arabic subset contains thousands of validated audio clips with transcriptions
contributed by native Arabic speakers.

**Usage in this project:**
- **Training**: Fine-tune Whisper with LoRA adaptation
- **Evaluation**: Compute Word Error Rate (WER) on the test split
- **Fields used**: `audio` (waveform), `sentence` (reference transcription)

**Source:** https://commonvoice.mozilla.org/en

---

### 2. MASC Arabic Speech Dataset

| Field | Value |
|-------|-------|
| **HuggingFace ID** | `hirundo-io/MASC` |
| **Task** | Automatic Speech Recognition (ASR) |
| **Format** | Audio (WAV) + text transcriptions |
| **Splits** | train, test |
| **Language** | Arabic (MSA + dialects) |

**Description:**  
MASC (Multi-Arabic Speech Corpus) is a large-scale Arabic speech dataset
covering multiple Arabic dialects and recording conditions.

**Usage in this project:**
- **Alternative/supplementary** ASR training data
- **Cross-dataset evaluation**: Test model generalization across different recording conditions
- Download: `python data/download_datasets.py --datasets masc`

**Source:** https://huggingface.co/datasets/hirundo-io/MASC

---

### 3. XL-Sum Arabic (Arabic News Summary Dataset)

| Field | Value |
|-------|-------|
| **HuggingFace ID** | `csebuetnlp/xlsum` (lang="arabic") |
| **Task** | Abstractive Text Summarization |
| **Format** | Text articles + summaries |
| **Splits** | train, validation, test |
| **Language** | Arabic (MSA, news domain) |

**Description:**  
XL-Sum is a large-scale multilingual summarization dataset sourced from
BBC News articles. The Arabic subset contains news articles paired with
professionally written summaries. This serves as our **Arabic News Summary Dataset**
as required by the project specification.

**Usage in this project:**
- **Training**: Fine-tune AraT5 with LoRA adaptation
- **Evaluation**: Compute ROUGE-1, ROUGE-2, ROUGE-L on the test split
- **Fields used**: `text` (full article), `summary` (reference summary)

---

### 4. ARCD (Arabic Reading Comprehension Dataset)

| Field | Value |
|-------|-------|
| **HuggingFace ID** | `hsseinmz/arcd` |
| **Task** | Semantic Search / Retrieval Evaluation |
| **Format** | Questions + context passages + answers |
| **Splits** | train, validation |
| **Language** | Arabic (MSA) |

**Description:**  
ARCD is a crowd-sourced reading comprehension dataset modelled after SQuAD,
containing Arabic Wikipedia passages paired with questions and answer spans.

**Usage in this project:**
- **Evaluation**: Evaluate the semantic search pipeline
  - Index all unique context passages
  - Use questions as queries
  - Measure if the correct passage appears in top-K results
- **Metrics**: Precision@K, Recall@K, Mean Reciprocal Rank (MRR)
- **Fields used**: `context` (passage), `question` (search query), `answers`

---

## Additional Datasets (Referenced in Requirements)

The following datasets are mentioned in the project requirements as alternatives.
They are **not auto-downloaded** but can be used manually if available:

### 5. Arabic Speech Corpus

| Field | Value |
|-------|-------|
| **Source** | https://en.arabicspeechcorpus.com/ |
| **Task** | ASR |
| **Language** | Modern Standard Arabic |
| **Access** | Manual download from website |

**Notes:** High-quality studio-recorded Arabic speech. Useful for clean-audio ASR evaluation.

### 6. Arabic Broadcast News Dataset

| Field | Value |
|-------|-------|
| **Source** | https://catalog.ldc.upenn.edu/LDC2006S46 |
| **Task** | ASR |
| **Language** | Arabic (broadcast news) |
| **Access** | LDC subscription required |

**Notes:** Broadcast-quality Arabic speech. Requires LDC institutional license.

### 7. EJUST Dataset

| Field | Value |
|-------|-------|
| **Source** | Google Drive (restricted) |
| **Task** | ASR |
| **Language** | Arabic |
| **Access** | Private — do not share online |

**Notes:** Internal academic dataset. Must not be redistributed.

### 8. Arabic Gigaword

| Field | Value |
|-------|-------|
| **Source** | LDC Arabic Gigaword releases (licensed) |
| **Task** | Summarization pretraining / language modeling |
| **Language** | Arabic (newswire) |
| **Access** | Manual (LDC license required) |

**Notes:** Arabic Gigaword is commonly used as large-scale Arabic news text and can be used to build custom Arabic summarization corpora.

---

## Dataset Statistics

| Dataset | Train | Validation | Test | Auto-Download |
|---------|-------|------------|------|:---:|
| Common Voice Arabic | ~20K+ | ~5K | ~5K | ✅ |
| MASC Arabic | ~5K+ | — | ~1K+ | ✅ |
| XL-Sum Arabic | ~37K | ~5K | ~5K | ✅ |
| ARCD | ~48K | ~5K | — | ✅ |
| Arabic Speech Corpus | varies | — | — | ❌ (manual) |
| Arabic Broadcast News | varies | — | — | ❌ (LDC) |
| EJUST | varies | — | — | ❌ (private) |

*Note: Exact sizes may vary by dataset version.*

## Recommended Dataset Combination

As specified in the project requirements:

| Task | Primary Dataset | Alternative |
|------|----------------|-------------|
| **Speech Recognition** | Mozilla Common Voice Arabic | MASC, Arabic Speech Corpus |
| **Summarization** | XL-Sum Arabic (News Summaries) | Arabic Gigaword (manual) |
| **Semantic Search** | ARCD | — |

## Download Instructions

```bash
# Download all auto-downloadable datasets
python data/download_datasets.py --datasets all

# Download specific dataset
python data/download_datasets.py --datasets common_voice
python data/download_datasets.py --datasets masc
python data/download_datasets.py --datasets xlsum
python data/download_datasets.py --datasets arcd

# Quick test with limited samples
python data/download_datasets.py --datasets all --max-samples 100
```
