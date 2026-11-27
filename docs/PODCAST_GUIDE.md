# Arabic Podcast Summarizer Guide

## Overview

The **Arabic Podcast Summarizer** is a specialized application of the Arabic Audio Understanding System designed specifically for processing podcast episodes. It combines pretrained Arabic models to transcribe, summarize, and analyze podcast content with keyword spotting capabilities.

## Features

- **🎤 Speech-to-Text**: Transcribe Arabic podcast audio using pretrained Whisper Small Arabic
- **📝 Summarization**: Generate concise summaries using pretrained AraT5
- **🔑 Keyword Spotting**: Identify important topics using semantic and substring matching
- **🔍 Semantic Search**: Enable semantic search across processed podcasts
- **📊 Processing Metrics**: Track timing and performance for each stage

## System Pipeline

```
Audio Input (File or URL)
        │
        ▼
[URL Download] (if URL provided)
        │
        ▼
Speech Recognition (Whisper Small Arabic)
        │
        ▼
Text Transcript
        │
        ▼
Text Summarization (AraT5)
        │
        ▼
Keyword Spotting (Semantic + Substring)
        │
        ▼
Semantic Embeddings (LaBSE)
        │
        ▼
Search Engine (Query → retrieve podcast segments)
```

## URL Download Feature

### Supported Platforms

The podcast summarizer can download audio from the following platforms using yt-dlp:

- **YouTube** (youtube.com, youtu.be)
- **Anghami** (anghami.com)
- **Apple Music/Podcasts** (music.apple.com, podcasts.apple.com)
- **SoundCloud** (soundcloud.com)
- **Spotify** (spotify.com)
- **Any platform supported by yt-dlp**

### How It Works

1. You provide a URL from any supported platform
2. The system uses yt-dlp to download the audio
3. Audio is converted to MP3 format (192kbps quality)
4. Downloaded file is saved to `data/podcasts/downloads/`
5. The audio is then processed through the standard pipeline

### Limitations

- **Maximum Duration**: 1 hour (3600 seconds) by default
- **File Size**: Downloaded files are saved in MP3 format
- **Platform Restrictions**: Some platforms may have regional restrictions or require authentication
- **Internet Connection**: Requires active internet connection for download

### Configuration

You can customize download behavior:

```python
from src.podcast.podcast_summarizer import PodcastSummarizer

# Custom download directory
summarizer = PodcastSummarizer(download_dir="./my_downloads")

# Process with custom max duration (2 hours)
result = summarizer.process_podcast_from_url(
    url="https://www.youtube.com/watch?v=example",
    max_duration=7200  # 2 hours
)
```

## Models Used

### Speech Recognition (ASR)
- **Model**: `ayoubkirouane/whisper-small-ar`
- **Type**: Whisper Small (fine-tuned for Arabic)
- **Architecture**: Encoder-Decoder Transformer
- **Size**: ~242M parameters
- **Advantages**: Fast inference, good accuracy, supports Arabic natively

### Summarization
- **Model**: `malmarjeh/t5-arabic-text-summarization`
- **Type**: AraT5 (Text-to-Text Transfer Transformer)
- **Architecture**: Encoder-Decoder Transformer
- **Size**: ~223M parameters
- **Advantages**: Arabic-specific training, abstractive summarization

### Embeddings
- **Model**: `sentence-transformers/LaBSE`
- **Type**: Language-Agnostic BERT Sentence Embedding
- **Dimension**: 768
- **Advantages**: Multilingual support, high-quality semantic embeddings

## Usage

### Option 1: Gradio Demo Interface (Recommended)

```bash
# Start the podcast demo
python demo/podcast_app.py
```

Access at: http://localhost:7861

**Features:**
- **Upload podcast audio files** (WAV, MP3, FLAC, etc.)
- **Or provide a URL** (YouTube, Anghami, Apple Music, etc.)
- Enter podcast title
- Add custom keywords (optional)
- View transcription, summary, and keywords
- Search across processed podcasts

**Supported Platforms for URL Download:**
- YouTube (youtube.com, youtu.be)
- Anghami (anghami.com)
- Apple Music/Podcasts (music.apple.com, podcasts.apple.com)
- SoundCloud (soundcloud.com)
- Spotify (spotify.com)
- Any platform supported by yt-dlp

### Option 2: Command Line Interface

```bash
# Process single podcast from file
python scripts/run_podcast_summarizer.py \
    --audio podcast.mp3 \
    --title "My Podcast Episode" \
    --keywords "تكنولوجيا,اقتصاد"

# Process podcast from URL (YouTube, Anghami, Apple Music, etc.)
python scripts/run_podcast_summarizer.py \
    --url https://www.youtube.com/watch?v=example \
    --title "My Podcast Episode" \
    --keywords "تكنولوجيا,اقتصاد"

# Process directory of podcasts
python scripts/run_podcast_summarizer.py \
    --directory ./podcasts/ \
    --keywords "تكنولوجيا,اقتصاد,صحة"
```

### Option 3: Python API

```python
from src.podcast.podcast_summarizer import PodcastSummarizer, get_podcast_keywords

# Initialize
summarizer = PodcastSummarizer()

# Get default keywords
default_keywords = get_podcast_keywords()

# Process single podcast from file
result = summarizer.process_podcast(
    audio_path="podcast.mp3",
    podcast_title="My Podcast",
    custom_keywords=["تكنولوجيا", "اقتصاد"]
)

# Process podcast from URL (YouTube, Anghami, Apple Music, etc.)
result = summarizer.process_podcast_from_url(
    url="https://www.youtube.com/watch?v=example",
    podcast_title="My Podcast",
    custom_keywords=["تكنولوجيا", "اقتصاد"],
    max_duration=3600  # 1 hour max
)

# Access results
print(f"Transcription: {result.transcript_text}")
print(f"Summary: {result.summary_text}")
print(f"Keywords: {result.keyword_list}")
print(f"Total time: {result.total_time:.2f}s")

# Process batch
results = summarizer.process_podcast_batch(
    audio_dir="./podcasts/",
    custom_keywords=default_keywords
)
```

## Keyword Spotting

### Default Keywords

The system includes default Arabic keywords for common podcast topics:

**Technology (تكنولوجيا)**
- تكنولوجيا (Technology)
- ذكاء اصطناعي (Artificial Intelligence)
- برمجة (Programming)
- تطبيقات (Applications)

**Business (اقتصاد)**
- اقتصاد (Economy)
- استثمار (Investment)
- ريادة أعمال (Entrepreneurship)
- شركات (Companies)

**Education (تعليم)**
- تعليم (Education)
- جامعة (University)
- طلاب (Students)
- بحث (Research)

**Health (صحة)**
- صحة (Health)
- طب (Medicine)
- علاج (Treatment)
- أمراض (Diseases)

**Society (مجتمع)**
- مجتمع (Society)
- ثقافة (Culture)
- فن (Art)
- رياضة (Sports)

**General (عام)**
- أخبار (News)
- سياسة (Politics)
- حكومة (Government)
- قانون (Law)

### Custom Keywords

You can add custom keywords via the Gradio interface or CLI:

```bash
--keywords "keyword1,keyword2,keyword3"
```

### Keyword Spotting Methods

1. **Substring Matching**: Direct text search for exact keyword matches
2. **Semantic Matching**: Embedding-based similarity to find semantically related terms

## Processing Stages

### Stage 1: Speech Recognition (ASR)
- **Input**: Audio file (WAV, MP3, FLAC, etc.)
- **Model**: Whisper Small Arabic
- **Output**: Arabic text transcript
- **Typical Time**: 0.5-2.0x real-time factor (RTF)

### Stage 2: Summarization
- **Input**: Full transcript
- **Model**: AraT5
- **Output**: Concise summary (typically 20-30% of original length)
- **Typical Time**: 1-5 seconds per 1000 characters

### Stage 3: Keyword Spotting
- **Input**: Transcript
- **Methods**: Substring + Semantic matching
- **Output**: List of matched keywords with scores
- **Typical Time**: <1 second

### Stage 4: Semantic Embedding
- **Input**: Transcript
- **Model**: LaBSE
- **Output**: 768-dimensional embedding vector
- **Typical Time**: <1 second

## Output

### Single Episode Result

Results are saved to `outputs/podcasts/{episode_id}_result.json`:

```json
{
  "episode_id": "episode_0001",
  "title": "My Podcast",
  "audio_path": "/path/to/podcast.mp3",
  "transcription": "Full transcript text...",
  "summary": "Concise summary...",
  "keywords": ["تكنولوجيا", "اقتصاد"],
  "timings": {
    "asr": 15.2,
    "summarization": 3.1,
    "keyword_spotting": 0.5,
    "embedding": 0.8
  },
  "total_time": 19.6
}
```

### Batch Results

Batch results are saved to `outputs/podcasts/batch_results.json`:

```json
[
  {
    "episode_id": "episode_0001",
    "title": "Podcast 1",
    "audio_path": "/path/to/podcast1.mp3",
    "transcription_length": 5432,
    "summary_length": 876,
    "keyword_count": 3,
    "keywords": ["تكنولوجيا", "ذكاء اصطناعي"],
    "total_time": 19.6
  },
  ...
]
```

## Requirements

### Minimum Requirements (CPU-only)
- Python 3.10+
- RAM: 8 GB
- Disk: 20 GB (for models and outputs)
- CPU: 4 cores

### Recommended Requirements (GPU)
- Python 3.10+
- RAM: 16 GB
- GPU: NVIDIA GPU with 8+ GB VRAM
- Disk: 50 GB

## Installation

```bash
# Clone repository
git clone <repository-url>
cd nlp_project2

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Validate environment
python scripts/validate_startup.py
```

## Example Use Cases

### 1. Podcast Summarizer
Generate summaries of long-form Arabic podcasts for quick content consumption.

### 2. Topic-Based Search
Index podcasts by keywords and enable search for specific topics.

### 3. Content Analysis
Analyze podcast trends by tracking keyword frequencies across episodes.

### 4. Multi-Episode Processing
Process entire podcast libraries to build a searchable knowledge base.

## Evaluation Metrics

### Speech Recognition
- **Metric**: Word Error Rate (WER)
- **Target**: < 0.15 (15%)
- **Model Performance**: Whisper Small Arabic typically achieves 10-15% WER on Arabic

### Summarization
- **Metrics**: ROUGE-1, ROUGE-2, ROUGE-L (F1 scores)
- **Target**: ROUGE-L > 0.40
- **Model Performance**: AraT5 typically achieves 0.35-0.45 ROUGE-L on Arabic news

### Keyword Spotting
- **Metric**: Precision, Recall, F1
- **Target**: Precision > 0.70
- **Performance**: Depends on keyword relevance and podcast content

## Troubleshooting

### Issue: Out of Memory
**Solution**:
- Reduce batch size
- Use smaller audio files
- Increase system RAM or use GPU

### Issue: Slow ASR
**Solution**:
- Use GPU acceleration (set DEVICE=cuda in .env)
- Use smaller Whisper model
- Split long audio into segments

### Issue: Poor Transcription Quality
**Solution**:
- Ensure clear audio quality
- Use Whisper Large V3 for better accuracy
- Check audio sample rate (should be 16kHz)

### Issue: No Keywords Found
**Solution**:
- Add custom keywords relevant to your content
- Adjust keyword spotting threshold
- Check transcript quality

## Advanced Features

### Semantic Search

Semantic search is integrated in `PodcastSummarizer` and the Gradio demo:

1. Each processed episode is indexed automatically (title + summary + transcript).
2. Search queries are embedded with LaBSE.
3. Retrieval runs through FAISS cosine similarity (inner product on normalized vectors).
4. Results include episode ID, title, similarity score, and a transcript snippet.

```python
from src.podcast.podcast_summarizer import PodcastSummarizer

summarizer = PodcastSummarizer()
summarizer.process_podcast("episode1.mp3", podcast_title="Episode 1")
summarizer.process_podcast("episode2.mp3", podcast_title="Episode 2")

results = summarizer.search_podcasts("الذكاء الاصطناعي", top_k=5)
```

### Speaker Diarization (Optional)

Speaker diarization can be enabled with `enable_diarization=True`.
If SpeechBrain is unavailable, the pipeline falls back to single-speaker mode so podcast processing still succeeds.

### Timestamped Keywords (Future Enhancement)

Add timestamp information to keyword matches for easy navigation.

## Comparison with Other Applications

| Feature | Podcast Summarizer | Lecture Search | Meeting Assistant |
|---------|-------------------|----------------|-------------------|
| ASR Model | Whisper Small Arabic | Whisper | Whisper |
| Summarization | AraT5 | mT5 | AraT5 |
| Keyword Spotting | ✅ Yes | ✅ Yes | ✅ Yes |
| Speaker ID | Optional | ✅ Yes | ✅ Yes |
| Real-time | ❌ Batch | ❌ Batch | ✅ Yes |
| Audio Length | Long (30min+) | Medium (1hr) | Medium (1hr) |

## References

- **Project Requirements**: Deep Learning Based Arabic Audio Understanding and Retrieval System
- **ASR Model**: [Whisper Small Arabic](https://huggingface.co/ayoubkirouane/whisper-small-ar)
- **Summarization Model**: [AraT5](https://huggingface.co/malmarjeh/t5-arabic-text-summarization)
- **Embedding Model**: [LaBSE](https://huggingface.co/sentence-transformers/LaBSE)

## Support

For issues or questions:
1. Check logs in `outputs/podcasts/`
2. Run validation: `python scripts/validate_startup.py`
3. Review this guide
4. Check main deployment guide: `docs/DEPLOYMENT.md`

---

**Last Updated**: 2026-04-16
**Status**: ✅ Core Pipeline Ready (ASR + Summary + Keywords + Semantic Search)

