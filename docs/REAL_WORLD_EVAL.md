# Real-World Evaluation

Template for the campaign that produces honest, podcast-grade quality numbers. Eval scripts give you metrics on benchmark datasets (Common Voice, XL-Sum, ARCD); this doc captures end-to-end performance on **real Arabic podcasts** that customers will actually run through the system.

> Status: **template only — to be populated.** Owner: (assign). Target completion: (set).

## Why This Matters

Benchmark numbers (WER on Common Voice, ROUGE on XL-Sum) measure something different from "how well does this work on my podcast?" The benchmarks are clean read speech and news articles; podcasts are conversational, dialect-heavy, often code-switched, and frequently contain music, ads, and overlapping speech. **A WER of 18% on Common Voice can mean 35% WER on a Levantine interview podcast.** This doc captures the gap.

## Methodology

1. **Pick 5 podcasts** spanning the dialect spectrum:
   - Episode 1: MSA news (e.g., BBC Arabic, Al Jazeera podcast)
   - Episode 2: Egyptian conversational (e.g., a popular Cairo-based show)
   - Episode 3: Levantine interview (one Lebanese / Syrian host + guest)
   - Episode 4: Gulf (Saudi / Emirati / Kuwaiti)
   - Episode 5: Code-switched (Lebanese or Moroccan with English/French interleaved)
2. Each ~30 min long. Process the **full episode** through the pipeline.
3. **Manually transcribe a 60-second slice** from each episode (gold transcription). Native speaker required.
4. Native speaker also rates:
   - Summary faithfulness (1–5: does it accurately capture what was said?)
   - Summary completeness (1–5: does it miss key points?)
   - Search relevance: 10 queries per episode → rate top-3 results (1–5).

## Per-Episode Report Template

### Episode <N>: <Title> — <Dialect>

- **URL / source**: `<...>`
- **Duration**: `<MM:SS>`
- **Date processed**: `<YYYY-MM-DD>`
- **Speakers**: `<count>`
- **Has music intro/outro**: yes/no
- **Has ads**: yes/no
- **Has code-switching**: yes/no (which languages: `<...>`)
- **Recording quality (subjective)**: clean / moderate / noisy

#### ASR

| Metric | Value | Notes |
|---|---|---|
| WER (60-sec slice) |  |  |
| CER (60-sec slice) |  |  |
| Hallucination rate (full episode) |  | from `/metrics` after run |
| RTF |  |  |
| Per-speaker WER |  | (only if diarization enabled) |

#### Summarization

| Metric | Value | Notes |
|---|---|---|
| Faithfulness (1–5) |  | native-speaker rating |
| Completeness (1–5) |  | native-speaker rating |
| Length compression |  | summary_chars / transcript_chars |
| Notable hallucinations |  | list any factual errors |

#### Search (in-episode)

| Query | Top-1 relevant? | Top-3 relevant count | Notes |
|---|---|---|---|
| `<q1>` | y/n | 0–3 |  |
| `<q2>` | y/n | 0–3 |  |
| ... |  |  |  |
| Mean Hit@1 |  |  |  |
| Mean Hit@3 |  |  |  |

#### Diarization (if enabled)

| Metric | Value | Notes |
|---|---|---|
| DER (60-sec slice) |  |  |
| Detected speakers vs. ground truth |  | (e.g., "detected 3, actual 2") |

#### Failure modes observed

- `<...>`

#### Sample errors

| Audio time | Reference | Hypothesis | Diagnosis |
|---|---|---|---|
| 00:42 |  |  |  |

---

## Aggregate Results

| Episode | Dialect | WER | CER | Faithfulness | Hit@3 | DER |
|---|---|---|---|---|---|---|
| 1 | MSA |  |  |  |  |  |
| 2 | Egyptian |  |  |  |  |  |
| 3 | Levantine |  |  |  |  |  |
| 4 | Gulf |  |  |  |  |  |
| 5 | Code-switched |  |  |  |  |  |
| **Mean** | — |  |  |  |  |  |

## Findings to Capture

After all 5 episodes are processed, write a short narrative covering:

- Which dialect performed worst, by how much, and what the dominant error mode was.
- Which podcast format (interview / monologue / panel) the system handles well vs. poorly.
- Whether code-switching was a hard failure or a graceful degradation.
- Whether music intros/outros leaked into transcripts (VAD effectiveness).
- Whether summary faithfulness varied by length (short episodes vs. long).
- Top 3 product changes the data suggests (e.g., "Egyptian dialect needs its own checkpoint", "summary length cap should scale with episode length").

## Action Items

The findings feed into:
- [IMPROVEMENT_ROADMAP.md](IMPROVEMENT_ROADMAP.md) "Next Quarter" — concrete model / pipeline changes.
- [MODEL_CARD.md](MODEL_CARD.md) "Known Limitations & Failure Modes" — empirically grounded.
- [CHANGELOG.md](CHANGELOG.md) under "Unreleased / Changed" — note when each finding leads to a fix.

## Reproducibility

For each episode:

```bash
# Process
curl -X POST -H "Content-Type: application/json" \
  -d '{"url":"<podcast-url>","title":"<title>"}' \
  $BASE_URL/api/podcast/url

# Once completed, fetch the SRT for manual scoring
curl "$BASE_URL/api/podcast/<episode_id>/export?format=srt" -o ep<N>.srt

# Compute WER on the manually-transcribed slice
python -m src.utils.metrics_cli wer --reference ep<N>_gold.txt --hypothesis ep<N>_hyp.txt
```

Commit raw episode metadata, hypothesis SRTs, and gold transcripts under `data/real_world_eval/ep<N>/`.
