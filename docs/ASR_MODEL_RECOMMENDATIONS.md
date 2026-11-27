# Arabic ASR Model Recommendations (Team Lead Note)

Date: 2026-05-11

## Executive Recommendation

For this project pipeline, use **language-based routing** (enabled by default):

| Language | Model | WER | Rationale |
|----------|-------|-----|-----------|
| **Arabic** | `omniASR_LLM_Unlimited_1B_v2` | ~11% | SOTA for Arabic long-form audio |
| **English** | `ibm-granite/granite-speech-4.1-2b` | ~5.3% | #1 on Open ASR Leaderboard |
| **Other** | `openai/whisper-large-v3` | ~12% | Best multilingual fallback |

Additional models available for comparison/evaluation:
- `ayoubkirouane/whisper-small-ar` — Arabic-specific, fast demo model (WER ~18%, RTF 0.21)
- `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` — CTC architecture baseline (WER ~25%)

**How routing works**: Set `language="ar"` or `language="en"` on the `Transcriber` — it auto-selects the best model. Override with `model_id=` to force a specific model.

## Why This Stack

- **Whisper Large V3** is the strongest general-purpose multilingual ASR model, with Arabic support out of the box.
- **Whisper Small Arabic** is fine-tuned specifically for Arabic, making it practical for classroom demos and limited compute (242M params vs 1.5B).
- **Wav2Vec2 XLSR Arabic** provides architectural diversity (CTC decoder) and a useful baseline to compare encoder-decoder vs. CTC approaches.
- **OmniASR LLM 1B** (Meta AI) represents the next generation of ASR — combining a wav2vec2 encoder with an LLM decoder for context-aware transcription across 1600+ languages including Arabic.

## IBM Granite Speech 4.1 2B — Team Lead Assessment

### Model: `ibm-granite/granite-speech-4.1-2b`

**Verdict: ❌ NOT suitable for this project (Arabic not supported)**

Granite Speech 4.1 2B (released April 29, 2026) is a compact and impressive speech-language model from IBM Research. It uses a novel dual-head CTC encoder with both graphemic and BPE outputs, a Q-Former speech projector, and a Granite 4.0 1B LLM decoder. It achieves a **mean WER of 5.33** on the Open ASR Leaderboard — which is genuinely excellent.

However, there is one critical disqualifier:

### Why It Cannot Be Used

1. **Arabic is not in the supported language list.** The model explicitly supports only 6 languages:
   - English, French, German, Spanish, Portuguese, Japanese
   
   Arabic is **not** among them. The model was trained on 174,000 hours of audio, but none of it includes Arabic speech data.

2. **No Arabic in training data.** The training corpora (Common Voice 17.0, LibriSpeech, VoxPopuli, AMI, YODAS, Granary, ReazonSpeech) contain data for the 6 supported languages only. There is no Arabic subset in any of these.

3. **CTC encoder is language-specific.** The dual-head CTC encoder uses a character vocabulary consisting of "the first 256 ASCII entries for European languages plus 92 phonetic Katakana for Japanese." Arabic script (Unicode block U+0600–U+06FF) is not in the ASCII range, so the CTC heads cannot produce Arabic characters.

4. **Would produce garbage on Arabic audio.** If you fed Arabic speech to this model, it would attempt to map Arabic phonemes to English/French/German/Spanish/Portuguese/Japanese characters, producing unintelligible output. This is a hard architectural limitation, not a fine-tuning opportunity.

### What Would Make It Viable

For Granite Speech to support Arabic, IBM would need to:
- Add Arabic to the CTC character vocabulary
- Include Arabic training data (e.g., Common Voice Arabic, MGB-2)
- Retrain the speech encoder and projector
- This is a **full retraining** effort, not a LoRA adaptation

### Why It's Worth Mentioning in the Report

Despite being unusable for Arabic, Granite Speech is architecturally interesting:
- **Dual-head CTC**: Novel approach with both character and BPE outputs for improved accuracy
- **Frame importance sampling**: Focuses on informative audio frames, reducing noise sensitivity
- **Keyword biasing**: Built-in support for domain-specific vocabulary via prompting
- **Punctuation & truecasing**: Handles capitalization and punctuation natively

These architectural innovations could be adopted by future Arabic-specific models.

### Comparison with Our Stack

| Feature | Granite Speech 4.1 2B | Our Stack (Whisper + OmniASR) |
|---------|----------------------|-------------------------------|
| Arabic support | ❌ Not supported | ✅ Full support |
| Architecture | Conformer + Q-Former + LLM | Encoder-Decoder / W2V + LLM |
| Mean WER (English) | 5.33 | ~5-8 (Whisper Large V3) |
| Arabic WER | N/A | 11-18% (depending on model) |
| Keyword biasing | ✅ Built-in | ✅ Via initial_prompt / hotwords |
| Parameters | 2B | 242M–1.5B |
| License | Apache 2.0 | Apache 2.0 / MIT |

---

## DeepSpeech Suitability for Arabic

### Why DeepSpeech Is NOT Suitable for Arabic ASR

DeepSpeech is **not recommended** for this project for the following reasons:

1. **No Arabic pretrained model exists.** Mozilla DeepSpeech was primarily developed for English and a handful of European languages. No pretrained Arabic model was ever released by Mozilla or the community, meaning users would need to train a model from scratch — a task requiring hundreds of hours of labelled Arabic audio and significant GPU resources.

2. **Archived and discontinued.** The `mozilla/DeepSpeech` repository was archived on 2025-06-19 and is now read-only. No further updates, bug fixes, or community support are available. Using an abandoned framework in a new academic project is inadvisable.

3. **Superseded architecture.** DeepSpeech uses an RNN-CTC architecture (bidirectional LSTM + CTC loss), which has been comprehensively surpassed by:
   - **Transformer encoder-decoder models** (Whisper, SeamlessM4T) — better long-range context
   - **Self-supervised pretrained models** (Wav2Vec2, HuBERT) — better representations from unlabelled data
   - **LLM-augmented ASR** (OmniASR) — language model decoding for Arabic morphology

4. **Arabic-specific challenges.** Arabic ASR requires:
   - Handling of diacritics, alef variants, and morphological complexity
   - Support for dialectal Arabic (Egyptian, Gulf, Levantine, Maghrebi)
   - Right-to-left text processing in the decoder
   
   None of these were addressed in DeepSpeech's design.

### Conclusion

DeepSpeech should be referenced only as **historical context** in the project report — it was an important milestone in open-source ASR (2017-2020) but is not a viable choice for Arabic in 2026. The Whisper/Wav2Vec2/OmniASR stack used in this project represents the current state of the art.

## Evidence Sources

- Open Universal Arabic ASR Leaderboard paper (arXiv:2412.13788): multi-dialect benchmarking and model ranking.
- Whisper Large V3 model card: multilingual support and training scale details.
- Wav2Vec2 XLSR-53 Arabic model card: Arabic fine-tuning details on Common Voice and Arabic Speech Corpus.
- OmniASR paper (Meta AI): unlimited-length multilingual ASR with LLM decoder.
- Mozilla DeepSpeech GitHub repository: archived/discontinued status confirmed.
