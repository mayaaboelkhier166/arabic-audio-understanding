"""
Tests for podcast summarization workflow and podcast-level search.
"""

import numpy as np


def test_keyword_spotter_accepts_custom_keywords():
    from src.advanced.keyword_spotting import KeywordSpotter

    spotter = KeywordSpotter(use_semantic=False)
    text = "هذه حلقة تتكلم عن الروبوتات والتعليم."
    result = spotter.spot(text, custom_keywords=["الروبوتات"])

    assert result.has_matches
    assert "الروبوتات" in result.keywords_found


def test_podcast_pipeline_indexes_and_searches(tmp_path):
    from src.podcast.podcast_summarizer import PodcastSummarizer
    from src.asr.transcriber import TranscriptionResult
    from src.summarization.summarizer import SummaryResult
    from src.advanced.keyword_spotting import KeywordSpottingResult

    class FakeTranscriber:
        def transcribe_file(self, _path):
            return TranscriptionResult(
                text="هذه الحلقة عن الذكاء الاصطناعي والتقنية.",
                model_id="fake-asr",
                audio_duration=12.0,
                processing_time=0.1,
            )

    class FakeSummarizer:
        def summarize(self, text):
            return SummaryResult(
                summary="ملخص عن الذكاء الاصطناعي.",
                original_length=len(text),
                summary_length=25,
                model_id="fake-summarizer",
                processing_time=0.05,
            )

    class FakeKeywordSpotter:
        def spot(self, _text, custom_keywords=None):
            return KeywordSpottingResult(text=_text)

    class FakeEncoder:
        dimension = 4

        def encode_text(self, text):
            if "ذكاء" in text or "تقنية" in text:
                vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "رياضة" in text:
                vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
            else:
                vec = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
            return vec / np.linalg.norm(vec)

        def encode_texts(self, texts):
            return np.vstack([self.encode_text(t) for t in texts])

    summarizer = PodcastSummarizer(auto_index=True, enable_diarization=False)
    summarizer._transcriber = FakeTranscriber()
    summarizer._summarizer = FakeSummarizer()
    summarizer._keyword_spotter = FakeKeywordSpotter()
    summarizer._encoder = FakeEncoder()

    audio_path = tmp_path / "episode.wav"
    audio_path.write_bytes(b"fake-audio")

    result = summarizer.process_podcast(audio_path, podcast_title="حلقة التقنية")

    assert result.indexed is True
    assert result.diarization.num_speakers == 1
    assert summarizer.indexed_count == 1
    assert summarizer.indexed_segment_count == 1

    hits = summarizer.search_podcasts("الذكاء الاصطناعي", top_k=3)
    assert len(hits) >= 1
    assert hits[0]["episode_id"] == result.episode_id

    segment_hits = summarizer.search_podcast_segments("الذكاء الاصطناعي", top_k=3)
    assert len(segment_hits) >= 1
    assert segment_hits[0]["episode_id"] == result.episode_id
    assert segment_hits[0]["start_time"] == 0.0
    assert segment_hits[0]["end_time"] >= 0.0
