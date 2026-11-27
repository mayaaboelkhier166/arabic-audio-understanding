"""
Run the Podcast Summarizer from command line.

Usage:
    # Process single podcast
    python scripts/run_podcast_summarizer.py --audio podcast.mp3 --title "My Podcast"

    # Process directory of podcasts
    python scripts/run_podcast_summarizer.py --directory ./podcasts/

    # With custom keywords
    python scripts/run_podcast_summarizer.py --audio podcast.mp3 --keywords "تكنولوجيا,اقتصاد"
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.logging_config import setup_logging
from src.podcast.podcast_summarizer import PodcastSummarizer, get_podcast_keywords
from config.settings import ASRConfig


def process_single(
    audio_path: str | None,
    url: str | None,
    title: str,
    custom_keywords: list[str] | None,
    asr_model: str | None,
):
    """Process a single podcast episode from file or URL."""
    summarizer = PodcastSummarizer(asr_model=asr_model)

    if url:
        print(f"\n🔗 Downloading from URL: {url}")
        result = summarizer.process_podcast_from_url(
            url,
            podcast_title=title,
            custom_keywords=custom_keywords,
        )
    else:
        result = summarizer.process_podcast(
            audio_path,
            podcast_title=title,
            custom_keywords=custom_keywords,
        )

    print("\n" + "=" * 60)
    print("PODCAST PROCESSING RESULT")
    print("=" * 60)
    print(f"\n📻 Title: {result.podcast_title}")
    print(f"🆔 Episode ID: {result.episode_id}")
    print(f"🎵 Audio: {result.audio_path}")

    if result.transcription:
        print(f"\n📝 Transcription ({len(result.transcript_text)} chars):")
        print("-" * 60)
        print(result.transcript_text[:1000] + "..." if len(result.transcript_text) > 1000 else result.transcript_text)
        print(f"\n⏱️  ASR Time: {result.timings.get('asr', 0):.2f}s (RTF={result.transcription.real_time_factor:.2f})")

    if result.summary:
        print(f"\n📋 Summary ({len(result.summary_text)} chars):")
        print("-" * 60)
        print(result.summary_text)
        print(f"\n⏱️  Summarization Time: {result.timings.get('summarization', 0):.2f}s")
        print(f"📊 Compression: {result.summary.compression_ratio:.1%}")

    if result.keywords and result.keywords.has_matches:
        print(f"\n🔑 Keywords ({result.keywords.num_matches} found):")
        print("-" * 60)
        for match in result.keywords.matches:
            print(f"  • {match.keyword} (score={match.score:.2f}, method={match.method})")
    else:
        print(f"\n🔑 Keywords: None found")

    print(f"\n🗂️  Indexed for Search: {'Yes' if result.indexed else 'No'}")
    print(f"📚 Indexed Episodes in Session: {summarizer.indexed_count}")
    print(f"\n⏱️  Total Processing Time: {result.total_time:.2f}s")
    print("=" * 60)

    # Save results
    output_dir = Path("outputs/podcasts")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{result.episode_id}_result.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "episode_id": result.episode_id,
                "title": result.podcast_title,
                "audio_path": result.audio_path,
                "transcription": result.transcript_text,
                "summary": result.summary_text,
                "keywords": result.keyword_list,
                "timings": result.timings,
                "total_time": result.total_time,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\n💾 Results saved to: {output_file}")


def process_batch(directory: str, custom_keywords: list[str] | None, asr_model: str | None):
    """Process all podcasts in a directory."""
    summarizer = PodcastSummarizer(asr_model=asr_model)
    results = summarizer.process_podcast_batch(directory, custom_keywords=custom_keywords)

    print("\n" + "=" * 60)
    print(f"BATCH PROCESSING COMPLETE: {len(results)} episodes")
    print("=" * 60)

    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result.podcast_title}")
        print(f"   Transcript: {len(result.transcript_text)} chars")
        print(f"   Summary: {len(result.summary_text)} chars")
        print(f"   Keywords: {result.keywords.num_matches} found")
        print(f"   Time: {result.total_time:.2f}s")

    # Save batch results
    output_dir = Path("outputs/podcasts")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "batch_results.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            [
                {
                    "episode_id": r.episode_id,
                    "title": r.podcast_title,
                    "audio_path": r.audio_path,
                    "transcription_length": len(r.transcript_text),
                    "summary_length": len(r.summary_text),
                    "keyword_count": r.keywords.num_matches if r.keywords else 0,
                    "keywords": r.keyword_list,
                    "total_time": r.total_time,
                }
                for r in results
            ],
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\n💾 Batch results saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Arabic Podcast Summarizer with Keyword Spotting"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--audio", type=str, help="Single audio file path")
    group.add_argument("--url", type=str, help="Podcast URL (YouTube, Anghami, Apple Music, etc.)")
    group.add_argument("--directory", type=str, help="Directory of audio files")

    parser.add_argument("--title", type=str, help="Podcast title (for single file or URL)")
    parser.add_argument("--keywords", type=str, help="Custom keywords (comma-separated)")
    parser.add_argument(
        "--asr-model",
        type=str,
        default=ASRConfig.WHISPER_SMALL_AR,
        help=(
            "ASR model ID (e.g. ayoubkirouane/whisper-small-ar, "
            "openai/whisper-large-v3, omniASR_LLM_Unlimited_1B_v2)"
        ),
    )
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)

    # Parse custom keywords
    custom_keywords = None
    if args.keywords:
        custom_keywords = [k.strip() for k in args.keywords.split(",")]
        logger.info("Custom keywords: %s", custom_keywords)

    # Show default keywords
    default_keywords = get_podcast_keywords()
    logger.info("Default keywords: %s", default_keywords)

    try:
        if args.url:
            process_single(None, args.url, args.title or "", custom_keywords, args.asr_model)
        elif args.audio:
            process_single(args.audio, None, args.title or "", custom_keywords, args.asr_model)
        else:
            process_batch(args.directory, custom_keywords, args.asr_model)
    except Exception as e:
        logger.error("Processing failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
