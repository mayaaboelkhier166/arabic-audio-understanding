"""
Demonstrate the full pipeline on sample audio files.

Usage:
    python scripts/run_pipeline_demo.py --audio data/samples/example.wav
    python scripts/run_pipeline_demo.py --directory data/samples/
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.logging_config import setup_logging


def demo_single(audio_path: str):
    """Run the pipeline on a single audio file."""
    from src.pipeline.audio_pipeline import ArabicAudioPipeline

    pipeline = ArabicAudioPipeline()
    result = pipeline.process_audio(audio_path)

    print("\n" + "=" * 60)
    print("PIPELINE DEMO RESULT")
    print("=" * 60)
    print(f"Audio: {result.audio_path}")
    print(f"Doc ID: {result.doc_id}")
    print(f"\n📝 Transcription:\n{result.transcription_text}")
    print(f"\n📋 Summary:\n{result.summary_text}")
    print(f"\n⏱  Timings:")
    for stage, t in result.timings.items():
        print(f"   {stage}: {t:.2f}s")
    print(f"   Total: {result.total_time:.2f}s")

    if result.indexed:
        print(f"\n🔍 Indexed as: {result.doc_id}")
        # Demo search
        search_query = result.transcription_text[:50] if result.transcription_text else ""
        if search_query:
            results = pipeline.search(search_query, top_k=3)
            print(f"\nSearch for: '{search_query}…'")
            for r in results.results:
                print(f"  #{r.rank} [Score: {r.score:.4f}] {r.doc_id}: {r.text[:100]}…")


def demo_batch(directory: str):
    """Run the pipeline on all audio files in a directory."""
    from src.pipeline.batch_processor import BatchProcessor

    processor = BatchProcessor()
    results = processor.process_directory(directory)
    report = processor.get_summary_report()

    print("\n" + "=" * 60)
    print("BATCH PROCESSING REPORT")
    print("=" * 60)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Pipeline demo")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--audio", type=str, help="Single audio file path")
    group.add_argument("--directory", type=str, help="Directory of audio files")
    args = parser.parse_args()

    setup_logging()

    if args.audio:
        demo_single(args.audio)
    else:
        demo_batch(args.directory)


if __name__ == "__main__":
    main()
