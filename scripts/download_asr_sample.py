"""
Download a small sample of Common Voice Arabic data for ASR evaluation.

This script downloads ~50 audio samples with transcriptions.
Requires: huggingface-cli login (for gated dataset access)
"""

import argparse
import csv
import logging
import os
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

logger = logging.getLogger(__name__)


def download_common_voice_sample(
    output_dir: str = "data/audio",
    max_samples: int = 50,
    split: str = "test",
) -> str:
    """
    Download a sample of Common Voice Arabic audio data.
    
    Returns path to the created CSV file.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    csv_file = output_path / "asr_dataset.csv"
    
    logger.info(f"Loading Common Voice Arabic {split} split (this may take a while)...")
    
    try:
        # Try multiple dataset name formats
        dataset_names = [
            "mozilla-foundation/common_voice_14_0",
            "mozilla-foundation/common_voice",
        ]
        
        dataset = None
        for name in dataset_names:
            try:
                dataset = load_dataset(
                    name,
                    "ar",
                    split=split,
                    trust_remote_code=True,
                    streaming=True,  # Use streaming to avoid full download
                )
                logger.info(f"Successfully loaded dataset: {name}")
                break
            except Exception as e:
                logger.warning(f"Failed to load {name}: {e}")
                continue
        
        if dataset is None:
            raise RuntimeError("Could not load Common Voice dataset. Please login with: huggingface-cli login")
        
        # Download samples
        logger.info(f"Downloading {max_samples} audio samples...")
        
        rows = []
        for i, sample in enumerate(tqdm(dataset, total=max_samples, desc="Downloading")):
            if i >= max_samples:
                break
            
            # Get audio path and transcription
            audio_path = sample.get("path", sample.get("audio", {}).get("path", f"sample_{i}.mp3"))
            sentence = sample.get("sentence", sample.get("text", ""))
            
            if not sentence:
                continue
            
            # Save audio file
            audio_data = sample.get("audio", {}).get("array")
            if audio_data is not None:
                import soundfile as sf
                local_audio_path = output_path / f"sample_{i:04d}.wav"
                sf.write(local_audio_path, audio_data, 16000)
                
                rows.append({
                    "audio_path": str(local_audio_path),
                    "text": sentence,
                })
        
        # Save CSV
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=["audio_path", "text"])
            writer.writeheader()
            writer.writerows(rows)
        
        logger.info(f"✓ Downloaded {len(rows)} samples to {output_path}")
        logger.info(f"✓ Dataset CSV: {csv_file}")
        
        return str(csv_file)
        
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")
        logger.error("\nTo access Common Voice:")
        logger.error("1. Create a Hugging Face account: https://huggingface.co/join")
        logger.error("2. Login: huggingface-cli login")
        logger.error("3. Accept the dataset terms: https://huggingface.co/datasets/mozilla-foundation/common_voice_14_0")
        raise


def main():
    parser = argparse.ArgumentParser(description="Download ASR evaluation sample data")
    parser.add_argument("--output-dir", default="data/audio",
                        help="Output directory for audio files")
    parser.add_argument("--max-samples", type=int, default=50,
                        help="Number of samples to download")
    parser.add_argument("--split", default="test",
                        help="Dataset split to use (test/validation/train)")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    
    try:
        csv_path = download_common_voice_sample(
            output_dir=args.output_dir,
            max_samples=args.max_samples,
            split=args.split,
        )
        print(f"\nDataset ready: {csv_path}")
        print(f"\nTo evaluate ASR models, run:")
        print(f"  python -m src.asr.evaluate_asr --local-dataset {csv_path}")
    except Exception as e:
        logger.error(f"Download failed: {e}")
        exit(1)


if __name__ == "__main__":
    main()
