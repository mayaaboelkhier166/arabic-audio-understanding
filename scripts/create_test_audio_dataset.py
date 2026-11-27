"""
Create a small test audio dataset for ASR evaluation.

This generates synthetic audio files with Arabic text for testing purposes.
For real evaluation, you should use actual Arabic speech recordings.
"""

import argparse
import csv
import logging
import os
from pathlib import Path

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

# Sample Arabic sentences for testing
ARABIC_TEST_SENTENCES = [
    "بسم الله الرحمن الرحيم",
    "الحمد لله رب العالمين",
    "السلام عليكم ورحمة الله",
    "كيف حالك اليوم",
    "أنا أحب اللغة العربية",
    "مصر أم الدنيا",
    "التعلم مفتاح النجاح",
    "العلم نور والجهل ظلام",
    "الوقت كالسيف إن لم تقطعه قطعك",
    "الصحة تاج على رؤوس الأصحاء",
    "خير الكلام ما قل ودل",
    "من شابه أباه فما ظلم",
    "الجنة تحت أقدام الأمهات",
    "إنما الأعمال بالنيات",
    "لا يؤمن أحدكم حتى يحب لأخيه ما يحب لنفسه",
    "الكتاب خير جليس",
    "اطلب العلم من المهد إلى اللحد",
    "إذا أردت أن تطاع فاطلب المستطاع",
    "من طلب العلا سهر الليالي",
    "Actions speak louder than words",
]


def generate_synthetic_audio(text: str, output_path: str, duration: float = 3.0):
    """
    Generate synthetic audio (white noise) for testing.
    
    NOTE: This is NOT real speech - just for testing the pipeline.
    """
    # Generate white noise at 16kHz
    sample_rate = 16000
    samples = int(duration * sample_rate)
    
    # Add some variation based on text length
    noise = np.random.normal(0, 0.1, samples)
    
    # Add simple amplitude modulation to make it sound slightly different
    t = np.linspace(0, duration, samples)
    modulation = 0.5 + 0.5 * np.sin(2 * np.pi * 2 * t)  # 2 Hz modulation
    audio = noise * modulation
    
    # Save as WAV
    sf.write(output_path, audio, sample_rate)


def create_test_dataset(
    output_dir: str = "data/audio",
    num_samples: int = 20,
):
    """Create a test audio dataset with synthetic audio."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    csv_file = output_path / "asr_test_dataset.csv"
    
    logger.info(f"Creating {num_samples} synthetic audio samples...")
    logger.warning("⚠️  These are synthetic audio files (white noise) for testing only!")
    logger.warning("⚠️  For real ASR evaluation, use actual Arabic speech recordings.")
    
    rows = []
    sentences = ARABIC_TEST_SENTENCES * ((num_samples // len(ARABIC_TEST_SENTENCES)) + 1)
    sentences = sentences[:num_samples]
    
    for i, sentence in enumerate(sentences):
        audio_path = output_path / f"test_sample_{i:04d}.wav"
        
        # Generate synthetic audio
        generate_synthetic_audio(sentence, str(audio_path))
        
        rows.append({
            "audio_path": str(audio_path),
            "text": sentence,
        })
        
        if (i + 1) % 5 == 0:
            logger.info(f"Created {i + 1}/{num_samples} samples...")
    
    # Save CSV
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=["audio_path", "text"])
        writer.writeheader()
        writer.writerows(rows)
    
    logger.info(f"✓ Created {len(rows)} test samples in {output_path}")
    logger.info(f"✓ Dataset CSV: {csv_file}")
    
    return str(csv_file)


def main():
    parser = argparse.ArgumentParser(
        description="Create test audio dataset for ASR evaluation"
    )
    parser.add_argument("--output-dir", default="data/audio",
                        help="Output directory for audio files")
    parser.add_argument("--num-samples", type=int, default=20,
                        help="Number of samples to create")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    
    csv_path = create_test_dataset(
        output_dir=args.output_dir,
        num_samples=args.num_samples,
    )
    
    print(f"\n{'='*60}")
    print("TEST DATASET CREATED")
    print(f"{'='*60}")
    print(f"Dataset: {csv_path}")
    print(f"\nTo run ASR evaluation:")
    print(f"  python -m src.asr.evaluate_asr --local-dataset {csv_path} --max-samples 10")
    print(f"\n⚠️  IMPORTANT:")
    print(f"   These are SYNTHETIC audio files for testing the pipeline.")
    print(f"   Real ASR evaluation requires actual Arabic speech recordings.")
    print(f"   For real data, use Common Voice or MASC datasets.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
