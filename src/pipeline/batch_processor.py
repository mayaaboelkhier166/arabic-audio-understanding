"""
Batch processor for multiple audio files with progress tracking.
"""

import json
import logging
import time
from pathlib import Path
from typing import List, Optional

from tqdm import tqdm

from config.settings import PipelineConfig, TRANSCRIPTIONS_DIR, SUMMARIES_DIR
from src.pipeline.audio_pipeline import ArabicAudioPipeline, PipelineResult

logger = logging.getLogger(__name__)


class BatchProcessor:
    """
    Process multiple audio files through the pipeline with
    progress tracking and result persistence.

    Parameters
    ----------
    pipeline : ArabicAudioPipeline, optional
    config : PipelineConfig, optional
    """

    def __init__(
        self,
        pipeline: ArabicAudioPipeline | None = None,
        config: PipelineConfig | None = None,
    ):
        self.config = config or PipelineConfig()
        self.pipeline = pipeline or ArabicAudioPipeline(config=self.config)
        self.results: List[PipelineResult] = []

    def process_files(
        self,
        audio_paths: List[str | Path],
        save_results: bool = True,
    ) -> List[PipelineResult]:
        """
        Process a batch of audio files.

        Parameters
        ----------
        audio_paths : list[str | Path]
        save_results : bool
            If True, save transcriptions and summaries to disk.

        Returns
        -------
        list[PipelineResult]
        """
        logger.info("Batch processing %d audio files …", len(audio_paths))
        start = time.time()

        self.results = []
        for path in tqdm(audio_paths, desc="Processing audio"):
            try:
                result = self.pipeline.process_audio(path)
                self.results.append(result)

                if save_results:
                    self._save_result(result)

            except Exception as exc:
                logger.error("Failed to process %s: %s", path, exc)
                self.results.append(
                    PipelineResult(audio_path=str(path), timings={"error": 0})
                )

        elapsed = time.time() - start
        successful = sum(
            1 for r in self.results if r.transcription is not None
        )
        logger.info(
            "Batch complete: %d/%d successful in %.1fs",
            successful,
            len(audio_paths),
            elapsed,
        )
        return self.results

    def process_directory(
        self,
        directory: str | Path,
        extensions: tuple[str, ...] = (".wav", ".mp3", ".flac", ".ogg"),
        save_results: bool = True,
    ) -> List[PipelineResult]:
        """
        Process all audio files in a directory.

        Parameters
        ----------
        directory : str | Path
        extensions : tuple[str]
            Audio file extensions to process.
        save_results : bool

        Returns
        -------
        list[PipelineResult]
        """
        directory = Path(directory)
        audio_files = sorted(
            p for p in directory.rglob("*") if p.suffix.lower() in extensions
        )
        logger.info("Found %d audio files in %s", len(audio_files), directory)
        return self.process_files(audio_files, save_results)

    def _save_result(self, result: PipelineResult) -> None:
        """Save transcription and summary to disk."""
        doc_id = result.doc_id or Path(result.audio_path).stem

        # Save transcription
        if result.transcription:
            trans_dir = Path(TRANSCRIPTIONS_DIR)
            trans_dir.mkdir(parents=True, exist_ok=True)
            trans_path = trans_dir / f"{doc_id}.txt"
            trans_path.write_text(result.transcription_text, encoding="utf-8")

        # Save summary
        if result.summary:
            sum_dir = Path(SUMMARIES_DIR)
            sum_dir.mkdir(parents=True, exist_ok=True)
            sum_path = sum_dir / f"{doc_id}.txt"
            sum_path.write_text(result.summary_text, encoding="utf-8")

    def get_summary_report(self) -> dict:
        """Generate a summary report of the batch processing."""
        if not self.results:
            return {"status": "no results"}

        successful = [r for r in self.results if r.transcription is not None]
        total_audio = sum(
            r.transcription.audio_duration for r in successful if r.transcription
        )
        total_time = sum(r.total_time for r in successful)

        return {
            "total_files": len(self.results),
            "successful": len(successful),
            "failed": len(self.results) - len(successful),
            "total_audio_duration": total_audio,
            "total_processing_time": total_time,
            "avg_rtf": total_time / total_audio if total_audio > 0 else 0,
            "avg_timings": {
                stage: sum(r.timings.get(stage, 0) for r in successful) / len(successful)
                for stage in ["asr", "summarization", "embedding", "indexing"]
            }
            if successful
            else {},
        }
