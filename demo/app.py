"""
Gradio demo application for the Arabic Audio Understanding system.

Tabs
----
1. Speech-to-Text
2. Summarization
3. Search
4. Full Pipeline
5. Advanced
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import gradio as gr

# Ensure project root is on sys.path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from config.settings import (
    ASRConfig,
    SummarizationConfig,
    RESULTS_DIR,
    TRANSCRIPTIONS_DIR,
    SUMMARIES_DIR,
    INDEXES_DIR,
)

logger = logging.getLogger(__name__)


# Lazy-loaded singletons
_transcriber = None
_summarizer = None
_pipeline = None
_emotion_detector = None
_keyword_spotter = None


PERSISTED_INDEX_NAME = "gradio_demo_index"
PERSISTED_INDEX_DIR = Path(INDEXES_DIR) / PERSISTED_INDEX_NAME
GRADIO_RUNS_DIR = Path(RESULTS_DIR) / "gradio_runs"

Path(TRANSCRIPTIONS_DIR).mkdir(parents=True, exist_ok=True)
Path(SUMMARIES_DIR).mkdir(parents=True, exist_ok=True)
GRADIO_RUNS_DIR.mkdir(parents=True, exist_ok=True)


def _run_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _persist_index(pipeline) -> str | None:
    try:
        path = pipeline.save_index(name=PERSISTED_INDEX_NAME)
        return str(path)
    except Exception as exc:
        logger.warning("Could not persist index: %s", exc)
        return None


def _try_index_text(doc_id: str, text: str, source: str) -> dict:
    """
    Best-effort indexing for Gradio handlers.

    The UI should still return transcription/summary even if indexing fails
    due to model download/memory/runtime issues.
    """
    index_info = {
        "indexed_doc_id": "",
        "saved_index_dir": "",
        "index_warning": "",
    }
    try:
        pipeline = get_pipeline()
        pipeline.retriever.index_single(
            doc_id=doc_id,
            text=text,
            source=source,
        )
        index_info["indexed_doc_id"] = doc_id
        index_info["saved_index_dir"] = _persist_index(pipeline) or ""
    except Exception as exc:
        logger.warning("Indexing skipped for %s: %s", doc_id, exc)
        index_info["index_warning"] = str(exc)

    return index_info


def get_transcriber(model_id: str | None = None):
    global _transcriber
    from src.asr.transcriber import Transcriber

    if _transcriber is None or (model_id and model_id != _transcriber._model_id):
        _transcriber = Transcriber(model_id=model_id)
    return _transcriber


def get_summarizer(model_id: str | None = None):
    global _summarizer
    from src.summarization.summarizer import Summarizer

    if _summarizer is None or (model_id and model_id != _summarizer._model_id):
        _summarizer = Summarizer(model_id=model_id)
    return _summarizer


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        from src.pipeline.audio_pipeline import ArabicAudioPipeline

        _pipeline = ArabicAudioPipeline()
        # Load persisted index so search survives app restarts.
        try:
            if (PERSISTED_INDEX_DIR / "index.faiss").exists():
                _pipeline.load_index(PERSISTED_INDEX_DIR)
                logger.info("Loaded persisted index: %s", PERSISTED_INDEX_DIR)
        except Exception as exc:
            logger.warning("Failed to load persisted index: %s", exc)
    return _pipeline


def get_emotion_detector():
    global _emotion_detector
    if _emotion_detector is None:
        from src.advanced.emotion_detection import EmotionDetector

        _emotion_detector = EmotionDetector()
    return _emotion_detector


def get_keyword_spotter():
    global _keyword_spotter
    if _keyword_spotter is None:
        from src.advanced.keyword_spotting import KeywordSpotter

        _keyword_spotter = KeywordSpotter()
    return _keyword_spotter


ASR_MODELS = [
    ASRConfig.WHISPER_SMALL_AR,
    ASRConfig.WHISPER_LARGE_V3,
    ASRConfig.WAV2VEC2_XLSR_AR,
    ASRConfig.OMNIASR_LLM_1B,
]

SUMMARIZATION_MODELS = [
    SummarizationConfig.FAST_EXTRACTIVE,
    SummarizationConfig.ARAT5,
    SummarizationConfig.MT5,
    SummarizationConfig.ARABART,
]


def transcribe_audio(audio_path, model_id):
    if audio_path is None:
        return "Please upload an audio file.", {}
    try:
        transcriber = get_transcriber(model_id)
        result = transcriber.transcribe_file(audio_path)

        run_id = _run_id("asr")
        transcript_path = Path(TRANSCRIPTIONS_DIR) / f"{run_id}.txt"
        transcript_path.write_text(result.text, encoding="utf-8")

        indexed_doc_id = f"doc_{run_id}"
        index_info = _try_index_text(
            doc_id=indexed_doc_id,
            text=result.text,
            source=str(audio_path),
        )

        details = {
            "model": result.model_id,
            "duration_sec": round(result.audio_duration, 2),
            "processing_sec": round(result.processing_time, 2),
            "rtf": round(result.real_time_factor, 3),
            "chunks": result.num_chunks,
            "saved_transcription": str(transcript_path),
            "indexed_doc_id": index_info["indexed_doc_id"],
            "saved_index_dir": index_info["saved_index_dir"],
            "index_warning": index_info["index_warning"],
        }
        _write_json(
            GRADIO_RUNS_DIR / f"{run_id}.json",
            {
                "type": "asr",
                "audio_path": str(audio_path),
                "text": result.text,
                "details": details,
            },
        )
        return result.text, details
    except Exception as e:
        return f"Error: {e}", {}


def summarize_text(text, model_id):
    if not text or not text.strip():
        return "Please enter Arabic text.", {}
    try:
        summarizer = get_summarizer(model_id)
        result = summarizer.summarize(text)

        run_id = _run_id("sum")
        summary_path = Path(SUMMARIES_DIR) / f"{run_id}.txt"
        summary_path.write_text(result.summary, encoding="utf-8")

        indexed_doc_id = f"doc_{run_id}"
        index_info = _try_index_text(
            doc_id=indexed_doc_id,
            text=f"INPUT:\n{text}\n\nSUMMARY:\n{result.summary}",
            source="gradio_summarization_tab",
        )

        details = {
            "model": result.model_id,
            "original_chars": result.original_length,
            "summary_chars": result.summary_length,
            "compression": f"{result.compression_ratio:.1%}",
            "hierarchical": result.is_hierarchical,
            "chunks": result.num_chunks,
            "time_sec": round(result.processing_time, 2),
            "saved_summary": str(summary_path),
            "indexed_doc_id": index_info["indexed_doc_id"],
            "saved_index_dir": index_info["saved_index_dir"],
            "index_warning": index_info["index_warning"],
        }
        _write_json(
            GRADIO_RUNS_DIR / f"{run_id}.json",
            {
                "type": "summarization",
                "input_text": text,
                "summary": result.summary,
                "details": details,
            },
        )
        return result.summary, details
    except Exception as e:
        return f"Error: {e}", {}


def search_text(query, top_k):
    if not query or not query.strip():
        return "Please enter a search query.", None
    try:
        pipeline = get_pipeline()
        results = pipeline.search(query, top_k=int(top_k))
        if results.num_results == 0:
            return "No results found. Index some content first in ASR/Summarization/Full Pipeline tabs.", None

        output_lines = [
            f"Found {results.num_results} results in {results.search_time:.3f}s\n"
        ]
        # Find the audio path for the top result (for playback)
        audio_path = None
        for r in results.results:
            ts_info = ""
            if hasattr(r, "start_time") and r.start_time is not None:
                ts_info = f" [{r.start_time:.1f}s - {getattr(r, 'end_time', 0):.1f}s]"
            output_lines.append(f"#{r.rank} [Score: {r.score:.4f}] ID: {r.doc_id}{ts_info}")
            output_lines.append(f"  {r.text[:200]}...")
            # Try to get audio path from the first result
            if audio_path is None and hasattr(r, "audio_path"):
                audio_path = r.audio_path
        return "\n".join(output_lines), audio_path
    except Exception as e:
        return f"Error: {e}", None


def search_audio(audio_path, top_k):
    if audio_path is None:
        return "Please upload an audio file."
    try:
        pipeline = get_pipeline()
        results = pipeline.search_by_audio(audio_path, top_k=int(top_k))
        if results.num_results == 0:
            return "No results found."

        output_lines = [
            f"Query transcription: {results.query[:100]}...\n",
            f"Found {results.num_results} results\n",
        ]
        for r in results.results:
            output_lines.append(f"#{r.rank} [Score: {r.score:.4f}] ID: {r.doc_id}")
            output_lines.append(f"  {r.text[:200]}...")
        return "\n".join(output_lines)
    except Exception as e:
        return f"Error: {e}"


def run_full_pipeline(audio_path):
    if audio_path is None:
        return "Upload audio", "", "", {}
    try:
        pipeline = get_pipeline()
        result = pipeline.process_audio(audio_path)

        run_id = _run_id("pipeline")
        transcription = result.transcription_text or ""
        summary = result.summary_text or ""

        transcript_path = Path(TRANSCRIPTIONS_DIR) / f"{run_id}.txt"
        transcript_path.write_text(transcription, encoding="utf-8")
        summary_path = Path(SUMMARIES_DIR) / f"{run_id}.txt"
        summary_path.write_text(summary, encoding="utf-8")

        saved_index_dir = None
        if result.indexed:
            saved_index_dir = _persist_index(pipeline)

        details = {
            "doc_id": result.doc_id,
            "indexed": result.indexed,
            "total_time_sec": round(result.total_time, 2),
            "timings": {k: round(v, 2) for k, v in result.timings.items()},
            "saved_transcription": str(transcript_path),
            "saved_summary": str(summary_path),
            "saved_index_dir": saved_index_dir,
        }
        _write_json(
            GRADIO_RUNS_DIR / f"{run_id}.json",
            {
                "type": "full_pipeline",
                "audio_path": str(audio_path),
                "transcription": transcription,
                "summary": summary,
                "details": details,
            },
        )

        return "Pipeline complete", transcription or "-", summary or "-", details
    except Exception as e:
        run_id = _run_id("pipeline_error")
        _write_json(
            GRADIO_RUNS_DIR / f"{run_id}.json",
            {
                "type": "full_pipeline_error",
                "audio_path": str(audio_path) if audio_path else "",
                "error": str(e),
            },
        )
        return f"Error: {e}", "", "", {}


def detect_emotion(text):
    if not text or not text.strip():
        return "Please enter Arabic text.", {}
    try:
        detector = get_emotion_detector()
        result = detector.detect(text)
        return f"{result.label} ({result.score:.3f})", result.all_scores
    except Exception as e:
        return f"Error: {e}", {}


def spot_keywords(text):
    if not text or not text.strip():
        return "Please enter Arabic text."
    try:
        spotter = get_keyword_spotter()
        result = spotter.spot(text)
        if not result.has_matches:
            return "No keywords found."
        lines = [f"Found {result.num_matches} keyword matches:\n"]
        for m in result.matches:
            lines.append(f"- {m.keyword} ({m.method}, score={m.score:.2f})")
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"


def create_app() -> gr.Blocks:
    with gr.Blocks(title="Arabic Audio Understanding System") as app:
        gr.Markdown(
            """
            # Arabic Audio Understanding and Retrieval System
            Speech -> Text -> Summary -> Embeddings -> Search
            """
        )

        with gr.Tab("Speech-to-Text"):
            with gr.Row():
                with gr.Column():
                    asr_audio = gr.Audio(type="filepath", label="Upload Audio")
                    asr_model = gr.Dropdown(
                        choices=ASR_MODELS,
                        value=ASR_MODELS[0],
                        label="ASR Model",
                    )
                    asr_btn = gr.Button("Transcribe", variant="primary")
                with gr.Column():
                    asr_output = gr.Textbox(label="Transcription", rtl=True, lines=8)
                    asr_details = gr.JSON(label="Details")
            asr_btn.click(
                transcribe_audio,
                inputs=[asr_audio, asr_model],
                outputs=[asr_output, asr_details],
            )

        with gr.Tab("Summarization"):
            with gr.Row():
                with gr.Column():
                    sum_input = gr.Textbox(
                        label="Arabic Text",
                        rtl=True,
                        lines=10,
                        placeholder="Enter Arabic text here...",
                    )
                    sum_model = gr.Dropdown(
                        choices=SUMMARIZATION_MODELS,
                        value=SUMMARIZATION_MODELS[0],
                        label="Summarization Model",
                    )
                    sum_btn = gr.Button("Summarize", variant="primary")
                with gr.Column():
                    sum_output = gr.Textbox(label="Summary", rtl=True, lines=6)
                    sum_details = gr.JSON(label="Details")
            sum_btn.click(
                summarize_text,
                inputs=[sum_input, sum_model],
                outputs=[sum_output, sum_details],
            )

        with gr.Tab("Search"):
            search_top_k = gr.Slider(1, 20, value=5, step=1, label="Top-K Results")
            with gr.Tabs():
                with gr.Tab("Text Query"):
                    search_query = gr.Textbox(label="Search Query", rtl=True)
                    search_text_btn = gr.Button("Search", variant="primary")
                    search_text_output = gr.Textbox(label="Results", rtl=True, lines=12)
                    search_audio_player = gr.Audio(label="Play Result Segment", visible=True)
                    search_text_btn.click(
                        search_text,
                        inputs=[search_query, search_top_k],
                        outputs=[search_text_output, search_audio_player],
                    )
                with gr.Tab("Audio Query"):
                    search_audio_input = gr.Audio(type="filepath", label="Upload Audio Query")
                    search_audio_btn = gr.Button("Search by Audio", variant="primary")
                    search_audio_output = gr.Textbox(label="Results", rtl=True, lines=12)
                    search_audio_btn.click(
                        search_audio,
                        inputs=[search_audio_input, search_top_k],
                        outputs=[search_audio_output],
                    )

        with gr.Tab("Full Pipeline"):
            with gr.Row():
                with gr.Column():
                    pipe_audio = gr.Audio(type="filepath", label="Upload Audio")
                    pipe_btn = gr.Button("Run Pipeline", variant="primary")
                with gr.Column():
                    pipe_status = gr.Textbox(label="Status", interactive=False)
                    pipe_transcript = gr.Textbox(label="Transcription", rtl=True, lines=6)
                    pipe_summary = gr.Textbox(label="Summary", rtl=True, lines=4)
                    pipe_details = gr.JSON(label="Pipeline Details")
            pipe_btn.click(
                run_full_pipeline,
                inputs=[pipe_audio],
                outputs=[pipe_status, pipe_transcript, pipe_summary, pipe_details],
            )

        with gr.Tab("Advanced"):
            with gr.Tabs():
                with gr.Tab("Emotion"):
                    emo_input = gr.Textbox(label="Arabic Text", rtl=True, lines=4)
                    emo_btn = gr.Button("Detect Emotion", variant="primary")
                    emo_output = gr.Textbox(label="Result", interactive=False)
                    emo_scores = gr.JSON(label="All Scores")
                    emo_btn.click(
                        detect_emotion,
                        inputs=[emo_input],
                        outputs=[emo_output, emo_scores],
                    )
                with gr.Tab("Keyword Spotting"):
                    kw_input = gr.Textbox(label="Arabic Text", rtl=True, lines=4)
                    kw_btn = gr.Button("Spot Keywords", variant="primary")
                    kw_output = gr.Textbox(label="Results", lines=8)
                    kw_btn.click(
                        spot_keywords,
                        inputs=[kw_input],
                        outputs=[kw_output],
                    )

    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft(),
    )
