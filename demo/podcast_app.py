"""
Podcast Summarizer Gradio interface.

Features:
- Process podcast from uploaded audio or URL
- Transcription + summary + keyword spotting
- Episode-level semantic search
- Segment-level timestamped search
- Persistent state across app restarts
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

from config.settings import ASRConfig, INDEXES_DIR, RESULTS_DIR, SUMMARIES_DIR, TRANSCRIPTIONS_DIR
from src.podcast.podcast_summarizer import PodcastSummarizer, get_podcast_keywords

logger = logging.getLogger(__name__)

PODCAST_STATE_DIR = Path(INDEXES_DIR) / "podcast_demo_state"
PODCAST_RUNS_DIR = Path(RESULTS_DIR) / "podcast_gradio_runs"

Path(TRANSCRIPTIONS_DIR).mkdir(parents=True, exist_ok=True)
Path(SUMMARIES_DIR).mkdir(parents=True, exist_ok=True)
PODCAST_RUNS_DIR.mkdir(parents=True, exist_ok=True)

_podcast_summarizer = None


def _run_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _list_history_files() -> list[Path]:
    return sorted(
        PODCAST_RUNS_DIR.glob("podcast_*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def _history_choices(max_items: int = 200) -> list[tuple[str, str]]:
    files = _list_history_files()[:max_items]
    choices: list[tuple[str, str]] = []
    for path in files:
        label = path.name
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            run_type = payload.get("type", "unknown")
            details = payload.get("details", {})
            run_id = details.get("run_id", path.stem)
            title = payload.get("podcast_title", "") or details.get("episode_id", "Untitled")
            label = f"{run_id} | {title} | {run_type}"
        except Exception:
            pass
        choices.append((label, path.name))
    return choices


def refresh_history():
    choices = _history_choices()
    if not choices:
        return gr.update(choices=[], value=None), "No saved runs found yet."
    return gr.update(choices=choices, value=choices[0][1]), f"Loaded {len(choices)} saved run(s)."


def load_history_run(selected_file):
    if not selected_file:
        return "Select a saved run first.", "", "", "", {}

    path = PODCAST_RUNS_DIR / str(selected_file)
    if not path.exists():
        return f"Saved run not found: {selected_file}", "", "", "", {}

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        details = payload.get("details", {})
        transcript = payload.get("transcription", "")
        summary = payload.get("summary", "")
        keywords = payload.get("keywords_output", "")

        # Backward-compatibility for older run logs.
        if not keywords:
            num_keywords = details.get("num_keywords")
            if isinstance(num_keywords, int):
                keywords = f"Saved run reports {num_keywords} keyword match(es)."
            else:
                keywords = "No saved keyword output for this run."

        status = f"Loaded {path.name}"
        return status, transcript, summary, keywords, details
    except Exception as exc:
        return f"Failed to read {path.name}: {exc}", "", "", "", {}


def get_podcast_summarizer() -> PodcastSummarizer:
    return get_podcast_summarizer_for_model(None)


def get_podcast_summarizer_for_model(asr_model: str | None) -> PodcastSummarizer:
    global _podcast_summarizer
    effective_model = asr_model or ASRConfig.WHISPER_SMALL_AR
    needs_new_instance = (
        _podcast_summarizer is None
        or getattr(_podcast_summarizer, "_asr_model_id", None) != effective_model
    )
    if needs_new_instance:
        _podcast_summarizer = PodcastSummarizer(asr_model=effective_model)
        try:
            state = _podcast_summarizer.load_runtime_state(PODCAST_STATE_DIR)
            logger.info(
                "Loaded podcast state from disk: episodes=%d, segments=%d",
                state.get("loaded_episodes", 0),
                state.get("loaded_segments", 0),
            )
        except Exception as exc:
            logger.warning("Could not load podcast state: %s", exc)
    return _podcast_summarizer


def process_podcast(audio_path, podcast_url, podcast_title, custom_keywords_text, max_duration_minutes, asr_model):
    """
    Process one podcast episode from file or URL.

    Returns:
        status, transcription, summary, keywords, details
    """
    if audio_path is None and not podcast_url:
        return "Error: Please upload an audio file or provide a URL.", "", "", "", {}

    run_id = _run_id("podcast")
    source_input = str(audio_path) if audio_path else (podcast_url or "")

    try:
        custom_keywords = None
        if custom_keywords_text and custom_keywords_text.strip():
            custom_keywords = [k.strip() for k in custom_keywords_text.split(",")]

        summarizer = get_podcast_summarizer_for_model(asr_model)

        if podcast_url and podcast_url.strip():
            max_duration_seconds = 3600
            if max_duration_minutes and float(max_duration_minutes) > 0:
                max_duration_seconds = int(float(max_duration_minutes) * 60)
            result = summarizer.process_podcast_from_url(
                podcast_url,
                podcast_title=podcast_title or "Untitled Episode",
                custom_keywords=custom_keywords,
                max_duration=max_duration_seconds,
            )
        else:
            result = summarizer.process_podcast(
                audio_path,
                podcast_title=podcast_title or "Untitled Episode",
                custom_keywords=custom_keywords,
            )

        transcript_path = Path(TRANSCRIPTIONS_DIR) / f"{run_id}.txt"
        transcript_path.write_text(result.transcript_text or "", encoding="utf-8")
        summary_path = Path(SUMMARIES_DIR) / f"{run_id}.txt"
        summary_path.write_text(result.summary_text or "", encoding="utf-8")

        state_info = {}
        state_warning = ""
        try:
            state_info = summarizer.save_runtime_state(PODCAST_STATE_DIR)
        except Exception as exc:
            state_warning = str(exc)
            logger.warning("Could not persist podcast state: %s", exc)

        if result.keywords and result.keywords.has_matches:
            keyword_lines = [f"Found {result.keywords.num_matches} keywords:\n"]
            for match in result.keywords.matches:
                keyword_lines.append(
                    f"- {match.keyword} (score={match.score:.2f}, method={match.method})"
                )
            keywords_output = "\n".join(keyword_lines)
        else:
            keywords_output = "No keywords found."

        details = {
            "run_id": run_id,
            "episode_id": result.episode_id,
            "asr_requested_model": asr_model,
            "source_input": source_input,
            "audio_duration_sec": round(result.transcription.audio_duration, 2) if result.transcription else 0,
            "asr_model": result.transcription.model_id if result.transcription else "",
            "summarization_model": result.summary.model_id if result.summary else "",
            "num_keywords": result.keywords.num_matches if result.keywords else 0,
            "indexed_episodes": summarizer.indexed_count,
            "indexed_segments": summarizer.indexed_segment_count,
            "timings": {k: round(v, 2) for k, v in result.timings.items()},
            "total_time_sec": round(result.total_time, 2),
            "saved_transcription": str(transcript_path),
            "saved_summary": str(summary_path),
            "podcast_state_dir": str(PODCAST_STATE_DIR),
            "state_info": state_info,
            "state_warning": state_warning,
        }

        _write_json(
            PODCAST_RUNS_DIR / f"{run_id}.json",
            {
                "type": "podcast_run",
                "source_input": source_input,
                "podcast_url": podcast_url or "",
                "podcast_title": podcast_title or "",
                "custom_keywords": custom_keywords or [],
                "keywords_output": keywords_output,
                "transcription": result.transcript_text,
                "summary": result.summary_text,
                "details": details,
            },
        )

        return "Podcast processed successfully", result.transcript_text, result.summary_text, keywords_output, details

    except Exception as exc:
        error_text = str(exc)
        if asr_model == ASRConfig.OMNIASR_LLM_1B and sys.platform.startswith("win"):
            error_text = (
                "OmniASR is Linux/WSL-only (fairseq2). Run this project inside WSL "
                "or use scripts/setup_omniasr_wsl.ps1 then scripts/run_omniasr_eval_wsl.ps1. "
                f"Original error: {exc}"
            )
        _write_json(
            PODCAST_RUNS_DIR / f"{run_id}.json",
            {
                "type": "podcast_run_error",
                "source_input": source_input,
                "podcast_url": podcast_url or "",
                "podcast_title": podcast_title or "",
                "asr_requested_model": asr_model,
                "error": error_text,
            },
        )
        return f"Error: {error_text}", "", "", "", {}


def search_podcasts(query, top_k):
    """Search across persisted podcast episodes."""
    if not query or not query.strip():
        return "Please enter a search query."

    summarizer = get_podcast_summarizer()
    results = summarizer.search_podcasts(query, top_k=int(top_k))
    if not results:
        return "No indexed podcasts yet. Process at least one podcast first."

    lines = [f"Found {len(results)} result(s) for: {query}", ""]
    for item in results:
        lines.append(f"{item['rank']}. {item['title']} (score={item['score']:.3f})")
        lines.append(f"   Episode ID: {item['episode_id']}")
        lines.append(f"   Snippet: {item['snippet']}")
        lines.append("")
    return "\n".join(lines).strip()


def search_podcast_segments(query, top_k, episode_filter):
    """Search timestamped segments across persisted podcast content."""
    if not query or not query.strip():
        return "Please enter a segment search query."

    summarizer = get_podcast_summarizer()
    episode_filter = (episode_filter or "").strip() or None
    results = summarizer.search_podcast_segments(
        query=query,
        top_k=int(top_k),
        episode_id=episode_filter,
    )
    if not results:
        return "No indexed segments yet. Process podcasts first."

    lines = [f"Found {len(results)} segment result(s) for: {query}", ""]
    for item in results:
        lines.append(
            f"{item['rank']}. {item['title']} [{item['start_time']:.1f}s - {item['end_time']:.1f}s]"
        )
        lines.append(f"   Episode ID: {item['episode_id']} | Speaker: {item['speaker_id']}")
        lines.append(f"   Snippet: {item['snippet']}")
        lines.append("")
    return "\n".join(lines).strip()


def create_app() -> gr.Blocks:
    default_keywords = ", ".join(get_podcast_keywords()[:8])
    asr_model_choices = [
        ASRConfig.WHISPER_SMALL_AR,
        ASRConfig.WHISPER_LARGE_V3,
        ASRConfig.WAV2VEC2_XLSR_AR,
        ASRConfig.OMNIASR_LLM_1B,
    ]
    with gr.Blocks(title="Arabic Podcast Summarizer") as app:
        gr.Markdown(
            """
            # Arabic Podcast Summarizer
            Audio -> Transcript -> Summary -> Keywords -> Search
            """
        )

        with gr.Tab("Process Podcast"):
            gr.Markdown(
                "Upload Arabic podcast audio or provide a URL (YouTube/other supported sources)."
            )
            with gr.Row():
                with gr.Column():
                    podcast_url = gr.Textbox(
                        label="Podcast URL",
                        placeholder="https://www.youtube.com/watch?v=...",
                    )
                    gr.Markdown("OR upload a file:")
                    podcast_audio = gr.Audio(type="filepath", label="Upload Podcast Audio")
                    podcast_title = gr.Textbox(label="Podcast Title")
                    custom_keywords = gr.Textbox(
                        label="Custom Keywords (comma-separated)",
                        placeholder="e.g., تكنولوجيا, اقتصاد, صحة",
                    )
                    asr_model = gr.Dropdown(
                        choices=asr_model_choices,
                        value=ASRConfig.WHISPER_SMALL_AR,
                        label="ASR Model",
                    )
                    max_duration_minutes = gr.Slider(
                        minimum=5,
                        maximum=300,
                        value=120,
                        step=5,
                        label="Max URL Duration (minutes)",
                    )
                    process_btn = gr.Button("Process Podcast", variant="primary")
                with gr.Column():
                    process_status = gr.Textbox(label="Status", interactive=False)
                    transcript_output = gr.Textbox(label="Transcription", lines=10)
                    summary_output = gr.Textbox(label="Summary", lines=6)
                    keywords_output = gr.Textbox(label="Keywords", lines=6)
                    process_details = gr.JSON(label="Processing Details")

            process_btn.click(
                process_podcast,
                inputs=[podcast_audio, podcast_url, podcast_title, custom_keywords, max_duration_minutes, asr_model],
                outputs=[process_status, transcript_output, summary_output, keywords_output, process_details],
            )

        with gr.Tab("Search Podcasts"):
            gr.Markdown("Search across indexed podcasts (state persists across app restart).")
            with gr.Row():
                search_query = gr.Textbox(label="Search Query", lines=2)
                search_top_k = gr.Slider(1, 20, value=5, step=1, label="Top-K Results")
                search_btn = gr.Button("Search", variant="primary")
            search_output = gr.Textbox(label="Search Results", lines=12)
            search_btn.click(
                search_podcasts,
                inputs=[search_query, search_top_k],
                outputs=[search_output],
            )

        with gr.Tab("Search Segments"):
            gr.Markdown("Search by timestamped segments (start/end time).")
            with gr.Row():
                segment_query = gr.Textbox(label="Segment Query", lines=2)
                segment_top_k = gr.Slider(1, 20, value=5, step=1, label="Top-K Segments")
                episode_filter = gr.Textbox(
                    label="Episode ID Filter (optional)",
                    placeholder="episode_0001",
                )
                segment_search_btn = gr.Button("Search Segments", variant="primary")
            segment_output = gr.Textbox(label="Segment Results", lines=12)
            segment_search_btn.click(
                search_podcast_segments,
                inputs=[segment_query, segment_top_k, episode_filter],
                outputs=[segment_output],
            )

        with gr.Tab("History"):
            gr.Markdown("Browse and reopen saved podcast runs from disk.")
            with gr.Row():
                history_select = gr.Dropdown(
                    label="Saved Runs",
                    choices=[],
                    value=None,
                )
                history_refresh_btn = gr.Button("Refresh")
                history_load_btn = gr.Button("Load Selected", variant="primary")
            history_status = gr.Textbox(label="History Status", interactive=False)
            with gr.Row():
                history_transcript = gr.Textbox(label="Saved Transcription", lines=10)
                history_summary = gr.Textbox(label="Saved Summary", lines=6)
            history_keywords = gr.Textbox(label="Saved Keywords", lines=6)
            history_details = gr.JSON(label="Saved Details")

            history_refresh_btn.click(
                refresh_history,
                outputs=[history_select, history_status],
            )
            history_load_btn.click(
                load_history_run,
                inputs=[history_select],
                outputs=[
                    history_status,
                    history_transcript,
                    history_summary,
                    history_keywords,
                    history_details,
                ],
            )
            app.load(
                refresh_history,
                outputs=[history_select, history_status],
            )

        with gr.Tab("Info"):
            gr.Markdown(
                f"""
                ## Defaults
                - ASR: `ayoubkirouane/whisper-small-ar`
                - Summarization: `malmarjeh/t5-arabic-text-summarization`
                - Embeddings: `sentence-transformers/LaBSE`

                ## Persistence
                - Transcriptions: `{TRANSCRIPTIONS_DIR}`
                - Summaries: `{SUMMARIES_DIR}`
                - Run logs: `{PODCAST_RUNS_DIR}`
                - Episode/segment indexes + metadata: `{PODCAST_STATE_DIR}`

                ## Sample Keywords
                `{default_keywords}`
                """
            )

        gr.Markdown("---\nBuilt with Transformers, Sentence-Transformers, and Gradio.")

    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7861,
        share=False,
        theme=gr.themes.Soft(),
    )
