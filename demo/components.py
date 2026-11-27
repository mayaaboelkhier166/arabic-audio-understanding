"""
Reusable Gradio UI components for RTL Arabic text display.
"""


def arabic_textbox(label: str = "", lines: int = 5, **kwargs):
    """Create a Gradio Textbox configured for Arabic RTL text."""
    import gradio as gr

    return gr.Textbox(
        label=label,
        lines=lines,
        rtl=True,
        **kwargs,
    )


def model_dropdown(choices: list[str], label: str = "Model", value: str | None = None):
    """Create a model selection dropdown."""
    import gradio as gr

    return gr.Dropdown(
        choices=choices,
        value=value or choices[0],
        label=label,
    )


def result_json(label: str = "Details"):
    """Create a JSON display component."""
    import gradio as gr

    return gr.JSON(label=label)


def status_text(label: str = "Status"):
    """Create a status display."""
    import gradio as gr

    return gr.Textbox(label=label, interactive=False, lines=1)
