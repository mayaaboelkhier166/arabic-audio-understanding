"""
LLM-based Arabic summarization adapter.

Provides instruction-style summarization using Arabic LLMs
(Jais, AceGPT, or API-based models like Cohere Command-R+).
Gated behind SUMMARIZER_BACKEND=llm env var.
"""

import logging
import os
from typing import Optional

from config.settings import SummarizationConfig

logger = logging.getLogger(__name__)

# Module-level flag so the missing-key warning is logged once per process,
# not on every call from the podcast pipeline.
_warned_no_api_key = False


class LLMSummarizer:
    """
    LLM-based summarizer for Arabic text.

    Supports:
    - HuggingFace local models (Jais-13B-chat, AceGPT)
    - API-based models (Cohere Command-R+, OpenAI)

    Parameters
    ----------
    model_id : str
        HuggingFace model ID or API endpoint identifier.
    config : SummarizationConfig, optional
        Summarization configuration.
    """

    def __init__(
        self,
        model_id: str = "inception-mbzuai/jais-13b-chat",
        config: Optional[SummarizationConfig] = None,
    ):
        self.model_id = model_id
        self.config = config or SummarizationConfig()
        self._model = None
        self._tokenizer = None

    def load(self) -> "LLMSummarizer":
        """Load the LLM model and tokenizer."""
        api_key = os.getenv("LLM_API_KEY", "")
        api_base = os.getenv("LLM_API_BASE", "")

        # If API key is set, use API-based inference
        if api_key:
            logger.info("Using API-based LLM summarizer: %s", self.model_id)
            self._model = "api"
            self._tokenizer = "api"
            return self

        # Otherwise load local model
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            logger.info("Loading LLM summarizer: %s", self.model_id)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                trust_remote_code=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            if not torch.cuda.is_available():
                from src.utils.device import get_device
                self._model.to(get_device())
            self._model.eval()
            logger.info("LLM summarizer loaded")
        except Exception as exc:
            logger.error("Failed to load LLM summarizer: %s", exc)
            raise

        return self

    def summarize(self, text: str) -> str:
        """
        Generate a summary using instruction-style prompting.

        Parameters
        ----------
        text : str
            Arabic text to summarize.

        Returns
        -------
        str
            Generated Arabic summary.
        """
        if self._model is None:
            self.load()

        prompt = (
            "قم بتلخيص النص التالي بشكل مختصر وشامل باللغة العربية:\n\n"
            f"{text}\n\n"
            "الملخص:"
        )

        # API-based inference
        if self._model == "api":
            return self._summarize_via_api(prompt)

        # Local inference
        try:
            import torch

            inputs = self._tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self.config.max_input_length,
            ).to(self._model.device)

            with torch.no_grad():
                outputs = self._model.generate(
                    inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=self.config.max_output_length,
                    min_new_tokens=self.config.min_output_length,
                    num_beams=self.config.num_beams,
                    no_repeat_ngram_size=self.config.no_repeat_ngram_size,
                    temperature=0.3,
                    do_sample=False,
                )

            # Decode only the generated tokens (skip the prompt)
            generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
            summary = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
            return summary.strip()
        except Exception as exc:
            logger.error("LLM summarization failed: %s", exc)
            return ""

    def _summarize_via_api(self, prompt: str) -> str:
        """Call an external API for summarization."""
        import json
        import urllib.request

        api_key = os.getenv("LLM_API_KEY", "")
        api_base = os.getenv("LLM_API_BASE", "https://api.cohere.ai/v1")

        if not api_key.strip():
            global _warned_no_api_key
            if not _warned_no_api_key:
                logger.warning(
                    "LLMSummarizer: LLM_API_KEY is not set — skipping API call. "
                    "Set LLM_API_KEY (and optionally LLM_API_BASE) to enable LLM summarisation, "
                    "or use a different SUMMARIZER_BACKEND."
                )
                _warned_no_api_key = True
            return ""

        try:
            url = f"{api_base}/generate"
            payload = json.dumps({
                "prompt": prompt,
                "max_tokens": self.config.max_output_length,
                "temperature": 0.3,
            }).encode("utf-8")

            req = urllib.request.Request(
                url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("generations", [{}])[0].get("text", "").strip()
        except Exception as exc:
            logger.error("API summarization failed: %s", exc)
            return ""

    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None
