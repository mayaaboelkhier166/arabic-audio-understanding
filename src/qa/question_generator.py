"""
Arabic Question Generation Module.

Generates questions from Arabic text using either:
1. A fine-tuned AraT5v2 question-generation model (primary)
2. An LLM prompt-based approach (secondary)
3. Heuristic sentence-to-question conversion (fallback)

Pipeline:
  Source text → Sentence selection → Model/LLM/heuristic → Questions list
"""

import logging
import os
import time
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class QuestionGenerationResult:
    """Result from question generation."""

    questions: List[str]
    method: str  # "model" | "llm" | "heuristic"
    processing_time: float


class ArabicQuestionGenerator:
    """
    Generate questions from Arabic text.

    Tries, in order:
    1. AraT5v2-based question generation model
    2. LLM prompt-based generation (Jais/AceGPT/API)
    3. Heuristic fallback (prepends interrogative prefixes)

    Parameters
    ----------
    model_name : str
        HuggingFace model ID for question generation.
    llm_model_id : str
        Model ID for LLM-based generation fallback.
    """

    def __init__(
        self,
        model_name: str = "UBC-NLP/AraT5v2-msa-base",
        llm_model_id: str = "inception-mbzuai/jais-13b-chat",
    ):
        self.model_name = model_name
        self.llm_model_id = llm_model_id
        self._model = None
        self._tokenizer = None

    def generate(
        self,
        text: str,
        num_questions: int = 5,
        prefer_method: str = "auto",  # "auto" | "model" | "llm" | "heuristic"
    ) -> QuestionGenerationResult:
        """
        Generate questions from Arabic text.

        Parameters
        ----------
        text : str
            Source text to generate questions from.
        num_questions : int
            Number of questions to generate.
        prefer_method : str
            Preferred generation method. "auto" tries model → LLM → heuristic.

        Returns
        -------
        QuestionGenerationResult
        """
        t0 = time.time()

        if not text or len(text.strip()) < 20:
            return QuestionGenerationResult(
                questions=[], method="none", processing_time=time.time() - t0
            )

        if prefer_method == "heuristic":
            questions = self._heuristic_questions(text, num_questions)
            return QuestionGenerationResult(
                questions=questions, method="heuristic",
                processing_time=time.time() - t0,
            )

        if prefer_method in ("auto", "model"):
            questions = self._model_questions(text, num_questions)
            if questions:
                return QuestionGenerationResult(
                    questions=questions, method="model",
                    processing_time=time.time() - t0,
                )

        if prefer_method in ("auto", "llm"):
            questions = self._llm_questions(text, num_questions)
            if questions:
                return QuestionGenerationResult(
                    questions=questions, method="llm",
                    processing_time=time.time() - t0,
                )

        # Fallback
        logger.warning("Model and LLM question generation unavailable; using heuristic fallback")
        questions = self._heuristic_questions(text, num_questions)
        return QuestionGenerationResult(
            questions=questions, method="heuristic",
            processing_time=time.time() - t0,
        )

    def _model_questions(self, text: str, num_questions: int) -> List[str]:
        """Generate questions using AraT5v2 question-generation model."""
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            if self._model is None:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
                logger.info("Loaded QG model: %s", self.model_name)

            sentences = self._split_sentences(text)
            if not sentences:
                return []

            questions = []
            for sent in sentences[:num_questions * 2]:
                if len(questions) >= num_questions:
                    break
                # Format: "generate question: <context>"
                input_text = f"generate question: {sent}"
                inputs = self._tokenizer(
                    input_text, return_tensors="pt",
                    max_length=512, truncation=True,
                )
                outputs = self._model.generate(
                    **inputs,
                    max_length=64,
                    num_beams=4,
                    no_repeat_ngram_size=3,
                )
                q = self._tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
                # Basic validation: must start with an Arabic interrogative or be > 5 chars
                if q and len(q) > 5:
                    questions.append(q)

            return questions[:num_questions]
        except Exception as exc:
            logger.debug("AraT5v2 QG model unavailable: %s", exc)
            return []

    def _llm_questions(self, text: str, num_questions: int) -> List[str]:
        """Generate questions using LLM prompt."""
        try:
            from src.summarization.llm_summarizer import LLMSummarizer
            llm = LLMSummarizer(model_id=self.llm_model_id)

            prompt = (
                f"اقترح {num_questions} أسئلة مهمة يمكن أن يطرحها مستمع عن هذا النص. "
                f"اكتب كل سؤال في سطر منفصل:\n\n{text}\n\nالأسئلة:"
            )

            response = llm.summarize(prompt)
            if not response:
                return []

            # Parse numbered/bulleted questions
            lines = [l.strip() for l in response.split("\n") if l.strip()]
            questions = []
            for line in lines:
                # Remove leading numbers/bullets
                cleaned = line.lstrip("0123456789.-) ")
                if cleaned and len(cleaned) > 5:
                    questions.append(cleaned)
                if len(questions) >= num_questions:
                    break

            return questions
        except Exception as exc:
            logger.debug("LLM question generation unavailable: %s", exc)
            return []

    @staticmethod
    def _heuristic_questions(text: str, num_questions: int) -> List[str]:
        """
        Heuristic question generation: prepend Arabic interrogatives to key sentences.
        """
        sentences = [s.strip() for s in text.replace("۔", ".").split(".") if len(s.strip()) > 20]
        if not sentences:
            return []

        prefixes = ["ما هو", "ما هي", "من هو", "كيف", "لماذا", "متى", "أين", "هل"]

        questions = []
        for i, sentence in enumerate(sentences[:num_questions]):
            prefix = prefixes[i % len(prefixes)]
            core = sentence[:80].strip()
            questions.append(f"{prefix} {core}؟")

        return questions

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """Split Arabic text into sentences."""
        for punct in ["۔", "؟", "!"]:
            text = text.replace(punct, ".")
        raw = [s.strip() for s in text.split(".") if s.strip()]
        merged: List[str] = []
        for s in raw:
            if merged and len(s) < 15:
                merged[-1] += " " + s
            else:
                merged.append(s)
        return merged
