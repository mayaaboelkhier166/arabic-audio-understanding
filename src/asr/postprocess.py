"""
ASR post-processing utilities.

Punctuation restoration for Arabic ASR output using a small BERT classifier.
Doesn't change WER but improves downstream ROUGE and readability.
"""

import logging
import re

logger = logging.getLogger(__name__)


def restore_punctuation(text: str, model_id: str = "oliverguhr/fullstop-punctuation-prediction-multilingual-large") -> str:
    """
    Restore punctuation in unpunctuated Arabic ASR output.

    Uses a multilingual punctuation prediction model. Falls back to
    heuristic-based restoration if the model is unavailable.

    Parameters
    ----------
    text : str
        Unpunctuated Arabic text from ASR.
    model_id : str
        HuggingFace punctuation model ID.

    Returns
    -------
    str
        Text with restored punctuation.
    """
    if not text or not text.strip():
        return text

    try:
        from deepmultilingualpunctuation import PunctuationModel
        model = PunctuationModel(model_id)
        result = model.restore_punctuation(text)
        return result
    except ImportError:
        logger.debug("deepmultilingualpunctuation not available, using heuristic fallback")
        return _heuristic_punctuation(text)
    except Exception as exc:
        logger.warning("Punctuation model failed (%s), using heuristic fallback", exc)
        return _heuristic_punctuation(text)


def _heuristic_punctuation(text: str) -> str:
    """
    Rule-based punctuation restoration for Arabic.

    Adds period after common sentence-ending patterns and commas
    after conjunctions.  This is a rough heuristic but better than
    nothing when the ML model is unavailable.
    """
    # Add period after question words followed by a pause
    text = re.sub(r'(هل|ما|من|أين|متى|كيف|لماذا|لما)\s+([^،.؟!]+?)\s+(و|ثم|لكن|أما|بينما)', r'\1 \2، \3', text)

    # Add question mark after question words at start of sentence
    text = re.sub(r'(هل|ما|من|أين|متى|كيف|لماذا)\s+([^،.؟!]{5,})$', r'\1 \2؟', text)

    # Add period at end if no terminal punctuation
    text = text.rstrip()
    if text and text[-1] not in '.؟!،':
        text += '.'

    return text
