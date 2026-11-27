"""
Tests for QA RAG engine and hybrid routing.
"""

from unittest.mock import MagicMock, patch

import pytest

from src.qa.qa_system import QASystem, RAGQAEngine, QAAnswer, QAResult


class TestQARouting:
    """Test QA engine routing (extractive / rag / hybrid)."""

    def test_extractive_engine(self):
        """extractive engine should call _answer_extractive."""
        qa = QASystem.__new__(QASystem)
        qa._rag_engine = None
        qa._documents = ["نص تجريبي عن الذكاء الاصطناعي"]
        qa._indexer = None
        qa._retrieval_mode = "keyword"

        with patch.object(qa, '_answer_extractive', return_value=QAResult(
            answer=QAAnswer(answer="test", context="ctx", confidence=0.8,
                            start_pos=0, end_pos=4, engine="extractive"),
            query="ما هو الذكاء الاصطناعي؟",
            processing_time=0.1,
        )) as mock:
            result = qa.answer("ما هو الذكاء الاصطناعي؟", engine="extractive")
            mock.assert_called_once()
            assert result.answer.engine == "extractive"

    def test_rag_engine(self):
        """rag engine should call _answer_rag."""
        qa = QASystem.__new__(QASystem)
        qa._rag_engine = None
        qa._documents = ["نص تجريبي"]
        qa._indexer = None
        qa._retrieval_mode = "keyword"

        with patch.object(qa, '_answer_rag', return_value=QAResult(
            answer=QAAnswer(answer="rag answer", context="ctx", confidence=0.6,
                            start_pos=0, end_pos=10, engine="rag"),
            query="سؤال",
            processing_time=0.2,
        )) as mock:
            result = qa.answer("سؤال", engine="rag")
            mock.assert_called_once()
            assert result.answer.engine == "rag"

    def test_hybrid_falls_back_to_rag(self):
        """hybrid should fall back to RAG when extractive confidence < threshold."""
        qa = QASystem.__new__(QASystem)
        qa._rag_engine = None
        qa._documents = ["نص"]
        qa._indexer = None
        qa._retrieval_mode = "keyword"

        low_conf_result = QAResult(
            answer=QAAnswer(answer="weak", context="ctx", confidence=0.1,
                            start_pos=0, end_pos=4, engine="extractive"),
            query="سؤال",
            processing_time=0.1,
        )
        rag_result = QAResult(
            answer=QAAnswer(answer="rag answer", context="ctx", confidence=0.6,
                            start_pos=0, end_pos=10, engine="rag"),
            query="سؤال",
            processing_time=0.2,
        )

        with patch.object(qa, '_answer_extractive', return_value=low_conf_result):
            with patch.object(qa, '_answer_rag', return_value=rag_result):
                result = qa.answer("سؤال", engine="hybrid")
                assert "rag" in result.answer.engine

    def test_hybrid_uses_extractive_when_confident(self):
        """hybrid should use extractive when confidence >= threshold."""
        qa = QASystem.__new__(QASystem)
        qa._rag_engine = None
        qa._documents = ["نص"]
        qa._indexer = None
        qa._retrieval_mode = "keyword"

        high_conf_result = QAResult(
            answer=QAAnswer(answer="good answer", context="ctx", confidence=0.9,
                            start_pos=0, end_pos=10, engine="extractive"),
            query="سؤال",
            processing_time=0.1,
        )

        with patch.object(qa, '_answer_extractive', return_value=high_conf_result):
            result = qa.answer("سؤال", engine="hybrid")
            assert "extractive" in result.answer.engine


class TestRAGQAEngine:
    """Test RAGQAEngine generation."""

    def test_generate_empty_contexts(self):
        """generate with empty contexts should return empty answer."""
        engine = RAGQAEngine.__new__(RAGQAEngine)
        result = engine.generate("سؤال", [])
        assert result["answer"] == ""
        assert result["confidence"] == 0.0

    def test_generate_with_mock_llm(self):
        """generate should call LLM and return answer."""
        engine = RAGQAEngine.__new__(RAGQAEngine)
        engine.encoder = MagicMock()
        engine.llm_model_id = "test"
        engine._llm = MagicMock()
        engine._llm.summarize.return_value = "الذكاء الاصطناعي هو فرع من علوم الحاسوب"

        result = engine.generate("ما هو الذكاء الاصطناعي؟", ["الذكاء الاصطناعي هو تقنية"])
        assert result["answer"] != ""
        assert result["confidence"] > 0.0


class TestQuestionGenerator:
    """Test ArabicQuestionGenerator."""

    def test_heuristic_fallback(self):
        """Heuristic question generation should produce questions."""
        from src.qa.question_generator import ArabicQuestionGenerator
        gen = ArabicQuestionGenerator.__new__(ArabicQuestionGenerator)
        gen.model_name = "test"
        gen.llm_model_id = "test"
        gen._model = None
        gen._tokenizer = None

        result = gen.generate(
            "الذكاء الاصطناعي هو فرع من علوم الحاسوب يهتم ببناء أنظمة ذكية. "
            "يمكن تطبيقه في مجالات كثيرة مثل الطب والتعليم.",
            num_questions=3,
            prefer_method="heuristic",
        )
        assert len(result.questions) > 0
        assert result.method == "heuristic"
