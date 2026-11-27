"""
Unit tests for Q&A System module.
"""

import pytest
from src.qa.qa_system import QASystem, QAResult, QAAnswer


def test_qa_system_initialization():
    """Test Q&A system initialization."""
    qa = QASystem()
    assert qa is not None
    assert qa.encoder is not None


def test_index_documents():
    """Test document indexing for Q&A."""
    qa = QASystem()
    documents = [
        "الذكاء الاصطناعي هو مجال مهم",
        "التعلم الآلي جزء من الذكاء الاصطناعي",
    ]

    qa.index_documents(documents)

    assert qa._indexer is not None
    assert len(qa._documents) == len(documents)


def test_answer_question():
    """Test answering a question."""
    qa = QASystem()
    documents = ["الذكاء الاصطناعي هو مجال مهم في التكنولوجيا الحديثة"]

    qa.index_documents(documents)
    result = qa.answer("ما هو الذكاء الاصطناعي؟")

    assert isinstance(result, QAResult)
    assert result.answer is not None
    assert result.query == "ما هو الذكاء الاصطناعي؟"
    assert result.processing_time >= 0


def test_answer_without_documents():
    """Test answering without indexed documents."""
    qa = QASystem()
    result = qa.answer("سؤال تجريبي")

    assert isinstance(result, QAResult)
    assert result.answer is not None


def test_generate_questions():
    """Test question generation from document."""
    qa = QASystem()
    document = "الذكاء الاصطناعي هو مجال مهم في التكنولوجيا الحديثة"

    questions = qa.generate_questions(document, num_questions=3)

    assert isinstance(questions, list)
    assert len(questions) <= 3
    for question in questions:
        assert isinstance(question, str)


def test_conversational_qa():
    """Test conversational Q&A."""
    qa = QASystem()
    documents = ["الذكاء الاصطناعي هو مجال مهم"]

    qa.index_documents(documents)
    conversation = [{"question": "ما هو الذكاء الاصطناعي؟"}]

    result = qa.conversational_qa(conversation)

    assert isinstance(result, QAResult)
    assert result.answer is not None


def test_conversational_qa_empty():
    """Test conversational Q&A with empty conversation."""
    qa = QASystem()
    result = qa.conversational_qa([])

    assert isinstance(result, QAResult)
    assert result.answer is not None
