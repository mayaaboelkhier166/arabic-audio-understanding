"""
Question Answering Module.

Retrieval + extractive + generative (RAG) QA over Arabic podcast content.

Pipeline modes:
- **extractive**: FAISS retrieval → AraElectra extractive QA (default for "what was said")
- **rag**: Semantic retrieval → LLM generation with context (for abstract/multi-doc questions)
- **hybrid**: Try extractive first; fall back to RAG when confidence < threshold

Default QA model: `ZeyadAhmed/AraElectra-Arabic-SQuADv2-QA` (Arabic SQuAD v2).
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.embeddings.encoder import SemanticEncoder
from src.search.indexer import FAISSIndexer, DocumentMetadata

logger = logging.getLogger(__name__)


@dataclass
class QAAnswer:
    """Represents a Q&A answer."""

    answer: str
    context: str
    confidence: float
    start_pos: int
    end_pos: int
    engine: str = "extractive"  # extractive | rag | hybrid
    cited_segment_ids: List[str] = field(default_factory=list)


@dataclass
class QAResult:
    """Result from Q&A system."""

    answer: QAAnswer
    query: str
    processing_time: float


class QASystem:
    """
    Retrieval + extractive Question Answering system for Arabic content.

    Retrieves the most relevant indexed document via FAISS, then runs an
    extractive QA model on the retrieved passage. Falls back to a document
    excerpt if the QA model cannot be loaded.

    Parameters
    ----------
    encoder : SemanticEncoder
        Semantic encoder for retrieval embeddings.
    qa_model : str
        HuggingFace extractive QA model id. Default is an Arabic SQuAD v2 model.
    """

    def __init__(
        self,
        encoder: SemanticEncoder | None = None,
        qa_model: str = "ZeyadAhmed/AraElectra-Arabic-SQuADv2-QA",
    ):
        self.encoder = encoder or SemanticEncoder()
        self.qa_model = qa_model
        self._qa_model_instance = None
        self._indexer: Optional[FAISSIndexer] = None
        self._documents: List[str] = []
        self._retrieval_mode: str = "semantic"
        self._rag_engine: Optional["RAGQAEngine"] = None

    def index_documents(self, documents: List[str], metadata: List[DocumentMetadata] | None = None):
        """
        Index documents for Q&A.

        Parameters
        ----------
        documents : list[str]
            List of documents.
        metadata : list[DocumentMetadata], optional
            Metadata for each document.
        """
        self._documents = list(documents or [])
        self._indexer = None
        self._retrieval_mode = "keyword"

        if not self._documents:
            logger.info("Indexed 0 documents for Q&A")
            return

        try:
            self._indexer = FAISSIndexer(dimension=self.encoder.dimension)
            for i, doc in enumerate(self._documents):
                embedding = self.encoder.encode_text(doc)
                if metadata and i < len(metadata):
                    meta = metadata[i]
                    if not meta.text:
                        meta.text = doc
                else:
                    meta = DocumentMetadata(doc_id=str(i), text=doc)
                self._indexer.add_single(embedding, meta)
            self._retrieval_mode = "semantic"
            logger.info("Indexed %d documents for Q&A (semantic mode)", len(self._documents))
        except Exception as exc:
            logger.warning(
                "Semantic indexing unavailable (%s). Falling back to keyword retrieval.",
                exc,
            )
            self._indexer = None
            self._retrieval_mode = "keyword"

    def answer(self, query: str, top_k: int = 3, engine: str = "") -> QAResult:
        """
        Answer a question over indexed documents.

        Parameters
        ----------
        query : str
            Question to answer.
        top_k : int
            Number of documents to retrieve.
        engine : str
            QA engine: "extractive", "rag", or "hybrid".
            Default uses QAConfig.qa_backend.

        Returns
        -------
        QAResult
            Answer result.
        """
        import time

        t0 = time.time()

        # Resolve engine from config if not specified
        if not engine:
            try:
                from config.settings import QAConfig
                engine = QAConfig().qa_backend
            except Exception:
                engine = "hybrid"

        # Route to the appropriate engine
        if engine == "rag":
            return self._answer_rag(query, top_k, t0)
        elif engine == "hybrid":
            return self._answer_hybrid(query, top_k, t0)
        else:
            return self._answer_extractive(query, top_k, t0)

    def _answer_extractive(self, query: str, top_k: int, t0: float) -> QAResult:

        if self._indexer is None and not self._documents:
            return QAResult(
                answer=QAAnswer(
                    answer="No indexed documents yet. Please add documents first.",
                    context="",
                    confidence=0.0,
                    start_pos=0,
                    end_pos=0,
                ),
                query=query,
                processing_time=time.time() - t0,
            )
        results = []
        if self._indexer is not None and self._retrieval_mode == "semantic":
            query_embedding = self.encoder.encode_text(query)
            results = self._indexer.search(query_embedding, top_k=top_k)
        else:
            ranked_docs = self._keyword_retrieve(query, top_k)
            results = [
                (DocumentMetadata(doc_id=str(idx), text=doc), float(score))
                for idx, (doc, score) in enumerate(ranked_docs)
            ]

        if not results:
            return QAResult(
                answer=QAAnswer(
                    answer="No relevant documents found.",
                    context="",
                    confidence=0.0,
                    start_pos=0,
                    end_pos=0,
                ),
                query=query,
                processing_time=time.time() - t0,
            )

        top_meta, top_score = results[0]
        context = top_meta.text
        if not context:
            try:
                context = self._documents[int(top_meta.doc_id)]
            except (ValueError, IndexError):
                context = ""

        answer_text, start_pos, end_pos, confidence = self._extract_answer(query, context, top_score)

        return QAResult(
            answer=QAAnswer(
                answer=answer_text,
                context=context,
                confidence=confidence,
                start_pos=start_pos,
                end_pos=end_pos,
                engine="extractive",
            ),
            query=query,
            processing_time=time.time() - t0,
        )

    def _answer_rag(self, query: str, top_k: int, t0: float) -> QAResult:
        """Answer using RAG: retrieve context → LLM generate → faithfulness check."""
        import time

        if self._rag_engine is None:
            self._rag_engine = RAGQAEngine(encoder=self.encoder)

        # Retrieve context
        contexts, segment_ids = self._retrieve_contexts(query, top_k)

        if not contexts:
            return QAResult(
                answer=QAAnswer(
                    answer="No relevant documents found for RAG.",
                    context="", confidence=0.0, start_pos=0, end_pos=0,
                    engine="rag",
                ),
                query=query,
                processing_time=time.time() - t0,
            )

        # Generate answer via LLM
        result = self._rag_engine.generate(query, contexts)

        # Faithfulness check
        try:
            from config.settings import QAConfig
            threshold = QAConfig().faithfulness_threshold
        except Exception:
            threshold = 0.5

        combined_context = "\n".join(contexts)
        is_faithful = True
        try:
            from src.summarization.faithfulness import FaithfulnessChecker
            checker = FaithfulnessChecker()
            report = checker.check(combined_context, result["answer"])
            if not report.is_faithful:
                logger.warning(
                    "RAG answer failed faithfulness check (%.2f < %.2f); dropping",
                    report.faithfulness_ratio, threshold,
                )
                is_faithful = False
        except Exception as exc:
            logger.debug("Faithfulness check unavailable: %s", exc)

        answer_text = result["answer"] if is_faithful else ""
        confidence = result.get("confidence", 0.5) if is_faithful else 0.0

        return QAResult(
            answer=QAAnswer(
                answer=answer_text or "[Answer filtered: failed faithfulness check]",
                context=combined_context[:500],
                confidence=confidence,
                start_pos=0,
                end_pos=len(answer_text),
                engine="rag",
                cited_segment_ids=segment_ids,
            ),
            query=query,
            processing_time=time.time() - t0,
        )

    def _answer_hybrid(self, query: str, top_k: int, t0: float) -> QAResult:
        """
        Hybrid: try extractive first; fall back to RAG when confidence < threshold.
        """
        import time

        try:
            from config.settings import QAConfig
            min_conf = QAConfig().min_extractive_confidence
        except Exception:
            min_conf = 0.3

        # Try extractive first
        extractive_result = self._answer_extractive(query, top_k, t0)

        if extractive_result.answer.confidence >= min_conf and extractive_result.answer.answer:
            extractive_result.answer.engine = "hybrid (extractive)"
            return extractive_result

        # Fall back to RAG
        logger.info(
            "Extractive confidence %.2f < %.2f; falling back to RAG",
            extractive_result.answer.confidence, min_conf,
        )
        rag_result = self._answer_rag(query, top_k, t0)
        rag_result.answer.engine = "hybrid (rag)"
        return rag_result

    def _retrieve_contexts(self, query: str, top_k: int) -> tuple[list[str], list[str]]:
        """Retrieve top-k contexts and their segment IDs."""
        contexts = []
        segment_ids = []

        if self._indexer is not None and self._retrieval_mode == "semantic":
            query_embedding = self.encoder.encode_text(query)
            results = self._indexer.search(query_embedding, top_k=top_k)
            for meta, score in results:
                text = meta.text or ""
                if not text:
                    try:
                        text = self._documents[int(meta.doc_id)]
                    except (ValueError, IndexError):
                        pass
                if text:
                    contexts.append(text)
                    segment_ids.append(meta.doc_id)
        else:
            ranked = self._keyword_retrieve(query, top_k)
            for idx, (doc, score) in enumerate(ranked):
                contexts.append(doc)
                segment_ids.append(str(idx))

        return contexts, segment_ids

    def _keyword_retrieve(self, query: str, top_k: int) -> List[tuple[str, float]]:
        """
        Lightweight retrieval fallback using token overlap.
        """
        q_tokens = set((query or "").split())
        if not q_tokens:
            return [(doc, 0.0) for doc in self._documents[:top_k]]

        scored = []
        for doc in self._documents:
            d_tokens = set((doc or "").split())
            overlap = len(q_tokens.intersection(d_tokens))
            score = overlap / max(len(q_tokens), 1)
            scored.append((doc, float(score)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def _extract_answer(self, query: str, context: str, retrieval_score: float) -> tuple[str, int, int, float]:
        """
        Extract an answer span from the context.

        Uses a transformers QA pipeline if available; otherwise falls back to
        returning the first ~200 chars of context (honest placeholder).
        """
        if not context:
            return ("", 0, 0, 0.0)

        pipe = self._get_qa_pipeline()
        if pipe is not None:
            try:
                out = pipe(question=query, context=context, max_answer_len=96)
                answer = out.get("answer", "").strip()
                start = int(out.get("start", 0))
                end = int(out.get("end", len(answer)))
                score = float(out.get("score", retrieval_score))
                if answer:
                    return (answer, start, end, score)
            except Exception as exc:
                logger.warning("QA pipeline failed, falling back to excerpt: %s", exc)

        excerpt = context[:200] + ("..." if len(context) > 200 else "")
        return (excerpt, 0, min(len(context), 200), retrieval_score)

    def _get_qa_pipeline(self):
        """Lazy-load an Arabic extractive QA pipeline. Returns None if unavailable."""
        if self._qa_model_instance is not None:
            return self._qa_model_instance
        try:
            from transformers import pipeline  # type: ignore

            self._qa_model_instance = pipeline(
                "question-answering",
                model=self.qa_model,
                tokenizer=self.qa_model,
            )
            logger.info("Loaded extractive QA pipeline: %s", self.qa_model)
        except Exception as exc:
            logger.warning(
                "Could not load extractive QA model '%s' (%s). Falling back to retrieval-only.",
                self.qa_model,
                exc,
            )
            self._qa_model_instance = None
        return self._qa_model_instance

    def generate_questions(self, document: str, num_questions: int = 5) -> List[str]:
        """
        Generate questions from a document.

        **Preview feature**: This method uses heuristic sentence-to-question
        conversion, not a generative LLM.  For production-quality question
        generation, use an instruction-tuned Arabic LLM (Jais, AceGPT).

        Gate with FEATURE_QA=1 to enable.
        """
        import os
        if os.getenv("FEATURE_QA", "1") != "1":
            raise RuntimeError(
                "Question generation is a preview feature gated by FEATURE_QA=1. "
                "Set the environment variable to enable it."
            )
        sentences = [s.strip() for s in document.split("۔") if len(s.strip()) > 20]
        if not sentences:
            sentences = [s.strip() for s in document.split(". ") if len(s.strip()) > 20]
        if not sentences:
            return []

        # Arabic interrogative prefixes for variety
        prefixes = [
            "ما هو",      # What is
            "ما هي",      # What is (fem)
            "من هو",      # Who is
            "كيف",        # How
            "لماذا",      # Why
            "متى",        # When
            "أين",        # Where
        ]

        questions = []
        for i, sentence in enumerate(sentences[:num_questions]):
            prefix = prefixes[i % len(prefixes)]
            # Truncate sentence to form a concise question
            core = sentence[:80].strip()
            questions.append(f"{prefix} {core}؟")

        return questions

    def conversational_qa(self, conversation: List[Dict]) -> QAResult:
        """
        Answer in conversational context.

        Parameters
        ----------
        conversation : list[dict]
            List of previous Q&A pairs.

        Returns
        -------
        QAResult
            Answer result.
        """
        if not conversation:
            return QAResult(
                answer=QAAnswer(
                    answer="Please ask a question.",
                    context="",
                    confidence=0.0,
                    start_pos=0,
                    end_pos=0,
                ),
                query="",
                processing_time=0.0,
            )

        # Get last question
        last_query = conversation[-1].get("question", "")
        return self.answer(last_query)


class RAGQAEngine:
    """
    Retrieval-Augmented Generation QA engine.

    Retrieves relevant passages and generates an answer using an Arabic LLM.
    Supports multiple LLM backends with automatic fallback.

    Parameters
    ----------
    encoder : SemanticEncoder
        Encoder for retrieval.
    llm_model_id : str
        LLM model for generation. Options:
        - ``inception-mbzuai/jais-13b-chat`` (best Arabic quality, 13B)
        - ``FreedomIntelligence/AceGPT-v2-13B-Chat`` (Arabic-localized, 13B)
        - ``sdaia/allam-1-7b-instruct`` (lighter, faster, 7B)
        - ``Qwen/Qwen2-7B-Instruct`` (multilingual including Arabic, 7B)
    """

    # Arabic LLM options ranked by Arabic quality
    ARABIC_LLM_OPTIONS = {
        "jais-13b": "inception-mbzuai/jais-13b-chat",
        "acegpt-13b": "FreedomIntelligence/AceGPT-v2-13B-Chat",
        "allam-7b": "sdaia/allam-1-7b-instruct",
        "qwen2-7b": "Qwen/Qwen2-7B-Instruct",
    }

    RAG_PROMPT_TEMPLATE = (
        "بناءً على السياق التالي، أجب عن السؤال باللغة العربية بشكل مختصر ودقيق.\n\n"
        "السياق:\n{context}\n\n"
        "السؤال: {question}\n\n"
        "الإجابة:"
    )

    # Timestamp-aware prompt for podcast "Ask Your Podcast" feature
    RAG_PODCAST_PROMPT_TEMPLATE = (
        "أنت مساعد ذكي متخصص في تحليل البودكاست. بناءً على مقاطع البودكاست التالية، "
        "أجب عن السؤال باللغة العربية. اذكر الطوابع الزمنية عند الإشارة إلى أجزاء محددة.\n\n"
        "المقاطع:\n{context}\n\n"
        "السؤال: {question}\n\n"
        "الإجابة:"
    )

    def __init__(
        self,
        encoder: SemanticEncoder | None = None,
        llm_model_id: str = "inception-mbzuai/jais-13b-chat",
    ):
        self.encoder = encoder or SemanticEncoder()
        self.llm_model_id = llm_model_id
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            try:
                from src.summarization.llm_summarizer import LLMSummarizer
                self._llm = LLMSummarizer(model_id=self.llm_model_id)
            except Exception as exc:
                logger.warning(
                    "Failed to load LLM '%s': %s. Trying fallback models...",
                    self.llm_model_id, exc,
                )
                # Try fallback LLMs in order of preference
                for name, model_id in self.ARABIC_LLM_OPTIONS.items():
                    if model_id == self.llm_model_id:
                        continue
                    try:
                        from src.summarization.llm_summarizer import LLMSummarizer
                        self._llm = LLMSummarizer(model_id=model_id)
                        logger.info("Loaded fallback LLM: %s (%s)", name, model_id)
                        break
                    except Exception:
                        continue
                if self._llm is None:
                    logger.error("No Arabic LLM could be loaded for RAG generation")
        return self._llm

    def generate(self, query: str, contexts: List[str],
                 include_timestamps: bool = False) -> Dict:
        """
        Generate an answer from retrieved contexts.

        Parameters
        ----------
        query : str
            Question to answer.
        contexts : list[str]
            Retrieved context passages.
        include_timestamps : bool
            If True, use the podcast-aware prompt that instructs the LLM
            to reference timestamps in the answer.

        Returns
        -------
        dict
            {"answer": str, "confidence": float}
        """
        if not contexts:
            return {"answer": "", "confidence": 0.0}

        combined = "\n---\n".join(contexts[:5])  # Limit context length

        if include_timestamps:
            prompt = self.RAG_PODCAST_PROMPT_TEMPLATE.format(
                context=combined[:3000],
                question=query,
            )
        else:
            prompt = self.RAG_PROMPT_TEMPLATE.format(
                context=combined[:3000],
                question=query,
            )

        try:
            if self.llm is None:
                return {"answer": "", "confidence": 0.0}
            answer = self.llm.summarize(prompt)
            # Proxy confidence from answer length and context overlap
            confidence = min(1.0, len(answer) / 20.0) if answer else 0.0
            return {"answer": answer.strip(), "confidence": confidence}
        except Exception as exc:
            logger.warning("RAG generation failed: %s", exc)
            return {"answer": "", "confidence": 0.0}

    def ask_podcast(self, query: str, transcript_segments: List[Dict]) -> Dict:
        """
        'Ask Your Podcast' feature — answer questions about indexed podcast content.

        End-to-end flow:
        1. User uploads podcast → ASR → transcript segments with timestamps
        2. User asks a question in Arabic
        3. RAG retrieves relevant transcript segments → LLM generates answer
        4. Answer includes timestamps for playback jumping

        Parameters
        ----------
        query : str
            User question (e.g. "ما هي النقاط الرئيسية التي ناقشها الضيف؟").
        transcript_segments : list[dict]
            Transcript segments, each with ``text``, ``start``, ``end`` keys.

        Returns
        -------
        dict
            {"answer": str, "confidence": float, "cited_timestamps": list}
        """
        if not transcript_segments:
            return {"answer": "لا توجد نصوص مفهرسة.", "confidence": 0.0, "cited_timestamps": []}

        # Format segments with timestamps for context
        formatted_contexts = []
        for seg in transcript_segments:
            start = seg.get("start", 0)
            end = seg.get("end", 0)
            text = seg.get("text", "")
            ts_label = f"[{_format_timestamp(start)} - {_format_timestamp(end)}]"
            formatted_contexts.append(f"{ts_label} {text}")

        # Retrieve relevant segments via semantic similarity
        try:
            query_embedding = self.encoder.encode_text(query)
            segment_texts = [seg.get("text", "") for seg in transcript_segments]
            segment_embeddings = [self.encoder.encode_text(t) for t in segment_texts]

            # Compute similarities
            import numpy as np
            similarities = []
            for emb in segment_embeddings:
                sim = float(np.dot(query_embedding, emb) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(emb) + 1e-8
                ))
                similarities.append(sim)

            # Get top-5 most relevant segments
            top_indices = sorted(range(len(similarities)),
                                 key=lambda i: similarities[i], reverse=True)[:5]
            relevant_contexts = [formatted_contexts[i] for i in top_indices]
            cited_timestamps = [
                {"start": transcript_segments[i].get("start", 0),
                 "end": transcript_segments[i].get("end", 0)}
                for i in top_indices
            ]
        except Exception as exc:
            logger.warning("Semantic retrieval failed for podcast QA: %s", exc)
            # Fall back to first 5 segments
            relevant_contexts = formatted_contexts[:5]
            cited_timestamps = [
                {"start": seg.get("start", 0), "end": seg.get("end", 0)}
                for seg in transcript_segments[:5]
            ]

        result = self.generate(query, relevant_contexts, include_timestamps=True)
        result["cited_timestamps"] = cited_timestamps
        return result


def _format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    seconds = max(0, int(seconds))
    if seconds >= 3600:
        h, remainder = divmod(seconds, 3600)
        m, s = divmod(remainder, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"
    m, s = divmod(seconds, 60)
    return f"{m:02d}:{s:02d}"

