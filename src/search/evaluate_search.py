"""
Search evaluation on ARCD dataset.

Measures P@K, R@K, Hit@K, nDCG@K, MRR, MAP across K=[1,3,5,10]
for semantic, hybrid, and reranked search engines.
"""

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from config.settings import SearchConfig, EmbeddingConfig, RESULTS_DIR
from src.embeddings.encoder import SemanticEncoder
from src.search.retriever import SemanticRetriever
from src.search.hybrid_search import HybridSearcher
from src.utils.metrics import compute_ranking_metrics_curve

logger = logging.getLogger(__name__)


def run_search_evaluation(
    model_id: str | None = None,
    max_questions: int | None = None,
    top_k: int = 10,
    engine: str = "rerank",
) -> dict:
    """
    Evaluate the search pipeline on ARCD.

    Parameters
    ----------
    engine : str
        ``semantic`` (FAISS only), ``hybrid`` (BM25 + semantic),
        or ``rerank`` (hybrid + cross-encoder reranker).
    """
    search_config = SearchConfig(top_k=top_k)
    embedding_config = EmbeddingConfig()
    model_id = model_id or embedding_config.default_model

    encoder = SemanticEncoder(model_id=model_id)

    # ── Load ARCD ─────────────────────────────────────────────────────────
    logger.info("Loading ARCD dataset …")
    dataset = load_dataset(
        search_config.eval_dataset, split="validation", trust_remote_code=True
    )

    # Deduplicate contexts
    context_map: dict[str, str] = {}
    for i, item in enumerate(dataset):
        ctx = item["context"]
        if ctx not in context_map:
            context_map[ctx] = f"doc_{len(context_map)}"

    contexts = list(context_map.keys())
    doc_ids = [context_map[c] for c in contexts]
    logger.info("Unique contexts: %d", len(contexts))

    # ── Build index ───────────────────────────────────────────────────────
    start = time.time()

    if engine == "semantic":
        retriever = SemanticRetriever(encoder=encoder, config=search_config)
        retriever.index_documents(doc_ids, contexts)
    elif engine in ("hybrid", "rerank"):
        use_reranking = engine == "rerank"
        reranker_model = "BAAI/bge-reranker-v2-m3" if use_reranking else "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
        retriever = HybridSearcher(
            encoder=encoder, alpha=0.7, use_reranking=use_reranking,
            reranker_model=reranker_model,
        )
        retriever.index_documents(contexts)
    else:
        raise ValueError(f"Unknown engine: {engine}. Use semantic, hybrid, or rerank.")

    index_time = time.time() - start
    logger.info("Index built (%s) in %.2fs", engine, index_time)

    # ── Evaluate ──────────────────────────────────────────────────────────
    questions = []
    relevant_doc_ids = []
    for item in dataset:
        questions.append(item["question"])
        relevant_doc_ids.append(context_map[item["context"]])

    if max_questions:
        questions = questions[:max_questions]
        relevant_doc_ids = relevant_doc_ids[:max_questions]

    all_relevants = []
    all_retrieveds = []
    total_search_time = 0.0

    for question, rel_id in tqdm(
        zip(questions, relevant_doc_ids), total=len(questions), desc="Searching"
    ):
        # Both semantic (SemanticRetriever) and hybrid/rerank (HybridSearcher)
        # return a SearchResults dataclass with .results (list[SearchResult])
        # and .search_time.  Treat them uniformly.
        results = retriever.search(question, top_k=top_k)
        retrieved_ids = [r.doc_id for r in results.results]
        total_search_time += getattr(results, "search_time", 0.0)

        all_relevants.append([rel_id])
        all_retrieveds.append(retrieved_ids)

    # Compute full metrics curve
    metrics = compute_ranking_metrics_curve(all_relevants, all_retrieveds)

    result = {
        "model_id": model_id,
        "engine": engine,
        "top_k": top_k,
        **{f"P@{k}": v for k, v in metrics["P@K"].items()},
        **{f"R@{k}": v for k, v in metrics["R@K"].items()},
        **{f"Hit@{k}": v for k, v in metrics["Hit@K"].items()},
        **{f"nDCG@{k}": v for k, v in metrics["nDCG@K"].items()},
        "MRR": metrics["MRR"],
        "MAP": metrics["MAP"],
        "num_questions": len(questions),
        "num_indexed": len(contexts),
        "index_build_time": index_time,
        "avg_search_time": total_search_time / len(questions) if questions else 0,
    }

    logger.info(
        "Search eval (%s) — Hit@1: %.4f  Hit@5: %.4f  MRR: %.4f  nDCG@10: %.4f  MAP: %.4f",
        engine,
        metrics["Hit@K"].get(1, 0),
        metrics["Hit@K"].get(5, 0),
        metrics["MRR"],
        metrics["nDCG@K"].get(10, 0),
        metrics["MAP"],
    )

    # Save
    output_path = Path(RESULTS_DIR) / "search_evaluation.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    logger.info("Results saved to: %s", output_path)

    # Save baseline
    baselines_dir = Path(RESULTS_DIR) / "baselines"
    baselines_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now().strftime("%Y%m%d")
    mid = model_id.replace("/", "__")
    baseline_path = baselines_dir / f"{mid}__arcd__{engine}__{date_str}.json"
    with open(baseline_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate search pipeline on ARCD")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--max-questions", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--engine", type=str, default="rerank",
                        choices=["semantic", "hybrid", "rerank"],
                        help="Search engine. Default 'rerank' = semantic + BM25 + "
                             "bge-reranker-v2-m3, typically +10-20 MRR points over "
                             "semantic-only. Use 'semantic' only for fast smoke tests.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    run_search_evaluation(args.model, args.max_questions, args.top_k, args.engine)


if __name__ == "__main__":
    main()
