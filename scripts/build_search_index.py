"""
Build a FAISS search index from ARCD passages or custom documents.

Usage:
    python scripts/build_search_index.py --source arcd
    python scripts/build_search_index.py --source directory --path data/transcriptions/
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.logging_config import setup_logging
from config.settings import SearchConfig


def build_from_arcd(max_contexts: int | None = None):
    """Build index from ARCD dataset contexts."""
    from datasets import load_dataset
    from src.search.retriever import SemanticRetriever

    config = SearchConfig()
    retriever = SemanticRetriever(config=config)

    dataset = load_dataset(config.eval_dataset, split="validation", trust_remote_code=True)

    # Deduplicate contexts
    seen = set()
    doc_ids = []
    texts = []
    for item in dataset:
        ctx = item["context"]
        if ctx not in seen:
            seen.add(ctx)
            doc_ids.append(f"arcd_{len(doc_ids)}")
            texts.append(ctx)

    if max_contexts:
        doc_ids = doc_ids[:max_contexts]
        texts = texts[:max_contexts]

    retriever.index_documents(doc_ids, texts)
    save_path = retriever.save_index("arcd_index")
    print(f"✅ Index saved: {save_path} ({len(texts)} documents)")


def build_from_directory(directory: str, extensions: tuple = (".txt",)):
    """Build index from text files in a directory."""
    from src.search.retriever import SemanticRetriever

    retriever = SemanticRetriever()
    dir_path = Path(directory)
    files = sorted(p for p in dir_path.rglob("*") if p.suffix in extensions)

    doc_ids = []
    texts = []
    for f in files:
        doc_ids.append(f.stem)
        texts.append(f.read_text(encoding="utf-8").strip())

    if not texts:
        print(f"⚠ No text files found in {directory}")
        return

    retriever.index_documents(doc_ids, texts)
    save_path = retriever.save_index("custom_index")
    print(f"✅ Index saved: {save_path} ({len(texts)} documents)")


def main():
    parser = argparse.ArgumentParser(description="Build FAISS search index")
    parser.add_argument("--source", choices=["arcd", "directory"], default="arcd")
    parser.add_argument("--path", type=str, default=None,
                        help="Directory path (for --source directory)")
    parser.add_argument("--max-contexts", type=int, default=None)
    args = parser.parse_args()

    setup_logging()

    if args.source == "arcd":
        build_from_arcd(args.max_contexts)
    elif args.source == "directory":
        if not args.path:
            parser.error("--path is required when --source is directory")
        build_from_directory(args.path)


if __name__ == "__main__":
    main()
