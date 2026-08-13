"""
Session 1: Ingest & Chunk

Reads raw documents from data/raw_corpus.jsonl and splits each one into
overlapping, fixed-size chunks. This is deliberately the simplest chunking
strategy (word-count windows with overlap) — good enough to build the rest
of the pipeline against, and a baseline to compare smarter strategies to
later (sentence-aware, semantic, etc).

Usage:
    python3 chunk.py --chunk-size 60 --overlap 15
"""

import argparse
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_PATH = DATA_DIR / "raw_corpus.jsonl"
OUT_PATH = DATA_DIR / "chunks.jsonl"


def load_documents(path: Path) -> list[dict]:
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[dict]:
    """
    Word-based fixed-size chunking with overlap.

    chunk_size: number of words per chunk
    overlap: number of words shared between consecutive chunks

    Returns a list of dicts with the chunk text and its word-index span,
    so we can trace a chunk back to its exact position in the source doc.
    """
    words = text.split()
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    stride = chunk_size - overlap
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunks.append({
            "text": " ".join(chunk_words),
            "start_word": start,
            "end_word": end,
        })
        if end == len(words):
            break
        start += stride
    return chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=60,
                         help="Words per chunk")
    parser.add_argument("--overlap", type=int, default=15,
                         help="Overlapping words between consecutive chunks")
    args = parser.parse_args()

    docs = load_documents(RAW_PATH)
    all_chunks = []

    for doc in docs:
        doc_chunks = chunk_text(doc["text"], args.chunk_size, args.overlap)
        for i, c in enumerate(doc_chunks):
            all_chunks.append({
                "chunk_id": f"{doc['id']}_c{i}",
                "doc_id": doc["id"],
                "title": doc["title"],
                "text": c["text"],
                "start_word": c["start_word"],
                "end_word": c["end_word"],
            })

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c) + "\n")

    # Stats — this is the part worth actually looking at
    doc_word_counts = [len(d["text"].split()) for d in docs]
    chunks_per_doc = {}
    for c in all_chunks:
        chunks_per_doc[c["doc_id"]] = chunks_per_doc.get(c["doc_id"], 0) + 1

    print(f"Documents:        {len(docs)}")
    print(f"Total chunks:     {len(all_chunks)}")
    print(f"Avg doc length:   {sum(doc_word_counts) / len(doc_word_counts):.0f} words")
    print(f"Chunk size:       {args.chunk_size} words, overlap {args.overlap}")
    print(f"Avg chunks/doc:   {sum(chunks_per_doc.values()) / len(chunks_per_doc):.2f}")
    print(f"Wrote:            {OUT_PATH}")
    print()
    print("Example chunk (doc001, chunk 0):")
    print(json.dumps(all_chunks[0], indent=2))


if __name__ == "__main__":
    main()
