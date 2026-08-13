"""
Session 3: Retrieval Core

Loads the vector store built in Session 2, embeds an incoming query with
the SAME fitted vectorizer (this matters: the query must be projected into
the same vector space the chunks were embedded into), and returns the
top-k most similar chunks by cosine similarity.

Usage:
    python3 query.py "How does fail-closed webhook configuration work?"
    python3 query.py "What is single-flight locking used for?" --k 5
"""

import argparse
import pickle
from pathlib import Path

from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STORE_PATH = DATA_DIR / "vector_store.pkl"


def load_store(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def retrieve(query: str, store: dict, k: int = 3) -> list[dict]:
    vectorizer = store["vectorizer"]
    matrix = store["matrix"]
    chunks = store["chunks"]

    # IMPORTANT: transform(), not fit_transform() — we reuse the vocabulary
    # learned at indexing time. A word the query uses that never appeared
    # in the corpus is simply ignored (this is a real limitation: an
    # out-of-vocabulary query term contributes nothing to the match).
    query_vec = vectorizer.transform([query])

    scores = cosine_similarity(query_vec, matrix)[0]  # shape: (n_chunks,)
    ranked_indices = scores.argsort()[::-1][:k]

    results = []
    for idx in ranked_indices:
        results.append({
            "chunk_id": chunks[idx]["chunk_id"],
            "title": chunks[idx]["title"],
            "text": chunks[idx]["text"],
            "score": float(scores[idx]),
        })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str, help="The question to retrieve chunks for")
    parser.add_argument("--k", type=int, default=3, help="Number of chunks to retrieve")
    args = parser.parse_args()

    store = load_store(STORE_PATH)
    results = retrieve(args.query, store, k=args.k)

    print(f"Query: {args.query}\n")
    for rank, r in enumerate(results, 1):
        print(f"[{rank}] score={r['score']:.3f}  {r['chunk_id']}  ({r['title']})")
        print(f"    {r['text'][:160]}...")
        print()


if __name__ == "__main__":
    main()
