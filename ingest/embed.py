"""
Session 2: Embed & Store

Reads chunks from data/chunks.jsonl, vectorizes each chunk, and persists
the vectors + a fitted vectorizer to disk as a simple "vector store".

We use TF-IDF here instead of a neural embedding model (e.g.
sentence-transformers) because this sandbox can't reach Hugging Face to
download model weights. TF-IDF is a *lexical* representation (weighted
word overlap) rather than a *semantic* one (meaning captured in dense
vectors) — it won't catch paraphrases or synonyms the way a neural
embedding would, but the pipeline shape (vectorize -> store -> cosine
similarity -> top-k) is exactly the same either way.

    SWAP-IN POINT for real semantic embeddings (run this on a machine
    with internet access):

        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        vectors = model.encode(chunk_texts, normalize_embeddings=True)

    That replaces the TfidfVectorizer fit/transform below. Everything
    downstream (storage format, similarity search) stays the same.

Usage:
    python3 embed.py
"""

import json
import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
STORE_PATH = DATA_DIR / "vector_store.pkl"


def load_chunks(path: Path) -> list[dict]:
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def build_store(chunks: list[dict]):
    texts = [c["text"] for c in chunks]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_df=0.85,   # ignore terms that appear in >85% of chunks (too common to be useful)
        min_df=1,
    )
    matrix = vectorizer.fit_transform(texts)  # shape: (n_chunks, vocab_size), sparse

    return vectorizer, matrix


def save_store(vectorizer, matrix, chunks: list[dict], path: Path):
    with open(path, "wb") as f:
        pickle.dump({
            "vectorizer": vectorizer,
            "matrix": matrix,
            "chunks": chunks,  # keep metadata alongside vectors so retrieval can look up text/source
        }, f)


def sanity_check(vectorizer, matrix, chunks: list[dict]):
    """
    Pick a couple of chunk pairs we *expect* to be related or unrelated,
    and print their cosine similarity, as a smoke test that the vectors
    are capturing something reasonable before we build a real query loop.
    """
    def sim_between(id_a: str, id_b: str) -> float:
        idx_a = next(i for i, c in enumerate(chunks) if c["chunk_id"] == id_a)
        idx_b = next(i for i, c in enumerate(chunks) if c["chunk_id"] == id_b)
        return float(cosine_similarity(matrix[idx_a], matrix[idx_b])[0][0])

    # Same-topic pair: two chunks both about RAG/embeddings (doc011, doc012)
    related = sim_between("doc011_c0", "doc012_c0")
    # Same-topic pair: both about Kannada film music (doc004, doc010)
    related2 = sim_between("doc004_c0", "doc010_c0")
    # Unrelated pair: Kubernetes admission control vs cricket history
    unrelated = sim_between("doc001_c0", "doc007_c0")

    print("Sanity check (cosine similarity, 0=unrelated, 1=identical):")
    print(f"  RAG overview <-> vector search chunk:   {related:.3f}")
    print(f"  Hamsalekha <-> SPB (both film music):    {related2:.3f}")
    print(f"  Admission controllers <-> cricket:       {unrelated:.3f}")


def main():
    chunks = load_chunks(CHUNKS_PATH)
    vectorizer, matrix = build_store(chunks)
    save_store(vectorizer, matrix, chunks, STORE_PATH)

    print(f"Chunks embedded:  {len(chunks)}")
    print(f"Vocabulary size:  {len(vectorizer.vocabulary_)}")
    print(f"Matrix shape:     {matrix.shape}")
    print(f"Sparsity:         {100 * (1 - matrix.nnz / (matrix.shape[0] * matrix.shape[1])):.1f}% zeros")
    print(f"Saved store to:   {STORE_PATH}")
    print()
    sanity_check(vectorizer, matrix, chunks)


if __name__ == "__main__":
    main()
