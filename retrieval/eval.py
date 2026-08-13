"""
Session 3 (continued): Retrieval Evaluation

A tiny labeled eval set: each question has a known correct doc_id.
We check whether the retriever's top-k results contain a chunk from the
correct document — this is Hit@k, the simplest retrieval metric there is.

This matters more than it looks: without an eval set, "does retrieval
work" is just vibes from staring at a few queries. With one, tuning
chunk size, overlap, or (later) swapping in a different embedding model
becomes a number you can compare before/after, not a guess.

Usage:
    python3 eval.py
"""

from pathlib import Path

from query import load_store, retrieve, STORE_PATH

# (question, expected_doc_id) -- some phrased close to the source text,
# some deliberately paraphrased to stress-test lexical (TF-IDF) matching.
EVAL_SET = [
    ("How does fail-closed webhook configuration affect security?", "doc001"),
    ("What is single-flight locking used for?", "doc002"),
    ("How does Workload Identity avoid storing credentials in the cluster?", "doc003"),
    ("Which Kannada lyricist personifies wind and rivers in his songs?", "doc004"),  # paraphrase: "personifies" vs corpus "anthropomorphization"
    ("Why is cluster scale-down slower than scale-up?", "doc005"),
    ("How does Argo CD avoid reverting a cert-manager CA bundle?", "doc006"),
    ("How many teams played in the 2023 Cricket World Cup group stage?", "doc007"),
    ("What does an OutOfSync status mean in a GitOps tool?", "doc008"),
    ("How can DNS be used to fail over traffic between clusters?", "doc009"),
    ("What made SPB unusual among playback singers?", "doc010"),
    ("What problem does retrieval-augmented generation solve?", "doc011"),
    ("What algorithm allows fast nearest-neighbor search over embeddings?", "doc012"),
    ("Why is overlap added between text chunks?", "doc013"),
    ("Why do EKS nodes hit pod limits before running out of CPU?", "doc014"),
    ("What's the tradeoff between DaemonSet and webhook-based instrumentation?", "doc015"),
]


def hit_at_k(question: str, expected_doc_id: str, store: dict, k: int) -> bool:
    results = retrieve(question, store, k=k)
    return any(r["chunk_id"].startswith(expected_doc_id) for r in results)


def main():
    store = load_store(STORE_PATH)

    for k in (1, 3, 5):
        hits = 0
        misses = []
        for question, expected in EVAL_SET:
            if hit_at_k(question, expected, store, k):
                hits += 1
            else:
                misses.append((question, expected))

        print(f"Hit@{k}: {hits}/{len(EVAL_SET)} ({100 * hits / len(EVAL_SET):.0f}%)")
        if k == 5 and misses:
            print("  Misses at k=5:")
            for q, exp in misses:
                print(f"    - \"{q}\" (expected {exp})")
        print()


if __name__ == "__main__":
    main()
