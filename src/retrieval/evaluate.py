"""Offline recall@5 check for the hybrid ranker.

This is the local stand-in for the P0 golden-set gate. It does not call a hosted
embedding model. BM25 plus the deterministic hash embedder must keep every
labeled passage inside the top 5.
"""

from __future__ import annotations

from embeddings.router import hash_embed
from retrieval.rank import BM25Index, fuse_rrf

PASSAGES = [
    ("sla", "Enterprise SLA credits apply automatically when monthly uptime falls below 99.9 percent."),
    ("refund", "Refunds are issued within thirty days of an approved request."),
    ("coffee", "The office coffee machine is cleaned every Friday by the facilities team."),
    ("hindi", "रिफंड नीति के अनुसार तीस दिन में राशि लौटाई जाती है।"),
    ("arabic", "سياسة الاسترجاع تسمح بإعادة المبلغ خلال ثلاثين يوما."),
    ("hours", "Support hours are 09:00 to 18:00 India Standard Time on business days."),
]

QUESTIONS = [
    ("What happens when uptime falls below 99.9 percent?", "sla"),
    ("When are refunds issued?", "refund"),
    ("Who cleans the coffee machine?", "coffee"),
    ("रिफंड कितने दिन में मिलता है?", "hindi"),
    ("ما هي سياسة الاسترجاع؟", "arabic"),
    ("What are the support hours?", "hours"),
]


def recall_at_5() -> float:
    index = BM25Index.build(PASSAGES)
    hits = 0
    for query, relevant in QUESTIONS:
        sparse = index.search(query, k=5)
        dense = sorted(
            ((passage_id, _dot(hash_embed(query, 384), hash_embed(text, 384))) for passage_id, text in PASSAGES),
            key=lambda item: -item[1],
        )[:5]
        fused = fuse_rrf(dense, sparse, rrf_k=60)
        if any(passage_id == relevant for passage_id, _score in fused[:5]):
            hits += 1
    return hits / len(QUESTIONS)


def _dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=False))


def main() -> None:
    score = recall_at_5()
    print(f"recall@5 {score:.2%} on {len(QUESTIONS)} questions")
    if score < 0.9:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
