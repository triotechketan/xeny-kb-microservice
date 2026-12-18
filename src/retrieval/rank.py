"""Okapi BM25 and reciprocal rank fusion. Dense cosine lives in vectordb."""

from __future__ import annotations

import math

from chunking.splitter import tokenize


class BM25Index:
    def __init__(self, doc_ids: list[str], docs: list[list[str]], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.doc_ids = doc_ids
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.count = len(docs)
        self.doc_len = [len(tokens) for tokens in docs]
        self.avgdl = (sum(self.doc_len) / self.count) if self.count else 0.0
        self.tf: list[dict[str, int]] = []
        df: dict[str, int] = {}
        for tokens in docs:
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            self.tf.append(counts)
            for token in counts:
                df[token] = df.get(token, 0) + 1
        self.idf = {
            token: math.log(1.0 + (self.count - freq + 0.5) / (freq + 0.5)) for token, freq in df.items()
        }

    @classmethod
    def build(cls, rows: list[tuple[str, str]], *, k1: float = 1.5, b: float = 0.75) -> BM25Index:
        return cls([row[0] for row in rows], [tokenize(row[1]) for row in rows], k1=k1, b=b)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if self.count == 0 or self.avgdl == 0 or k <= 0:
            return []
        scores = [0.0] * self.count
        seen: set[str] = set()
        for term in tokenize(query):
            if term in seen:
                continue
            seen.add(term)
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, counts in enumerate(self.tf):
                freq = counts.get(term, 0)
                if freq == 0:
                    continue
                denom = freq + self.k1 * (1.0 - self.b + self.b * self.doc_len[index] / self.avgdl)
                scores[index] += idf * (freq * (self.k1 + 1.0)) / denom
        ranked = [(self.doc_ids[index], score) for index, score in enumerate(scores) if score > 0]
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked[:k]


def fuse_rrf(
    dense: list[tuple[str, float]],
    sparse: list[tuple[str, float]],
    *,
    rrf_k: int = 60,
) -> list[tuple[str, float]]:
    """Return (chunk_id, hybrid_score) in 0..1, highest first.

    hybrid_score blends min-max normalised RRF with the normalised dense and
    sparse signals so a top hit sits near the 0.9 range used in the contract sample.
    """
    rankings: list[list[str]] = []
    dense_map = dict(dense)
    sparse_map = dict(sparse)
    if dense:
        rankings.append([chunk_id for chunk_id, _score in dense])
    if sparse:
        rankings.append([chunk_id for chunk_id, _score in sparse])
    if not rankings:
        return []
    rrf: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            rrf[chunk_id] = rrf.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    max_rrf = max(rrf.values())
    max_sparse = max(sparse_map.values()) if sparse_map else 0.0
    fused: list[tuple[str, float]] = []
    for chunk_id, rrf_score in rrf.items():
        parts = [rrf_score / max_rrf if max_rrf else 0.0]
        if chunk_id in dense_map:
            cosine = dense_map[chunk_id]
            parts.append(max(0.0, min(1.0, (cosine + 1.0) / 2.0)))
        if chunk_id in sparse_map and max_sparse:
            parts.append(sparse_map[chunk_id] / max_sparse)
        fused.append((chunk_id, sum(parts) / len(parts)))
    fused.sort(key=lambda item: (-item[1], item[0]))
    return fused
