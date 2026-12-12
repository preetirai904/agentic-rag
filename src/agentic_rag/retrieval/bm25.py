"""Okapi BM25 sparse retriever implemented from scratch."""

from __future__ import annotations

import math
from collections import Counter

from agentic_rag.text import tokenize


class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter] = []
        self.idf: dict[str, float] = {}
        self.doc_len: list[int] = []
        self.avgdl = 0.0

    def fit(self, texts: list[str]) -> "BM25Retriever":
        self.doc_freqs = [Counter(tokenize(t)) for t in texts]
        self.doc_len = [sum(c.values()) for c in self.doc_freqs]
        self.avgdl = sum(self.doc_len) / max(len(self.doc_len), 1)
        df: Counter = Counter()
        for c in self.doc_freqs:
            df.update(c.keys())
        n = len(texts)
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}
        return self

    def scores(self, query: str) -> list[float]:
        q_terms = tokenize(query)
        out = []
        for freqs, dl in zip(self.doc_freqs, self.doc_len):
            s = 0.0
            for t in q_terms:
                if t not in freqs:
                    continue
                tf = freqs[t]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                s += self.idf.get(t, 0.0) * tf * (self.k1 + 1) / denom
            out.append(s)
        return out

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        scored = [(i, s) for i, s in enumerate(self.scores(query)) if s > 0]
        return sorted(scored, key=lambda x: x[1], reverse=True)[:k]
