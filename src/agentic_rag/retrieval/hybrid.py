"""Hybrid retrieval: BM25 + dense search fused with Reciprocal Rank Fusion,
followed by Maximal Marginal Relevance (MMR) re-ranking for diversity."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from agentic_rag.ingest import Chunk
from agentic_rag.retrieval.bm25 import BM25Retriever
from agentic_rag.retrieval.dense import DenseRetriever, EmbedFn


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    sparse_rank: Optional[int] = None
    dense_rank: Optional[int] = None


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """RRF(d) = sum over rankers of 1 / (k + rank(d)). Robust to score-scale differences."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return fused


class HybridRetriever:
    def __init__(self, embedding_dim: int = 128, rrf_k: int = 60, mmr_lambda: float = 0.7,
                 embed_fn: Optional[EmbedFn] = None):
        self.rrf_k = rrf_k
        self.mmr_lambda = mmr_lambda
        self.sparse = BM25Retriever()
        self.dense = DenseRetriever(dim=embedding_dim, embed_fn=embed_fn)
        self.chunks: list[Chunk] = []

    def index(self, chunks: list[Chunk]) -> "HybridRetriever":
        if not chunks:
            raise ValueError("No chunks to index - check your document folder")
        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.sparse.fit(texts)
        self.dense.fit(texts)
        return self

    def search(self, query: str, k: int = 5, candidates: int = 20) -> list[SearchResult]:
        sparse_hits = self.sparse.search(query, candidates)
        dense_hits = self.dense.search(query, candidates)
        sparse_ids = [i for i, _ in sparse_hits]
        dense_ids = [i for i, _ in dense_hits]
        fused = reciprocal_rank_fusion([sparse_ids, dense_ids], k=self.rrf_k)
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        selected = self._mmr([i for i, _ in ranked], fused, k)
        return [
            SearchResult(
                chunk=self.chunks[i],
                score=fused[i],
                sparse_rank=sparse_ids.index(i) + 1 if i in sparse_ids else None,
                dense_rank=dense_ids.index(i) + 1 if i in dense_ids else None,
            )
            for i in selected
        ]

    def _mmr(self, candidate_ids: list[int], relevance: dict[int, float], k: int) -> list[int]:
        """Greedy MMR: pick chunks that are relevant but not near-duplicates of ones already chosen."""
        if not candidate_ids:
            return []
        emb = self.dense.matrix
        max_rel = max(relevance.values()) or 1.0
        selected: list[int] = []
        pool = list(candidate_ids)
        while pool and len(selected) < k:
            best, best_score = None, -np.inf
            for i in pool:
                redundancy = max((float(emb[i] @ emb[j]) for j in selected), default=0.0)
                score = self.mmr_lambda * relevance[i] / max_rel - (1 - self.mmr_lambda) * redundancy
                if score > best_score:
                    best, best_score = i, score
            selected.append(best)
            pool.remove(best)
        return selected

    # ---- persistence -------------------------------------------------
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "index.pkl", "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(directory: str | Path) -> "HybridRetriever":
        # Only load index files you created yourself: pickle is not safe for untrusted input.
        with open(Path(directory) / "index.pkl", "rb") as f:
            return pickle.load(f)
