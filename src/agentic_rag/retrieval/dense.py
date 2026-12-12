"""Dense (semantic) retriever.

By default it builds local Latent Semantic Analysis embeddings
(TF-IDF -> truncated SVD), so it runs fully offline with no model download.
Any callable ``embed_fn(list[str]) -> np.ndarray`` can be plugged in instead,
e.g. OpenAI / Ollama / sentence-transformers embeddings.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from agentic_rag.text import tokenize

EmbedFn = Callable[[list[str]], np.ndarray]


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class DenseRetriever:
    def __init__(self, dim: int = 128, embed_fn: Optional[EmbedFn] = None):
        self.dim = dim
        self.embed_fn = embed_fn
        self.matrix: Optional[np.ndarray] = None
        self._vectorizer = None
        self._svd = None

    def fit(self, texts: list[str]) -> "DenseRetriever":
        if self.embed_fn is not None:
            self.matrix = _normalize(np.asarray(self.embed_fn(texts), dtype=np.float32))
            return self

        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True
        )
        tfidf = self._vectorizer.fit_transform(texts)
        n_components = max(1, min(self.dim, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
        if n_components >= 2:
            self._svd = TruncatedSVD(n_components=n_components, random_state=42)
            emb = self._svd.fit_transform(tfidf)
        else:  # tiny corpora: fall back to raw TF-IDF space
            emb = tfidf.toarray()
        self.matrix = _normalize(emb.astype(np.float32))
        return self

    def embed_query(self, query: str) -> np.ndarray:
        if self.embed_fn is not None:
            v = np.asarray(self.embed_fn([query]), dtype=np.float32)
        else:
            v = self._vectorizer.transform([query])
            v = self._svd.transform(v) if self._svd is not None else v.toarray()
        return _normalize(np.asarray(v, dtype=np.float32))[0]

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        if self.matrix is None:
            raise RuntimeError("DenseRetriever.fit() must be called first")
        sims = self.matrix @ self.embed_query(query)
        idx = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in idx if sims[i] > 0]
