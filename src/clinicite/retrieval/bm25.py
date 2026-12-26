"""Sparse-matrix BM25 (Okapi) that scales to 500k+ abstracts.

``rank_bm25.BM25Okapi`` loops over every document per query term in Python, which is too
slow for 500k documents. This implementation precomputes the BM25 weight of every
(document, term) pair into a CSC matrix, so a query is one sparse column slice and a
matrix–vector product. Scores are numerically identical to ``BM25Okapi`` (same IDF
definition, including its epsilon floor for negative IDF) — see ``tests/test_bm25.py``.
"""

from __future__ import annotations

import pickle
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy import sparse

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how if in into is "
    "it its may might more most no not of on or our should such than that the their then there these "
    "they this those to was we were what when where which while who whom why will with would".split()
)


def tokenize(text: str, stopwords: frozenset[str] = STOPWORDS) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in stopwords]


class SparseBM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        self.k1, self.b, self.epsilon = k1, b, epsilon
        self.vocab: dict[str, int] = {}
        self.weights: sparse.csc_matrix | None = None
        self.idf: np.ndarray | None = None
        self.doc_ids: list[str] = []

    # ------------------------------------------------------------------ build
    def fit(self, tokenized_docs: Sequence[Sequence[str]], doc_ids: Sequence[str] | None = None) -> SparseBM25:
        rows, cols, vals = [], [], []
        doc_len = np.zeros(len(tokenized_docs), dtype=np.float64)
        for i, toks in enumerate(tokenized_docs):
            doc_len[i] = len(toks)
            counts: dict[int, int] = {}
            for t in toks:
                j = self.vocab.setdefault(t, len(self.vocab))
                counts[j] = counts.get(j, 0) + 1
            rows.extend([i] * len(counts))
            cols.extend(counts.keys())
            vals.extend(counts.values())
        n_docs, n_terms = len(tokenized_docs), len(self.vocab)
        tf = sparse.csr_matrix(
            (np.asarray(vals, dtype=np.float64), (np.asarray(rows), np.asarray(cols))),
            shape=(n_docs, n_terms),
        )
        df = np.bincount(np.asarray(cols, dtype=np.int64), minlength=n_terms).astype(np.float64)
        idf = np.log(n_docs - df + 0.5) - np.log(df + 0.5)
        eps = self.epsilon * idf.mean() if n_terms else 0.0
        idf[idf < 0] = eps
        self.idf = idf

        avgdl = doc_len.mean() if n_docs else 0.0
        norm = self.k1 * (1 - self.b + self.b * doc_len / max(avgdl, 1e-9))
        tf = tf.tocoo()
        w = idf[tf.col] * tf.data * (self.k1 + 1) / (tf.data + norm[tf.row])
        self.weights = sparse.csc_matrix((w.astype(np.float32), (tf.row, tf.col)), shape=(n_docs, n_terms))
        self.doc_ids = list(doc_ids) if doc_ids is not None else [str(i) for i in range(n_docs)]
        return self

    # ----------------------------------------------------------------- query
    def get_scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        assert self.weights is not None, "call fit() first"
        counts: dict[int, int] = {}
        for t in query_tokens:
            j = self.vocab.get(t)
            if j is not None:
                counts[j] = counts.get(j, 0) + 1
        if not counts:
            return np.zeros(self.weights.shape[0], dtype=np.float32)
        idx = np.fromiter(counts.keys(), dtype=np.int64)
        q = np.fromiter(counts.values(), dtype=np.float32)
        return np.asarray(self.weights[:, idx] @ q).ravel()

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        scores = self.get_scores(tokenize(query))
        k = min(k, len(scores))
        if k == 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self.doc_ids[i], float(scores[i])) for i in top if scores[i] > 0]

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(path / "weights.npz", self.weights)
        with open(path / "meta.pkl", "wb") as fh:
            pickle.dump({"vocab": self.vocab, "idf": self.idf, "doc_ids": self.doc_ids,
                         "params": (self.k1, self.b, self.epsilon)}, fh)

    @classmethod
    def load(cls, path: str | Path) -> SparseBM25:
        path = Path(path)
        with open(path / "meta.pkl", "rb") as fh:
            meta = pickle.load(fh)
        obj = cls(*meta["params"])
        obj.vocab, obj.idf, obj.doc_ids = meta["vocab"], meta["idf"], meta["doc_ids"]
        obj.weights = sparse.load_npz(path / "weights.npz").tocsc()
        return obj
