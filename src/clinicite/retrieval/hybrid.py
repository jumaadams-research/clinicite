"""Hybrid search: BM25 + dense, fused with Reciprocal Rank Fusion, then cross-encoder re-ranking."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from clinicite.data.corpus import Corpus
from clinicite.utils import require


class Retriever(Protocol):
    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]: ...


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[tuple[str, float]]], k: int = 60, weights: Sequence[float] | None = None
) -> list[tuple[str, float]]:
    """RRF (Cormack et al., 2009): score(d) = sum_i w_i / (k + rank_i(d)), ranks from 1."""
    weights = weights or [1.0] * len(ranked_lists)
    fused: dict[str, float] = {}
    for w, lst in zip(weights, ranked_lists):
        for rank, (doc, _) in enumerate(lst, start=1):
            fused[doc] = fused.get(doc, 0.0) + w / (k + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


class CrossEncoderReranker:
    """e.g. ``ncbi/MedCPT-Cross-Encoder`` or ``cross-encoder/ms-marco-MiniLM-L-6-v2``."""

    def __init__(self, model_name: str = "ncbi/MedCPT-Cross-Encoder", max_length: int = 512,
                 batch_size: int = 32, device: str | None = None):
        st = require("sentence_transformers", "retrieval")
        self.model = st.CrossEncoder(model_name, max_length=max_length, device=device)
        self.batch_size = batch_size

    def score(self, query: str, docs: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, d) for d in docs], batch_size=self.batch_size)]


@dataclass
class Hit:
    pmid: str
    score: float
    title: str
    abstract: str
    ranks: dict[str, int] = field(default_factory=dict)

    @property
    def url(self) -> str:
        return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"


class HybridSearcher:
    def __init__(
        self,
        corpus: Corpus,
        sparse: Retriever | None = None,
        dense: Retriever | None = None,
        reranker: CrossEncoderReranker | None = None,
        k_candidates: int = 100,
        k_rerank: int = 50,
        rrf_k: int = 60,
        weights: tuple[float, float] = (1.0, 1.0),
    ):
        if sparse is None and dense is None:
            raise ValueError("Need at least one retriever")
        self.corpus, self.sparse, self.dense, self.reranker = corpus, sparse, dense, reranker
        self.k_candidates, self.k_rerank, self.rrf_k, self.weights = k_candidates, k_rerank, rrf_k, weights

    def search(self, query: str, k: int = 10) -> list[Hit]:
        lists, names, w = [], [], []
        if self.sparse is not None:
            lists.append(self.sparse.search(query, self.k_candidates))
            names.append("bm25")
            w.append(self.weights[0])
        if self.dense is not None:
            lists.append(self.dense.search(query, self.k_candidates))
            names.append("dense")
            w.append(self.weights[1])
        fused = reciprocal_rank_fusion(lists, self.rrf_k, w) if len(lists) > 1 else lists[0]
        ranks = {n: {d: r for r, (d, _) in enumerate(lst, 1)} for n, lst in zip(names, lists)}

        if self.reranker is not None:
            pool = [d for d, _ in fused[: self.k_rerank]]
            docs = [self.corpus[p].text() for p in pool]
            scores = self.reranker.score(query, docs)
            fused = sorted(zip(pool, scores), key=lambda x: -x[1])
        hits = []
        for pmid, score in fused[:k]:
            doc = self.corpus[pmid]
            hits.append(Hit(pmid, float(score), doc.title, doc.abstract,
                            {n: r[pmid] for n, r in ranks.items() if pmid in r}))
        return hits
