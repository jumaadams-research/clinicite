"""Index builders used by the CLI and the Kaggle notebooks."""

from __future__ import annotations

import logging
from pathlib import Path

from clinicite.data.corpus import Corpus
from clinicite.retrieval.bm25 import SparseBM25, tokenize
from clinicite.retrieval.dense import DenseIndex, Encoder

log = logging.getLogger(__name__)


class BM25Retriever:
    def __init__(self, bm25: SparseBM25):
        self.bm25 = bm25

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        return self.bm25.search(query, k)


def build_bm25(corpus: Corpus, include_title: bool = True, out_dir: str | Path | None = None) -> SparseBM25:
    log.info("Tokenising %d documents for BM25", len(corpus))
    bm25 = SparseBM25().fit([tokenize(d.text(include_title)) for d in corpus.docs], corpus.pmids)
    if out_dir:
        bm25.save(out_dir)
    return bm25


def build_dense(corpus: Corpus, encoder: Encoder, out_dir: str | Path | None = None,
                hnsw_m: int | None = None, include_title: bool = True) -> DenseIndex:
    titles = [d.title if include_title else "" for d in corpus.docs]
    emb = encoder.encode_docs(titles, [d.abstract for d in corpus.docs])
    index = DenseIndex(emb, corpus.pmids, hnsw_m=hnsw_m)
    if out_dir:
        index.save(out_dir)
    return index
