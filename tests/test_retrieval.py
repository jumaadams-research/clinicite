import numpy as np

from clinicite.retrieval.dense import DenseIndex, DenseRetriever
from clinicite.retrieval.evaluate import (
    evaluate_retrieval,
    paired_bootstrap_diff,
    per_query_metrics,
)
from clinicite.retrieval.hybrid import HybridSearcher, reciprocal_rank_fusion
from clinicite.retrieval.index import BM25Retriever, build_bm25


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[("a", 9), ("b", 8), ("c", 7)], [("b", 1), ("c", 0.9), ("a", 0.1)]])
    assert fused[0][0] == "b"
    assert abs(fused[0][1] - (1 / 62 + 1 / 61)) < 1e-12


def test_metrics_values():
    m = per_query_metrics([1, 3, None, 12], ks=(1, 10))
    assert m["recall@1"].tolist() == [1, 0, 0, 0]
    assert m["recall@10"].tolist() == [1, 1, 0, 0]
    assert np.isclose(m["mrr@10"][1], 1 / 3)
    assert np.isclose(m["ndcg@10"][1], 1 / np.log2(4))
    assert m["mrr@10"][3] == 0


class _ToyEncoder:
    """Bag-of-words hashing encoder: deterministic stand-in for a bi-encoder."""
    dim = 64

    def _vec(self, text):
        v = np.zeros(self.dim, np.float32)
        for t in text.lower().split():
            v[hash(t.strip(".,")) % self.dim] += 1
        return v / max(np.linalg.norm(v), 1e-9)

    def encode_queries(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def encode_docs(self, titles, abstracts):
        return np.stack([self._vec(f"{t} {a}") for t, a in zip(titles, abstracts)])


def test_hybrid_end_to_end(corpus):
    enc = _ToyEncoder()
    dense = DenseRetriever(enc, DenseIndex(enc.encode_docs([d.title for d in corpus.docs],
                                                           [d.abstract for d in corpus.docs]),
                                           corpus.pmids, use_faiss=False))
    searcher = HybridSearcher(corpus, sparse=BM25Retriever(build_bm25(corpus)), dense=dense, k_candidates=6)
    hits = searcher.search("chlorhexidine bathing ICU bloodstream infection", k=3)
    assert hits[0].pmid == "103" and "bm25" in hits[0].ranks
    res = evaluate_retrieval(lambda q, k: [h.pmid for h in searcher.search(q, k)],
                             ["warfarin bleeding elderly", "metformin lactic acidosis"], ["101", "102"],
                             ks=(1, 5), n_boot=200)
    assert res["metrics"]["recall@1"]["mean"] == 1.0


def test_paired_bootstrap_detects_difference():
    a = np.ones(50)
    b = np.zeros(50)
    r = paired_bootstrap_diff(a, b, n_boot=500)
    assert r["diff"] == 1 and r["p_value"] < 0.01
