import numpy as np
import pytest

from clinicite.retrieval.bm25 import SparseBM25, tokenize
from tests.conftest import DOCS

rank_bm25 = pytest.importorskip("rank_bm25")


def test_scores_match_rank_bm25_exactly():
    docs = [tokenize(f"{t} {a}") for _, t, a in DOCS] * 3  # repeated docs exercise negative IDF
    ours = SparseBM25().fit(docs)
    ref = rank_bm25.BM25Okapi(docs)
    for q in ["warfarin bleeding", "chlorhexidine icu infections", "patients", "unknownterm", "bleeding bleeding"]:
        np.testing.assert_allclose(ours.get_scores(tokenize(q)), ref.get_scores(tokenize(q)), rtol=1e-5, atol=1e-5)


def test_search_ranks_relevant_doc_first(tmp_path):
    bm = SparseBM25().fit([tokenize(f"{t} {a}") for _, t, a in DOCS], [p for p, _, _ in DOCS])
    assert bm.search("vancomycin nephrotoxicity", 3)[0][0] == "105"
    bm.save(tmp_path / "bm25")
    again = SparseBM25.load(tmp_path / "bm25")
    assert again.search("vancomycin nephrotoxicity", 3) == bm.search("vancomycin nephrotoxicity", 3)


def test_empty_query_returns_nothing():
    bm = SparseBM25().fit([["a"], ["b"]])
    assert bm.search("", 5) == []
