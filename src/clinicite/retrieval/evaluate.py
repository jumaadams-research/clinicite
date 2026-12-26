"""Retrieval evaluation on PubMedQA: Recall@k, MRR@10, nDCG@10 with bootstrap CIs.

Each PubMedQA (PQA-L) question was written from one source article, so that article's
PMID is the single relevant document. Two caveats are reported with the numbers:

* Questions are usually paraphrases of the article *title*, which favours lexical
  matching. ``index_title=False`` (abstract-only index) is a harder, less leaky setting.
* Other abstracts in the corpus may also answer the question; Recall@k on one gold PMID is
  therefore a lower bound on useful retrieval.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

SearchFn = Callable[[str, int], list[str]]


def rank_of(gold: str, ranked: Sequence[str]) -> int | None:
    for i, d in enumerate(ranked, start=1):
        if d == gold:
            return i
    return None


def per_query_metrics(ranks: list[int | None], ks: Sequence[int]) -> dict[str, np.ndarray]:
    r = np.array([np.inf if x is None else x for x in ranks], dtype=float)
    out = {f"recall@{k}": (r <= k).astype(float) for k in ks}
    out["mrr@10"] = np.where(r <= 10, 1.0 / r, 0.0)
    out["ndcg@10"] = np.where(r <= 10, 1.0 / np.log2(r + 1), 0.0)
    return out


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def evaluate_retrieval(
    search: SearchFn,
    queries: Sequence[str],
    gold_pmids: Sequence[str],
    ks: Sequence[int] = (1, 5, 10, 20, 50, 100),
    n_boot: int = 2000,
) -> dict:
    depth = max(ks)
    ranks = [rank_of(str(g), [str(d) for d in search(q, depth)]) for q, g in zip(queries, gold_pmids)]
    metrics = per_query_metrics(ranks, ks)
    return {
        "n_queries": len(queries),
        "metrics": {
            name: {"mean": float(v.mean()), "ci95": bootstrap_ci(v, n_boot)} for name, v in metrics.items()
        },
        "ranks": ranks,
    }


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0) -> dict:
    """Difference of means for two systems on the same queries, with CI and two-sided p."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a, float) - np.asarray(b, float)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"diff": float(d.mean()), "ci95": (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))),
            "p_value": float(min(p, 1.0))}


def format_table(results: dict[str, dict], ks=(1, 5, 10, 20, 50, 100)) -> str:
    cols = [f"recall@{k}" for k in ks] + ["mrr@10", "ndcg@10"]
    lines = ["| system | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, res in results.items():
        cells = []
        for c in cols:
            m = res["metrics"][c]
            cells.append(f"{m['mean']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
