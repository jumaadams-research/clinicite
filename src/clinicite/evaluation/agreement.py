"""Inter-/intra-rater agreement statistics.

Kappa alone is misleading when one category dominates (the "kappa paradox": high raw
agreement, low kappa). Hallucination and harmful omission are rare events, so every report
also gives raw agreement, Gwet's AC1, PABAK and the prevalence/bias indices
(Byrt, Bishop & Carlin, 1993), plus bootstrap CIs. Claim-level statistics use a cluster
bootstrap over answers because claims from one answer are not independent.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np


def _encode(a: Sequence, b: Sequence, labels: Sequence | None):
    if len(a) != len(b):
        raise ValueError("rating vectors differ in length")
    labels = list(labels) if labels is not None else sorted(set(a) | set(b), key=str)
    idx = {lab: i for i, lab in enumerate(labels)}
    try:
        return np.array([idx[x] for x in a]), np.array([idx[x] for x in b]), labels
    except KeyError as exc:
        raise ValueError(f"rating {exc} not in labels {labels}") from exc


def confusion(a: Sequence, b: Sequence, labels: Sequence | None = None) -> tuple[np.ndarray, list]:
    ia, ib, labels = _encode(a, b, labels)
    m = np.zeros((len(labels), len(labels)), dtype=float)
    np.add.at(m, (ia, ib), 1)
    return m, labels


def cohen_kappa(a: Sequence, b: Sequence, labels: Sequence | None = None, weights: str | None = None) -> float:
    """Cohen's kappa; ``weights`` in {None, 'linear', 'quadratic'} (labels must be ordered)."""
    m, labels = confusion(a, b, labels)
    n = m.sum()
    if n == 0:
        return float("nan")
    k = len(labels)
    if weights is None:
        w = 1 - np.eye(k)
    else:
        d = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / max(k - 1, 1)
        w = d if weights == "linear" else d**2
    obs = m / n
    exp = np.outer(obs.sum(1), obs.sum(0))
    denom = (w * exp).sum()
    if denom == 0:  # both raters used a single identical category
        return float("nan")
    return float(1 - (w * obs).sum() / denom)


def percent_agreement(a: Sequence, b: Sequence) -> float:
    return float(np.mean([x == y for x, y in zip(a, b)])) if len(a) else float("nan")


def gwet_ac1(a: Sequence, b: Sequence, labels: Sequence | None = None) -> float:
    m, labels = confusion(a, b, labels)
    n, q = m.sum(), len(labels)
    if n == 0:
        return float("nan")
    if q < 2:
        return 1.0
    po = np.trace(m) / n
    pi = (m.sum(1) + m.sum(0)) / (2 * n)
    pe = (pi * (1 - pi)).sum() / (q - 1)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def pabak(a: Sequence, b: Sequence, n_categories: int | None = None) -> float:
    q = n_categories or max(len(set(a) | set(b)), 2)
    po = percent_agreement(a, b)
    return float((q * po - 1) / (q - 1))


def prevalence_bias(a: Sequence[bool], b: Sequence[bool]) -> dict[str, float]:
    """Byrt et al. indices for binary ratings (True = error present)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n = len(a)
    n11, n00 = np.sum(a & b), np.sum(~a & ~b)
    n10, n01 = np.sum(a & ~b), np.sum(~a & b)
    return {
        "prevalence_index": float(abs(n11 - n00) / n) if n else float("nan"),
        "bias_index": float(abs(n10 - n01) / n) if n else float("nan"),
        "rate_rater_a": float(a.mean()) if n else float("nan"),
        "rate_rater_b": float(b.mean()) if n else float("nan"),
    }


def landis_koch(k: float) -> str:
    if k != k:  # NaN
        return "undefined"
    for bound, label in ((0, "poor"), (0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")):
        if k <= bound:
            return label
    return "almost perfect"


def _bootstrap(stat, a, b, groups, n_boot, seed):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    if groups is None:
        index_sets = [np.array([i]) for i in range(len(a))]
    else:
        by: dict[Hashable, list[int]] = {}
        for i, g in enumerate(groups):
            by.setdefault(g, []).append(i)
        index_sets = [np.array(v) for v in by.values()]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(index_sets), len(index_sets))
        idx = np.concatenate([index_sets[j] for j in pick])
        v = stat(list(a[idx]), list(b[idx]))
        if v == v:
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def agreement_report(
    a: Sequence,
    b: Sequence,
    labels: Sequence | None = None,
    ordinal: bool = False,
    groups: Sequence | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Full agreement summary between two raters (or one rater at two time points)."""
    a, b = list(a), list(b)
    labels = list(labels) if labels is not None else sorted(set(a) | set(b), key=str)
    weights = "linear" if ordinal else None

    def kap(x, y):
        return cohen_kappa(x, y, labels, weights)

    def ac1(x, y):
        return gwet_ac1(x, y, labels)

    k = kap(a, b)
    m, _ = confusion(a, b, labels)
    rep = {
        "n": len(a),
        "percent_agreement": percent_agreement(a, b),
        "kappa": k,
        "kappa_type": "linear-weighted" if ordinal else "unweighted",
        "kappa_ci95": _bootstrap(kap, a, b, groups, n_boot, seed),
        "kappa_interpretation": landis_koch(k),
        "gwet_ac1": ac1(a, b),
        "gwet_ac1_ci95": _bootstrap(ac1, a, b, groups, n_boot, seed),
        "pabak": pabak(a, b, len(labels)),
        "labels": [str(x) for x in labels],
        "confusion": m.astype(int).tolist(),  # rows = rater A, cols = rater B
    }
    if set(labels) <= {True, False}:
        rep.update(prevalence_bias([bool(x) for x in a], [bool(x) for x in b]))
    return rep
