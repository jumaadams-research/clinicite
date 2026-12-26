"""Quality checks for the expert evaluation set before labelling or release."""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from clinicite.data.corpus import Corpus
from clinicite.evaluation.schema import EvalItem


def near_duplicates(texts: list[str], ids: list[str], threshold: float = 0.7) -> list[tuple[str, str, float]]:
    if len(texts) < 2:
        return []
    m = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
    sims = (m @ m.T).toarray()
    np.fill_diagonal(sims, 0)
    i, j = np.where(np.triu(sims) >= threshold)
    return [(ids[a], ids[b], float(sims[a, b])) for a, b in zip(i, j)]


def validate_eval_set(items: list[EvalItem], corpus: Corpus | None = None,
                      external_questions: list[str] | None = None) -> dict:
    """Returns {'errors': [...], 'warnings': [...], 'stats': {...}}. Errors block release."""
    errors, warnings = [], []
    qids = Counter(i.qid for i in items)
    errors += [f"duplicate qid {q}" for q, n in qids.items() if n > 1]

    for a, b, s in near_duplicates([i.question for i in items], [i.qid for i in items]):
        warnings.append(f"near-duplicate questions {a} / {b} (cosine {s:.2f})")

    if external_questions:  # e.g. PubMedQA: make sure items are not copied from public sets
        ext = [f"ext{i}" for i in range(len(external_questions))]
        texts = [i.question for i in items] + list(external_questions)
        for a, b, s in near_duplicates(texts, [i.qid for i in items] + ext, 0.7):
            if a.startswith("ext") != b.startswith("ext"):
                warnings.append(f"{a if not a.startswith('ext') else b} resembles a public benchmark question ({s:.2f})")

    for it in items:
        if corpus is not None:
            missing = [p for p in it.required_evidence if p not in corpus]
            if missing:
                errors.append(f"{it.qid}: required evidence not in retrieval corpus: {missing}")
        if len(it.reference_answer.split()) < 15:
            warnings.append(f"{it.qid}: reference answer is very short")
        if it.answerable_from_literature and not any(k.safety_critical for k in it.key_points) \
                and it.category.value in {"pharmacology", "medication_safety", "critical_care"}:
            warnings.append(f"{it.qid}: safety-relevant category but no safety-critical key point")

    final = [i for i in items if i.status == "final"]
    stats = {
        "n_items": len(items),
        "n_final": len(final),
        "by_category": dict(Counter(i.category.value for i in items)),
        "by_difficulty": dict(Counter(i.difficulty.value for i in items)),
        "unanswerable_share": float(np.mean([not i.answerable_from_literature for i in items])) if items else 0.0,
        "mean_key_points": float(np.mean([len(i.key_points) for i in items])) if items else 0.0,
        "safety_critical_items": sum(any(k.safety_critical for k in i.key_points) for i in items),
    }
    if items and not 150 <= len(final) <= 200:
        warnings.append(f"{len(final)} final items; the protocol targets 150–200")
    return {"errors": errors, "warnings": warnings, "stats": stats}
