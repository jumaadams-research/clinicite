"""Pair-level evaluation and error taxonomy for drug–adverse-event extraction.

Both the fine-tuned pipeline and zero-shot LLMs output (drug, effect) string pairs per
sentence, so they are scored with the same function. Two matching regimes:

* strict  – normalised strings are identical;
* lenient – each predicted string contains, or is contained by, the gold string
  (captures boundary disagreements such as "severe hepatotoxicity" vs "hepatotoxicity").
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from clinicite.utils import normalize_text

Pair = tuple[str, str]

ERROR_TYPES = (
    "missed_drug",          # FN: gold drug never predicted
    "missed_effect",        # FN: gold effect never predicted
    "missed_relation",      # FN: both entities predicted elsewhere but the pair was not
    "boundary",             # FN+FP: lenient match only (span boundaries differ)
    "wrong_pairing",        # FP: both entities are gold entities but not related in gold
    "hallucinated_span",    # FP: predicted string does not occur in the sentence
    "negative_sentence_fp", # FP: sentence has no ADE at all (often indication/disease confusion)
    "spurious_entity",      # FP: other false positive (non-gold drug or effect string)
)


def _norm_pairs(pairs: Iterable[Pair]) -> set[Pair]:
    return {(normalize_text(d), normalize_text(e)) for d, e in pairs if d and e}


def _lenient(a: str, b: str) -> bool:
    return bool(a and b) and (a in b or b in a)


def _lenient_pair(p: Pair, q: Pair) -> bool:
    return _lenient(p[0], q[0]) and _lenient(p[1], q[1])


@dataclass
class PRF:
    tp: float = 0
    fp: float = 0
    fn: float = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def as_dict(self) -> dict:
        return {"precision": self.precision, "recall": self.recall, "f1": self.f1,
                "tp": self.tp, "fp": self.fp, "fn": self.fn}


@dataclass
class SentenceResult:
    tp: int
    fp: int
    fn: int
    lenient_tp: int
    errors: list[tuple[str, Pair]] = field(default_factory=list)


def score_sentence(text: str, gold: Iterable[Pair], pred: Iterable[Pair]) -> SentenceResult:
    gold_n, pred_n = _norm_pairs(gold), _norm_pairs(pred)
    text_n = normalize_text(text)
    tp_set = gold_n & pred_n
    fn_set, fp_set = gold_n - tp_set, pred_n - tp_set

    # Lenient one-to-one matching of the leftovers = boundary errors.
    boundary: list[tuple[Pair, Pair]] = []
    fp_left = set(fp_set)
    for g in sorted(fn_set):
        match = next((p for p in sorted(fp_left) if _lenient_pair(g, p)), None)
        if match is not None:
            boundary.append((g, match))
            fp_left.discard(match)
    fn_left = fn_set - {g for g, _ in boundary}

    gold_drugs = {d for d, _ in gold_n}
    gold_effects = {e for _, e in gold_n}
    pred_drugs = {d for d, _ in pred_n}
    pred_effects = {e for _, e in pred_n}

    errors: list[tuple[str, Pair]] = [("boundary", g) for g, _ in boundary]
    for d, e in sorted(fn_left):
        drug_found = any(_lenient(d, p) for p in pred_drugs)
        eff_found = any(_lenient(e, p) for p in pred_effects)
        if not drug_found:
            errors.append(("missed_drug", (d, e)))
        elif not eff_found:
            errors.append(("missed_effect", (d, e)))
        else:
            errors.append(("missed_relation", (d, e)))
    for d, e in sorted(fp_left):
        if d not in text_n or e not in text_n:
            errors.append(("hallucinated_span", (d, e)))
        elif not gold_n:
            errors.append(("negative_sentence_fp", (d, e)))
        elif any(_lenient(d, g) for g in gold_drugs) and any(_lenient(e, g) for g in gold_effects):
            errors.append(("wrong_pairing", (d, e)))
        else:
            errors.append(("spurious_entity", (d, e)))

    return SentenceResult(
        tp=len(tp_set),
        fp=len(fp_set),
        fn=len(fn_set),
        lenient_tp=len(tp_set) + len(boundary),
        errors=errors,
    )


def evaluate_pairs(
    texts: list[str], gold: list[Iterable[Pair]], pred: list[Iterable[Pair]]
) -> dict:
    """Micro-averaged strict and lenient P/R/F1 plus error-type counts."""
    assert len(texts) == len(gold) == len(pred)
    strict, lenient = PRF(), PRF()
    errors: Counter[str] = Counter()
    examples: dict[str, list] = {k: [] for k in ERROR_TYPES}
    for text, g, p in zip(texts, gold, pred):
        r = score_sentence(text, g, p)
        strict.tp += r.tp
        strict.fp += r.fp
        strict.fn += r.fn
        lenient.tp += r.lenient_tp
        lenient.fp += r.fp - (r.lenient_tp - r.tp)
        lenient.fn += r.fn - (r.lenient_tp - r.tp)
        for etype, pair in r.errors:
            errors[etype] += 1
            if len(examples[etype]) < 25:
                examples[etype].append({"text": text, "pair": list(pair)})
    total_err = sum(errors.values()) or 1
    return {
        "strict": strict.as_dict(),
        "lenient": lenient.as_dict(),
        "errors": {k: errors.get(k, 0) for k in ERROR_TYPES},
        "error_share": {k: errors.get(k, 0) / total_err for k in ERROR_TYPES},
        "error_examples": examples,
        "n_sentences": len(texts),
    }
