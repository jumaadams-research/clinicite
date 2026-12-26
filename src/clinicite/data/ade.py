"""ADE corpus v2 (Gurulingappa et al., 2012) loading and leakage-safe splitting.

The Hugging Face release (``ade-benchmark-corpus/ade_corpus_v2``) stores one row per
(drug, adverse effect) pair, so a sentence with three pairs appears three times. Naive
random splits put the same sentence in train and test. We regroup rows into sentences,
attach all gold pairs, add ADE-negative sentences from the classification config, and
split by sentence hash.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field

from clinicite.utils import normalize_text, require, stable_hash


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str
    label: str  # "DRUG" or "AE"


@dataclass
class AdeSentence:
    sid: str
    text: str
    drugs: list[Span] = field(default_factory=list)
    effects: list[Span] = field(default_factory=list)
    # Gold relations as normalised (drug, effect) strings.
    pairs: set[tuple[str, str]] = field(default_factory=set)

    def to_dict(self) -> dict:
        return {
            "sid": self.sid,
            "text": self.text,
            "drugs": [s.__dict__ for s in self.drugs],
            "effects": [s.__dict__ for s in self.effects],
            "pairs": sorted(self.pairs),
        }

    @classmethod
    def from_dict(cls, d: dict) -> AdeSentence:
        return cls(
            sid=d["sid"],
            text=d["text"],
            drugs=[Span(**s) for s in d["drugs"]],
            effects=[Span(**s) for s in d["effects"]],
            pairs={tuple(p) for p in d["pairs"]},
        )


def _add_span(spans: list[Span], span: Span) -> None:
    if all((s.start, s.end) != (span.start, span.end) for s in spans):
        spans.append(span)


def group_relation_rows(rows: list[dict], negatives: list[str] = ()) -> list[AdeSentence]:
    """Group HF ``drug_ade_relation`` rows into sentences with all their gold pairs."""
    by_text: dict[str, AdeSentence] = {}
    for r in rows:
        text = r["text"]
        sent = by_text.setdefault(text, AdeSentence(sid=stable_hash(text), text=text))
        idx = r.get("indexes") or {}
        for key, label, target in (("drug", "DRUG", sent.drugs), ("effect", "AE", sent.effects)):
            starts = (idx.get(key) or {}).get("start_char") or []
            ends = (idx.get(key) or {}).get("end_char") or []
            if not starts:  # fall back to string search
                pos = text.find(r[key])
                if pos >= 0:
                    starts, ends = [pos], [pos + len(r[key])]
            for s, e in zip(starts, ends):
                _add_span(target, Span(int(s), int(e), text[int(s) : int(e)], label))
        sent.pairs.add((normalize_text(r["drug"]), normalize_text(r["effect"])))
    for text in negatives:
        if text not in by_text:
            by_text[text] = AdeSentence(sid=stable_hash(text), text=text)
    return list(by_text.values())


def load_ade_hf(include_negatives: bool = True, max_negatives: int | None = 4000, seed: int = 13) -> list[AdeSentence]:
    datasets = require("datasets", "train")
    repo = "ade-benchmark-corpus/ade_corpus_v2"
    rel = datasets.load_dataset(repo, "Ade_corpus_v2_drug_ade_relation", split="train")
    negatives: list[str] = []
    if include_negatives:
        cls = datasets.load_dataset(repo, "Ade_corpus_v2_classification", split="train")
        negatives = sorted({r["text"] for r in cls if r["label"] == 0})
        random.Random(seed).shuffle(negatives)
        if max_negatives is not None:
            negatives = negatives[:max_negatives]
    return group_relation_rows(list(rel), negatives)


def split_sentences(
    sentences: list[AdeSentence], ratios=(0.8, 0.1, 0.1), seed: int = 13
) -> dict[str, list[AdeSentence]]:
    """Deterministic split by sentence id (positives and negatives stratified separately)."""
    assert abs(sum(ratios) - 1) < 1e-9
    groups = defaultdict(list)
    for s in sentences:
        groups[bool(s.pairs)].append(s)
    out = {"train": [], "validation": [], "test": []}
    for members in groups.values():
        members = sorted(members, key=lambda s: s.sid)
        random.Random(seed).shuffle(members)
        n = len(members)
        a, b = int(n * ratios[0]), int(n * (ratios[0] + ratios[1]))
        out["train"] += members[:a]
        out["validation"] += members[a:b]
        out["test"] += members[b:]
    return out
