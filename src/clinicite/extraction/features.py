"""Tokenizer-agnostic feature construction for the two-stage extraction pipeline.

Stage 1 (NER): BIO tags for DRUG and AE from character spans + tokenizer offsets.
Stage 2 (RE): typed entity markers around each candidate (drug, effect) pair
(Zhong & Chen, 2021, "A Frustratingly Easy Approach for Entity and Relation Extraction").
"""

from __future__ import annotations

from dataclasses import dataclass

from clinicite.data.ade import AdeSentence, Span
from clinicite.utils import normalize_text

NER_LABELS = ["O", "B-DRUG", "I-DRUG", "B-AE", "I-AE"]
LABEL2ID = {label: i for i, label in enumerate(NER_LABELS)}
MARKERS = ["[DRUG]", "[/DRUG]", "[AE]", "[/AE]"]
IGNORE = -100


def bio_labels(offsets: list[tuple[int, int]], spans: list[Span]) -> list[int]:
    """Assign BIO ids to tokens. Special tokens (offset (0, 0)) get IGNORE.

    Overlapping gold spans are resolved by keeping the longer one.
    """
    spans = sorted(spans, key=lambda s: (s.start, -(s.end - s.start)))
    kept: list[Span] = []
    for s in spans:
        if all(s.end <= k.start or s.start >= k.end for k in kept):
            kept.append(s)
    labels = []
    for start, end in offsets:
        if start == end:
            labels.append(IGNORE)
            continue
        tag = "O"
        for s in kept:
            if start >= s.start and end <= s.end:
                tag = ("B-" if start == s.start else "I-") + s.label
                break
            if start < s.end and end > s.start:  # partial overlap: token straddles boundary
                tag = ("B-" if start <= s.start else "I-") + s.label
                break
        labels.append(LABEL2ID[tag])
    return labels


def decode_bio(text: str, offsets: list[tuple[int, int]], label_ids: list[int]) -> list[Span]:
    """Inverse of ``bio_labels``: merge token tags into character spans."""
    spans: list[Span] = []
    cur: list | None = None
    for (start, end), lid in zip(offsets, label_ids):
        if start == end or lid == IGNORE:
            continue
        tag = NER_LABELS[lid]
        if tag == "O":
            if cur:
                spans.append(Span(cur[0], cur[1], text[cur[0]:cur[1]], cur[2]))
            cur = None
            continue
        prefix, label = tag.split("-", 1)
        if prefix == "B" or cur is None or cur[2] != label:
            if cur:
                spans.append(Span(cur[0], cur[1], text[cur[0]:cur[1]], cur[2]))
            cur = [start, end, label]
        else:
            cur[1] = end
    if cur:
        spans.append(Span(cur[0], cur[1], text[cur[0]:cur[1]], cur[2]))
    return spans


@dataclass
class RelationCandidate:
    sid: str
    marked_text: str
    drug: str
    effect: str
    label: int  # 1 = adverse-effect relation, 0 = none


def mark_pair(text: str, drug: Span, effect: Span) -> str:
    inserts = sorted(
        [(drug.start, "[DRUG] "), (drug.end, " [/DRUG]"), (effect.start, "[AE] "), (effect.end, " [/AE]")],
        # Inserted right-to-left; at equal offsets the opening marker is inserted first so
        # that the closing marker of the preceding entity ends up before it.
        key=lambda x: (x[0], not x[1].startswith(" [/")),
        reverse=True,
    )
    out = text
    for pos, tok in inserts:
        out = out[:pos] + tok + out[pos:]
    return out


def relation_candidates(
    sent: AdeSentence, drugs: list[Span] | None = None, effects: list[Span] | None = None
) -> list[RelationCandidate]:
    """All drug × effect candidates (gold spans for training, predicted spans at inference)."""
    drugs = sent.drugs if drugs is None else drugs
    effects = sent.effects if effects is None else effects
    seen: set[tuple[str, str]] = set()
    out = []
    for d in drugs:
        for e in effects:
            if not (d.end <= e.start or e.end <= d.start):
                continue  # overlapping spans cannot be marked cleanly
            key = (normalize_text(d.text), normalize_text(e.text))
            if key in seen:
                continue
            seen.add(key)
            out.append(
                RelationCandidate(
                    sid=sent.sid,
                    marked_text=mark_pair(sent.text, d, e),
                    drug=d.text,
                    effect=e.text,
                    label=int(key in sent.pairs),
                )
            )
    return out
