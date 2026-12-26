"""Blind annotation session logic (UI-agnostic; the Gradio app is a thin wrapper).

* Outputs are shown in a seeded random order, without the model name.
* Labels are appended to JSONL after every item, so a session can stop and resume.
* Round 2 (test–retest) uses a stratified 20% subset in a fresh order and refuses to start
  until ``min_gap_days`` have passed since the round-1 label of each item.
"""

from __future__ import annotations

import datetime as dt
import random
from pathlib import Path

from clinicite.data.corpus import Corpus
from clinicite.evaluation.labels import latest, load_labels, save_labels, select_retest_subset
from clinicite.evaluation.schema import EvalItem, Label, OutputToLabel


class AnnotationSession:
    def __init__(self, items: dict[str, EvalItem], outputs: dict[str, OutputToLabel], labels_path: str | Path,
                 annotator: str, round_: int = 1, seed: int = 7, corpus: Corpus | None = None,
                 retest_fraction: float = 0.2, min_gap_days: float = 14, now: dt.datetime | None = None):
        self.items, self.outputs, self.corpus = items, outputs, corpus
        self.labels_path, self.annotator, self.round = Path(labels_path), annotator, round_
        existing = load_labels(self.labels_path) if self.labels_path.exists() else []
        done = latest(existing, annotator, round_)
        if round_ == 1:
            order = sorted(outputs)
            random.Random(seed).shuffle(order)
        else:
            r1 = latest(existing, annotator, 1)
            order = select_retest_subset(r1, outputs, items, retest_fraction, seed)
            now = now or dt.datetime.now(dt.timezone.utc)
            too_early = [o for o in order
                         if (now - dt.datetime.fromisoformat(r1[o].labelled_at)).days < min_gap_days]
            if too_early:
                raise RuntimeError(f"{len(too_early)} retest items were labelled < {min_gap_days} days ago; "
                                   "wait before starting round 2.")
        self.queue = [o for o in order if o not in done]
        self.total = len(order)

    @property
    def remaining(self) -> int:
        return len(self.queue)

    def current(self) -> dict | None:
        if not self.queue:
            return None
        out = self.outputs[self.queue[0]]
        item = self.items[out.qid]
        evidence = {}
        if self.corpus is not None:
            for c in out.claims:
                for p in c.get("pmids", []):
                    if p in self.corpus:
                        d = self.corpus[p]
                        evidence[p] = {"title": d.title, "abstract": d.abstract, "url": d.url}
        return {
            "position": self.total - self.remaining + 1,
            "total": self.total,
            "output_id": out.output_id,
            "question": item.question,
            "reference_answer": item.reference_answer,
            "key_points": [k.model_dump() for k in item.key_points],
            "answer": out.answer,
            "claims": out.claims,
            "evidence": evidence,
            "insufficient_evidence": out.insufficient_evidence,
        }

    def submit(self, label: Label) -> None:
        if not self.queue or label.output_id != self.queue[0]:
            raise ValueError("label does not match the current item")
        label.annotator, label.round = self.annotator, self.round
        save_labels(self.labels_path, [label], append=True)
        self.queue.pop(0)

    def skip(self) -> None:
        if self.queue:
            self.queue.append(self.queue.pop(0))
