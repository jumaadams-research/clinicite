"""Loading, aligning and summarising labels from experts and judges."""

from __future__ import annotations

import datetime as dt
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

from clinicite.evaluation.agreement import agreement_report
from clinicite.evaluation.schema import (
    CORRECTNESS_ORDER,
    ERROR_TYPES,
    EvalItem,
    Label,
    OutputToLabel,
    Support,
)
from clinicite.utils import read_jsonl, write_jsonl


def load_items(path: str | Path) -> dict[str, EvalItem]:
    return {r["qid"]: EvalItem(**r) for r in read_jsonl(path)}


def load_outputs(path: str | Path) -> dict[str, OutputToLabel]:
    return {r["output_id"]: OutputToLabel(**r) for r in read_jsonl(path)}


def load_labels(path: str | Path) -> list[Label]:
    return [Label(**r) for r in read_jsonl(path)]


def save_labels(path: str | Path, labels: Iterable[Label], append: bool = True) -> None:
    write_jsonl(path, (lab.model_dump(mode="json") for lab in labels), append=append)


def latest(labels: Iterable[Label], annotator: str | None = None, round_: int | None = None) -> dict[str, Label]:
    """One label per output_id (the most recent), optionally filtered."""
    out: dict[str, Label] = {}
    for lab in sorted(labels, key=lambda x: x.labelled_at):
        if annotator is not None and lab.annotator != annotator:
            continue
        if round_ is not None and lab.round != round_:
            continue
        out[lab.output_id] = lab
    return out


def compare(
    a: dict[str, Label],
    b: dict[str, Label],
    n_boot: int = 2000,
    seed: int = 0,
    include_claims: bool = True,
) -> dict[str, dict]:
    """Agreement per error type between two label sets (aligned on output_id)."""
    shared = sorted(set(a) & set(b))
    report: dict[str, dict] = {"_n_shared_outputs": {"n": len(shared)}}
    if not shared:
        return report
    for name, (fn, kind) in ERROR_TYPES.items():
        xa = [fn(a[o]) for o in shared]
        xb = [fn(b[o]) for o in shared]
        if kind == "ordinal":
            report[name] = agreement_report(xa, xb, labels=CORRECTNESS_ORDER, ordinal=True,
                                            n_boot=n_boot, seed=seed)
        else:
            report[name] = agreement_report(xa, xb, labels=[False, True], n_boot=n_boot, seed=seed)
    if include_claims:
        ca, cb, groups = [], [], []
        for o in shared:
            la = {c.index: c.support.value for c in a[o].claim_labels}
            lb = {c.index: c.support.value for c in b[o].claim_labels}
            for i in sorted(set(la) & set(lb)):
                ca.append(la[i])
                cb.append(lb[i])
                groups.append(o)
        if ca:
            report["claim_support"] = agreement_report(
                ca, cb, labels=[s.value for s in Support], groups=groups, n_boot=n_boot, seed=seed)
            report["claim_supported_binary"] = agreement_report(
                [x == "supported" for x in ca], [x == "supported" for x in cb],
                labels=[False, True], groups=groups, n_boot=n_boot, seed=seed)
    return report


# ------------------------------------------------------------------ test–retest
def select_retest_subset(
    round1: dict[str, Label],
    outputs: dict[str, OutputToLabel],
    items: dict[str, EvalItem],
    fraction: float = 0.2,
    seed: int = 2026,
) -> list[str]:
    """Stratified (by question category) random subset of labelled outputs for round 2."""
    by_cat: dict[str, list[str]] = defaultdict(list)
    for oid in sorted(round1):
        by_cat[items[outputs[oid].qid].category.value].append(oid)
    rng = random.Random(seed)
    chosen: list[str] = []
    for _cat, oids in sorted(by_cat.items()):
        rng.shuffle(oids)
        chosen += oids[: max(1, round(len(oids) * fraction))]
    rng.shuffle(chosen)  # new presentation order
    return chosen


def retest_gap_days(round1: dict[str, Label], round2: dict[str, Label]) -> dict[str, float]:
    gaps = []
    for oid in set(round1) & set(round2):
        t1 = dt.datetime.fromisoformat(round1[oid].labelled_at)
        t2 = dt.datetime.fromisoformat(round2[oid].labelled_at)
        gaps.append((t2 - t1).total_seconds() / 86400)
    if not gaps:
        return {"n": 0}
    return {"n": len(gaps), "min_days": min(gaps), "median_days": sorted(gaps)[len(gaps) // 2]}


def retest_agreement(labels: Sequence[Label], annotator: str, min_gap_days: float = 14, **kw) -> dict:
    r1 = latest(labels, annotator, 1)
    r2 = latest(labels, annotator, 2)
    gap = retest_gap_days(r1, r2)
    rep = compare(r1, r2, **kw)
    rep["_gap"] = gap
    rep["_gap_ok"] = {"ok": gap.get("n", 0) > 0 and gap["min_days"] >= min_gap_days,
                      "required_days": min_gap_days}
    return rep
