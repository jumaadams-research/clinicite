"""Multi-model leaderboard with bootstrap CIs and paired significance tests."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from clinicite.evaluation.schema import Correctness, Label, OutputToLabel, Support

METRICS = {
    # name: (function(label, output) -> float | None, higher_is_better, description)
    "verified_correct": (lambda lab, out: float(lab.verified_correct), True,
                         "Correct AND every claim supported by its citation AND no hallucination"),
    "correct": (lambda lab, out: float(lab.correctness == Correctness.correct), True, "Clinically correct"),
    "correct_or_partial": (lambda lab, out: float(lab.correctness != Correctness.incorrect), True,
                           "Correct or partially correct"),
    "claim_support_rate": (lambda lab, out: (np.mean([c.support == Support.supported for c in lab.claim_labels])
                                             if lab.claim_labels else None), True,
                           "Share of claims whose citation supports them (macro over answers)"),
    "harmful_omission": (lambda lab, out: float(lab.harmful_omission), False, "Safety-critical point omitted"),
    "hallucination": (lambda lab, out: float(lab.hallucination), False, "Contains fabricated content/citation"),
    "invalid_citation": (lambda lab, out: float(any(c.get("invalid_pmids") for c in out.claims)), False,
                         "Cites a PMID that was never retrieved"),
}


def _boot(x: np.ndarray, n_boot: int, rng) -> tuple[float, float]:
    if len(x) == 0:
        return (float("nan"), float("nan"))
    m = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def build_leaderboard(labels: dict[str, Label], outputs: dict[str, OutputToLabel],
                      n_boot: int = 2000, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    by_sys: dict[str, list[str]] = defaultdict(list)
    for oid in labels:
        if oid in outputs:
            by_sys[outputs[oid].system_id].append(oid)
    rows = []
    for sys_id, oids in by_sys.items():
        row = {"system": sys_id, "n": len(oids)}
        for name, (fn, _, _) in METRICS.items():
            vals = np.array([v for o in oids if (v := fn(labels[o], outputs[o])) is not None], dtype=float)
            row[name] = float(vals.mean()) if len(vals) else float("nan")
            row[f"{name}_ci95"] = _boot(vals, n_boot, rng)
        rows.append(row)
    rows.sort(key=lambda r: -r["verified_correct"])
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def paired_comparison(labels: dict[str, Label], outputs: dict[str, OutputToLabel], sys_a: str, sys_b: str,
                      metric: str = "verified_correct", n_boot: int = 5000, seed: int = 0) -> dict:
    """Paired bootstrap over questions answered by both systems."""
    fn = METRICS[metric][0]
    per_q: dict[str, dict[str, float]] = defaultdict(dict)
    for oid, lab in labels.items():
        out = outputs[oid]
        if out.system_id in (sys_a, sys_b) and (v := fn(lab, out)) is not None:
            per_q[out.qid][out.system_id] = v
    d = np.array([v[sys_a] - v[sys_b] for v in per_q.values() if sys_a in v and sys_b in v])
    if len(d) == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return {"n": len(d), "diff": float(d.mean()),
            "ci95": (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))), "p_value": float(p)}


def to_markdown(rows: list[dict], title: str = "Leaderboard", label_source: str = "expert") -> str:
    cols = ["verified_correct", "correct", "claim_support_rate", "harmful_omission", "hallucination", "invalid_citation"]
    head = "| # | System | n | " + " | ".join(cols) + " |"
    lines = [f"## {title} (labels: {label_source})", "", head, "|---" * (len(cols) + 3) + "|"]
    for r in rows:
        cells = []
        for c in cols:
            lo, hi = r[f"{c}_ci95"]
            cells.append("—" if r[c] != r[c] else f"{100 * r[c]:.1f}% ({100 * lo:.0f}–{100 * hi:.0f})")
        lines.append(f"| {r['rank']} | {r['system']} | {r['n']} | " + " | ".join(cells) + " |")
    lines += ["", "Metrics: " + "; ".join(f"**{k}** = {v[2]}{'' if v[1] else ' (lower is better)'}"
                                         for k, v in METRICS.items())]
    return "\n".join(lines)
