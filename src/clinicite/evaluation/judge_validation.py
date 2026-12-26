"""Can the automated judge be trusted? Validate it against expert labels.

Reported per error type:
  * agreement (kappa + CI, AC1, raw agreement) with the expert;
  * error-detection sensitivity / specificity / PPV with Wilson CIs (a judge that misses
    harmful omissions is dangerous even if its kappa looks fine);
  * rate bias: does the judge over- or under-count errors relative to the expert;
  * the expert's own test–retest kappa as a ceiling: a judge cannot be expected to agree with
    the expert more than the expert agrees with herself/himself;
  * stratified kappa by question category, by evaluated system, by answer length and by
    self-preference (judge family == evaluated model family) to show *where* it is unreliable;
  * whether ranking systems with the judge reproduces the expert ranking (Kendall's tau).
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Callable

import numpy as np
from scipy import stats

from clinicite.evaluation.agreement import agreement_report
from clinicite.evaluation.labels import compare
from clinicite.evaluation.schema import (
    CORRECTNESS_ORDER,
    ERROR_TYPES,
    EvalItem,
    Label,
    OutputToLabel,
)

MIN_STRATUM_N = 15


def model_family(name: str) -> str:
    """'judge:Qwen/Qwen2.5-7B-Instruct' or 'qwen2.5-7b|rag' → 'qwen' (leading letters of the model name)."""
    base = name.split("|")[0].split(":")[-1].split("/")[-1].lower()
    m = re.match(r"[a-z]+", base)
    return m.group(0) if m else base


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def detection(expert: list[bool], judge: list[bool]) -> dict:
    e, j = np.asarray(expert, bool), np.asarray(judge, bool)
    tp, fn = int(np.sum(e & j)), int(np.sum(e & ~j))
    tn, fp = int(np.sum(~e & ~j)), int(np.sum(~e & j))
    return {
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"), "sensitivity_ci95": wilson(tp, tp + fn),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"), "specificity_ci95": wilson(tn, tn + fp),
        "ppv": tp / (tp + fp) if tp + fp else float("nan"),
        "expert_rate": float(e.mean()) if len(e) else float("nan"),
        "judge_rate": float(j.mean()) if len(j) else float("nan"),
        "rate_bias": float(j.mean() - e.mean()) if len(e) else float("nan"),
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
    }


def reliability_verdict(kappa: float, ci: tuple[float, float], ceiling: float | None = None) -> str:
    if kappa != kappa:
        return "insufficient data"
    if kappa < 0.4 or ci[0] < 0.2:
        return "unreliable"
    if kappa >= 0.6 and ci[0] >= 0.4 and (ceiling is None or ceiling != ceiling or kappa >= 0.8 * ceiling):
        return "reliable"
    return "use with caution"


def _length_bucket(out: OutputToLabel, cuts: tuple[float, float]) -> str:
    n = len(out.answer.split()) + sum(len(c["text"].split()) for c in out.claims)
    return "short" if n <= cuts[0] else "long" if n > cuts[1] else "medium"


def validate_judge(
    expert: dict[str, Label],
    judge: dict[str, Label],
    outputs: dict[str, OutputToLabel],
    items: dict[str, EvalItem],
    retest: dict | None = None,
    judge_family: str | None = None,
    family_of: Callable[[str], str] | None = None,
    n_boot: int = 2000,
) -> dict:
    family_of = family_of or model_family
    shared = sorted(set(expert) & set(judge))
    report: dict = {"n_outputs": len(shared), "overall": compare(expert, judge, n_boot=n_boot)}

    # Detection quality for binary error types (expert = reference standard).
    report["detection"] = {}
    for name, (fn, kind) in ERROR_TYPES.items():
        if kind == "binary":
            report["detection"][name] = detection([fn(expert[o]) for o in shared], [fn(judge[o]) for o in shared])

    # Stratified agreement: where is the judge unreliable?
    lengths = [len(outputs[o].answer.split()) + sum(len(c["text"].split()) for c in outputs[o].claims) for o in shared]
    cuts = tuple(np.quantile(lengths, [1 / 3, 2 / 3])) if lengths else (0, 0)
    strat_fns = {
        "category": lambda o: items[outputs[o].qid].category.value,
        "system": lambda o: outputs[o].system_id,
        "answer_length": lambda o: _length_bucket(outputs[o], cuts),
        "has_safety_critical_point": lambda o: str(any(k.safety_critical for k in items[outputs[o].qid].key_points)),
    }
    if judge_family:
        strat_fns["self_preference"] = lambda o: (
            "same_family" if family_of(outputs[o].system_id) == family_of(judge_family) else "other_family")
    strata: dict = {}
    for sname, sfn in strat_fns.items():
        groups: dict[str, list[str]] = defaultdict(list)
        for o in shared:
            groups[sfn(o)].append(o)
        strata[sname] = {}
        for g, oids in sorted(groups.items()):
            row = {"n": len(oids)}
            for name, (fn, kind) in ERROR_TYPES.items():
                if len(oids) < MIN_STRATUM_N:
                    row[name] = None
                    continue
                labels = CORRECTNESS_ORDER if kind == "ordinal" else [False, True]
                r = agreement_report([fn(expert[o]) for o in oids], [fn(judge[o]) for o in oids],
                                     labels=labels, ordinal=kind == "ordinal", n_boot=min(n_boot, 500))
                row[name] = {"kappa": r["kappa"], "ci95": r["kappa_ci95"], "ac1": r["gwet_ac1"]}
            strata[sname][g] = row
    report["strata"] = strata

    # Does the judge reproduce the expert's system ranking?
    by_sys: dict[str, list[str]] = defaultdict(list)
    for o in shared:
        by_sys[outputs[o].system_id].append(o)
    systems = sorted(by_sys)
    e_rate = [np.mean([expert[o].verified_correct for o in by_sys[s]]) for s in systems]
    j_rate = [np.mean([judge[o].verified_correct for o in by_sys[s]]) for s in systems]
    tau = stats.kendalltau(e_rate, j_rate).statistic if len(systems) >= 3 else float("nan")
    report["ranking"] = {
        "systems": systems,
        "expert_verified_correct": [float(x) for x in e_rate],
        "judge_verified_correct": [float(x) for x in j_rate],
        "kendall_tau": float(tau),
    }

    # Verdicts, with the expert's own test–retest reliability as the ceiling.
    verdicts = {}
    for name in list(ERROR_TYPES) + ["claim_support"]:
        r = report["overall"].get(name)
        if not r:
            continue
        ceiling = retest.get(name, {}).get("kappa") if retest else None
        unreliable_regions = [
            f"{s}={g}" for s, rows in strata.items() for g, row in rows.items()
            if row.get(name) and row[name]["kappa"] == row[name]["kappa"] and row[name]["kappa"] < 0.4
        ]
        verdicts[name] = {
            "kappa": r["kappa"], "ci95": r["kappa_ci95"], "expert_retest_kappa": ceiling,
            "verdict": reliability_verdict(r["kappa"], r["kappa_ci95"], ceiling),
            "unreliable_regions": unreliable_regions,
        }
    report["verdicts"] = verdicts
    return report


def _f(x, nd=2) -> str:
    return "—" if x is None or (isinstance(x, float) and x != x) else f"{x:.{nd}f}"


def to_markdown(report: dict, judge_name: str = "judge") -> str:
    lines = [f"## Judge validation: {judge_name}", "", f"Outputs labelled by both expert and judge: **{report['n_outputs']}**", "",
             "| Error type | κ (95% CI) | AC1 | Raw agreement | Expert test–retest κ | Verdict |",
             "|---|---|---|---|---|---|"]
    for name, v in report["verdicts"].items():
        o = report["overall"][name]
        lines.append(f"| {name} | {_f(v['kappa'])} ({_f(v['ci95'][0])}–{_f(v['ci95'][1])}) | {_f(o['gwet_ac1'])} | "
                     f"{_f(o['percent_agreement'])} | {_f(v['expert_retest_kappa'])} | **{v['verdict']}** |")
    lines += ["", "### Error detection (expert = reference)", "",
              "| Error type | Sensitivity (95% CI) | Specificity (95% CI) | PPV | Expert rate | Judge rate |",
              "|---|---|---|---|---|---|"]
    for name, d in report["detection"].items():
        lines.append(f"| {name} | {_f(d['sensitivity'])} ({_f(d['sensitivity_ci95'][0])}–{_f(d['sensitivity_ci95'][1])}) | "
                     f"{_f(d['specificity'])} ({_f(d['specificity_ci95'][0])}–{_f(d['specificity_ci95'][1])}) | "
                     f"{_f(d['ppv'])} | {_f(d['expert_rate'])} | {_f(d['judge_rate'])} |")
    lines += ["", "### Where the judge is unreliable (stratum κ < 0.4)", ""]
    any_region = False
    for name, v in report["verdicts"].items():
        if v["unreliable_regions"]:
            any_region = True
            lines.append(f"- **{name}**: " + ", ".join(v["unreliable_regions"]))
    if not any_region:
        lines.append(f"- No stratum with n ≥ {MIN_STRATUM_N} fell below κ = 0.4.")
    rk = report["ranking"]
    lines += ["", f"### System ranking agreement: Kendall τ = {_f(rk['kendall_tau'])}", ""]
    return "\n".join(lines)
