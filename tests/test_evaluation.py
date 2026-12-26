import datetime as dt
import json
import random

import pytest

from clinicite.evaluation.annotate import AnnotationSession
from clinicite.evaluation.judge_validation import (
    detection,
    reliability_verdict,
    to_markdown,
    validate_judge,
    wilson,
)
from clinicite.evaluation.judges import LLMJudge
from clinicite.evaluation.labels import compare, latest, load_labels, retest_agreement, save_labels
from clinicite.evaluation.leaderboard import build_leaderboard, paired_comparison
from clinicite.evaluation.leaderboard import to_markdown as lb_markdown
from clinicite.evaluation.schema import (
    ClaimLabel,
    Correctness,
    EvalItem,
    KeyPoint,
    Label,
    OutputToLabel,
    Support,
)
from clinicite.evaluation.validate_set import validate_eval_set
from clinicite.llm import ScriptedLLM

CATS = ["pharmacology", "infection_prevention", "nursing_procedures"]
SYSTEMS = {"qwen-7b|rag": 0.75, "llama-8b|rag": 0.55, "mistral-7b|rag": 0.35}


def _simulate(n_q=60, judge_noise=0.1, seed=0):
    """Synthetic benchmark: expert labels driven by system quality; judge = expert + noise."""
    rng = random.Random(seed)
    items = {f"q{i}": EvalItem(qid=f"q{i}", question=f"Question {i} about topic {i % 7}?",
                               reference_answer="A reference answer long enough to pass validation checks here.",
                               key_points=[KeyPoint(text="k1", safety_critical=True), KeyPoint(text="k2")],
                               required_evidence=["1"], category=CATS[i % 3], status="final")
             for i in range(n_q)}
    outputs, expert, judge = {}, {}, {}
    for sid, quality in SYSTEMS.items():
        for qid in items:
            oid = f"{qid}-{sid}"
            outputs[oid] = OutputToLabel(output_id=oid, qid=qid, system_id=sid, answer="answer " * rng.randint(5, 60),
                                         claims=[{"text": "c", "pmids": ["1"]}, {"text": "d", "pmids": ["1"]}])
            good = rng.random() < quality
            e = Label(output_id=oid, qid=qid, annotator="expert:juma",
                      correctness=Correctness.correct if good else rng.choice([Correctness.partially_correct, Correctness.incorrect]),
                      claim_labels=[ClaimLabel(index=i, support=Support.supported if (good or rng.random() < 0.5) else Support.unsupported) for i in range(2)],
                      harmful_omission=(not good) and rng.random() < 0.4,
                      hallucination=(not good) and rng.random() < 0.3)
            j = e.model_copy(deep=True)
            j.annotator = "judge:toy"
            if rng.random() < judge_noise:
                j.hallucination = not j.hallucination
            if rng.random() < judge_noise:
                j.correctness = Correctness.correct
            expert[oid], judge[oid] = e, j
    return items, outputs, expert, judge


def test_label_derivations():
    lab = Label(output_id="o", qid="q", annotator="x", correctness="correct",
                claim_labels=[ClaimLabel(index=0, support="supported")])
    assert lab.verified_correct and not lab.any_unsupported_citation
    lab.claim_labels.append(ClaimLabel(index=1, support="not_checkable"))
    assert not lab.verified_correct and lab.any_unsupported_citation


def test_final_item_requires_evidence():
    with pytest.raises(ValueError):
        EvalItem(qid="x", question="q", reference_answer="r", key_points=[KeyPoint(text="k")], status="final")
    with pytest.raises(ValueError):
        EvalItem(qid="x", question="q", reference_answer="r", required_evidence=["PMID12"])


def test_judge_validation_and_leaderboard():
    items, outputs, expert, judge = _simulate()
    rep = validate_judge(expert, judge, outputs, items, retest={"hallucination": {"kappa": 0.9}},
                         judge_family="qwen", n_boot=200)
    assert rep["n_outputs"] == 180
    assert rep["overall"]["unsupported_citation"]["kappa"] == pytest.approx(1.0)
    assert rep["verdicts"]["unsupported_citation"]["verdict"] == "reliable"
    assert rep["ranking"]["kendall_tau"] == pytest.approx(1.0)
    assert "self_preference" in rep["strata"]
    md = to_markdown(rep, "toy")
    assert "Judge validation" in md and "Kendall" in md

    rows = build_leaderboard(expert, outputs, n_boot=200)
    assert [r["system"] for r in rows] == list(SYSTEMS)
    lo, hi = rows[0]["verified_correct_ci95"]
    assert lo <= rows[0]["verified_correct"] <= hi
    cmp = paired_comparison(expert, outputs, "qwen-7b|rag", "mistral-7b|rag", n_boot=500)
    assert cmp["n"] == 60 and cmp["diff"] > 0
    assert "verified_correct" in lb_markdown(rows)


def test_noisy_judge_is_flagged():
    items, outputs, expert, judge = _simulate(judge_noise=0.6, seed=3)
    rep = validate_judge(expert, judge, outputs, items, n_boot=200)
    assert rep["verdicts"]["hallucination"]["verdict"] in {"unreliable", "use with caution"}
    assert reliability_verdict(0.7, (0.5, 0.85), ceiling=0.95) == "use with caution"
    assert reliability_verdict(0.7, (0.5, 0.85), ceiling=0.8) == "reliable"


def test_detection_and_wilson():
    d = detection([True, True, False, False], [True, False, False, True])
    assert d["sensitivity"] == 0.5 and d["specificity"] == 0.5
    lo, hi = wilson(8, 10)
    assert 0.44 < lo < 0.5 and 0.94 < hi < 0.98


def test_retest_and_annotation_session(tmp_path, items, corpus):
    outputs = {f"o{i}": OutputToLabel(output_id=f"o{i}", qid=["q1", "q2"][i % 2], system_id="m|rag",
                                      answer="a", claims=[{"text": "c", "pmids": ["101"]}]) for i in range(10)}
    path = tmp_path / "labels.jsonl"
    s1 = AnnotationSession(items, outputs, path, "expert:juma", corpus=corpus)
    assert s1.remaining == 10
    cur = s1.current()
    assert cur["evidence"]["101"]["title"].startswith("Warfarin") and "system_id" not in cur
    old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=20)).isoformat()
    while (cur := s1.current()) is not None:
        s1.submit(Label(output_id=cur["output_id"], qid=outputs[cur["output_id"]].qid, annotator="?",
                        correctness="correct", claim_labels=[ClaimLabel(index=0, support="supported")],
                        labelled_at=old))
    assert AnnotationSession(items, outputs, path, "expert:juma").remaining == 0  # resume

    with pytest.raises(RuntimeError):  # retest blocked if too soon
        AnnotationSession(items, outputs, path, "expert:juma", round_=2,
                          now=dt.datetime.fromisoformat(old) + dt.timedelta(days=3))
    s2 = AnnotationSession(items, outputs, path, "expert:juma", round_=2)
    assert s2.total == 2  # 20% of 10, stratified over 2 categories
    while (cur := s2.current()) is not None:
        s2.submit(Label(output_id=cur["output_id"], qid=outputs[cur["output_id"]].qid, annotator="?",
                        correctness="correct", claim_labels=[ClaimLabel(index=0, support="supported")]))
    rep = retest_agreement(load_labels(path), "expert:juma", n_boot=100)
    assert rep["_gap_ok"]["ok"] and rep["correctness"]["percent_agreement"] == 1.0


def test_llm_judge_with_rules(items, corpus):
    def responder(msgs):
        p = msgs[-1]["content"]
        if "grading an answer" in p:
            return json.dumps({"rationale": "ok", "verdict": "partially_correct"})
        if "verify citations" in p:
            return json.dumps({"verdict": "supported" if "Warfarin" in p.split("Claim:")[1] else "unsupported"})
        if "Key points" in p:
            return json.dumps({"missing": [1]})
        return json.dumps({"hallucination": False, "hallucinated_statements": []})

    judge = LLMJudge(ScriptedLLM(responder, name="judge-llm"), corpus)
    out = OutputToLabel(output_id="o1", qid="q1", system_id="m|rag", answer="Warfarin raises bleeding.",
                        retrieved=["101"],
                        claims=[{"text": "Warfarin increased major bleeding.", "pmids": ["101"]},
                                {"text": "Something else.", "pmids": []}])
    lab = judge.label(items["q1"], out)
    assert lab.correctness == Correctness.partially_correct
    assert [c.support for c in lab.claim_labels] == [Support.supported, Support.not_checkable]
    assert lab.omitted_key_points == [0] and lab.harmful_omission  # key point 1 is safety-critical
    assert not lab.hallucination
    out.claims[0]["invalid_pmids"] = ["999"]
    assert judge.judge_hallucination(out)  # fabricated citation → rule-based hallucination


def test_compare_and_io(tmp_path):
    a = Label(output_id="o", qid="q", annotator="e", correctness="correct")
    save_labels(tmp_path / "l.jsonl", [a])
    assert latest(load_labels(tmp_path / "l.jsonl"))["o"].correctness == Correctness.correct
    assert compare({"o": a}, {"o": a}, n_boot=10)["_n_shared_outputs"]["n"] == 1


def test_validate_set(items, corpus):
    dup = items["q1"].model_copy(update={"qid": "q3"})
    rep = validate_eval_set(list(items.values()) + [dup], corpus,
                            external_questions=["Does chlorhexidine bathing reduce CLABSI in the ICU?"])
    assert any("near-duplicate" in w for w in rep["warnings"])
    assert any("public benchmark" in w for w in rep["warnings"])
    assert rep["stats"]["n_final"] == 3 and not rep["errors"]
