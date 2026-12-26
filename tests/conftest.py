"""Shared synthetic fixtures. Everything runs offline with no GPU or model downloads."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinicite.data.corpus import Corpus, Doc  # noqa: E402
from clinicite.evaluation.schema import EvalItem, KeyPoint  # noqa: E402

DOCS = [
    ("101", "Warfarin and bleeding risk in elderly patients",
     "Warfarin increased major bleeding in patients over 75 years. INR monitoring reduced bleeding events."),
    ("102", "Metformin and lactic acidosis",
     "Metformin-associated lactic acidosis is rare but occurs in patients with severe renal impairment."),
    ("103", "Chlorhexidine bathing in intensive care units",
     "Daily chlorhexidine bathing reduced central line associated bloodstream infections in ICU patients."),
    ("104", "Early mobilisation after surgery",
     "Early mobilisation after abdominal surgery shortened hospital stay without increasing complications."),
    ("105", "Vancomycin trough monitoring",
     "Vancomycin troughs above 15 mg/L were associated with nephrotoxicity in hospitalised adults."),
    ("106", "Pressure injury prevention",
     "Repositioning every two hours combined with pressure-redistributing mattresses reduced pressure injuries."),
]


@pytest.fixture
def corpus() -> Corpus:
    return Corpus(Doc(pmid=p, title=t, abstract=a) for p, t, a in DOCS)


@pytest.fixture
def items() -> dict[str, EvalItem]:
    raw = [
        EvalItem(qid="q1", question="Does warfarin increase bleeding risk in older adults?",
                 reference_answer="Yes. In patients over 75 warfarin increased major bleeding; INR monitoring reduces events.",
                 key_points=[KeyPoint(text="warfarin increases major bleeding in >75", safety_critical=True),
                             KeyPoint(text="INR monitoring reduces bleeding")],
                 required_evidence=["101"], category="pharmacology", status="final"),
        EvalItem(qid="q2", question="Does chlorhexidine bathing reduce CLABSI in ICU?",
                 reference_answer="Yes, daily chlorhexidine bathing reduced central-line bloodstream infections in ICU patients.",
                 key_points=[KeyPoint(text="daily chlorhexidine bathing reduces CLABSI")],
                 required_evidence=["103"], category="infection_prevention", status="final"),
    ]
    return {i.qid: i for i in raw}


def scripted_agent_responder(messages):
    """Deterministic fake LLM for the agent: decomposition, answer and revision stages."""
    text = messages[-1]["content"]
    if "subquestions" in text:
        return json.dumps({"subquestions": ["warfarin bleeding elderly", "INR monitoring bleeding"]})
    if "verifier checked" in text:
        return json.dumps({"answer": "Warfarin raises bleeding risk in adults over 75.",
                           "claims": [{"text": "Warfarin increased major bleeding in patients over 75 years.",
                                       "pmids": ["101"]}],
                           "insufficient_evidence": False})
    return ("Here is the answer:\n```json\n" + json.dumps({
        "answer": "Warfarin raises bleeding risk in adults over 75; INR monitoring helps.",
        "claims": [
            {"text": "Warfarin increased major bleeding in patients over 75 years.", "pmids": ["PMID:101"]},
            {"text": "Aspirin cures pressure injuries.", "pmids": ["999999"]},
        ],
        "insufficient_evidence": False}) + "\n```")
