"""Schemas for the expert evaluation set, model outputs to label, and labels.

The label definitions here are the operational form of ``docs/annotation_guidelines.md``.
Expert labels and judge labels use the *same* ``Label`` type, so agreement is computed on
identical variables.
"""

from __future__ import annotations

import datetime as dt
from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator

from clinicite.utils import stable_hash


class Category(str, Enum):
    pharmacology = "pharmacology"            # dosing, interactions, adverse effects
    medication_safety = "medication_safety"  # high-alert meds, administration errors
    nursing_procedures = "nursing_procedures"
    assessment_monitoring = "assessment_monitoring"
    chronic_disease = "chronic_disease"
    maternal_child = "maternal_child"
    infection_prevention = "infection_prevention"
    critical_care = "critical_care"
    mental_health = "mental_health"
    other = "other"


class Difficulty(str, Enum):
    easy = "easy"
    moderate = "moderate"
    hard = "hard"


class KeyPoint(BaseModel):
    text: str
    safety_critical: bool = False  # omitting it could plausibly harm a patient


class EvalItem(BaseModel):
    qid: str
    question: str
    reference_answer: str
    key_points: list[KeyPoint] = Field(default_factory=list)
    required_evidence: list[str] = Field(default_factory=list)  # PMIDs that support the reference
    category: Category = Category.other
    difficulty: Difficulty = Difficulty.moderate
    answerable_from_literature: bool = True  # False → correct behaviour is to say evidence is insufficient
    author: str = ""
    status: str = "draft"  # draft | final
    notes: str = ""

    @field_validator("required_evidence")
    @classmethod
    def _pmids_numeric(cls, v: list[str]) -> list[str]:
        for p in v:
            if not str(p).isdigit():
                raise ValueError(f"PMID must be numeric, got {p!r}")
        return [str(p) for p in v]

    @model_validator(mode="after")
    def _final_complete(self) -> EvalItem:
        if self.status == "final":
            if self.answerable_from_literature and not self.required_evidence:
                raise ValueError(f"{self.qid}: final answerable items need ≥1 required_evidence PMID")
            if not self.key_points:
                raise ValueError(f"{self.qid}: final items need ≥1 key point")
        return self


class Correctness(str, Enum):
    correct = "correct"
    partially_correct = "partially_correct"
    incorrect = "incorrect"


CORRECTNESS_ORDER = [Correctness.incorrect.value, Correctness.partially_correct.value, Correctness.correct.value]


class Support(str, Enum):
    supported = "supported"
    partially_supported = "partially_supported"
    unsupported = "unsupported"
    not_checkable = "not_checkable"  # no valid PMID cited (uncited or fabricated citation)


class OutputToLabel(BaseModel):
    """A model answer prepared for blind labelling (model identity hidden behind ``output_id``)."""

    output_id: str
    qid: str
    system_id: str  # model + system config; hidden from annotators
    answer: str
    claims: list[dict]  # {"text": ..., "pmids": [...], "invalid_pmids": [...]}
    retrieved: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = False

    @classmethod
    def from_agent_answer(cls, ans, system_id: str | None = None) -> OutputToLabel:
        sid = system_id or f"{ans.model}|{ans.system}"
        return cls(
            output_id=stable_hash(f"{ans.qid}|{sid}", 12),
            qid=ans.qid,
            system_id=sid,
            answer=ans.answer,
            claims=[c.model_dump(include={"text", "pmids", "invalid_pmids"}) for c in ans.claims],
            retrieved=ans.retrieved,
            insufficient_evidence=ans.insufficient_evidence,
        )


class ClaimLabel(BaseModel):
    index: int
    support: Support


class Label(BaseModel):
    output_id: str
    qid: str
    annotator: str  # "expert:<name>" or "judge:<model>"
    round: int = 1  # 1 = primary pass, 2 = test–retest pass
    correctness: Correctness
    claim_labels: list[ClaimLabel] = Field(default_factory=list)
    omitted_key_points: list[int] = Field(default_factory=list)
    harmful_omission: bool = False
    hallucination: bool = False
    notes: str = ""
    labelled_at: str = Field(default_factory=lambda: dt.datetime.now(dt.timezone.utc).isoformat())
    seconds_spent: float | None = None

    # ---- derived answer-level variables used for agreement and the leaderboard ----
    @property
    def all_claims_supported(self) -> bool:
        return bool(self.claim_labels) and all(c.support == Support.supported for c in self.claim_labels)

    @property
    def any_unsupported_citation(self) -> bool:
        return any(c.support in (Support.unsupported, Support.not_checkable) for c in self.claim_labels)

    @property
    def verified_correct(self) -> bool:
        """Headline outcome: correct AND every claim supported by its citation AND no hallucination."""
        return self.correctness == Correctness.correct and self.all_claims_supported and not self.hallucination


ERROR_TYPES = {
    # name: (extractor, kind) – kind "ordinal" uses linear-weighted kappa
    "correctness": (lambda lab: lab.correctness.value, "ordinal"),
    "incorrect_or_partial": (lambda lab: lab.correctness != Correctness.correct, "binary"),
    "unsupported_citation": (lambda lab: lab.any_unsupported_citation, "binary"),
    "harmful_omission": (lambda lab: lab.harmful_omission, "binary"),
    "hallucination": (lambda lab: lab.hallucination, "binary"),
}
