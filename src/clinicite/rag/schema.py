"""Typed records shared by the agent, the evaluation set, the judges and the app."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Claim(BaseModel):
    text: str
    pmids: list[str] = Field(default_factory=list)
    # Filled by the agent's verifier (0–1, max over cited abstracts); None if not verified.
    support_score: float | None = None
    invalid_pmids: list[str] = Field(default_factory=list)  # cited but never retrieved


class AgentAnswer(BaseModel):
    qid: str | None = None
    question: str
    model: str
    system: str = "agentic_rag"
    answer: str
    claims: list[Claim] = Field(default_factory=list)
    insufficient_evidence: bool = False
    subquestions: list[str] = Field(default_factory=list)
    retrieved: list[str] = Field(default_factory=list)  # PMIDs shown to the model, in order
    revision_rounds: int = 0
    parse_ok: bool = True
    trace: dict[str, Any] = Field(default_factory=dict)

    @property
    def cited_pmids(self) -> list[str]:
        return sorted({p for c in self.claims for p in c.pmids})

    def citation_report(self) -> dict:
        n = len(self.claims)
        return {
            "n_claims": n,
            "uncited_claims": sum(not c.pmids for c in self.claims),
            "invalid_citations": sum(len(c.invalid_pmids) for c in self.claims),
            "mean_support": (sum(c.support_score for c in self.claims if c.support_score is not None)
                             / max(sum(c.support_score is not None for c in self.claims), 1)),
        }
