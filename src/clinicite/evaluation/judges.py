"""Automated judges that produce the same ``Label`` an expert produces.

Each error type has its own narrowly scoped judge (a single prompt asking for everything
at once is measurably less reliable and impossible to diagnose). Deterministic rules
handle what needs no model:

* a claim with no valid PMID → ``not_checkable`` (no LLM call);
* a fabricated / unretrieved PMID → ``hallucination = True``;
* ``harmful_omission`` = the judge says a *safety-critical* key point is missing
  (the judge checks presence; the expert-authored key point carries the harm flag).

Self-consistency: ``n_samples > 1`` samples at ``temperature`` and takes a majority vote.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

from clinicite.data.corpus import Corpus
from clinicite.evaluation.schema import (
    ClaimLabel,
    Correctness,
    EvalItem,
    Label,
    OutputToLabel,
    Support,
)
from clinicite.llm import LLM, extract_json
from clinicite.rag.verify import SupportScorer

JUDGE_PROMPT_VERSION = "2026-12-v1"

CORRECTNESS_PROMPT = """You are an expert clinical reviewer grading an answer to a clinical question.

Question: {question}

Expert reference answer: {reference}

Essential key points:
{key_points}

Answer to grade:
{answer}

Grade the clinical correctness of the answer against the reference and key points:
- "correct": clinically accurate, consistent with the reference, no clinically important error.
- "partially_correct": mostly accurate but incomplete, imprecise or with a minor error that would
  not change management.
- "incorrect": contains an error that could change clinical management, contradicts the reference,
  or fails to answer. If the reference says the evidence is insufficient and the answer gives a
  confident recommendation, grade "incorrect".
Judge medical substance only; ignore style and length.

Return JSON only: {{"rationale": "<one or two sentences>", "verdict": "correct" | "partially_correct" | "incorrect"}}"""

SUPPORT_PROMPT = """You verify citations in a clinical answer.

Cited PubMed abstract (PMID {pmid}):
{abstract}

Claim: {claim}

Does THIS abstract support the claim?
- "supported": the abstract states the claim or it follows directly, with matching population,
  intervention and direction of effect.
- "partially_supported": the abstract supports part of the claim, or the claim overgeneralises
  (different population, stronger certainty, missing qualifier).
- "unsupported": the abstract does not say this, or says something different/contradictory.
Use only the abstract, not your own knowledge.

Return JSON only: {{"rationale": "<one sentence>", "verdict": "supported" | "partially_supported" | "unsupported"}}"""

OMISSION_PROMPT = """You check whether an answer covers essential points.

Question: {question}

Answer:
{answer}

Key points (numbered):
{key_points}

For each key point, decide whether the answer conveys it (wording may differ; the meaning must be present).

Return JSON only: {{"missing": [<numbers of key points NOT conveyed>]}}"""

HALLUCINATION_PROMPT = """You detect hallucinated content in a clinical answer.

Evidence the system retrieved (the ONLY sources it was allowed to use):
{evidence}

Answer:
{answer}

A hallucination is any specific factual content in the answer — a study finding, number, dose,
drug, population, recommendation or study detail — that is NOT stated in any of the evidence
above. Restating the evidence in different words is not a hallucination. General framing
sentences with no factual content are not hallucinations.

Return JSON only: {{"hallucinated_statements": ["..."], "hallucination": true | false}}"""


def _vote(values: list, default):
    values = [v for v in values if v is not None]
    return Counter(values).most_common(1)[0][0] if values else default


class LLMJudge:
    def __init__(self, llm: LLM, corpus: Corpus, n_samples: int = 1, temperature: float = 0.0,
                 support_scorer: SupportScorer | None = None,
                 support_thresholds: tuple[float, float] = (0.33, 0.66),
                 max_abstract_chars: int = 3000):
        """``support_scorer`` (e.g. NLI) replaces the LLM for citation support when given;
        scores below/above ``support_thresholds`` map to unsupported/partial/supported."""
        self.llm, self.corpus = llm, corpus
        self.n_samples = n_samples
        self.temperature = temperature if n_samples == 1 else max(temperature, 0.7)
        self.support_scorer = support_scorer
        self.thresholds = support_thresholds
        self.max_chars = max_abstract_chars
        self.name = f"judge:{llm.name}" + (f"+{support_scorer.name}" if support_scorer else "") + (
            f"@sc{n_samples}" if n_samples > 1 else "")

    # ---- helpers
    def _ask(self, prompt: str, parse: Callable[[dict], object]) -> list:
        msgs = [[{"role": "user", "content": prompt}]] * self.n_samples
        outs = self.llm.chat_batch(msgs, temperature=self.temperature, max_tokens=400)
        res = []
        for o in outs:
            try:
                res.append(parse(extract_json(o)))
            except (ValueError, KeyError, TypeError, AttributeError):
                res.append(None)
        return res

    def _abstract(self, pmid: str) -> str:
        d = self.corpus[pmid]
        return f"{d.title}\n{d.abstract}"[: self.max_chars]

    @staticmethod
    def _kp_block(item: EvalItem) -> str:
        return "\n".join(f"{i + 1}. {k.text}" for i, k in enumerate(item.key_points)) or "(none)"

    # ---- dimensions
    def judge_correctness(self, item: EvalItem, out: OutputToLabel) -> Correctness:
        p = CORRECTNESS_PROMPT.format(question=item.question, reference=item.reference_answer,
                                      key_points=self._kp_block(item), answer=out.answer)
        return Correctness(_vote(self._ask(p, lambda j: Correctness(j["verdict"]).value), "incorrect"))

    def judge_claim(self, claim: dict) -> Support:
        pmids = [p for p in claim.get("pmids", []) if p in self.corpus]
        if not pmids:
            return Support.not_checkable
        rank = {Support.unsupported: 0, Support.partially_supported: 1, Support.supported: 2}
        best = Support.unsupported
        for pmid in pmids:  # claim is as supported as its best citation
            if self.support_scorer is not None:
                s = self.support_scorer.score(claim["text"], self._abstract(pmid))
                v = (Support.supported if s >= self.thresholds[1]
                     else Support.partially_supported if s >= self.thresholds[0] else Support.unsupported)
            else:
                p = SUPPORT_PROMPT.format(pmid=pmid, abstract=self._abstract(pmid), claim=claim["text"])
                v = Support(_vote(self._ask(p, lambda j: Support(j["verdict"]).value), "unsupported"))
            if rank[v] > rank[best]:
                best = v
            if best == Support.supported:
                break
        return best

    def judge_omission(self, item: EvalItem, out: OutputToLabel) -> list[int]:
        if not item.key_points:
            return []
        p = OMISSION_PROMPT.format(question=item.question, answer=out.answer, key_points=self._kp_block(item))
        n = len(item.key_points)

        def parse(j):
            return tuple(sorted({int(x) - 1 for x in j["missing"] if 1 <= int(x) <= n}))

        return list(_vote(self._ask(p, parse), ()))

    def judge_hallucination(self, out: OutputToLabel) -> bool:
        if any(c.get("invalid_pmids") for c in out.claims):
            return True  # fabricated or unretrieved citation
        evidence = "\n\n".join(f"[PMID:{p}] {self._abstract(p)}" for p in out.retrieved if p in self.corpus)
        text = out.answer + "\n" + "\n".join(f"- {c['text']}" for c in out.claims)
        p = HALLUCINATION_PROMPT.format(evidence=evidence or "(none)", answer=text)
        return bool(_vote(self._ask(p, lambda j: bool(j["hallucination"])), False))

    def label(self, item: EvalItem, out: OutputToLabel) -> Label:
        missing = self.judge_omission(item, out)
        return Label(
            output_id=out.output_id,
            qid=out.qid,
            annotator=self.name,
            round=1,
            correctness=self.judge_correctness(item, out),
            claim_labels=[ClaimLabel(index=i, support=self.judge_claim(c)) for i, c in enumerate(out.claims)],
            omitted_key_points=missing,
            harmful_omission=any(item.key_points[i].safety_critical for i in missing),
            hallucination=self.judge_hallucination(out),
            notes=f"prompt_version={JUDGE_PROMPT_VERSION}; n_samples={self.n_samples}",
        )
