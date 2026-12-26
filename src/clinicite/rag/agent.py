"""Agentic RAG that must cite a PMID for every claim.

Pipeline (each stage is batched across questions so vLLM can generate in parallel):

    decompose → retrieve per sub-question → merge evidence → answer with claim-level PMIDs
    → validate PMIDs (must be in the retrieved set) → verify support → revise flagged claims

Ablations are switches on ``AgentConfig``: ``decompose=False`` (single-query RAG),
``verify=False`` (no self-check), ``closed_book=True`` (no retrieval).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Protocol

from clinicite.llm import LLM, extract_json
from clinicite.rag import prompts as P
from clinicite.rag.schema import AgentAnswer, Claim
from clinicite.rag.verify import SupportScorer
from clinicite.retrieval.hybrid import Hit

_PMID = re.compile(r"\d{1,9}")


class Searcher(Protocol):
    def search(self, query: str, k: int = 10) -> list[Hit]: ...


@dataclass
class AgentConfig:
    decompose: bool = True
    max_subquestions: int = 3
    k_per_query: int = 6
    max_docs: int = 8
    max_abstract_chars: int = 1800
    verify: bool = True
    support_threshold: float = 0.5
    max_revisions: int = 1
    closed_book: bool = False
    temperature: float = 0.0
    max_tokens: int = 1200


def normalise_pmids(raw) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (str, int)):
        raw = [raw]
    out = []
    for item in raw:
        out += _PMID.findall(str(item))
    return list(dict.fromkeys(out))


def merge_hits(hit_lists: Sequence[list[Hit]], max_docs: int) -> list[Hit]:
    """Round-robin interleave so every sub-question contributes its best evidence."""
    seen, merged = set(), []
    depth = max((len(h) for h in hit_lists), default=0)
    for i in range(depth):
        for hits in hit_lists:
            if i < len(hits) and hits[i].pmid not in seen:
                seen.add(hits[i].pmid)
                merged.append(hits[i])
                if len(merged) >= max_docs:
                    return merged
    return merged


class CitingAgent:
    def __init__(self, llm: LLM, searcher: Searcher | None, scorer: SupportScorer | None = None,
                 config: AgentConfig | None = None):
        self.llm, self.searcher, self.scorer = llm, searcher, scorer
        self.cfg = config or AgentConfig()
        if not self.cfg.closed_book and searcher is None:
            raise ValueError("A searcher is required unless closed_book=True")

    @property
    def system_name(self) -> str:
        if self.cfg.closed_book:
            return "closed_book"
        parts = ["rag"]
        if self.cfg.decompose:
            parts.append("decomp")
        if self.cfg.verify and self.scorer is not None:
            parts.append("verify")
        return "+".join(parts)

    # ------------------------------------------------------------------ stages
    def _gen(self, batch: list[list[dict]]) -> list[str]:
        return self.llm.chat_batch(batch, temperature=self.cfg.temperature, max_tokens=self.cfg.max_tokens)

    def _decompose(self, questions: list[str]) -> list[list[str]]:
        if not self.cfg.decompose:
            return [[] for _ in questions]
        raw = self._gen([[
            {"role": "system", "content": P.DECOMPOSE_SYSTEM},
            {"role": "user", "content": P.DECOMPOSE_USER.format(question=q, n=self.cfg.max_subquestions)},
        ] for q in questions])
        out = []
        for q, r in zip(questions, raw):
            try:
                subs = [s.strip() for s in extract_json(r).get("subquestions", []) if isinstance(s, str) and s.strip()]
            except (ValueError, AttributeError):
                subs = []
            out.append([s for s in subs if s.casefold() != q.casefold()][: self.cfg.max_subquestions])
        return out

    def _retrieve(self, question: str, subs: list[str]) -> list[Hit]:
        if self.cfg.closed_book:
            return []
        lists = [self.searcher.search(q, self.cfg.k_per_query) for q in [question, *subs]]
        return merge_hits(lists, self.cfg.max_docs)

    def _evidence_block(self, hits: list[Hit]) -> str:
        if not hits:
            return "(no evidence retrieved)"
        return "\n\n".join(
            P.EVIDENCE_ITEM.format(pmid=h.pmid, title=h.title, abstract=h.abstract[: self.cfg.max_abstract_chars])
            for h in hits
        )

    def _parse(self, raw: str, pool: dict[str, Hit]) -> tuple[str, list[Claim], bool, bool]:
        try:
            obj = extract_json(raw)
            if not isinstance(obj, dict):
                raise ValueError("not an object")
        except ValueError:
            return raw.strip(), [], False, False
        claims = []
        for c in obj.get("claims") or []:
            if not isinstance(c, dict) or not str(c.get("text", "")).strip():
                continue
            pmids = normalise_pmids(c.get("pmids"))
            claims.append(Claim(text=str(c["text"]).strip(),
                                pmids=[p for p in pmids if p in pool],
                                invalid_pmids=[p for p in pmids if p not in pool]))
        return str(obj.get("answer", "")).strip(), claims, bool(obj.get("insufficient_evidence", False)), True

    def _verify(self, claims: list[Claim], pool: dict[str, Hit]) -> list[int]:
        """Score claims in place; return indices of claims that need revision."""
        flagged = []
        for i, c in enumerate(claims):
            if self.scorer is not None and c.pmids:
                c.support_score = max(self.scorer.score(c.text, f"{pool[p].title}. {pool[p].abstract}")
                                      for p in c.pmids)
            bad = (not c.pmids) or bool(c.invalid_pmids) or (
                c.support_score is not None and c.support_score < self.cfg.support_threshold)
            if bad:
                flagged.append(i)
        return flagged

    @staticmethod
    def _feedback(claims: list[Claim], flagged: list[int]) -> str:
        lines = []
        for i in flagged:
            c = claims[i]
            if c.invalid_pmids:
                why = f"cites PMIDs not in the evidence list: {', '.join(c.invalid_pmids)}"
            elif not c.pmids:
                why = "has no citation"
            else:
                why = f"cited abstract(s) {', '.join(c.pmids)} do not appear to support it (score {c.support_score:.2f})"
            lines.append(f"- Claim {i + 1} \"{c.text}\" {why}.")
        return "\n".join(lines)

    # -------------------------------------------------------------------- API
    def answer_batch(self, questions: Sequence[str], qids: Sequence[str] | None = None) -> list[AgentAnswer]:
        questions = list(questions)
        qids = list(qids) if qids is not None else [None] * len(questions)
        subs = self._decompose(questions)
        hits = [self._retrieve(q, s) for q, s in zip(questions, subs)]
        pools = [{h.pmid: h for h in hs} for hs in hits]
        convs = [[
            {"role": "system", "content": P.ANSWER_SYSTEM},
            {"role": "user", "content": P.ANSWER_USER.format(evidence=self._evidence_block(hs), question=q)},
        ] for q, hs in zip(questions, hits)]
        raws = self._gen(convs)

        results: list[AgentAnswer] = []
        for q, qid, s, hs, pool, raw in zip(questions, qids, subs, hits, pools, raws):
            ans, claims, insufficient, ok = self._parse(raw, pool)
            results.append(AgentAnswer(
                qid=qid, question=q, model=self.llm.name, system=self.system_name, answer=ans,
                claims=claims, insufficient_evidence=insufficient, subquestions=s,
                retrieved=[h.pmid for h in hs], parse_ok=ok,
                trace={"config": asdict(self.cfg), "prompt_version": P.PROMPT_VERSION, "raw_initial": raw},
            ))

        do_verify = self.cfg.verify and not self.cfg.closed_book
        for round_ in range(self.cfg.max_revisions + 1 if do_verify else 0):
            flagged = {i: self._verify(r.claims, pools[i]) for i, r in enumerate(results)}
            todo = [i for i, f in flagged.items() if f and results[i].parse_ok]
            for i, r in enumerate(results):
                r.trace.setdefault("flagged_per_round", []).append(len(flagged[i]))
            if round_ == self.cfg.max_revisions or not todo:
                break
            revs = self._gen([
                convs[i] + [{"role": "assistant", "content": raws[i]},
                            {"role": "user", "content": P.REVISE_USER.format(
                                feedback=self._feedback(results[i].claims, flagged[i]))}]
                for i in todo
            ])
            for i, raw in zip(todo, revs):
                ans, claims, insufficient, ok = self._parse(raw, pools[i])
                if ok:  # keep the previous answer if the revision is unparsable
                    r = results[i]
                    r.trace.setdefault("pre_revision", []).append(
                        {"answer": r.answer, "claims": [c.model_dump() for c in r.claims]})
                    r.answer, r.claims, r.insufficient_evidence = ans, claims, insufficient
                    r.revision_rounds += 1
                    raws[i] = raw
        return results

    def answer(self, question: str, qid: str | None = None) -> AgentAnswer:
        return self.answer_batch([question], [qid])[0]
