"""Claim–evidence support scoring.

Used in two places: inside the agent (self-verification before answering) and in the demo
(support score shown next to each claim). The *benchmark* never trusts these scores — they
are validated against expert labels in ``evaluation.judge_validation``.
"""

from __future__ import annotations

import re
from typing import Protocol

from clinicite.llm import LLM, extract_json
from clinicite.utils import require

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


class SupportScorer(Protocol):
    name: str

    def score(self, claim: str, evidence: str) -> float: ...


def sentence_windows(text: str, size: int = 3, stride: int = 2) -> list[str]:
    sents = [s.strip() for s in _SENT.split(text.replace("\n", " ")) if s.strip()]
    if len(sents) <= size:
        return [" ".join(sents)] if sents else [""]
    return [" ".join(sents[i : i + size]) for i in range(0, len(sents) - size + stride, stride)]


class NLIScorer:
    """Entailment probability from an NLI cross-encoder, max over abstract windows.

    Default: ``cross-encoder/nli-deberta-v3-base`` (labels: contradiction, entailment, neutral).
    """

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-base", device: str | None = None):
        st = require("sentence_transformers", "retrieval")
        self.model = st.CrossEncoder(model_name, device=device)
        self.name = f"nli:{model_name}"
        config = getattr(self.model, "config", None) or self.model.model.config  # differs across ST versions
        labels = {v.lower(): k for k, v in config.id2label.items()}
        self.entail_idx = labels.get("entailment", 1)

    def score(self, claim: str, evidence: str) -> float:
        import numpy as np

        windows = sentence_windows(evidence)
        logits = np.asarray(self.model.predict([(w, claim) for w in windows]))
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        return float(probs[:, self.entail_idx].max())


class LLMScorer:
    """Asks an LLM for a 3-way verdict and maps it to a score."""

    MAP = {"supported": 1.0, "partially_supported": 0.5, "unsupported": 0.0}

    def __init__(self, llm: LLM):
        self.llm = llm
        self.name = f"llm:{llm.name}"

    def score(self, claim: str, evidence: str) -> float:
        msg = [
            {"role": "system", "content": "You check whether a PubMed abstract supports a clinical claim."},
            {"role": "user", "content": (
                f"Abstract:\n{evidence}\n\nClaim: {claim}\n\n"
                "Does the abstract state or directly imply the claim? Answer JSON only: "
                '{"verdict": "supported" | "partially_supported" | "unsupported"}')},
        ]
        try:
            return self.MAP.get(str(extract_json(self.llm.chat(msg, max_tokens=50))["verdict"]).lower(), 0.0)
        except (ValueError, KeyError, TypeError):
            return 0.0


class LexicalScorer:
    """Dependency-free fallback: fraction of claim content words found in the evidence.
    Only for offline demos/tests — it is NOT a valid support measure."""

    name = "lexical-overlap"

    def score(self, claim: str, evidence: str) -> float:
        from clinicite.retrieval.bm25 import tokenize

        c = set(tokenize(claim))
        return len(c & set(tokenize(evidence))) / len(c) if c else 0.0
