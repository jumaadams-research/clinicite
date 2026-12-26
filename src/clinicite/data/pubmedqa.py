"""PubMedQA loaders (expert-labelled PQA-L split).

Supports the Hugging Face dataset (``qiaojin/PubMedQA``, config ``pqa_labeled``) and the
original GitHub JSON (``ori_pqal.json``: {pmid: {QUESTION, CONTEXTS, ...}}).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from clinicite.utils import require


@dataclass
class PubMedQAItem:
    pmid: str
    question: str
    contexts: list[str]
    long_answer: str
    final_decision: str  # yes / no / maybe

    @property
    def context_text(self) -> str:
        return " ".join(self.contexts)


def load_pubmedqa_json(path: str | Path) -> list[PubMedQAItem]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        PubMedQAItem(
            pmid=str(pmid),
            question=v["QUESTION"],
            contexts=list(v["CONTEXTS"]),
            long_answer=v.get("LONG_ANSWER", ""),
            final_decision=v.get("final_decision", ""),
        )
        for pmid, v in data.items()
    ]


def load_pubmedqa_hf(config: str = "pqa_labeled", split: str = "train") -> list[PubMedQAItem]:
    datasets = require("datasets", "train")
    ds = datasets.load_dataset("qiaojin/PubMedQA", config, split=split)
    return [
        PubMedQAItem(
            pmid=str(r["pubid"]),
            question=r["question"],
            contexts=list(r["context"]["contexts"]),
            long_answer=r.get("long_answer", ""),
            final_decision=r.get("final_decision", ""),
        )
        for r in ds
    ]


def load_pubmedqa(source: str | Path = "hf") -> list[PubMedQAItem]:
    if str(source) == "hf":
        return load_pubmedqa_hf()
    return load_pubmedqa_json(source)
