"""In-memory document store keyed by PMID."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from clinicite.utils import iter_jsonl


@dataclass
class Doc:
    pmid: str
    title: str
    abstract: str
    year: int | None = None
    journal: str = ""

    def text(self, include_title: bool = True) -> str:
        return f"{self.title}\n{self.abstract}" if include_title else self.abstract

    @property
    def url(self) -> str:
        return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"


class Corpus:
    def __init__(self, docs: Iterable[Doc]):
        self.docs: list[Doc] = []
        self._index: dict[str, int] = {}
        for d in docs:
            if d.pmid in self._index:  # keep first occurrence
                continue
            self._index[d.pmid] = len(self.docs)
            self.docs.append(d)

    @classmethod
    def from_jsonl(cls, path: str | Path) -> Corpus:
        return cls(
            Doc(
                pmid=str(r["pmid"]),
                title=r.get("title", ""),
                abstract=r.get("abstract", ""),
                year=r.get("year"),
                journal=r.get("journal", ""),
            )
            for r in iter_jsonl(path)
        )

    def __len__(self) -> int:
        return len(self.docs)

    def __contains__(self, pmid: str) -> bool:
        return str(pmid) in self._index

    def __getitem__(self, pmid: str) -> Doc:
        return self.docs[self._index[str(pmid)]]

    def position(self, pmid: str) -> int:
        return self._index[str(pmid)]

    @property
    def pmids(self) -> list[str]:
        return [d.pmid for d in self.docs]
