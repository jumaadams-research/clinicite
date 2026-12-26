"""PubMed retrieval corpus builder using NCBI E-utilities.

Design notes
------------
* ESearch only returns the first 10,000 PMIDs of a query. To collect ~500k abstracts
  we split the query into publication-date windows and recursively bisect any window
  that still exceeds the limit (``_split_windows``).
* Requests are rate limited (3/s without an API key, 10/s with one, as NCBI requires)
  and retried with exponential backoff.
* Output is append-only JSONL. Re-running skips PMIDs that are already on disk, so a
  Kaggle session that times out can resume where it stopped.
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import requests
from lxml import etree

from clinicite.utils import iter_jsonl, write_jsonl

log = logging.getLogger(__name__)

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
ESEARCH_LIMIT = 9_999

# Default clinical domain: medication safety and pharmacotherapy in adult care.
# It lines up with the ADE extraction task and with nursing practice questions.
DEFAULT_DOMAIN_QUERY = (
    '("Drug-Related Side Effects and Adverse Reactions"[MeSH Terms] '
    'OR "Drug Therapy"[MeSH Terms] OR "Medication Errors"[MeSH Terms] '
    'OR "Nursing Care"[MeSH Terms] OR "Patient Safety"[MeSH Terms] '
    'OR "Drug Interactions"[MeSH Terms]) '
    "AND hasabstract[text] AND english[lang] "
    "NOT (animals[MeSH Terms] NOT humans[MeSH Terms])"
)


@dataclass
class Article:
    pmid: str
    title: str
    abstract: str
    journal: str = ""
    year: int | None = None
    mesh: list[str] = field(default_factory=list)
    pub_types: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.abstract}".strip()


class EUtilsClient:
    def __init__(
        self,
        api_key: str | None = None,
        email: str | None = None,
        tool: str = "clinicite",
        max_retries: int = 5,
        session: requests.Session | None = None,
    ) -> None:
        self.api_key = api_key
        self.email = email
        self.tool = tool
        self.max_retries = max_retries
        self.min_interval = 0.11 if api_key else 0.34
        self._last = 0.0
        self.session = session or requests.Session()

    def _params(self, **kw) -> dict:
        p = {"tool": self.tool, **kw}
        if self.api_key:
            p["api_key"] = self.api_key
        if self.email:
            p["email"] = self.email
        return p

    def _get(self, endpoint: str, **params) -> requests.Response:
        for attempt in range(self.max_retries):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                # POST avoids URL-length limits for long id lists.
                r = self.session.post(f"{EUTILS}/{endpoint}", data=self._params(**params), timeout=60)
                if r.status_code == 429 or r.status_code >= 500:
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                r.raise_for_status()
                return r
            except (requests.RequestException, requests.HTTPError) as exc:
                backoff = 2**attempt
                log.warning("E-utilities %s failed (%s); retrying in %ss", endpoint, exc, backoff)
                time.sleep(backoff)
        raise RuntimeError(f"E-utilities {endpoint} failed after {self.max_retries} attempts")

    def count(self, query: str, mindate: str | None = None, maxdate: str | None = None) -> int:
        params = {"db": "pubmed", "term": query, "retmax": 0, "retmode": "json"}
        if mindate:
            params.update(datetype="pdat", mindate=mindate, maxdate=maxdate)
        return int(self._get("esearch.fcgi", **params).json()["esearchresult"]["count"])

    def search_ids(self, query: str, mindate: str, maxdate: str) -> list[str]:
        params = {
            "db": "pubmed",
            "term": query,
            "retmax": ESEARCH_LIMIT,
            "retmode": "json",
            "datetype": "pdat",
            "mindate": mindate,
            "maxdate": maxdate,
        }
        return self._get("esearch.fcgi", **params).json()["esearchresult"]["idlist"]

    def fetch(self, pmids: list[str]) -> list[Article]:
        r = self._get("efetch.fcgi", db="pubmed", id=",".join(pmids), retmode="xml")
        return parse_pubmed_xml(r.content)


def _fmt(d: dt.date) -> str:
    return d.strftime("%Y/%m/%d")


def _split_windows(
    client: EUtilsClient, query: str, start: dt.date, end: dt.date
) -> Iterator[tuple[str, str, int]]:
    """Yield (mindate, maxdate, count) windows each holding <= ESEARCH_LIMIT records."""
    n = client.count(query, _fmt(start), _fmt(end))
    if n == 0:
        return
    if n <= ESEARCH_LIMIT or start >= end:
        if n > ESEARCH_LIMIT:
            log.warning("Single day %s has %d records; truncating to %d", start, n, ESEARCH_LIMIT)
        yield _fmt(start), _fmt(end), n
        return
    mid = start + (end - start) // 2
    yield from _split_windows(client, query, start, mid)
    yield from _split_windows(client, query, mid + dt.timedelta(days=1), end)


def _text(node) -> str:
    return "".join(node.itertext()).strip() if node is not None else ""


def parse_pubmed_xml(xml_bytes: bytes) -> list[Article]:
    """Parse EFetch PubMed XML. Structured abstracts keep their section labels."""
    root = etree.fromstring(xml_bytes)
    out: list[Article] = []
    for art in root.iter("PubmedArticle"):
        pmid = _text(art.find(".//MedlineCitation/PMID"))
        title = _text(art.find(".//Article/ArticleTitle"))
        parts = []
        for ab in art.findall(".//Article/Abstract/AbstractText"):
            label = ab.get("Label")
            body = _text(ab)
            if body:
                parts.append(f"{label.upper()}: {body}" if label else body)
        abstract = "\n".join(parts)
        if not pmid or not abstract:
            continue
        year_txt = _text(art.find(".//Article/Journal/JournalIssue/PubDate/Year")) or _text(
            art.find(".//Article/Journal/JournalIssue/PubDate/MedlineDate")
        )[:4]
        out.append(
            Article(
                pmid=pmid,
                title=title,
                abstract=abstract,
                journal=_text(art.find(".//Article/Journal/Title")),
                year=int(year_txt) if year_txt[:4].isdigit() else None,
                mesh=[_text(m) for m in art.findall(".//MeshHeading/DescriptorName")],
                pub_types=[_text(p) for p in art.findall(".//PublicationTypeList/PublicationType")],
            )
        )
    return out


def _batched(items: list[str], size: int) -> Iterable[list[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def build_corpus(
    out_path: str | Path,
    query: str = DEFAULT_DOMAIN_QUERY,
    start_year: int = 2000,
    end_year: int = 2025,
    target_n: int = 500_000,
    must_include: Iterable[str] = (),
    api_key: str | None = None,
    email: str | None = None,
    batch_size: int = 200,
    client: EUtilsClient | None = None,
) -> int:
    """Download up to ``target_n`` abstracts matching ``query`` into ``out_path`` (JSONL).

    ``must_include`` PMIDs (e.g. every PubMedQA source article) are always fetched so the
    retrieval evaluation has its gold documents in the index.
    """
    client = client or EUtilsClient(api_key=api_key, email=email)
    out_path = Path(out_path)
    have: set[str] = set()
    if out_path.exists():
        have = {row["pmid"] for row in iter_jsonl(out_path)}
        log.info("Resuming: %d abstracts already on disk", len(have))

    forced = [p for p in dict.fromkeys(str(p) for p in must_include) if p not in have]
    for chunk in _batched(forced, batch_size):
        arts = client.fetch(chunk)
        write_jsonl(out_path, (a.to_dict() for a in arts), append=True)
        have.update(a.pmid for a in arts)

    # Newest windows first so a capped corpus favours current evidence.
    windows = list(_split_windows(client, query, dt.date(start_year, 1, 1), dt.date(end_year, 12, 31)))
    windows.sort(key=lambda w: w[0], reverse=True)
    for mindate, maxdate, n in windows:
        if len(have) >= target_n:
            break
        ids = [i for i in client.search_ids(query, mindate, maxdate) if i not in have]
        log.info("Window %s-%s: %d hits, %d new", mindate, maxdate, n, len(ids))
        for chunk in _batched(ids, batch_size):
            arts = client.fetch(chunk)
            write_jsonl(out_path, (a.to_dict() for a in arts), append=True)
            have.update(a.pmid for a in arts)
            if len(have) >= target_n:
                break
    return len(have)
