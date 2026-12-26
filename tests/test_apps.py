import pytest

from clinicite.data.corpus import Corpus
from clinicite.evaluation.annotate import AnnotationSession
from clinicite.evaluation.schema import OutputToLabel
from clinicite.llm import ScriptedLLM
from clinicite.utils import write_jsonl
from tests.conftest import DOCS, scripted_agent_responder

gr = pytest.importorskip("gradio")


def test_demo_builds_and_answers(tmp_path, monkeypatch, corpus):
    from clinicite.app import demo
    from clinicite.retrieval.index import build_bm25

    write_jsonl(tmp_path / "corpus.jsonl", ({"pmid": p, "title": t, "abstract": a} for p, t, a in DOCS))
    build_bm25(corpus, out_dir=tmp_path / "index" / "bm25")
    monkeypatch.setenv("CLINICITE_HOME", str(tmp_path))
    monkeypatch.setenv("CLINICITE_VERIFIER", "lexical")
    monkeypatch.setattr("clinicite.llm.build_llm", lambda spec, **kw: ScriptedLLM(scripted_agent_responder, "toy"))
    app = demo.build_app()
    assert app is not None

    from clinicite.rag.agent import CitingAgent
    from clinicite.rag.verify import LexicalScorer
    from clinicite.retrieval.hybrid import HybridSearcher
    from clinicite.retrieval.index import BM25Retriever

    c = Corpus.from_jsonl(tmp_path / "corpus.jsonl")
    agent = CitingAgent(ScriptedLLM(scripted_agent_responder), HybridSearcher(c, BM25Retriever(build_bm25(c))),
                        LexicalScorer())
    html = demo.render(agent.answer("warfarin bleeding?"), c)
    assert "PMID 101" in html and "cc-high" in html


def test_annotation_ui_builds(tmp_path, items, corpus):
    from clinicite.app.annotate_ui import build

    outputs = {"o1": OutputToLabel(output_id="o1", qid="q1", system_id="m|rag", answer="a",
                                   claims=[{"text": "c", "pmids": ["101"]}])}
    session = AnnotationSession(items, outputs, tmp_path / "l.jsonl", "expert:test", corpus=corpus)
    assert build(session) is not None
