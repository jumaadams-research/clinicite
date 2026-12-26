from clinicite.llm import ScriptedLLM, extract_json
from clinicite.rag.agent import AgentConfig, CitingAgent, normalise_pmids
from clinicite.rag.verify import LexicalScorer, sentence_windows
from clinicite.retrieval.hybrid import HybridSearcher
from clinicite.retrieval.index import BM25Retriever, build_bm25
from tests.conftest import scripted_agent_responder


def _agent(corpus, **cfg):
    searcher = HybridSearcher(corpus, sparse=BM25Retriever(build_bm25(corpus)))
    return CitingAgent(ScriptedLLM(scripted_agent_responder, name="toy-7b"), searcher, LexicalScorer(),
                       AgentConfig(**cfg))


def test_agent_validates_citations_and_revises(corpus):
    ans = _agent(corpus).answer("Does warfarin increase bleeding in elderly?", qid="q1")
    assert ans.subquestions == ["warfarin bleeding elderly", "INR monitoring bleeding"]
    assert "101" in ans.retrieved
    assert ans.revision_rounds == 1  # fabricated PMID 999999 triggered a revision
    assert len(ans.claims) == 1 and ans.claims[0].pmids == ["101"]
    assert ans.claims[0].support_score > 0.5
    initial = ans.trace["pre_revision"][0]["claims"]
    assert initial[1]["invalid_pmids"] == ["999999"]
    assert ans.citation_report()["invalid_citations"] == 0


def test_ablation_names(corpus):
    assert _agent(corpus).system_name == "rag+decomp+verify"
    assert _agent(corpus, decompose=False, verify=False).system_name == "rag"
    closed = CitingAgent(ScriptedLLM(scripted_agent_responder), None, config=AgentConfig(closed_book=True))
    out = closed.answer("Does warfarin increase bleeding?")
    assert out.system == "closed_book" and out.retrieved == []
    assert all(c.invalid_pmids for c in out.claims)  # any citation in closed-book mode is invalid


def test_unparsable_answer_is_flagged(corpus):
    searcher = HybridSearcher(corpus, sparse=BM25Retriever(build_bm25(corpus)))
    agent = CitingAgent(ScriptedLLM(lambda m: "I cannot answer that."), searcher, config=AgentConfig(decompose=False))
    out = agent.answer("anything")
    assert out.parse_ok is False and out.claims == []


def test_helpers():
    assert normalise_pmids(["PMID: 123", 456, "789, 1011"]) == ["123", "456", "789", "1011"]
    assert extract_json('text {"a": {"b": "}"}} more') == {"a": {"b": "}"}}
    assert extract_json("```json\n[1, 2]\n```") == [1, 2]
    assert len(sentence_windows("A one. B two. C three. D four. E five.")) >= 2
