"""Gradio demo: ask a clinical question, see every claim linked to its PubMed source with a support score.

Configuration (environment variables, so the same code runs locally, on Kaggle and on HF Spaces):
  CLINICITE_CORPUS     path to corpus JSONL (default: space/data/corpus.jsonl)
  CLINICITE_INDEX      index directory containing bm25/ (and optionally dense/)
  CLINICITE_LLM        e.g. "openai:Qwen/Qwen2.5-7B-Instruct@https://router.huggingface.co/v1"
  OPENAI_API_KEY       key for that endpoint (on Spaces: an HF token stored as a secret)
  CLINICITE_VERIFIER   "nli" (default) or "lexical" (no model download; demo only)
"""

from __future__ import annotations

import html
import os
from pathlib import Path

from clinicite.utils import blocks, require

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;800&display=swap');
.gradio-container {font-family: 'Nunito', sans-serif !important; max-width: 980px !important; margin: auto;}
.cc-hero {background: linear-gradient(135deg,#0f766e,#14b8a6); color:#fff; padding:22px 26px; border-radius:20px;}
.cc-hero h1 {margin:0; font-size:1.9rem; font-weight:800;} .cc-hero p {margin:6px 0 0; font-size:1.05rem; opacity:.95;}
.cc-answer {background:#f0fdfa; border-radius:16px; padding:16px 20px; font-size:1.1rem; line-height:1.6; color:#134e4a;}
.cc-claim {border-radius:16px; padding:14px 18px; margin:10px 0; border-left:8px solid; background:#fff;
           box-shadow:0 1px 4px rgba(0,0,0,.08); font-size:1.05rem;}
.cc-high {border-color:#16a34a;} .cc-mid {border-color:#f59e0b;} .cc-low {border-color:#dc2626;}
.cc-badge {display:inline-block; border-radius:999px; padding:3px 12px; font-weight:800; font-size:.95rem; color:#fff;}
.cc-badge.cc-high {background:#16a34a;} .cc-badge.cc-mid {background:#d97706;} .cc-badge.cc-low {background:#dc2626;}
.cc-src {margin-top:8px; font-size:.98rem;} .cc-src a {color:#0f766e; font-weight:700;}
.cc-warn {background:#fef2f2; color:#991b1b; border-radius:14px; padding:12px 16px; font-weight:700; font-size:1.05rem;}
"""

DISCLAIMER = ("Research demo — not medical advice. Answers come only from retrieved PubMed abstracts and can "
              "still be wrong; support scores are automated estimates that were validated against expert labels "
              "(see the benchmark card).")


def _tier(score: float | None) -> tuple[str, str]:
    if score is None:
        return "cc-low", "No source"
    if score >= 0.66:
        return "cc-high", f"Supported · {score:.2f}"
    if score >= 0.33:
        return "cc-mid", f"Partly supported · {score:.2f}"
    return "cc-low", f"Not supported · {score:.2f}"


def render(ans, corpus) -> str:
    e = html.escape
    parts = []
    if ans.insufficient_evidence:
        parts.append('<div class="cc-warn">⚠️ The retrieved evidence does not fully answer this question.</div>')
    parts.append(f'<div class="cc-answer">{e(ans.answer)}</div><h3>Claims and their sources</h3>')
    for i, c in enumerate(ans.claims, 1):
        cls, label = _tier(c.support_score if c.pmids else None)
        srcs = []
        for p in c.pmids:
            d = corpus[p]
            srcs.append(f'<div class="cc-src">📄 <a href="{d.url}" target="_blank">PMID {p}</a> — {e(d.title)}</div>')
        for p in c.invalid_pmids:
            srcs.append(f'<div class="cc-src">❌ PMID {e(p)} was cited but never retrieved (removed)</div>')
        parts.append(f'<div class="cc-claim {cls}"><span class="cc-badge {cls}">{label}</span> '
                     f'<b>{i}.</b> {e(c.text)}{"".join(srcs)}</div>')
    if not ans.claims:
        parts.append('<div class="cc-warn">No verifiable claims were produced.</div>')
    return "".join(parts)


def build_app():
    gr = require("gradio", "app")
    from clinicite.data.corpus import Corpus
    from clinicite.llm import build_llm
    from clinicite.rag.agent import AgentConfig, CitingAgent
    from clinicite.rag.verify import LexicalScorer, NLIScorer
    from clinicite.retrieval.bm25 import SparseBM25
    from clinicite.retrieval.hybrid import HybridSearcher
    from clinicite.retrieval.index import BM25Retriever

    root = Path(os.environ.get("CLINICITE_HOME", "space/data"))
    corpus = Corpus.from_jsonl(os.environ.get("CLINICITE_CORPUS", root / "corpus.jsonl"))
    index = Path(os.environ.get("CLINICITE_INDEX", root / "index"))
    dense = None
    if (index / "dense").exists():
        from clinicite.retrieval.dense import DenseIndex, DenseRetriever, MedCPTEncoder

        dense = DenseRetriever(MedCPTEncoder(), DenseIndex.load(index / "dense", hnsw_m=32))
    searcher = HybridSearcher(corpus, BM25Retriever(SparseBM25.load(index / "bm25")), dense)
    scorer = LexicalScorer() if os.environ.get("CLINICITE_VERIFIER") == "lexical" else NLIScorer()
    llm = build_llm(os.environ.get("CLINICITE_LLM", "openai:Qwen/Qwen2.5-7B-Instruct@https://router.huggingface.co/v1"),
                    api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    agent = CitingAgent(llm, searcher, scorer, AgentConfig())

    def ask(q):
        if not q.strip():
            return "<p>Type a clinical question first.</p>", ""
        ans = agent.answer(q.strip())
        sub = "".join(f"<li>{html.escape(s)}</li>" for s in ans.subquestions)
        trace = (f"<b>Model:</b> {html.escape(ans.model)} · <b>Pipeline:</b> {ans.system} · "
                 f"<b>Abstracts read:</b> {len(ans.retrieved)} · <b>Revisions:</b> {ans.revision_rounds}"
                 + (f"<br><b>Searches:</b><ul>{sub}</ul>" if sub else ""))
        return render(ans, corpus), trace

    with blocks(gr, CSS, "CliniCite — verifiable clinical answers", gr.themes.Soft(primary_hue="teal")) as app:
        gr.HTML('<div class="cc-hero"><h1>CliniCite</h1><p>Clinical answers where every claim points to the '
                'PubMed abstract that supports it.</p></div>')
        gr.Markdown(f"**{DISCLAIMER}**")
        q = gr.Textbox(label="Your clinical question", lines=2,
                       placeholder="e.g. Does daily chlorhexidine bathing reduce bloodstream infections in ICU patients?")
        btn = gr.Button("Find the evidence", variant="primary", size="lg")
        out = gr.HTML()
        with gr.Accordion("How this answer was built", open=False):
            trace = gr.HTML()
        gr.Examples(["What are the risks of warfarin in adults over 75?",
                     "Does early mobilisation after abdominal surgery shorten hospital stay?",
                     "How often should patients be repositioned to prevent pressure injuries?"], q)
        btn.click(ask, q, [out, trace])
        q.submit(ask, q, [out, trace])
    return app


if __name__ == "__main__":
    build_app().launch()
