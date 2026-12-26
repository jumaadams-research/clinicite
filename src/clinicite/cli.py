"""Command-line entry point: ``clinicite <command> --help``.

Typical order (see README "Reproduce"):
  fetch-corpus → build-index → eval-retrieval → ade-train / ade-zeroshot → generate →
  export-for-labelling → annotate (app) → judge → agreement / validate-judge → leaderboard → export-hf
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from clinicite.utils import read_jsonl, write_jsonl

log = logging.getLogger("clinicite")


def _dump(obj, path: str | None):
    text = json.dumps(obj, indent=2, default=str)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text)
        log.info("wrote %s", path)
    else:
        print(text)


def _searcher(args):
    from clinicite.data.corpus import Corpus
    from clinicite.retrieval.bm25 import SparseBM25
    from clinicite.retrieval.hybrid import CrossEncoderReranker, HybridSearcher
    from clinicite.retrieval.index import BM25Retriever

    corpus = Corpus.from_jsonl(args.corpus)
    idx = Path(args.index_dir)
    sparse = BM25Retriever(SparseBM25.load(idx / "bm25")) if args.mode in ("bm25", "hybrid") else None
    dense = None
    if args.mode in ("dense", "hybrid"):
        from clinicite.retrieval.dense import (
            DenseIndex,
            DenseRetriever,
            MedCPTEncoder,
            SentenceTransformerEncoder,
        )

        enc = MedCPTEncoder() if args.encoder == "medcpt" else SentenceTransformerEncoder(args.encoder)
        dense = DenseRetriever(enc, DenseIndex.load(idx / "dense"))
    reranker = CrossEncoderReranker(args.reranker) if getattr(args, "reranker", None) else None
    return corpus, HybridSearcher(corpus, sparse, dense, reranker)


# ------------------------------------------------------------------ commands
def cmd_fetch_corpus(args):
    from clinicite.data.pubmed import DEFAULT_DOMAIN_QUERY, build_corpus

    must = []
    if args.include_pubmedqa:
        from clinicite.data.pubmedqa import load_pubmedqa

        must = [it.pmid for it in load_pubmedqa(args.include_pubmedqa)]
    n = build_corpus(args.out, query=args.query or DEFAULT_DOMAIN_QUERY, start_year=args.start_year,
                     end_year=args.end_year, target_n=args.target_n, must_include=must,
                     api_key=args.api_key or os.environ.get("NCBI_API_KEY"), email=args.email)
    log.info("corpus now holds %d abstracts", n)


def cmd_build_index(args):
    from clinicite.data.corpus import Corpus
    from clinicite.retrieval.index import build_bm25, build_dense

    corpus = Corpus.from_jsonl(args.corpus)
    out = Path(args.index_dir)
    build_bm25(corpus, include_title=not args.no_title, out_dir=out / "bm25")
    if args.encoder:
        from clinicite.retrieval.dense import MedCPTEncoder, SentenceTransformerEncoder

        enc = MedCPTEncoder() if args.encoder == "medcpt" else SentenceTransformerEncoder(args.encoder)
        build_dense(corpus, enc, out / "dense", hnsw_m=args.hnsw_m, include_title=not args.no_title)


def cmd_eval_retrieval(args):
    from clinicite.data.pubmedqa import load_pubmedqa
    from clinicite.retrieval.evaluate import evaluate_retrieval, format_table

    qa = load_pubmedqa(args.pubmedqa)
    _, searcher = _searcher(args)
    res = evaluate_retrieval(lambda q, k: [h.pmid for h in searcher.search(q, k)],
                             [x.question for x in qa], [x.pmid for x in qa])
    print(format_table({args.mode + ("+rerank" if args.reranker else ""): res}))
    _dump(res, args.out)


def cmd_ade_train(args):
    from clinicite.data.ade import load_ade_hf, split_sentences
    from clinicite.extraction.metrics import evaluate_pairs
    from clinicite.extraction.train import (
        AdePipeline,
        TrainConfig,
        save_report,
        train_ner,
        train_re,
    )

    splits = split_sentences(load_ade_hf())
    cfg = TrainConfig(model_name=args.model, output_dir=args.output_dir, epochs=args.epochs, seed=args.seed)
    ner_dir = train_ner(splits["train"], splits["validation"], cfg)
    re_dir = train_re(splits["train"], splits["validation"], cfg)
    test = splits["test"]
    pred = AdePipeline(ner_dir, re_dir).predict(test)
    report = evaluate_pairs([s.text for s in test], [s.pairs for s in test], pred)
    report["model"] = args.model
    save_report(report, Path(args.output_dir) / "test_report.json")
    write_jsonl(Path(args.output_dir) / "test_predictions.jsonl",
                ({"sid": s.sid, "pred": p} for s, p in zip(test, pred)))


def cmd_ade_zeroshot(args):
    from clinicite.data.ade import load_ade_hf, split_sentences
    from clinicite.extraction.metrics import evaluate_pairs
    from clinicite.extraction.zeroshot import predict_zero_shot
    from clinicite.llm import build_llm

    test = split_sentences(load_ade_hf())["test"]
    res = predict_zero_shot(build_llm(args.llm), test, few_shot=args.few_shot)
    report = evaluate_pairs([s.text for s in test], [s.pairs for s in test], res["predictions"])
    report.update(model=res["model"], parse_failure_rate=res["parse_failure_rate"], few_shot=args.few_shot)
    _dump(report, args.out)


def cmd_generate(args):
    from clinicite.evaluation.labels import load_items
    from clinicite.llm import build_llm
    from clinicite.rag.agent import AgentConfig, CitingAgent

    items = load_items(args.items)
    _, searcher = _searcher(args)
    scorer = None
    if args.verifier == "nli":
        from clinicite.rag.verify import NLIScorer

        scorer = NLIScorer()
    cfg = AgentConfig(decompose=not args.no_decompose, verify=scorer is not None, closed_book=args.closed_book)
    agent = CitingAgent(build_llm(args.llm), None if args.closed_book else searcher, scorer, cfg)
    qs = list(items.values())
    answers = agent.answer_batch([q.question for q in qs], [q.qid for q in qs])
    write_jsonl(args.out, (a.model_dump() for a in answers), append=True)
    log.info("%d answers from %s (%s) → %s", len(answers), agent.llm.name, agent.system_name, args.out)


def cmd_export_for_labelling(args):
    from clinicite.evaluation.schema import OutputToLabel
    from clinicite.rag.schema import AgentAnswer

    outs = [OutputToLabel.from_agent_answer(AgentAnswer(**r)) for f in args.answers for r in read_jsonl(f)]
    write_jsonl(args.out, (o.model_dump() for o in outs))
    log.info("%d outputs ready for blind labelling", len(outs))


def cmd_judge(args):
    from clinicite.data.corpus import Corpus
    from clinicite.evaluation.judges import LLMJudge
    from clinicite.evaluation.labels import load_items, load_outputs, save_labels
    from clinicite.llm import build_llm

    items, outputs = load_items(args.items), load_outputs(args.outputs)
    scorer = None
    if args.support == "nli":
        from clinicite.rag.verify import NLIScorer

        scorer = NLIScorer()
    judge = LLMJudge(build_llm(args.llm), Corpus.from_jsonl(args.corpus), n_samples=args.n_samples,
                     support_scorer=scorer)
    labels = [judge.label(items[o.qid], o) for o in outputs.values()]
    save_labels(args.out, labels, append=False)


def cmd_agreement(args):
    from clinicite.evaluation.labels import load_labels, retest_agreement

    _dump(retest_agreement(load_labels(args.labels), args.annotator, min_gap_days=args.min_gap_days), args.out)


def cmd_validate_judge(args):
    from clinicite.evaluation.judge_validation import to_markdown, validate_judge
    from clinicite.evaluation.labels import (
        latest,
        load_items,
        load_labels,
        load_outputs,
        retest_agreement,
    )

    items, outputs = load_items(args.items), load_outputs(args.outputs)
    exp_all = load_labels(args.expert_labels)
    expert = latest(exp_all, args.annotator, 1)
    retest = retest_agreement(exp_all, args.annotator) if any(x.round == 2 for x in exp_all) else None
    judge = latest(load_labels(args.judge_labels))
    rep = validate_judge(expert, judge, outputs, items, retest=retest, judge_family=args.judge_family)
    _dump(rep, args.out)
    md = to_markdown(rep, args.judge_family or "judge")
    if args.markdown:
        Path(args.markdown).write_text(md)
    print(md)


def cmd_leaderboard(args):
    from clinicite.evaluation.labels import latest, load_labels, load_outputs
    from clinicite.evaluation.leaderboard import build_leaderboard, to_markdown

    rows = build_leaderboard(latest(load_labels(args.labels), args.annotator, 1), load_outputs(args.outputs))
    write_jsonl(args.out, rows) if args.out else None
    md = to_markdown(rows, label_source=args.annotator or "all")
    if args.markdown:
        Path(args.markdown).write_text(md)
    print(md)


def cmd_validate_set(args):
    from clinicite.data.corpus import Corpus
    from clinicite.evaluation.labels import load_items
    from clinicite.evaluation.validate_set import validate_eval_set

    ext = None
    if args.pubmedqa:
        from clinicite.data.pubmedqa import load_pubmedqa

        ext = [x.question for x in load_pubmedqa(args.pubmedqa)]
    rep = validate_eval_set(list(load_items(args.items).values()),
                            Corpus.from_jsonl(args.corpus) if args.corpus else None, ext)
    _dump(rep, None)
    sys.exit(1 if rep["errors"] else 0)


def cmd_export_hf(args):
    from clinicite.release import export_benchmark

    export_benchmark(args.items, args.outputs, args.labels, args.out_dir, args.annotator)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(prog="clinicite", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def search_args(sp):
        sp.add_argument("--corpus", required=True)
        sp.add_argument("--index-dir", required=True)
        sp.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
        sp.add_argument("--encoder", default="medcpt", help="'medcpt' or a sentence-transformers model id")
        sp.add_argument("--reranker", default=None, help="cross-encoder id, e.g. ncbi/MedCPT-Cross-Encoder")

    s = sub.add_parser("fetch-corpus", help="download PubMed abstracts via E-utilities")
    s.add_argument("--out", required=True)
    s.add_argument("--query")
    s.add_argument("--start-year", type=int, default=2000)
    s.add_argument("--end-year", type=int, default=2025)
    s.add_argument("--target-n", type=int, default=500_000)
    s.add_argument("--include-pubmedqa", help="'hf' or path to ori_pqal.json; guarantees gold docs are indexed")
    s.add_argument("--api-key")
    s.add_argument("--email")
    s.set_defaults(fn=cmd_fetch_corpus)

    s = sub.add_parser("build-index", help="BM25 (+ dense) indexes")
    s.add_argument("--corpus", required=True)
    s.add_argument("--index-dir", required=True)
    s.add_argument("--encoder", help="'medcpt' or sentence-transformers id; omit for BM25 only")
    s.add_argument("--hnsw-m", type=int, default=None)
    s.add_argument("--no-title", action="store_true", help="index abstracts only (less title leakage)")
    s.set_defaults(fn=cmd_build_index)

    s = sub.add_parser("eval-retrieval", help="recall@k / MRR / nDCG on PubMedQA")
    search_args(s)
    s.add_argument("--pubmedqa", default="hf")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_eval_retrieval)

    s = sub.add_parser("ade-train", help="fine-tune NER + RE on ADE corpus v2 (GPU)")
    s.add_argument("--model", default="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext")
    s.add_argument("--output-dir", default="runs/ade-pubmedbert")
    s.add_argument("--epochs", type=int, default=5)
    s.add_argument("--seed", type=int, default=13)
    s.set_defaults(fn=cmd_ade_train)

    s = sub.add_parser("ade-zeroshot", help="zero/few-shot LLM extraction on the same test split")
    s.add_argument("--llm", required=True, help="vllm:<model> or openai:<model>@<url>")
    s.add_argument("--few-shot", action="store_true")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_ade_zeroshot)

    s = sub.add_parser("generate", help="run the citing agent over the evaluation set")
    search_args(s)
    s.add_argument("--items", required=True)
    s.add_argument("--llm", required=True)
    s.add_argument("--verifier", choices=["none", "nli"], default="nli")
    s.add_argument("--no-decompose", action="store_true")
    s.add_argument("--closed-book", action="store_true")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_generate)

    s = sub.add_parser("export-for-labelling", help="blind outputs (model names hidden)")
    s.add_argument("--answers", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_export_for_labelling)

    s = sub.add_parser("judge", help="label outputs with an LLM judge")
    s.add_argument("--items", required=True)
    s.add_argument("--outputs", required=True)
    s.add_argument("--corpus", required=True)
    s.add_argument("--llm", required=True)
    s.add_argument("--support", choices=["llm", "nli"], default="llm")
    s.add_argument("--n-samples", type=int, default=1)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_judge)

    s = sub.add_parser("agreement", help="expert test–retest agreement")
    s.add_argument("--labels", required=True)
    s.add_argument("--annotator", required=True)
    s.add_argument("--min-gap-days", type=float, default=14)
    s.add_argument("--out")
    s.set_defaults(fn=cmd_agreement)

    s = sub.add_parser("validate-judge", help="judge vs expert: kappa per error type, where it fails")
    for a in ("--items", "--outputs", "--expert-labels", "--judge-labels", "--annotator"):
        s.add_argument(a, required=True)
    s.add_argument("--judge-family", help="e.g. 'qwen' to test self-preference")
    s.add_argument("--out")
    s.add_argument("--markdown")
    s.set_defaults(fn=cmd_validate_judge)

    s = sub.add_parser("leaderboard", help="multi-model leaderboard with CIs")
    s.add_argument("--labels", required=True)
    s.add_argument("--outputs", required=True)
    s.add_argument("--annotator")
    s.add_argument("--out")
    s.add_argument("--markdown")
    s.set_defaults(fn=cmd_leaderboard)

    s = sub.add_parser("validate-set", help="quality checks on the evaluation set")
    s.add_argument("--items", required=True)
    s.add_argument("--corpus")
    s.add_argument("--pubmedqa")
    s.set_defaults(fn=cmd_validate_set)

    s = sub.add_parser("export-hf", help="build the Hugging Face dataset folder")
    s.add_argument("--items", required=True)
    s.add_argument("--outputs", required=True)
    s.add_argument("--labels", required=True)
    s.add_argument("--annotator", required=True)
    s.add_argument("--out-dir", required=True)
    s.set_defaults(fn=cmd_export_hf)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
