# CliniCite

**Verifiable clinical question answering, an expert-labelled benchmark, and LLM judges validated against a nurse expert.**

> How often do retrieval-augmented LLMs give clinically correct answers whose citations actually support the
> claim, and can an automated judge be trusted to measure that?

[![ci](https://github.com/jumaadams-research/clinicite/actions/workflows/ci.yml/badge.svg)](https://github.com/jumaadams-research/clinicite/actions)
· Dataset: `huggingface.co/datasets/jumaadams-research/clinicite` · Demo: `huggingface.co/spaces/jumaadams-research/clinicite`

```mermaid
flowchart LR
  Q[Clinical question] --> D[Decompose into<br/>sub-questions]
  D --> R[Hybrid retrieval<br/>BM25 + MedCPT · RRF<br/>MedCPT cross-encoder]
  R --> A[Answer as atomic claims<br/>each must cite a PMID]
  A --> V{PMID retrieved?<br/>Abstract supports claim?}
  V -- no --> A
  V -- yes --> O[Answer + claim→abstract links<br/>+ support scores]
  O --> E[Expert labels<br/>correctness · citation support<br/>harmful omission · hallucination]
  O --> J[LLM / NLI judges]
  E --> K[κ per error type<br/>vs expert test–retest ceiling]
  J --> K
```

## What is in this repository

| # | Component | Where | Highlights |
|---|---|---|---|
| 1 | **ADE extraction** | `extraction/` · notebook 01 | PubMedBERT / BioLinkBERT NER + entity-marker relation classifier vs zero-/few-shot LLMs on the same sentence-grouped split; 8-type error taxonomy |
| 2 | **Retrieval** | `retrieval/` · notebook 02 | ~500k abstracts via E-utilities (date-window bisection past the 10k ESearch cap, resumable); sparse-matrix BM25 numerically identical to `rank-bm25` but fast at 500k docs; MedCPT dense + FAISS; RRF; cross-encoder re-ranking; Recall@k / MRR / nDCG with bootstrap CIs, with and without titles |
| 3 | **Agentic RAG** | `rag/` · notebook 03 | decompose → retrieve → claim-level PMID citations → reject unretrieved PMIDs → NLI verification → revise; batched for vLLM; closed-book / single-query / full ablations |
| 4 | **Expert evaluation set** | `evaluation/schema.py`, `docs/annotation_guidelines.md`, `app/annotate_ui.py` | typed items with safety-critical key points and required evidence; blinded, resumable labelling app; enforced ≥ 14-day 20% stratified retest |
| 5 | **Judge validation** | `evaluation/judges.py`, `judge_validation.py` · notebook 04 | one narrow judge per error type plus rules; κ, AC1, PABAK and prevalence/bias indices with (cluster) bootstrap CIs; sensitivity for harmful omissions; strata where κ < 0.4; self-preference; Kendall τ of rankings; expert retest κ as the ceiling |
| 6 | **Benchmark release** | `release.py`, `docs/datasheet.md`, `docs/dataset_card.md` | HF dataset with datasheet, guidelines, leaderboard with CIs, canary string; pip-installable harness, 38 tests, CI on 3 Python versions |
| 7 | **Demo** | `app/demo.py`, `space/` | Gradio Space: each claim linked to its abstract with a colour-coded support score |

## Results

The numbers below are filled in by the notebooks; every rate has a bootstrap 95% CI.

| Result | Source |
|---|---|
| ADE strict F1: fine-tuned vs zero-shot, error mix | `runs/ade/comparison.csv`, `error_types.png` |
| Retrieval Recall@10, BM25 → hybrid → + re-rank, title vs no-title | `retrieval_results.json` |
| Multi-model leaderboard (verified-correct rate) | `LEADERBOARD.md` |
| Judge κ per error type vs expert test–retest κ | `judge_kappa.png`, judge-validation markdown |

## Quick start

```bash
pip install "clinicite[all] @ git+https://github.com/jumaadams-research/clinicite.git"
clinicite --help
pytest            # runs offline in about 10 s, no GPU or downloads
```

```python
from clinicite.rag.agent import CitingAgent, AgentConfig
from clinicite.llm import OpenAICompatibleLLM          # e.g. a local `vllm serve` endpoint
agent = CitingAgent(OpenAICompatibleLLM("Qwen/Qwen2.5-7B-Instruct"), searcher, scorer, AgentConfig())
ans = agent.answer("Does daily chlorhexidine bathing reduce CLABSI in ICU patients?")
for c in ans.claims:
    print(c.text, c.pmids, c.support_score)
```

## Reproduce

| Step | Command / notebook | Compute |
|---|---|---|
| 1. Corpus | `clinicite fetch-corpus --out corpus.jsonl --include-pubmedqa hf` | CPU, about 3–6 h with an NCBI API key |
| 2. Indexes | `clinicite build-index --corpus corpus.jsonl --index-dir index --encoder medcpt` (+ `--no-title`) | T4, about 2 h |
| 3. Retrieval eval | notebook `02_retrieval` | T4, under 1 h |
| 4. ADE | notebook `01_ade_extraction` | T4 ×2, about 3 h |
| 5. Write the eval set | `benchmark/` + `docs/annotation_guidelines.md`; `clinicite validate-set` | expert |
| 6. Generate answers | notebook `03_generate_answers` | T4 ×2, about 4 h |
| 7. Label (round 1) | `python -m clinicite.app.annotate_ui --items … --outputs … --corpus …` | expert |
| 8. Retest (round 2, ≥ 14 days later) | same, with `--round 2` | expert |
| 9. Judges, validation, leaderboard | notebook `04_judges_and_leaderboard` | T4 ×2 |
| 10. Release | `clinicite export-hf …` then `huggingface-cli upload` | — |

The full plan, outcomes and statistics are fixed in advance in [`docs/protocol.md`](docs/protocol.md).

## Design decisions worth knowing

* **The headline metric is strict.** *Verified-correct* = correct, every claim supported by its own citation,
  no hallucination. A right answer with a wrong citation does not count.
* **Citations are checked against what was retrieved.** A PMID the model never saw is removed and flagged.
  That is a fabricated citation, scored as hallucination by rule rather than by a judge.
* **Harm is defined by the expert, detected by the judge.** Key points are flagged safety-critical when the
  question is written. The judge only decides whether each point is present, so "harmful" never depends on
  the judge's opinion.
* **Kappa is not trusted alone.** Rare error types trigger the kappa paradox, so AC1, raw agreement and
  the prevalence index are always reported next to it.
* **A judge cannot be better than the expert's own consistency.** Judge κ is read against the expert's
  test–retest κ, and a judge counts as *reliable* only if it reaches ≥ 80% of that ceiling.
* **No data leakage in ADE.** The HF release repeats a sentence once per drug–effect pair, so splits
  are grouped by sentence.

## Repository layout

```
src/clinicite/
  data/        pubmed.py (E-utilities), pubmedqa.py, ade.py, corpus.py
  extraction/  features.py, train.py, zeroshot.py, metrics.py (error taxonomy)
  retrieval/   bm25.py, dense.py, hybrid.py, index.py, evaluate.py
  rag/         agent.py, prompts.py, verify.py, schema.py
  evaluation/  schema.py, annotate.py, agreement.py, labels.py, judges.py, judge_validation.py, leaderboard.py, validate_set.py
  app/         demo.py (Space), annotate_ui.py (labelling)
  cli.py, llm.py, release.py
notebooks/     01–04 Kaggle notebooks
docs/          protocol, annotation guidelines, datasheet, dataset card
benchmark/     evaluation-set template
space/         Hugging Face Space entry point
```

## Limitations

One expert (stability is measured, inter-expert agreement is not). Abstracts only, not full texts.
English only. Not for clinical use.

## Citation

See [`CITATION.cff`](CITATION.cff). Author: Juma Adams Awiti · ORCID [0009-0001-4548-2758](https://orcid.org/0009-0001-4548-2758).
