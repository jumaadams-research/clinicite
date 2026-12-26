---
license: cc-by-4.0
language: [en]
pretty_name: CliniCite
task_categories: [question-answering, text-classification]
tags: [medical, nursing, rag, citation, llm-as-judge, evaluation, pubmed, benchmark]
size_categories: [1K<n<10K]
configs:
  - config_name: questions
    data_files: data/questions.jsonl
  - config_name: model_outputs
    data_files: data/model_outputs.jsonl
  - config_name: expert_labels
    data_files: data/expert_labels.jsonl
  - config_name: leaderboard
    data_files: data/leaderboard.jsonl
---

# CliniCite: verifiable clinical question answering

**Do retrieval-augmented LLMs give clinically correct answers whose citations actually support the claim,
and can an automated judge be trusted to measure that?**

CliniCite has clinical and nursing questions written by a registered nurse, each with a reference answer,
safety-flagged key points and required PubMed evidence. It also has blinded answers from open-weight
models and expert labels for correctness, claim-level citation support, harmful omission and
hallucination. A 20% subset was relabelled ≥ 14 days later to measure expert reliability.

* Code, harness and judges: https://github.com/jumaadams-research/clinicite (`pip install clinicite`)
* Live demo: https://huggingface.co/spaces/jumaadams-research/clinicite
* Datasheet: `datasheet.md` · Labelling guidelines: `annotation_guidelines.md`

## Headline metric

**Verified-correct rate** = the answer is correct **and** every claim is supported by its cited abstract
**and** there is no hallucination. See `LEADERBOARD.md`.

## Files

| Config | One row per | Key fields |
|---|---|---|
| `questions` | question | `question`, `reference_answer`, `key_points[{text, safety_critical}]`, `required_evidence`, `category`, `answerable_from_literature` |
| `model_outputs` | model answer | `output_id`, `qid`, `system_id`, `answer`, `claims[{text, pmids, invalid_pmids}]`, `retrieved` |
| `expert_labels` | label | `output_id`, `round` (1 = benchmark, 2 = retest), `correctness`, `claim_labels`, `harmful_omission`, `hallucination` |
| `leaderboard` | system | rates with bootstrap 95% CIs |

## Evaluate your own system

```python
from clinicite.evaluation.judges import LLMJudge   # validated judge; see judge-reliability table
```
Run your system on `questions`, then score it with the judge for the error types the judge is reliable
on, and report expert-validated κ next to every judge-based number.

## Limitations
One expert; abstract-only evidence; English; not for clinical use. Canary: `CLINICITE-CANARY-7f3a9c2e-do-not-train`.

## Citation
```bibtex
@misc{awiti2026clinicite,
  title  = {CliniCite: Verifiable Clinical Question Answering and Expert-Validated LLM Judges},
  author = {Awiti, Juma Adams},
  year   = {2026},
  url    = {https://huggingface.co/datasets/jumaadams-research/clinicite}
}
```
