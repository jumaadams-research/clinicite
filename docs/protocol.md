# Study protocol and analysis plan

Fix this plan **before** running the models on the evaluation set, and commit it with a date. Deviations
are reported as deviations.

## Research questions

1. **RQ1 — Verifiable correctness.** How often do retrieval-augmented open-weight LLMs give clinically
   correct answers in which every claim is supported by the abstract it cites?
2. **RQ2 — What helps.** How much do retrieval, question decomposition and self-verification change
   correctness, citation support, harmful omissions and hallucination, compared with closed-book answers?
3. **RQ3 — Can a judge be trusted.** How well do automated judges agree with an expert, per error type,
   compared with the expert's own test–retest reliability, and where do they fail?
4. **RQ4 — Extraction.** How does a fine-tuned biomedical encoder compare with zero-shot LLMs for
   drug–adverse-event extraction, and what kinds of error does each make?

## Design

| Component | Setting |
|---|---|
| Retrieval corpus | ~500k PubMed abstracts, medication-safety / pharmacotherapy / nursing-care MeSH domain, 2000–2025, plus every PubMedQA PQA-L source article and every `required_evidence` PMID |
| Retrieval eval | PubMedQA PQA-L (1,000 questions), gold = source PMID; with- and without-title indexes |
| Systems | ≥ 3 open-weight instruction models × {closed-book, single-query RAG, decompose + verify RAG} |
| Decoding | temperature 0, fixed seed, prompt version recorded in every output |
| Labelling | one expert (registered nurse with a PhD), blinded to system, random order; 20% retest after ≥ 14 days |
| Judges | ≥ 2 judge LLMs; variants: single sample, self-consistency (5 samples), NLI citation scorer |

## Primary outcome

**Verified-correct rate**: the share of answers that are *correct* **and** have every claim *supported*
**and** contain no hallucination. This is reported per system with a bootstrap 95% CI.

## Secondary outcomes

Correctness (3-level), claim support rate, harmful-omission rate, hallucination rate, invalid-citation rate;
retrieval Recall@{1,5,10,20,50,100}, MRR@10, nDCG@10; ADE strict and lenient pair-level F1 plus error-type
distribution.

## Statistics

* CIs: non-parametric bootstrap (2,000 resamples) over questions. Claim-level statistics are clustered
  by answer.
* System comparisons: paired bootstrap on shared questions. Treat comparisons of the top system against
  each other system as one family and apply Holm correction.
* Agreement: Cohen's κ (linear-weighted for ordinal correctness), Gwet's AC1, PABAK, prevalence and bias
  indices. κ alone is not interpreted for rare error types.
* Judge reliability verdict per error type:
  * **reliable**: κ ≥ 0.6, lower CI bound ≥ 0.4, and κ ≥ 0.8 × the expert's test–retest κ;
  * **unreliable**: κ < 0.4 or lower CI bound < 0.2;
  * otherwise **use with caution**.
  Strata with n ≥ 15 and κ < 0.4 are reported as regions where the judge fails.
* Judge ranking validity: Kendall's τ between expert-based and judge-based system rankings.

## Sample size

With 180 questions × 9 system configurations = 1,620 labelled answers. For a binary error type with
prevalence 0.2 and expected κ = 0.6, n = 1,620 gives a κ 95% CI half-width of about 0.05; the
324-answer retest subset gives about 0.11 (large-sample standard-error approximation). If labelling time is short,
label all answers from 3 configurations first (540), then extend.

## Threats to validity

* **Single expert.** Test–retest measures stability, not inter-expert agreement. A second clinician
  could double-label a 10% subset; this is listed as future work.
* **Title leakage in PubMedQA.** Addressed by the no-title index.
* **Judge contamination / self-preference.** Measured by stratifying on judge family = answer family.
* **Abstract-only evidence.** Full texts can support claims that abstracts do not. The benchmark measures
  support by the abstract, and states this.
