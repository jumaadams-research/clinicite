# Datasheet for the CliniCite benchmark

Follows *Datasheets for Datasets* (Gebru et al., 2021). Fields marked **[fill]** are completed at release.

## Motivation
* **Purpose.** To measure whether retrieval-augmented LLMs give clinically correct answers whose cited
  PubMed abstracts actually support each claim, and whether automated judges can be trusted to measure this.
* **Creator.** Juma Adams Awiti (ORCID 0009-0001-4548-2758), registered nurse (PhD, nursing).
* **Funding.** None.

## Composition
* **Instances.** (1) Clinical questions with an expert reference answer, key points (safety-critical
  flagged) and required-evidence PMIDs. (2) Answers from open-weight models, blinded. (3) Expert labels
  per answer: correctness, claim-level citation support, harmful omission, hallucination; a 20%
  retest subset labelled twice.
* **Counts.** [fill] questions; [fill] model answers; [fill] expert labels; [fill] retest labels.
* **Label distribution.** [fill: table by category and by label]
* **Missing data.** Answers that could not be parsed are kept and labelled (usually *incorrect* or
  *not_checkable*).
* **Confidential or sensitive data.** None. No patient data. All evidence is public PubMed abstracts.
* **Known limitations.** One expert. Abstract-only evidence. English only. Mostly from the perspective
  of adult acute and chronic care.

## Collection process
* Questions were written by the creator from clinical experience **before** any model output was seen.
* Evidence was found by manual PubMed search. Each PMID was checked against its abstract.
* Model answers were produced with fixed prompts (version in each record), temperature 0.
* Labelling used the blinded tool in this repository, following `annotation_guidelines.md` v[fill].
* Timeframe: [fill].

## Preprocessing
Abstracts were parsed from PubMed XML. Structured abstracts keep their section labels. No other changes.

## Uses
* **Intended.** Evaluating clinical RAG systems and LLM judges; studying citation faithfulness.
* **Not intended.** Clinical decision-making; certifying any system as safe for patient care; training
  models to be evaluated on this same set.
* **Contamination.** Do not train on the test questions. A canary string is included in every file:
  `CLINICITE-CANARY-7f3a9c2e-do-not-train`.

## Distribution
* Hugging Face Datasets, license CC BY 4.0 (questions and labels). Model outputs follow the licences of
  the generating models. PubMed abstracts are referenced by PMID and not redistributed.

## Maintenance
* Maintained by the creator. Errors can be reported as GitHub issues. Versions are semantic (v1.0 = first
  public release); label corrections increase the minor version.

## Reliability
* Expert test–retest agreement per error type (κ, AC1, 95% CI): [fill from `clinicite agreement`].
