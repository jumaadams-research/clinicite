# Evaluation set — authoring workspace

* `questions_template.jsonl` shows the format with three **draft examples only**. Replace them with your
  own 150–200 items, written following `docs/annotation_guidelines.md` Part A.
* The questions, reference answers, key points and evidence must be written by the clinical expert;
  this is what makes the benchmark expert-validated.
* Validate before labelling: `clinicite validate-set --items benchmark/questions.jsonl --corpus corpus.jsonl --pubmedqa hf`
