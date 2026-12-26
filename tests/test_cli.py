import json

import pytest

from clinicite.cli import main
from clinicite.evaluation.labels import save_labels
from clinicite.release import export_benchmark
from clinicite.utils import read_jsonl, write_jsonl
from tests.test_evaluation import _simulate


@pytest.fixture
def bench(tmp_path):
    items, outputs, expert, judge = _simulate(n_q=30)
    write_jsonl(tmp_path / "items.jsonl", (i.model_dump(mode="json") for i in items.values()))
    write_jsonl(tmp_path / "outputs.jsonl", (o.model_dump() for o in outputs.values()))
    save_labels(tmp_path / "expert.jsonl", expert.values(), append=False)
    save_labels(tmp_path / "judge.jsonl", judge.values(), append=False)
    return tmp_path


def test_leaderboard_and_validate_judge_cli(bench, capsys):
    main(["leaderboard", "--labels", str(bench / "expert.jsonl"), "--outputs", str(bench / "outputs.jsonl"),
          "--annotator", "expert:juma", "--markdown", str(bench / "lb.md")])
    assert "qwen-7b|rag" in (bench / "lb.md").read_text()
    main(["validate-judge", "--items", str(bench / "items.jsonl"), "--outputs", str(bench / "outputs.jsonl"),
          "--expert-labels", str(bench / "expert.jsonl"), "--judge-labels", str(bench / "judge.jsonl"),
          "--annotator", "expert:juma", "--out", str(bench / "jv.json")])
    rep = json.loads((bench / "jv.json").read_text())
    assert rep["n_outputs"] == 90 and "verdicts" in rep
    assert "Judge validation" in capsys.readouterr().out


def test_validate_set_cli_exit_code(bench):
    with pytest.raises(SystemExit) as e:
        main(["validate-set", "--items", str(bench / "items.jsonl")])
    assert e.value.code == 0


def test_export_hf(bench):
    out = export_benchmark(bench / "items.jsonl", bench / "outputs.jsonl", bench / "expert.jsonl",
                           bench / "hf", "expert:juma")
    qs = read_jsonl(out / "data" / "questions.jsonl")
    assert len(qs) == 30 and qs[0]["canary"].startswith("CLINICITE-CANARY")
    assert (out / "LEADERBOARD.md").exists() and (out / "README.md").exists()
    assert (out / "annotation_guidelines.md").exists()
