"""Build the Hugging Face dataset release: questions, model outputs, expert labels, leaderboard."""

from __future__ import annotations

import shutil
from pathlib import Path

from clinicite.evaluation.labels import latest, load_items, load_labels, load_outputs
from clinicite.evaluation.leaderboard import build_leaderboard, to_markdown
from clinicite.utils import write_jsonl

_PKG_DOCS = Path(__file__).resolve().parent / "_docs"  # inside an installed wheel
DOCS = _PKG_DOCS if _PKG_DOCS.exists() else Path(__file__).resolve().parents[2] / "docs"
CANARY = "CLINICITE-CANARY-7f3a9c2e-do-not-train"


def export_benchmark(items_path, outputs_path, labels_path, out_dir, annotator: str) -> Path:
    out = Path(out_dir)
    (out / "data").mkdir(parents=True, exist_ok=True)
    items, outputs = load_items(items_path), load_outputs(outputs_path)
    final = [i for i in items.values() if i.status == "final"]
    all_labels = load_labels(labels_path)
    expert = latest(all_labels, annotator, 1)

    write_jsonl(out / "data" / "questions.jsonl", ({**i.model_dump(mode="json"), "canary": CANARY} for i in final))
    write_jsonl(out / "data" / "model_outputs.jsonl", (o.model_dump() for o in outputs.values()))
    write_jsonl(out / "data" / "expert_labels.jsonl",
                (lab.model_dump(mode="json") for lab in all_labels if lab.annotator == annotator))
    rows = build_leaderboard(expert, outputs)
    write_jsonl(out / "data" / "leaderboard.jsonl", rows)
    (out / "LEADERBOARD.md").write_text(to_markdown(rows, label_source=annotator))

    card = DOCS / "dataset_card.md"
    if card.exists():
        shutil.copy(card, out / "README.md")
    for extra in ("datasheet.md", "annotation_guidelines.md"):
        if (DOCS / extra).exists():
            shutil.copy(DOCS / extra, out / extra)
    return out
