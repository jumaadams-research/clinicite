"""Fine-tune a biomedical encoder for ADE extraction (run on a Kaggle GPU).

Two models are trained from the same backbone:

1. Token classifier (DRUG / AE spans, BIO tags).
2. Relation classifier over typed entity markers.

``AdePipeline`` chains them so the output is (drug, effect) pairs — the same format the
zero-shot LLMs produce — and both are scored with ``metrics.evaluate_pairs``.

Backbones:
  * PubMedBERT: ``microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext``
  * BioLinkBERT: ``michiyasunaga/BioLinkBERT-base``
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from clinicite.data.ade import AdeSentence
from clinicite.extraction.features import (
    LABEL2ID,
    MARKERS,
    NER_LABELS,
    bio_labels,
    decode_bio,
    relation_candidates,
)
from clinicite.utils import require, set_seed

PUBMEDBERT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
BIOLINKBERT = "michiyasunaga/BioLinkBERT-base"


@dataclass
class TrainConfig:
    model_name: str = PUBMEDBERT
    output_dir: str = "runs/ade"
    epochs: int = 5
    lr: float = 3e-5
    batch_size: int = 16
    max_length: int = 192
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    seed: int = 13
    fp16: bool = True


def _ner_dataset(sentences: list[AdeSentence], tokenizer, max_length: int):
    datasets = require("datasets", "train")
    rows = {"input_ids": [], "attention_mask": [], "labels": []}
    for s in sentences:
        enc = tokenizer(s.text, truncation=True, max_length=max_length, return_offsets_mapping=True)
        rows["input_ids"].append(enc["input_ids"])
        rows["attention_mask"].append(enc["attention_mask"])
        rows["labels"].append(bio_labels(enc["offset_mapping"], s.drugs + s.effects))
    return datasets.Dataset.from_dict(rows)


def _re_dataset(sentences: list[AdeSentence], tokenizer, max_length: int):
    datasets = require("datasets", "train")
    cands = [c for s in sentences for c in relation_candidates(s)]
    enc = tokenizer([c.marked_text for c in cands], truncation=True, max_length=max_length)
    return datasets.Dataset.from_dict({**enc, "labels": [c.label for c in cands]})


def _training_args(cfg: TrainConfig, subdir: str, metric: str):
    transformers = require("transformers", "train")
    torch = require("torch", "train")
    return transformers.TrainingArguments(
        output_dir=str(Path(cfg.output_dir) / subdir),
        num_train_epochs=cfg.epochs,
        learning_rate=cfg.lr,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size * 2,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=metric,
        fp16=cfg.fp16 and torch.cuda.is_available(),
        seed=cfg.seed,
        report_to="none",
        logging_steps=50,
    )


def train_ner(train: list[AdeSentence], val: list[AdeSentence], cfg: TrainConfig) -> str:
    transformers = require("transformers", "train")
    set_seed(cfg.seed)
    tok = transformers.AutoTokenizer.from_pretrained(cfg.model_name)
    model = transformers.AutoModelForTokenClassification.from_pretrained(
        cfg.model_name,
        num_labels=len(NER_LABELS),
        id2label=dict(enumerate(NER_LABELS)),
        label2id=LABEL2ID,
    )

    def compute_metrics(p):
        preds = p.predictions.argmax(-1)
        mask = p.label_ids != -100
        gold, pred = p.label_ids[mask], preds[mask]
        ent = gold != LABEL2ID["O"]
        tp = ((pred == gold) & ent).sum()
        prec = tp / max((pred != LABEL2ID["O"]).sum(), 1)
        rec = tp / max(ent.sum(), 1)
        return {"token_f1": 2 * prec * rec / max(prec + rec, 1e-9)}

    trainer = transformers.Trainer(
        model=model,
        args=_training_args(cfg, "ner", "token_f1"),
        train_dataset=_ner_dataset(train, tok, cfg.max_length),
        eval_dataset=_ner_dataset(val, tok, cfg.max_length),
        data_collator=transformers.DataCollatorForTokenClassification(tok),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    out = str(Path(cfg.output_dir) / "ner-best")
    trainer.save_model(out)
    tok.save_pretrained(out)
    return out


def train_re(train: list[AdeSentence], val: list[AdeSentence], cfg: TrainConfig) -> str:
    transformers = require("transformers", "train")
    set_seed(cfg.seed)
    tok = transformers.AutoTokenizer.from_pretrained(cfg.model_name)
    tok.add_special_tokens({"additional_special_tokens": MARKERS})
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name, num_labels=2, id2label={0: "none", 1: "ade"}, label2id={"none": 0, "ade": 1}
    )
    model.resize_token_embeddings(len(tok))

    def compute_metrics(p):
        pred = p.predictions.argmax(-1)
        gold = p.label_ids
        tp = ((pred == 1) & (gold == 1)).sum()
        prec = tp / max((pred == 1).sum(), 1)
        rec = tp / max((gold == 1).sum(), 1)
        return {"rel_f1": 2 * prec * rec / max(prec + rec, 1e-9)}

    trainer = transformers.Trainer(
        model=model,
        args=_training_args(cfg, "re", "rel_f1"),
        train_dataset=_re_dataset(train, tok, cfg.max_length),
        eval_dataset=_re_dataset(val, tok, cfg.max_length),
        data_collator=transformers.DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    out = str(Path(cfg.output_dir) / "re-best")
    trainer.save_model(out)
    tok.save_pretrained(out)
    return out


class AdePipeline:
    """NER → candidate pairs → relation classifier → (drug, effect) pairs."""

    def __init__(self, ner_dir: str, re_dir: str, device: str | None = None, threshold: float = 0.5):
        transformers = require("transformers", "train")
        self.torch = require("torch", "train")
        self.device = device or ("cuda" if self.torch.cuda.is_available() else "cpu")
        self.ner_tok = transformers.AutoTokenizer.from_pretrained(ner_dir)
        self.ner = transformers.AutoModelForTokenClassification.from_pretrained(ner_dir).to(self.device).eval()
        self.re_tok = transformers.AutoTokenizer.from_pretrained(re_dir)
        self.re = transformers.AutoModelForSequenceClassification.from_pretrained(re_dir).to(self.device).eval()
        self.threshold = threshold

    def predict(self, sentences: list[AdeSentence], batch_size: int = 32) -> list[list[tuple[str, str]]]:
        torch = self.torch
        out: list[list[tuple[str, str]]] = []
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i : i + batch_size]
            enc = self.ner_tok([s.text for s in batch], truncation=True, max_length=256,
                               padding=True, return_offsets_mapping=True, return_tensors="pt")
            offsets = enc.pop("offset_mapping").tolist()
            with torch.no_grad():
                logits = self.ner(**{k: v.to(self.device) for k, v in enc.items()}).logits
            tags = logits.argmax(-1).cpu().tolist()
            for s, off, tg in zip(batch, offsets, tags):
                spans = decode_bio(s.text, [tuple(o) for o in off], tg)
                drugs = [x for x in spans if x.label == "DRUG"]
                effects = [x for x in spans if x.label == "AE"]
                cands = relation_candidates(s, drugs, effects)
                if not cands:
                    out.append([])
                    continue
                renc = self.re_tok([c.marked_text for c in cands], truncation=True, max_length=256,
                                   padding=True, return_tensors="pt")
                with torch.no_grad():
                    probs = self.re(**{k: v.to(self.device) for k, v in renc.items()}).logits.softmax(-1)[:, 1]
                out.append([(c.drug, c.effect) for c, p in zip(cands, probs.cpu().numpy()) if p >= self.threshold])
        return out


def save_report(report: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else str(o)))
