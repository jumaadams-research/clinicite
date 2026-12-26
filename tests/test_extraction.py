from clinicite.data.ade import Span, group_relation_rows, split_sentences
from clinicite.extraction.features import (
    LABEL2ID,
    bio_labels,
    decode_bio,
    mark_pair,
    relation_candidates,
)
from clinicite.extraction.metrics import evaluate_pairs, score_sentence
from clinicite.extraction.zeroshot import parse_pairs

TEXT = "Severe hepatotoxicity developed after isoniazid and rifampicin therapy."


def _rows():
    return [
        {"text": TEXT, "drug": "isoniazid", "effect": "hepatotoxicity",
         "indexes": {"drug": {"start_char": [38], "end_char": [47]},
                     "effect": {"start_char": [7], "end_char": [21]}}},
        {"text": TEXT, "drug": "rifampicin", "effect": "hepatotoxicity",
         "indexes": {"drug": {"start_char": [52], "end_char": [62]},
                     "effect": {"start_char": [7], "end_char": [21]}}},
    ]


def test_grouping_merges_rows_and_adds_negatives():
    sents = group_relation_rows(_rows(), negatives=["Aspirin was given for pain."])
    assert len(sents) == 2
    pos = next(s for s in sents if s.pairs)
    assert pos.pairs == {("isoniazid", "hepatotoxicity"), ("rifampicin", "hepatotoxicity")}
    assert len(pos.drugs) == 2 and len(pos.effects) == 1
    assert pos.drugs[0].text == "isoniazid"


def test_split_is_grouped_and_deterministic():
    rows = [{"text": f"Drug{i} caused rash{i}.", "drug": f"Drug{i}", "effect": f"rash{i}", "indexes": {}}
            for i in range(50)]
    sents = group_relation_rows(rows, [f"neg {i}" for i in range(20)])
    a, b = split_sentences(sents), split_sentences(sents)
    assert [s.sid for s in a["test"]] == [s.sid for s in b["test"]]
    ids = [set(s.sid for s in v) for v in a.values()]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2])
    assert sum(map(len, ids)) == 70


def test_bio_roundtrip():
    text = "aspirin caused gi bleeding"
    offsets = [(0, 0), (0, 7), (8, 14), (15, 17), (18, 26), (0, 0)]
    spans = [Span(0, 7, "aspirin", "DRUG"), Span(15, 26, "gi bleeding", "AE")]
    labels = bio_labels(offsets, spans)
    assert labels[1] == LABEL2ID["B-DRUG"] and labels[3] == LABEL2ID["B-AE"] and labels[4] == LABEL2ID["I-AE"]
    assert [(s.text, s.label) for s in decode_bio(text, offsets, labels)] == [("aspirin", "DRUG"), ("gi bleeding", "AE")]


def test_markers_and_candidates():
    sent = group_relation_rows(_rows())[0]
    marked = mark_pair(sent.text, sent.drugs[0], sent.effects[0])
    assert "[AE] hepatotoxicity [/AE]" in marked and "[DRUG] isoniazid [/DRUG]" in marked
    adj = mark_pair("ab", Span(0, 1, "a", "DRUG"), Span(1, 2, "b", "AE"))
    assert adj == "[DRUG] a [/DRUG][AE] b [/AE]"
    cands = relation_candidates(sent)
    assert len(cands) == 2 and all(c.label == 1 for c in cands)


def test_error_taxonomy():
    gold = [("isoniazid", "hepatotoxicity"), ("rifampicin", "hepatotoxicity")]
    pred = [("isoniazid", "severe hepatotoxicity"), ("ethambutol", "hepatotoxicity")]
    r = score_sentence(TEXT, gold, pred)
    kinds = sorted(k for k, _ in r.errors)
    assert r.tp == 0 and r.lenient_tp == 1
    assert kinds == ["boundary", "hallucinated_span", "missed_drug"]
    res = evaluate_pairs([TEXT, "Aspirin was given for pain."], [gold, []],
                         [gold, [("aspirin", "pain")]])
    assert res["strict"]["precision"] == 2 / 3 and res["strict"]["recall"] == 1.0
    assert res["errors"]["negative_sentence_fp"] == 1


def test_zero_shot_parsing():
    pairs, ok = parse_pairs('Sure! {"pairs": [{"drug": "isoniazid", "adverse_effect": "hepatotoxicity"}]}')
    assert ok and pairs == [("isoniazid", "hepatotoxicity")]
    assert parse_pairs("no json here") == ([], False)
