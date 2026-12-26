"""Zero-shot (and optional few-shot) drug–ADE extraction with open-weight LLMs."""

from __future__ import annotations

from clinicite.data.ade import AdeSentence
from clinicite.llm import LLM, extract_json

SYSTEM = (
    "You are a pharmacovigilance expert. Extract adverse drug events from a sentence of a "
    "medical case report. An adverse drug event is an unintended, harmful effect that the "
    "sentence attributes to a drug. Do NOT extract the condition the drug was given for "
    "(the indication). Copy drug and effect text exactly as written in the sentence."
)

USER = (
    "Sentence: {text}\n\n"
    'Return JSON only: {{"pairs": [{{"drug": "...", "adverse_effect": "..."}}]}}. '
    'Return {{"pairs": []}} if there is no adverse drug event.'
)

FEW_SHOT = [
    ("Hepatotoxicity developed after 3 weeks of isoniazid therapy.",
     '{"pairs": [{"drug": "isoniazid", "adverse_effect": "Hepatotoxicity"}]}'),
    ("Methotrexate was started for her rheumatoid arthritis.", '{"pairs": []}'),
]


def build_messages(text: str, few_shot: bool = False) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}]
    if few_shot:
        for s, a in FEW_SHOT:
            msgs += [{"role": "user", "content": USER.format(text=s)}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": USER.format(text=text)})
    return msgs


def parse_pairs(raw: str) -> tuple[list[tuple[str, str]], bool]:
    """Returns (pairs, parse_ok). Invalid output counts as an empty prediction."""
    try:
        obj = extract_json(raw)
    except ValueError:
        return [], False
    items = obj.get("pairs", []) if isinstance(obj, dict) else obj
    pairs = []
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict):
            d = it.get("drug") or ""
            e = it.get("adverse_effect") or it.get("effect") or ""
            if isinstance(d, str) and isinstance(e, str) and d.strip() and e.strip():
                pairs.append((d.strip(), e.strip()))
    return pairs, True


def predict_zero_shot(llm: LLM, sentences: list[AdeSentence], few_shot: bool = False) -> dict:
    raw = llm.chat_batch([build_messages(s.text, few_shot) for s in sentences], temperature=0.0, max_tokens=256)
    parsed = [parse_pairs(r) for r in raw]
    return {
        "model": llm.name,
        "predictions": [p for p, _ in parsed],
        "parse_failure_rate": sum(not ok for _, ok in parsed) / max(len(parsed), 1),
        "raw": raw,
    }
