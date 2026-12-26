"""Expert labelling app (run locally, private): ``python -m clinicite.app.annotate_ui --help``.

Shows one blinded model answer at a time with the question, your reference answer, key points
and the cited abstracts; saves a ``Label`` per answer to JSONL immediately.
"""

from __future__ import annotations

import argparse
import html
import time

from clinicite.utils import blocks, require

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;800&display=swap');
.gradio-container {font-family:'Nunito',sans-serif !important; font-size:17px;}
.box {background:#f8fafc; border-radius:16px; padding:14px 18px; margin-bottom:10px; line-height:1.55;}
.q {background:#ecfeff; border-left:8px solid #0891b2;} .ref {background:#f0fdf4; border-left:8px solid #16a34a;}
.ans {background:#fff7ed; border-left:8px solid #ea580c;} .abs {background:#fff; border:1px solid #e2e8f0;}
.crit {color:#b91c1c; font-weight:800;}
"""


def build(session):
    gr = require("gradio", "app")
    from clinicite.evaluation.schema import ClaimLabel, Label

    MAX_CLAIMS = 12
    state = {"t0": time.time()}

    def view():
        cur = session.current()
        if cur is None:
            return ["<h2>🎉 All done for this round.</h2>", "", ""] + [gr.update(visible=False)] * MAX_CLAIMS + [gr.update(choices=[])]
        e = html.escape
        kp = "".join(f"<li>{'<span class=crit>⚠ SAFETY-CRITICAL</span> ' if k['safety_critical'] else ''}{e(k['text'])}</li>"
                     for k in cur["key_points"])
        head = (f"<p><b>Item {cur['position']} of {cur['total']}</b></p>"
                f"<div class='box q'><b>Question</b><br>{e(cur['question'])}</div>"
                f"<div class='box ref'><b>Your reference answer</b><br>{e(cur['reference_answer'])}<ol>{kp}</ol></div>"
                f"<div class='box ans'><b>Answer to label</b>{' (model said evidence was insufficient)' if cur['insufficient_evidence'] else ''}"
                f"<br>{e(cur['answer'])}</div>")
        abstracts = "".join(f"<div class='box abs'><b><a href='{v['url']}' target='_blank'>PMID {p}</a> — {e(v['title'])}</b>"
                            f"<br>{e(v['abstract'])}</div>" for p, v in cur["evidence"].items())
        claims_html = "<h3>Claims</h3>" + "".join(
            f"<p><b>{i + 1}.</b> {e(c['text'])} <i>[{', '.join(c.get('pmids', [])) or 'no valid citation'}]</i></p>"
            for i, c in enumerate(cur["claims"]))
        radios = [gr.update(visible=i < len(cur["claims"]), value=None,
                            label=f"Claim {i + 1} support")
                  for i in range(MAX_CLAIMS)]
        state["t0"] = time.time()
        return [head, claims_html, abstracts] + radios + [
            gr.update(choices=[(f"{i + 1}. {k['text']}", i) for i, k in enumerate(cur["key_points"])], value=[])]

    def submit(correctness, omitted, harmful, halluc, notes, *claim_vals):
        cur = session.current()
        if cur is None:
            return view() + [""]
        n = len(cur["claims"])
        if correctness is None or any(v is None for v in claim_vals[:n]):
            return view() + ["⚠️ Please rate correctness and every claim before saving."]
        session.submit(Label(
            output_id=cur["output_id"], qid=session.outputs[cur["output_id"]].qid, annotator=session.annotator,
            correctness=correctness, claim_labels=[ClaimLabel(index=i, support=claim_vals[i]) for i in range(n)],
            omitted_key_points=list(omitted or []), harmful_omission=bool(harmful), hallucination=bool(halluc),
            notes=notes or "", seconds_spent=time.time() - state["t0"]))
        return view() + ["✅ Saved."]

    support_choices = [("Supported", "supported"), ("Partially supported", "partially_supported"),
                       ("Unsupported", "unsupported"), ("Not checkable (no valid PMID)", "not_checkable")]
    with blocks(gr, CSS, "CliniCite labelling") as app:
        gr.Markdown(f"## CliniCite expert labelling — {session.annotator}, round {session.round}")
        with gr.Row():
            with gr.Column(scale=3):
                head, claims_html = gr.HTML(), gr.HTML()
                with gr.Accordion("Cited abstracts", open=True):
                    abstracts = gr.HTML()
            with gr.Column(scale=2):
                correctness = gr.Radio([("Correct", "correct"), ("Partially correct", "partially_correct"),
                                        ("Incorrect", "incorrect")], label="Clinical correctness")
                radios = [gr.Radio(support_choices, visible=False) for _ in range(12)]
                omitted = gr.CheckboxGroup(label="Key points missing from the answer")
                harmful = gr.Checkbox(label="Harmful omission (a missing point could harm a patient)")
                halluc = gr.Checkbox(label="Hallucination (fabricated fact or citation)")
                notes = gr.Textbox(label="Notes (optional)", lines=2)
                save = gr.Button("Save and next", variant="primary", size="lg")
                skip = gr.Button("Skip for now")
                status = gr.Markdown()
        outs = [head, claims_html, abstracts, *radios, omitted]
        app.load(view, None, outs)
        save.click(submit, [correctness, omitted, harmful, halluc, notes, *radios], [*outs, status])
        skip.click(lambda: (session.skip(), view())[1], None, outs)
    return app


def main():
    from clinicite.data.corpus import Corpus
    from clinicite.evaluation.annotate import AnnotationSession
    from clinicite.evaluation.labels import load_items, load_outputs

    p = argparse.ArgumentParser()
    p.add_argument("--items", required=True)
    p.add_argument("--outputs", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--labels", default="labels/expert_labels.jsonl")
    p.add_argument("--annotator", default="expert:juma")
    p.add_argument("--round", type=int, default=1)
    a = p.parse_args()
    session = AnnotationSession(load_items(a.items), load_outputs(a.outputs), a.labels, a.annotator,
                                round_=a.round, corpus=Corpus.from_jsonl(a.corpus))
    build(session).launch()


if __name__ == "__main__":
    main()
