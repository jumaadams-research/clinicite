"""Hugging Face Space entry point. Upload space/data/{corpus.jsonl,index/} (or a smaller demo
slice of the corpus) and set CLINICITE_LLM and OPENAI_API_KEY as Space secrets."""

from clinicite.app.demo import build_app

demo = build_app()

if __name__ == "__main__":
    demo.launch()
