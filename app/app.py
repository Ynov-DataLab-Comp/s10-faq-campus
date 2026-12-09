import gradio as gr
from datasets import load_dataset
from transformers import pipeline

MODEL_ID = "datalab-comp-ynov/s10-faq-campus-groupeA"            # à adapter
DATASET_ID = "datalab-comp-ynov/s10-faq-campus-dataset-groupeA"  # à adapter
SEUIL = 0.2  # seuil choisi dans 03_evaluation

qa = pipeline("question-answering", model=MODEL_ID)
docs = {}
for split in ["train", "validation", "test"]:
    for ex in load_dataset(DATASET_ID, split=split):
        docs[ex["title"]] = ex["context"]

def repondre(question, titre):
    out = qa(question=question, context=docs[titre], handle_impossible_answer=True)
    if not out["answer"] or out["score"] < SEUIL:
        return "Je ne trouve pas la réponse dans ce document.", docs[titre]
    d, f = out["start"], out["end"]
    ctx = docs[titre]
    return f"{out['answer']}  (confiance {out['score']:.0%})", ctx[:d] + "**" + ctx[d:f] + "**" + ctx[f:]

gr.Interface(
    fn=repondre,
    inputs=[gr.Textbox(label="Question"), gr.Dropdown(sorted(docs), label="Document")],
    outputs=[gr.Textbox(label="Réponse"), gr.Markdown(label="Passage")],
    title="Assistant FAQ du campus",
    description="Répondre aux questions fréquentes des étudiants à partir des documents du campus.",
).launch()
