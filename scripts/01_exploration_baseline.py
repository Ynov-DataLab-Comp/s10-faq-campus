# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "evaluate",
#     "pandas",
#     "protobuf",
#     "sentencepiece",
#     "torch",
#     "transformers",
# ]
# ///

# S10 · Assistant FAQ du campus · Exploration + baseline du modèle de base
# Lancer sur GPU Hugging Face : tâche VS Code "HF Job : lancer un script"
#   ou  .\job.ps1 -Script scripts\01_exploration_baseline.py -Flavor t4-small

import os
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)

# 01 · Exploration + baseline
# Le modèle `etalab-ia/camembert-base-squadFR-fquad-piaf` est déjà entraîné en QA français (PIAF / FQuAD) : on mesure ce qu'il donne **avant** fine-tuning sur nos données.

# Config du groupe : lue dans projet.env (passée par job.ps1 / local.ps1)
HF_ORG = os.environ.get("HF_ORG", "ynov")   # défini dans projet.env
GROUPE = os.environ.get("GROUPE", "groupeA")       # défini dans projet.env
MODEL_ID = f"{HF_ORG}/datalab-s10-faq-campus-{GROUPE}"
DATASET_ID = f"{HF_ORG}/datalab-s10-faq-campus-dataset-{GROUPE}"
CHECKPOINT = "etalab-ia/camembert-base-squadFR-fquad-piaf"

from datasets import load_dataset
ds = load_dataset(DATASET_ID)
print(ds)

import pandas as pd
for k in ds:
    d = ds[k]
    print(k, len(d), "questions,", sum(1 for a in d["answers"] if not a["text"]), "sans réponse")
print(pd.Series([len(c.split()) for c in ds["train"]["context"]]).describe())

import torch, evaluate, pandas as pd
from transformers import pipeline
squad = evaluate.load("squad_v2")

def evaluer(model_id, split="test", seuil=None):
    qa = pipeline("question-answering", model=model_id, device=0 if torch.cuda.is_available() else -1)
    preds, refs, lignes = [], [], []
    for ex in ds[split]:
        out = qa(question=ex["question"], context=ex["context"], handle_impossible_answer=True)
        rep = out["answer"] if (seuil is None or out["score"] >= seuil) else ""
        preds.append({"id": ex["id"], "prediction_text": rep, "no_answer_probability": 0.0})
        refs.append({"id": ex["id"], "answers": ex["answers"]})
        lignes.append({"question": ex["question"], "attendu": (ex["answers"]["text"] or [""])[0], "prédit": rep, "score": round(out["score"], 3)})
    r = squad.compute(predictions=preds, references=refs)
    res = {"exact": r["exact"], "f1": r["f1"]}
    if "HasAns_f1" in r: res["f1_avec_reponse"] = r["HasAns_f1"]
    if "NoAns_f1" in r: res["f1_sans_reponse"] = r["NoAns_f1"]
    return {k: round(v, 1) for k, v in res.items()}, pd.DataFrame(lignes)

res, details = evaluer(CHECKPOINT)
print(res)
print(details.head(20))
