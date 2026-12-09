# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "evaluate",
#     "huggingface_hub",
#     "pandas",
#     "protobuf",
#     "sentencepiece",
#     "torch",
#     "transformers",
# ]
# ///

# S10 · Assistant FAQ du campus · Évaluation, figures, analyse d'erreurs
# Lancer sur GPU Hugging Face : tâche VS Code "HF Job : lancer un script"
#   ou  .\job.ps1 -Script scripts\03_evaluation.py -Flavor t4-small

import os
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)

# 03 · Évaluation
# Exact match / F1 sur le test, comparaison avec la baseline, et comportement quand la réponse n'existe pas.

# Config du groupe : lue dans projet.env (passée par job.ps1 / local.ps1)
HF_ORG = os.environ.get("HF_ORG", "ynov")   # défini dans projet.env
GROUPE = os.environ.get("GROUPE", "groupeA")       # défini dans projet.env
MODEL_ID = f"{HF_ORG}/datalab-s10-faq-campus-{GROUPE}"
DATASET_ID = f"{HF_ORG}/datalab-s10-faq-campus-dataset-{GROUPE}"
CHECKPOINT = "etalab-ia/camembert-base-squadFR-fquad-piaf"

# Création des repos dans le resource group Ynov du labo (sinon le Hub refuse l'écriture)
from huggingface_hub import create_repo
RESOURCE_GROUP_ID = os.environ.get("RESOURCE_GROUP_ID") or None
def creer_repo(repo_id, repo_type="model"):
    create_repo(repo_id, repo_type=repo_type, exist_ok=True, resource_group_id=RESOURCE_GROUP_ID)
creer_repo(MODEL_ID)

from datasets import load_dataset
ds = load_dataset(DATASET_ID)
print(ds)

from huggingface_hub import upload_file
def publier_figure(path):
    """Envoie une figure / un CSV dans le repo du modèle (dossier eval/) pour la récupérer et la mettre dans docs/figures/."""
    upload_file(path_or_fileobj=path, path_in_repo=f"eval/{path}", repo_id=MODEL_ID)
    print("→", f"https://huggingface.co/{MODEL_ID}/blob/main/eval/{path}")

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

res_base, _ = evaluer(CHECKPOINT)
res_ft, details = evaluer(MODEL_ID)
comp = pd.DataFrame([res_base, res_ft], index=["baseline PIAF", "fine-tuné"])
comp.to_csv("comparaison.csv"); publier_figure("comparaison.csv")
print(comp)

# Questions sans réponse : choix d'un seuil de confiance
# En dessous du seuil, l'assistant répond "je ne trouve pas la réponse dans ce document".

lignes = []
for seuil in [None, 0.1, 0.2, 0.3, 0.5]:
    r_, _ = evaluer(MODEL_ID, seuil=seuil)
    lignes.append({"seuil": seuil or "aucun", **r_})
pd.DataFrame(lignes)

print(details[details["attendu"] != details["prédit"]])
