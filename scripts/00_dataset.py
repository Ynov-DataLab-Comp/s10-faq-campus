# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "datasets",
#     "huggingface_hub",
#     "pandas",
# ]
# ///

# S10 · Assistant FAQ du campus · Contrôle et publication du dataset sur le Hub
# Lancer en LOCAL (lit les fichiers du repo) : tâche VS Code "Local : lancer un script"
#   ou  .\local.ps1 -Script scripts\00_dataset.py

import os
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)

# 00 · Construction du dataset QA (format SQuAD v2)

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
creer_repo(DATASET_ID, "dataset")
creer_repo(MODEL_ID)

import pandas as pd
passages = pd.read_csv("data/passages.csv").set_index("passage_id")
qa = pd.read_csv("data/qa.csv", keep_default_na=False)
print(len(passages), "passages |", len(qa), "questions |", (qa.reponse == "").sum(), "sans réponse")

# Vérification : chaque réponse doit être un morceau exact du passage

lignes, problemes = [], []
for k, row in qa.iterrows():
    ctx = passages.loc[row.passage_id, "texte"]
    rep = row.reponse.strip()
    if rep and rep not in ctx:
        problemes.append((k + 2, row.question, rep)); continue
    if rep and ctx.count(rep) > 1:
        print(f"ligne {k + 2} : réponse présente plusieurs fois, 1re occurrence retenue")
    lignes.append({"id": f"q{k}", "title": passages.loc[row.passage_id, "titre"], "passage_id": row.passage_id,
                   "context": ctx, "question": row.question.strip(),
                   "answers": {"text": [rep] if rep else [], "answer_start": [ctx.index(rep)] if rep else []}})
for p in problemes:
    print("Réponse introuvable ligne %s : %s -> %s" % p)
assert not problemes, "Corriger qa.csv (copier-coller exact depuis le passage)"

# Découpage par passage
# Toutes les questions d'un même passage vont dans le même split, sinon le test est trop facile.

import random
from datasets import Dataset, DatasetDict
ids = sorted(passages.index); random.Random(42).shuffle(ids)
n = len(ids); coupe = {"train": ids[: int(.7 * n)], "validation": ids[int(.7 * n): int(.85 * n)], "test": ids[int(.85 * n):]}
ds = DatasetDict({k: Dataset.from_list([l for l in lignes if l["passage_id"] in v]) for k, v in coupe.items()})
print(ds)
ds.push_to_hub(DATASET_ID); print("https://huggingface.co/datasets/" + DATASET_ID)

from huggingface_hub import DatasetCard
card = DatasetCard(f"""---
language: [fr]
license: cc-by-4.0
task_categories: [question-answering]
---
# {DATASET_ID}

Dataset créé par le groupe {GROUPE} du Datalab Comp. (YLabs Ynov), projet S10 Assistant FAQ du campus.

## Contenu
Paires question / réponse au format SQuAD v2 construites à partir de documents publics du campus. Une partie des questions n'a pas de réponse dans le passage.

## Constitution
(qui a écrit / collecté les données, comment, en combien de temps)

## Limites et biais
(style limité, nombre d'auteurs, couverture des cas, anonymisation)
""")
card.push_to_hub(DATASET_ID)
print("Dataset card publiée : https://huggingface.co/datasets/" + DATASET_ID)
