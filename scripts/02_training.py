# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "huggingface_hub",
#     "protobuf",
#     "sentencepiece",
#     "torch",
#     "transformers",
# ]
# ///

# S10 · Assistant FAQ du campus · Fine-tuning + publication du modèle
# Lancer sur GPU Hugging Face : tâche VS Code "HF Job : lancer un script"
#   ou  .\job.ps1 -Script scripts\02_training.py -Flavor t4-small

import os

# 02 · Fine-tuning QA
# Fine-tuning extractif (début / fin de la réponse dans le passage). Les questions sans réponse pointent sur le token [CLS].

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

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(CHECKPOINT)
MAX_LEN, STRIDE = 384, 128

def preparer(batch):
    enc = tok([q.strip() for q in batch["question"]], batch["context"], truncation="only_second",
              max_length=MAX_LEN, stride=STRIDE, return_overflowing_tokens=True,
              return_offsets_mapping=True, padding="max_length")
    sample_map = enc.pop("overflow_to_sample_mapping")
    starts, ends = [], []
    for i, offsets in enumerate(enc.pop("offset_mapping")):
        ans = batch["answers"][sample_map[i]]
        seq = enc.sequence_ids(i)
        ctx_debut, ctx_fin = seq.index(1), len(seq) - 1 - seq[::-1].index(1)
        if not ans["text"]:
            starts.append(0); ends.append(0); continue
        d = ans["answer_start"][0]; f = d + len(ans["text"][0])
        if offsets[ctx_debut][0] > d or offsets[ctx_fin][1] < f:
            starts.append(0); ends.append(0); continue    # réponse hors de cette fenêtre
        s_tok = ctx_debut
        while s_tok <= ctx_fin and offsets[s_tok][0] <= d: s_tok += 1
        e_tok = ctx_fin
        while e_tok >= ctx_debut and offsets[e_tok][1] >= f: e_tok -= 1
        starts.append(s_tok - 1); ends.append(e_tok + 1)
    enc["start_positions"], enc["end_positions"] = starts, ends
    return enc

train = ds["train"].map(preparer, batched=True, remove_columns=ds["train"].column_names)
valid = ds["validation"].map(preparer, batched=True, remove_columns=ds["validation"].column_names)
print(len(train), "fenêtres d'entraînement")

import torch
from transformers import AutoModelForQuestionAnswering, TrainingArguments, Trainer, default_data_collator
model = AutoModelForQuestionAnswering.from_pretrained(CHECKPOINT)
args = TrainingArguments(
    output_dir="outputs", per_device_train_batch_size=16, per_device_eval_batch_size=32,
    num_train_epochs=4, learning_rate=3e-5, weight_decay=0.01, warmup_ratio=0.1,
    fp16=torch.cuda.is_available(), eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
    load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
    push_to_hub=True, hub_model_id=MODEL_ID, report_to="none")
trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=valid,
                  processing_class=tok, data_collator=default_data_collator)
trainer.train()

trainer.push_to_hub(finetuned_from=CHECKPOINT, dataset=DATASET_ID, tasks="question-answering", language="fr")
print("https://huggingface.co/" + MODEL_ID)

# Journal des essais
# | Essai | epochs | lr | MAX_LEN | f1 test | f1 sans réponse | remarque |
# |---|---|---|---|---|---|---|
# | 1 | 4 | 3e-5 | 384 | | | |
# > Piste LoRA (technique du sujet) : `peft` avec `LoraConfig(task_type="QUESTION_ANS", target_modules=["query", "value"])`, à comparer au fine-tuning complet.
