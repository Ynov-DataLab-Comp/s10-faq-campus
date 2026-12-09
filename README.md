# S10 · Assistant FAQ du campus

Datalab Comp. · YLabs Ynov · Projet Hugging Face n°10

Répondre aux questions fréquentes des étudiants à partir des documents du campus.

| Tâche ML | Durée | Difficulté | Modèle de base | Métrique |
|---|---|---|---|---|
| Question-réponse | 12 h (3 demi-journées) | Difficile | `etalab-ia/camembert-base-squadFR-fquad-piaf` | Exact match, F1 |

## Liens du projet (à compléter)
| | Lien |
|---|---|
| Modèle | https://huggingface.co/ynov/datalab-s10-faq-campus-groupeA |
| Dataset | https://huggingface.co/datasets/ynov/datalab-s10-faq-campus-dataset-groupeA |
| Space | https://huggingface.co/spaces/ynov/datalab-s10-faq-campus-groupeA-demo |

## Démarrer
1. Sur GitHub : **Use this template** > owner `Ynov-DataLab-Comp` > nom `s10-faq-campus-<groupe>`
2. Cloner le repo, l'ouvrir dans VS Code, puis dans le terminal : `powershell -ExecutionPolicy Bypass -File .\setup.ps1`
   (installe `uv` et la CLI Hugging Face, puis connexion HF avec un token en écriture)
3. Remplir `projet.env` : `GROUPE` et `RESOURCE_GROUP_ID` (ID du resource group du labo dans l'orga HF Ynov, donné par le directeur de labo)
4. Lancer les scripts depuis VS Code : `Ctrl+Shift+P` > **Tasks: Run Task** > tâche `HF Job` (GPU Hugging Face) ou `Local`
5. Dupliquer le "Modèle de projet" dans Notion et y coller le lien de ce repo

## Scripts
Les calculs lourds tournent sur les GPU Hugging Face (**Jobs**, facturés à la seconde sur les crédits). Rien à installer pour le GPU.

| Script | Où | Rôle |
|---|---|---|
| `scripts/00_dataset.py` | local | Contrôle et publication du dataset sur le Hub |
| `scripts/01_exploration_baseline.py` | GPU HF (Job) | Exploration + baseline du modèle de base |
| `scripts/02_training.py` | GPU HF (Job) | Fine-tuning + publication du modèle |
| `scripts/03_evaluation.py` | GPU HF (Job) | Évaluation, figures, analyse d'erreurs |

En ligne de commande : `.\job.ps1 -Script scripts\02_xxx.py -Flavor t4-small` ou `.\local.ps1 -Script scripts\00_xxx.py`.
Suivi : tâche `HF Job : lister mes jobs` / `logs` / `annuler`, ou https://huggingface.co/settings/jobs.
Figures et tableaux produits par l'évaluation : tâche `Récupérer les figures d'évaluation` (→ `docs/figures/`).

## Organisation
```
scripts/      00_dataset · 01_exploration_baseline · 02_training · 03_evaluation
data/         passages.csv + qa.csv (à remplir par le groupe)
app/          Space Gradio (app.py, requirements.txt, README du Space)
docs/         cahier des charges, analyse, REX, mémoire, figures/
```

## Avancement
### Demi-journée 1
- [ ] Cahier des charges validé
- [ ] Documents publics choisis et découpés en passages
- [ ] ~200 paires Q/R rédigées (dont ~20 % sans réponse)

### Demi-journée 2
- [ ] Conversion SQuAD + dataset publié (00)
- [ ] Baseline du modèle PIAF (01)
- [ ] Fine-tuning (02)

### Demi-journée 3
- [ ] EM / F1 + questions sans réponse (03)
- [ ] Model card + Space
- [ ] REX + mémoire

## Règles Git du groupe
- 1 issue par tâche, 1 branche par tâche (`feat/...`), PR relue par un autre membre avant merge
- 1 script = 1 responsable à la fois ; pair programming possible avec Live Share
- Poids des modèles, datasets et audios : sur le Hub, jamais sur Git
- Un job GPU ne voit pas les fichiers du PC : les données passent par le Hub (ou par GitHub pour les petites images de test)
- Un job oublié coûte des crédits : vérifier `hf jobs ls` en fin de séance, annuler avec `hf jobs cancel <id>`

## Livrables
1. Cahier des charges validé par le directeur de labo (`docs/cahier_des_charges.md`)
2. Analyse du sujet (`docs/analyse.md`)
3. Réalisation : dataset, scripts reproductibles, modèle publié sur le Hub avec sa model card
4. REX (`docs/rex.md`)
5. Mémoire technique, 5 à 10 pages (`docs/memoire_technique.md`)

Rendu : fin de la 3e demi-journée. Renseigner les liens du dataset, du modèle et du Space dans la fiche projet Notion.
