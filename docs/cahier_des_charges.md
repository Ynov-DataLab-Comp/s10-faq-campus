# Cahier des charges · S10 Assistant FAQ du campus

- **Groupe** :
- **Membres** :
- **Validé par le directeur de labo le** :

## Contexte
Les nouveaux étudiants posent toujours les mêmes questions (planning, absences, outils, alternance).

## Objectif
Fine-tuner un modèle qui trouve la réponse dans un document du campus à partir d'une question.

## Périmètre
| Dans le périmètre | Hors périmètre |
|---|---|
| QA extractif sur des documents publics, environ 200 paires question / réponse, démo Gradio | Chatbot conversationnel, accès à des données personnelles |

## Données
Documents publics du campus découpés en passages (`data/passages.csv`) + environ 200 paires question / réponse rédigées par le groupe (`data/qa.csv`), dont une partie sans réponse dans le passage. Converties au format SQuAD v2 et publiées sur le Hub.

## Solution technique
| | |
|---|---|
| Modèle de base | `etalab-ia/camembert-base-squadFR-fquad-piaf` |
| Techniques | Trainer, LoRA / PEFT |
| Métrique | Exact match, F1 |
| Démo | Space Gradio |

## Critères de réussite
- [ ] F1 ≥ 0,70 sur le jeu de test
- [ ] Comportement documenté quand la réponse n'existe pas dans le document

## Découpage
| Demi-journée | Contenu |
|---|---|
| 1 | Analyse du sujet et validation du cahier des charges, choix des documents, création des paires question / réponse |
| 2 | Publication du dataset, fine-tuning |
| 3 | Évaluation, model card, publication et Space, REX et mémoire technique |

## Points d'attention
- Uniquement des documents publics, rien de nominatif.

## Répartition des rôles
| Membre | Rôle principal | Notebook / fichier |
|---|---|---|
| | | |
| | | |
| | | |
