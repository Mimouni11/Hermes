# WP4 — gazetteer seul contre gazetteer + LLM

Généré par `scripts/exams/combine_exam_eval.py` depuis
`reports/exam_eval.csv` et `reports/exam_llm_eval.csv`.

Les deux colonnes de top-1 portent sur **le même dénominateur** : les
demandes étiquetées du jeu. La colonne LLM ajoute aux réponses du
gazetteer les examens que le modèle a effectivement récupérés, sans
remise à l'échelle. Seule la passe de qualité est comptée : la passe de
disponibilité fait expirer les appels exprès.

| jeu | étiquetées | top-1 gazetteer | top-1 gazetteer+LLM | envoyées au LLM | faux (gaz.) | faux (LLM) |
|---|---:|---:|---:|---:|---:|---:|
| T2 | 22 | 20/22 (91 %) | 20/22 (91 %) | 0 (0 %) | 0 | 0 |
| T3 | 35 | 23/35 (66 %) | 28/35 (80 %) | 8 (23 %) | 0 | 0 |
| T4 | 57 | 37/57 (65 %) | 45/57 (79 %) | 11 (19 %) | 0 | 0 |
| **T2–T4** | **114** | **80/114 (70 %)** | **93/114 (82 %)** | **19 (17 %)** | **0** | **0** |

## T1, à part

T1 retire la requête de toutes les bases du catalogue avant le classement :
c'est une construction de tenue à l'écart, pas une formulation d'appelant.
Elle répond à une autre question et n'est pas fondue dans le tableau.

| jeu | étiquetées | top-1 gazetteer | top-1 gazetteer+LLM | envoyées au LLM | faux (gaz.) | faux (LLM) |
|---|---:|---:|---:|---:|---:|---:|
| T1 | 841 | 231/841 (27 %) | 250/841 (30 %) | 25 (3 %) | 137 | 0 |
