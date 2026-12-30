# Analyse des causes d'attrition - TechNova Partners

## Objectif
Identifier les facteurs de démission et prédire le risque d'attrition.

## Stack
- Python 3.11
- pandas / sklearn / shap
- LightGBM / CatBoost / XGBoost

## Structure
- notebooks/ : EDA + modélisation
- src/ : fonctions
- data/ : données (non versionnées)

## Résultats
Le modèle retenu, **LightGBM**, détecte **40 des 47 départs** sur les
294 salariés du jeu de test. Au seuil de 0,211717, il manque 7 départs
et génère 36 fausses alertes.

| Métrique | Résultat |
| --- | ---: |
| Précision sur les départs | 52,6 % |
| Rappel sur les départs | 85,1 % |
| Score F1 | 0,650 |
| Average Precision | 0,695 |

L’**Average Precision** a servi à optimiser les modèles : les départs étant
minoritaires, cette métrique évalue la capacité à les placer en tête du
classement des risques à différents seuils.

Par rapport au SVC, LightGBM manque deux fois moins de départs (7 contre 14),
mais génère davantage de fausses alertes (36 contre 21). Le score sert à
prioriser les situations à examiner avec les équipes RH, pas à automatiser
les décisions individuelles.

[Configuration et résultats détaillés](src/config/model_config.yaml)
