# Architecture du projet

[Retour au README](../README.md)

## Organisation du dépôt

Les notebooks présentent chaque étape du travail. Le code qu'ils réutilisent (prétraitement, modèle retenu, validation croisée) est dans `src/`.

```text
MAP6014---Travail-Final/
├── data/                      # données Kaggle, non versionnées
├── notebooks/
│   ├── 01_choix_probleme.ipynb
│   ├── 02_presentation_probleme.ipynb
│   ├── 03_analyse_exploratoire.ipynb
│   ├── 04_pretraitement.ipynb
│   ├── 05_solution.ipynb
│   ├── 06_evaluation.ipynb
│   ├── 07_analyse_critique.ipynb
│   └── experiences/           # approches essayées avant le modèle retenu
├── src/
│   ├── __init__.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── pipelines.py
│   │   ├── steps/
│   │   │   ├── __init__.py
│   │   │   ├── cleaning.py
│   │   │   ├── missing.py
│   │   │   ├── features.py
│   │   │   ├── encoding.py
│   │   │   └── scaling.py
│   │   └── strategies/
│   │       ├── __init__.py
│   │       ├── correlation.py
│   │       ├── causal.py
│   │       └── pca.py
│   ├── training.py
│   └── evaluation.py
├── submissions/
├── docs/
│   └── figures/
├── .gitignore
├── pyproject.toml
└── README.md
```

| Élément | Rôle |
|---|---|
| `data/` | Fichiers Kaggle locaux, ignorés par Git; données brutes à garder intactes. Les expériences RAG y créent aussi leur index et leur cache. |
| `notebooks/` | Une étape des consignes par notebook, de 01 à 07. |
| `notebooks/experiences/` | Approches essayées avant le modèle retenu : RAG filtré, XGBoost, ensembles de trois à cinq modèles, réglage de Kernel Ridge et de Gradient Boosting. |
| `src/preprocessing/pipelines.py` | Assemble cinq recettes de prétraitement pour l'étape 4 (base, corrélation, causale, ACP, causale avec ACP par blocs). |
| `steps/cleaning.py` | Harmonise les codes, traite les incohérences et repère les deux ventes aberrantes, retirées de l'entraînement. |
| `steps/missing.py` | Distingue les absences d'équipement des valeurs inconnues à imputer. |
| `steps/features.py` | Crée les caractéristiques dérivées, dont l'âge à la vente. |
| `steps/encoding.py` | Encode les qualités ordinales et les catégories nominales. |
| `steps/scaling.py` | Corrige l'asymétrie par `log1p` et standardise les caractéristiques. |
| `strategies/correlation.py` | Sélectionne des variables selon leur corrélation avec le prix. |
| `strategies/causal.py` | Sélectionne des variables selon les hypothèses causales retenues. |
| `strategies/pca.py` | Réduit la dimension par ACP globale ou par blocs de variables. |
| `src/training.py` | Modèle retenu (étape 5) : moyenne de Lasso, ElasticNet, Kernel Ridge, Gradient Boosting et XGBoost sur le logarithme du prix, chacun avec son propre prétraitement. |
| `src/evaluation.py` | RMSE sur le logarithme des prix (métrique Kaggle), validation croisée et autres métriques de régression (étape 6). |
| `submissions/` | Fichiers de prédiction soumis à Kaggle, dont `05_ensemble.csv`, celui du modèle retenu. |
| `docs/` | Documentation, consignes, travail de mi-session et figures (dont la capture de la soumission Kaggle). |

Les fichiers à la racine définissent les dépendances (`pyproject.toml`) et les exclusions Git (`.gitignore`).

Tout ce que le prétraitement apprend (médianes, moyennes, catégories, colonnes sélectionnées, axes de l'ACP) est ajusté seulement sur les maisons d'entraînement de la partition ou du pli en cours.
