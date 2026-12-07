# House Prices — MAP6014

Travail de session de Julien Desrosiers et Tommy Gagné, cours **MAP6014**, automne **2026**.

Compétition Kaggle : [House Prices – Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/overview). Il s'agit de prédire le prix de vente (`SalePrice`) des maisons d'Ames, en Iowa, à partir de 79 caractéristiques : surfaces, quartier, qualité, année de construction, équipements, etc.

## Résultat

| | |
|---|---|
| Modèle retenu | Moyenne de cinq modèles : Lasso, ElasticNet, Kernel Ridge, Gradient Boosting et XGBoost |
| Score Kaggle (RMSE log) | **0,12246** |
| Rang | 1 179ᵉ sur 4 968 participants (27 novembre 2026) |
| Validation croisée à cinq plis (RMSE log) | 0,1074 |
| Fichier soumis | [`submissions/05_ensemble.csv`](submissions/05_ensemble.csv) |
| Capture de la soumission | [`docs/figures/06_kaggle_soumission.png`](docs/figures/06_kaggle_soumission.png) |

## Où trouver chaque étape du travail

Chaque étape des consignes correspond à un notebook.

| Étape des consignes | Notebook |
|---|---|
| 1. Choix du problème | [`01_choix_probleme.ipynb`](notebooks/01_choix_probleme.ipynb) |
| 2. Présentation du problème | [`02_presentation_probleme.ipynb`](notebooks/02_presentation_probleme.ipynb) |
| 3. Analyse exploratoire des données | [`03_analyse_exploratoire.ipynb`](notebooks/03_analyse_exploratoire.ipynb) |
| 4. Prétraitement des données | [`04_pretraitement.ipynb`](notebooks/04_pretraitement.ipynb) |
| 5. Développement de la solution (paramètres : section 5.2; hypothèses : section 5.3) | [`05_solution.ipynb`](notebooks/05_solution.ipynb) |
| 6. Évaluation : fichier de prédiction, soumission, score et rang | [`06_evaluation.ipynb`](notebooks/06_evaluation.ipynb) |
| 7. Analyse critique : performances, erreurs, limites, améliorations, pistes futures | [`07_analyse_critique.ipynb`](notebooks/07_analyse_critique.ipynb) |

Les approches essayées sont dans [`notebooks/experiences/`](notebooks/experiences/). Le notebook 05 résume ce que chacune a apporté.

Le code réutilisé par les notebooks est dans [`src/`](src/) : le prétraitement dans `src/preprocessing/`, le modèle retenu dans `src/training.py` et la validation croisée dans `src/evaluation.py`. Le rôle de chaque module est décrit dans [`docs/architecture.md`](docs/architecture.md).

## Exécuter le projet

Il faut **Python 3.14**.

### 1. Installer l'environnement

À la racine du projet (le dossier qui contient `pyproject.toml`), créer l'environnement virtuel, l'activer, puis installer les dépendances.

**Windows (PowerShell)** :

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Si PowerShell bloque l'activation, lancer d'abord `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`.

**macOS et Linux (Terminal)** :

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Sur macOS, XGBoost a besoin de la bibliothèque OpenMP. Si l'import de `xgboost` échoue avec une erreur sur `libomp`, l'installer avec [Homebrew](https://brew.sh/) : `brew install libomp`.

Une fois l'environnement activé, les commandes `python` utilisent le Python de `.venv`, quel que soit le système. Pour une nouvelle séance, il suffit de réactiver l'environnement (deuxième commande).

### 2. Ajouter les données

Les données de Kaggle ne sont pas versionnées. Les télécharger depuis la [page Data de la compétition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) (il faut un compte Kaggle et accepter les règles), puis placer ces quatre fichiers directement dans `data/` :

```text
data/
├── train.csv
├── test.csv
├── sample_submission.csv
└── data_description.txt
```

### 3. Exécuter les notebooks

Dans VS Code, ouvrir un notebook, choisir le kernel `.venv` (**Select Kernel > Python Environments**), puis **Run All**. Les notebooks s'exécutent dans l'ordre, de 01 à 07, mais chacun est indépendant : ils relisent tous les données de `data/`.

Le notebook 05 entraîne le modèle retenu sur toutes les ventes de `train.csv` et réécrit le fichier de prédiction `submissions/05_ensemble.csv`.

### Expériences (optionnel)

Les notebooks de `notebooks/experiences/` ne sont pas nécessaires pour reproduire le résultat. Les expériences RAG (01 et 02) demandent des dépendances plus lourdes et une clé OpenAI :

```text
python -m pip install -e ".[rag]"
```

Cette commande est la même sur Windows, macOS et Linux, dans le terminal où `.venv` est activé.

La clé se place dans un fichier `.env` à la racine (`OPENAI_API_KEY=...`), ignoré par Git. Sans clé, ces notebooks n'évaluent que les méthodes sans LLM.

Le détail de chaque expérience (dépendances, durée, fichiers produits) est dans [`docs/utilisation.md`](docs/utilisation.md).

## Organisation du dépôt

```text
├── data/            # données Kaggle (à télécharger, non versionnées)
├── docs/            # consignes, documentation et figures (dont la capture Kaggle)
├── notebooks/       # étapes 01 à 07 du travail
│   └── experiences/ # approches essayées avant le modèle retenu
├── src/             # prétraitement, modèle retenu et validation croisée
├── submissions/     # fichiers de prédiction soumis à Kaggle
└── pyproject.toml   # dépendances
```

## Technologies

Python 3.14, pandas, NumPy, scikit-learn, XGBoost, SciPy, Matplotlib et seaborn. Expériences RAG : ChromaDB, sentence-transformers et l'API OpenAI.

## Utilisation de l'intelligence artificielle

Nous avons utilisé Claude (Anthropic), notamment avec Claude Code, comme assistant pendant le travail : pour écrire et déboguer du code Python, et pour rédiger et relire les textes des notebooks et de la documentation. Nous avons relu, vérifié et exécuté tout ce qui en est sorti. Les choix de méthode, l'interprétation des résultats et les conclusions sont les nôtres.

## Documentation

- [Installation et utilisation](docs/utilisation.md) : installation détaillée, expériences optionnelles et dépannage.
- [Architecture](docs/architecture.md) : organisation du dépôt et rôle de chaque module de `src/`.
- [Collaboration](docs/collaboration.md) : travail à deux avec Git et GitHub.
- [Consignes universitaires](docs/consignes-universitaires.md) : exigences, livrables et barème.
- [Travail de mi-session](docs/travail-de-mi-session-v2.pdf) : version remise à la mi-session (PDF).
- [Figures](docs/figures/) : figures produites par les notebooks, dont la capture de la soumission Kaggle.
