# Atelier Pratique : Apprentissage supervisé avec Python (5A Big Data)

Ce dépôt contient le code factorisé et les notebooks de l'atelier pratique d'apprentissage supervisé (*credit scoring*), ainsi qu'une annexe expérimentale dédiée à l'algorithme **e-means** (Meta FAIR, 2026).

## Structure du projet

- **`utils.py`** : module principal regroupant l'ensemble des fonctions du TP (chargement, évaluation, normalisation, ACP sans *data leakage*, sélection de variables + bonus SHAP, `GridSearchCV`, construction et sauvegarde de `Pipeline` scikit-learn, orchestration train/test et validation croisée 10-fold, traitement des données hétérogènes avec `SimpleImputer` et `OneHotEncoder`).
- **`atelier_apprentissage_supervise.ipynb`** : notebook du TP appelant les fonctions de `utils.py` (Parties I & II).
- **`emeans.py`** *(annexe hors-TP)* : implémentation *from-scratch* en NumPy de `e-means` (EMA + *cosine schedule* + lois d'échelle + revitalisation des clusters morts + finalisation) et adaptateur supervisé `EMeansClassifier`.
- **`annexe_emeans.ipynb`** *(annexe hors-TP)* : benchmarks clustering (`e-means` vs `KMeans` Lloyd / `KMeans++` / `MiniBatchKMeans`) et tests supervisés comparatifs sur les jeux de données du TP.
- **`credit_scoring.csv` & `credit.data`** : jeux de données de l'atelier.
