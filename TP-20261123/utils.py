"""
Module utilitaire pour l'Atelier Pratique : Apprentissage supervisé avec Python.
Polytech Lyon — 5A Informatique — Big Data.

Ce module regroupe l'ensemble des fonctions de préparation de données,
d'évaluation, de sélection de variables, d'optimisation d'hyperparamètres,
de création de pipelines scikit-learn et d'orchestration (train/test split
et validation croisée) pour les Parties I et II du TP.
"""

from __future__ import annotations

import pickle
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")


# =============================================================================
# 0. TRANSFORMATEURS PERSONNALISÉS & MÉTRIQUE MÉTIER
# =============================================================================


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Sélectionne un sous-ensemble de colonnes par leurs indices dans un tableau NumPy."""

    def __init__(self, indices: list[int] | np.ndarray | None = None):
        self.indices = indices

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "ColumnSelector":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.indices is None:
            return X
        return np.asarray(X)[:, self.indices]


def compute_business_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: str = "precision",
) -> float:
    """
    Calcule le score métier : (accuracy + critère) / 2.

    En credit scoring, la précision sur la classe positive (1 = bon payeur) est
    privilégiée : un faux positif correspond à un crédit accordé à un mauvais
    payeur, ce qui engendre une perte financière directe pour la banque.
    """
    acc = accuracy_score(y_true, y_pred)
    if metric == "precision":
        crit = precision_score(y_true, y_pred, zero_division=0)
    elif metric == "recall":
        crit = recall_score(y_true, y_pred, zero_division=0)
    else:
        raise ValueError("`metric` doit être 'precision' ou 'recall'.")
    return float((acc + crit) / 2.0)


def get_business_scorer(metric: str = "precision"):
    """Retourne un scorer scikit-learn pour le critère (accuracy + critère) / 2."""
    return make_scorer(compute_business_score, metric=metric)


def _get_scaler(scaler_type: str = "standard"):
    """Instancie le normaliseur demandé ('standard' ou 'minmax')."""
    if scaler_type == "standard":
        return StandardScaler()
    if scaler_type == "minmax":
        return MinMaxScaler()
    raise ValueError("`scaler_type` doit être 'standard' ou 'minmax'.")


def _get_positive_scores(clf, X: np.ndarray) -> np.ndarray:
    """Extrait les probabilités (ou scores de décision) pour la classe positive."""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    if hasattr(clf, "decision_function"):
        return clf.decision_function(X)
    return clf.predict(X)


# =============================================================================
# 1. PARTIE I — CHARGEMENT DES DONNÉES & DICTIONNAIRES DE CLASSIFIEURS
# =============================================================================


def load_credit_scoring(
    filepath: str | Path = "credit_scoring.csv",
    test_size: float = 0.5,
    random_state: int = 1,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Charge `credit_scoring.csv`, analyse les propriétés des données et réalise
    le découpage apprentissage / test (50% / 50% par défaut).

    Retourne : (X, Y, X_train, X_test, y_train, y_test, feature_names)
    """
    df = pd.read_csv(filepath, sep=";")
    feature_names = df.columns[:-1].to_numpy()
    data = df.values

    X = data[:, :-1].astype(float)
    Y = data[:, -1].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=test_size, random_state=random_state
    )

    if verbose:
        pos_pct = 100.0 * np.mean(Y == 1)
        neg_pct = 100.0 * np.mean(Y == 0)
        print(f"Jeu de données : {filepath}")
        print(f"  - Dimensions X : {X.shape} | Cible Y : {Y.shape}")
        print(f"  - Variables ({len(feature_names)}) : {list(feature_names)}")
        print(f"  - Exemples positifs (1 = crédit remboursé) : {pos_pct:.2f}% ({np.sum(Y == 1)})")
        print(f"  - Exemples négatifs (0 = défaut)           : {neg_pct:.2f}% ({np.sum(Y == 0)})")
        print(f"  - Split Train/Test : {X_train.shape[0]} / {X_test.shape[0]}")

    return X, Y, X_train, X_test, y_train, y_test, feature_names


def get_base_classifiers() -> dict[str, Any]:
    """Retourne les 3 classifieurs simples demandés en Partie I.2."""
    return {
        "CART": DecisionTreeClassifier(random_state=1),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "MLP (40, 20)": MLPClassifier(hidden_layer_sizes=(40, 20), random_state=1, max_iter=300),
    }


def get_extended_classifiers() -> dict[str, Any]:
    """Retourne le dictionnaire étendu de classifieurs demandé en Partie I.9."""
    return {
        "CART (depth=3)": DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=1),
        "ID3 (depth=3)": DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=1),
        "MLP (20, 10)": MLPClassifier(hidden_layer_sizes=(20, 10), random_state=1, max_iter=300),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "KNN (k=10)": KNeighborsClassifier(n_neighbors=10, n_jobs=-1),
        "Bagging (200)": BaggingClassifier(n_estimators=200, random_state=1, n_jobs=-1),
        "AdaBoost (200)": AdaBoostClassifier(n_estimators=200, random_state=1),
        "RandomForest (200)": RandomForestClassifier(n_estimators=200, random_state=1, n_jobs=-1),
        "ExtraTrees (200)": ExtraTreesClassifier(n_estimators=200, random_state=1, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(random_state=1),
        "LogisticRegression": LogisticRegression(random_state=1, max_iter=500),
    }


def get_default_param_grids() -> dict[str, dict[str, list[Any]]]:
    """Grilles d'hyperparamètres par défaut pour GridSearchCV."""
    return {
        "CART": {"max_depth": [3, 5, 7, 10, None], "min_samples_split": [2, 10, 20]},
        "CART (depth=3)": {"max_depth": [3, 5, 7, 10, None], "min_samples_split": [2, 10, 20]},
        "ID3 (depth=3)": {"max_depth": [3, 5, 7, 10, None], "min_samples_split": [2, 10, 20]},
        "KNN (k=5)": {"n_neighbors": [3, 5, 7, 11, 15, 21], "weights": ["uniform", "distance"]},
        "KNN (k=10)": {"n_neighbors": [3, 5, 7, 11, 15, 21], "weights": ["uniform", "distance"]},
        "MLP (40, 20)": {
            "hidden_layer_sizes": [(20, 10), (40, 20), (60, 30)],
            "alpha": [0.0001, 0.001, 0.01],
        },
        "MLP (20, 10)": {
            "hidden_layer_sizes": [(20, 10), (40, 20), (60, 30)],
            "alpha": [0.0001, 0.001, 0.01],
        },
        "RandomForest (200)": {
            "n_estimators": [100, 200, 300],
            "max_depth": [5, 10, 15, None],
            "min_samples_split": [2, 5, 10],
        },
        "ExtraTrees (200)": {
            "n_estimators": [100, 200, 300],
            "max_depth": [5, 10, 15, None],
        },
        "Bagging (200)": {
            "n_estimators": [100, 200],
            "max_samples": [0.7, 0.85, 1.0],
        },
        "AdaBoost (200)": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.1, 0.5, 1.0],
        },
        "GradientBoosting": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.05, 0.1, 0.2],
            "max_depth": [2, 3, 5],
        },
        "LogisticRegression": {
            "C": [0.01, 0.1, 1.0, 10.0],
        },
    }


# =============================================================================
# 2. PARTIE I.2-4 — ÉVALUATION TRAIN/TEST, NORMALISATION & ACP
# =============================================================================


def evaluate_classifier(
    clf,
    X_test: np.ndarray,
    y_test: np.ndarray,
    name: str = "Modèle",
    metric: str = "precision",
    plot: bool = True,
) -> float:
    """
    Évalue un classifieur entraîné sur le jeu de test :
      - Affiche la matrice de confusion et la courbe ROC avec l'AUC (si plot=True)
      - Calcule l'accuracy, le critère choisi (precision ou recall), l'AUC
      - Retourne le score final : (accuracy + meilleur_critère) / 2
    """
    y_pred = clf.predict(X_test)
    y_scores = _get_positive_scores(clf, X_test)

    acc = accuracy_score(y_test, y_pred)
    crit = (
        precision_score(y_test, y_pred, zero_division=0)
        if metric == "precision"
        else recall_score(y_test, y_pred, zero_division=0)
    )
    auc = roc_auc_score(y_test, y_scores)
    final_score = (acc + crit) / 2.0

    print(
        f"[{name}] Accuracy={acc:.4f} | {metric.capitalize()}={crit:.4f} "
        f"| AUC={auc:.4f} | Score final={final_score:.4f}"
    )

    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        cm = confusion_matrix(y_test, y_pred)
        ConfusionMatrixDisplay(cm).plot(ax=axes[0], colorbar=False, cmap="Blues")
        axes[0].set_title(f"Matrice de confusion — {name}")

        fpr, tpr, _ = roc_curve(y_test, y_scores)
        axes[1].plot(fpr, tpr, label=f"ROC (AUC = {auc:.3f})", lw=2)
        axes[1].plot([0, 1], [0, 1], "k--", lw=1)
        axes[1].set_xlabel("Taux de Faux Positifs (FPR)")
        axes[1].set_ylabel("Taux de Vrais Positifs (TPR)")
        axes[1].set_title(f"Courbe ROC — {name}")
        axes[1].legend(loc="lower right")
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.show()

    return float(final_score)


def run_classifiers_train_test(
    clfs: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    metric: str = "precision",
    plot: bool = True,
) -> tuple[str, Any, pd.DataFrame]:
    """
    Entraîne et évalue chaque classifieur du dictionnaire `clfs` sur (X_train, X_test).
    Retourne : (nom_meilleur_modèle, meilleur_modèle_entraîné, tableau_comparatif).
    """
    results = []
    fitted_models = {}

    for name, base_clf in clfs.items():
        clf = clone(base_clf)
        t0 = time.time()
        clf.fit(X_train, y_train)
        elapsed = time.time() - t0

        score = evaluate_classifier(clf, X_test, y_test, name=name, metric=metric, plot=plot)
        y_pred = clf.predict(X_test)
        y_scores = _get_positive_scores(clf, X_test)

        results.append(
            {
                "Modèle": name,
                "Accuracy": round(accuracy_score(y_test, y_pred), 4),
                metric.capitalize(): round(
                    precision_score(y_test, y_pred, zero_division=0)
                    if metric == "precision"
                    else recall_score(y_test, y_pred, zero_division=0),
                    4,
                ),
                "AUC": round(roc_auc_score(y_test, y_scores), 4),
                "Score final": round(score, 4),
                "Temps (s)": round(elapsed, 4),
            }
        )
        fitted_models[name] = clf

    df_res = pd.DataFrame(results).sort_values("Score final", ascending=False).reset_index(drop=True)
    best_name = df_res.loc[0, "Modèle"]
    print(f"--> Meilleur modèle : {best_name} (Score final = {df_res.loc[0, 'Score final']:.4f})\n")
    return best_name, fitted_models[best_name], df_res


def run_classifiers_train_test_scaled(
    clfs: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scaler_type: str = "standard",
    metric: str = "precision",
    plot: bool = True,
) -> tuple[str, Any, pd.DataFrame, np.ndarray, np.ndarray, Any]:
    """
    Normalise proprement X_train (fit_transform) puis X_test (transform uniquement
    pour éviter toute fuite de données), et évalue les classifieurs.
    """
    scaler = _get_scaler(scaler_type)
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    best_name, best_model, df_res = run_classifiers_train_test(
        clfs, X_train_scaled, y_train, X_test_scaled, y_test, metric=metric, plot=plot
    )
    return best_name, best_model, df_res, X_train_scaled, X_test_scaled, scaler


def run_classifiers_train_test_pca(
    clfs: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scaler_type: str = "standard",
    n_components: int = 3,
    metric: str = "precision",
    plot: bool = True,
) -> tuple[str, Any, pd.DataFrame, np.ndarray, np.ndarray, Any, PCA]:
    """
    Normalise les données, applique une ACP (fit uniquement sur X_train_scaled)
    et concatène les `n_components` premières composantes aux variables normalisées,
    puis évalue les classifieurs.
    """
    scaler = _get_scaler(scaler_type)
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pca = PCA(n_components=n_components, random_state=1)
    X_train_pca = np.hstack([X_train_scaled, pca.fit_transform(X_train_scaled)])
    X_test_pca = np.hstack([X_test_scaled, pca.transform(X_test_scaled)])

    best_name, best_model, df_res = run_classifiers_train_test(
        clfs, X_train_pca, y_train, X_test_pca, y_test, metric=metric, plot=plot
    )
    return best_name, best_model, df_res, X_train_pca, X_test_pca, scaler, pca


# =============================================================================
# 3. PARTIE I.5 — SÉLECTION DE VARIABLES (3 FONCTIONS DISTINCTES)
# =============================================================================


def compute_feature_importance(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: np.ndarray | list[str],
    n_estimators: int = 1000,
    random_state: int = 1,
    plot: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Première fonction : calcule et affiche l'importance relative des variables
    à l'aide d'un RandomForestClassifier.
    """
    rf = RandomForestClassifier(
        n_estimators=n_estimators, random_state=random_state, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    importances = rf.feature_importances_
    std = np.std([tree.feature_importances_ for tree in rf.estimators_], axis=0)
    sorted_idx = np.argsort(importances)[::-1]

    features = np.asarray(feature_names)
    print("Variables classées par importance décroissante :")
    for rank, idx in enumerate(sorted_idx, start=1):
        print(f"  {rank:2d}. {features[idx]:<12s} : {importances[idx]:.4f} +/- {std[idx]:.4f}")

    if plot:
        padding = np.arange(len(features)) + 0.5
        plt.figure(figsize=(8, max(4, len(features) * 0.35)))
        plt.barh(
            padding,
            importances[sorted_idx][::-1],
            xerr=std[sorted_idx][::-1],
            align="center",
            color="steelblue",
            alpha=0.85,
        )
        plt.yticks(padding, features[sorted_idx][::-1])
        plt.xlabel("Importance relative")
        plt.title("Importance des variables (Random Forest)")
        plt.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        plt.show()

    return sorted_idx, importances, std


def select_optimal_features(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    sorted_idx: np.ndarray,
    metric: str = "precision",
    plot: bool = True,
) -> tuple[int, np.ndarray, np.ndarray]:
    """
    Deuxième fonction : détermine le nombre optimal de variables à conserver
    en évaluant le meilleur algorithme sur les 1..p variables les plus importantes
    selon le critère métier (accuracy + critère) / 2.
    """
    n_features = X_train.shape[1]
    scores = np.zeros(n_features)

    for f in range(n_features):
        cols = sorted_idx[: f + 1]
        clf = clone(model)
        clf.fit(X_train[:, cols], y_train)
        y_pred = clf.predict(X_test[:, cols])
        scores[f] = np.round(compute_business_score(y_test, y_pred, metric=metric), 4)

    best_n = int(np.argmax(scores) + 1)
    best_indices = sorted_idx[:best_n]
    print(
        f"Nombre optimal de variables : {best_n}/{n_features} "
        f"(Score (accuracy+{metric})/2 = {scores[best_n - 1]:.4f})"
    )

    if plot:
        plt.figure(figsize=(8, 4))
        x_axis = np.arange(1, n_features + 1)
        plt.plot(x_axis, scores, marker="o", lw=2)
        plt.axvline(best_n, color="red", linestyle="--", label=f"Optimum = {best_n} variables")
        plt.xticks(x_axis)
        plt.xlabel("Nombre de variables conservées")
        plt.ylabel(f"Score (accuracy + {metric}) / 2")
        plt.title("Évolution du score en fonction du nombre de variables")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    return best_n, best_indices, scores


def explain_with_shap(
    model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: np.ndarray | list[str],
    sample_idx: int = 0,
    max_background: int = 100,
):
    """
    (BONUS) Troisième fonction : explicabilité globale et locale avec SHAP.
    Nécessite la bibliothèque `shap` (`pip install shap`).
    """
    try:
        import shap
    except ImportError:
        print(
            "[BONUS SHAP] La bibliothèque `shap` n'est pas installée dans cet environnement.\n"
            "Installez-la via `pip install shap` pour afficher les graphiques globaux et locaux."
        )
        return None

    feature_names = list(feature_names)
    X_bg = shap.sample(X_train, min(max_background, len(X_train)), random_state=1)
    X_eval = X_test[: min(200, len(X_test))]

    # Choix automatique de l'explainer (rapide pour arbres, générique sinon)
    tree_types = (
        DecisionTreeClassifier,
        RandomForestClassifier,
        ExtraTreesClassifier,
        GradientBoostingClassifier,
    )
    if isinstance(model, tree_types):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X_eval)
    else:
        explainer = shap.Explainer(model.predict_proba, X_bg, feature_names=feature_names)
        shap_values = explainer(X_eval)

    # Pour la classification binaire, on isole les valeurs SHAP de la classe positive (1)
    if shap_values.values.ndim == 3:
        sv_pos = shap_values[:, :, 1]
    else:
        sv_pos = shap_values
    sv_pos.feature_names = feature_names

    print("Explicabilité globale (SHAP beeswarm) :")
    shap.plots.beeswarm(sv_pos, max_display=len(feature_names))

    print(f"Explicabilité locale pour l'individu test #{sample_idx} (SHAP waterfall) :")
    shap.plots.waterfall(sv_pos[sample_idx])

    return sv_pos


# =============================================================================
# 4. PARTIE I.6-8 — GRIDSEARCHCV, PIPELINE & ORCHESTRATION TRAIN/TEST
# =============================================================================


def tune_classifier(
    model,
    param_grid: dict[str, list[Any]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    metric: str = "precision",
    cv: int = 5,
    n_jobs: int = -1,
) -> tuple[Any, dict[str, Any], float, GridSearchCV]:
    """
    Optimise les hyperparamètres d'un classifieur par GridSearchCV selon le
    critère métier (accuracy + critère) / 2.
    """
    scorer = get_business_scorer(metric=metric)
    grid = GridSearchCV(
        estimator=clone(model),
        param_grid=param_grid,
        scoring=scorer,
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
    )
    grid.fit(X_train, y_train)
    print(f"Meilleurs hyperparamètres : {grid.best_params_}")
    print(f"Meilleur score CV (accuracy+{metric})/2 : {grid.best_score_:.4f}")
    return grid.best_estimator_, grid.best_params_, float(grid.best_score_), grid


def build_and_save_pipeline(
    best_model,
    selected_indices: np.ndarray | list[int] | None = None,
    use_scaler: bool = True,
    scaler_type: str = "standard",
    use_pca: bool = False,
    n_pca_components: int = 3,
    X_fit: np.ndarray | None = None,
    y_fit: np.ndarray | None = None,
    save_path: str | Path | None = "best_pipeline.pkl",
) -> Pipeline:
    """
    Construit un Pipeline scikit-learn complet (normalisation éventuelle,
    ajout éventuel de composantes ACP, sélection de variables, classifieur)
    et le sauvegarde au format pickle.
    """
    steps: list[tuple[str, Any]] = []

    if use_scaler:
        steps.append(("scaler", _get_scaler(scaler_type)))

    if use_pca:
        steps.append(
            (
                "pca_concat",
                FeatureUnion(
                    [
                        ("orig", "passthrough"),
                        ("pca", PCA(n_components=n_pca_components, random_state=1)),
                    ]
                ),
            )
        )

    if selected_indices is not None:
        steps.append(("feature_selection", ColumnSelector(list(selected_indices))))

    steps.append(("classifier", clone(best_model)))
    pipe = Pipeline(steps)

    if X_fit is not None and y_fit is not None:
        pipe.fit(X_fit, y_fit)

    if save_path is not None:
        save_path = Path(save_path)
        with open(save_path, "wb") as f:
            pickle.dump(pipe, f)
        print(f"Pipeline sauvegardé dans : {save_path.resolve()}")

    return pipe


def pipeline_generation_train_test_split(
    data_path: str | Path = "credit_scoring.csv",
    clfs: dict[str, Any] | None = None,
    param_grids: dict[str, dict[str, list[Any]]] | None = None,
    scaler_type: str = "standard",
    n_pca_components: int = 3,
    metric: str = "precision",
    save_path: str | Path = "pipeline_train_test.pkl",
    plot: bool = False,
) -> dict[str, Any]:
    """
    Orchestre l'intégralité de la chaîne Partie I (étapes 1 à 7) sur un split
    train/test 50%/50% et sauvegarde le pipeline final dans un fichier pickle.
    """
    clfs = clfs or get_base_classifiers()
    param_grids = param_grids or get_default_param_grids()

    # 1. Chargement & split
    _, _, X_train, X_test, y_train, y_test, feature_names = load_credit_scoring(
        data_path, test_size=0.5, random_state=1, verbose=False
    )

    # 2-4. Comparaison des 3 stratégies de préparation
    print("=== [Orchestration Train/Test] Données brutes ===")
    raw_name, raw_clf, df_raw = run_classifiers_train_test(
        clfs, X_train, y_train, X_test, y_test, metric=metric, plot=plot
    )

    print("=== [Orchestration Train/Test] Données normalisées ===")
    sc_name, sc_clf, df_sc, X_tr_sc, X_te_sc, _ = run_classifiers_train_test_scaled(
        clfs, X_train, y_train, X_test, y_test, scaler_type=scaler_type, metric=metric, plot=plot
    )

    print("=== [Orchestration Train/Test] Données normalisées + ACP ===")
    pca_name, pca_clf, df_pca, X_tr_pca, X_te_pca, _, _ = run_classifiers_train_test_pca(
        clfs,
        X_train,
        y_train,
        X_test,
        y_test,
        scaler_type=scaler_type,
        n_components=n_pca_components,
        metric=metric,
        plot=plot,
    )

    # Sélection automatique de la meilleure stratégie
    candidates = [
        ("raw", raw_name, raw_clf, df_raw.loc[0, "Score final"], X_train, X_test, feature_names),
        ("scaled", sc_name, sc_clf, df_sc.loc[0, "Score final"], X_tr_sc, X_te_sc, feature_names),
        (
            "pca",
            pca_name,
            pca_clf,
            df_pca.loc[0, "Score final"],
            X_tr_pca,
            X_te_pca,
            np.concatenate([feature_names, [f"PCA_{i + 1}" for i in range(n_pca_components)]]),
        ),
    ]
    strategy, best_name, best_clf, best_score, X_tr_best, X_te_best, best_feat_names = max(
        candidates, key=lambda c: c[3]
    )
    print(f"Stratégie retenue : '{strategy}' | Algorithme : '{best_name}' (Score={best_score:.4f})")

    # 5. Sélection de variables
    sorted_idx, _, _ = compute_feature_importance(
        X_tr_best, y_train, best_feat_names, n_estimators=500, random_state=1, plot=plot
    )
    best_n, best_indices, _ = select_optimal_features(
        clfs[best_name], X_tr_best, y_train, X_te_best, y_test, sorted_idx, metric=metric, plot=plot
    )

    # 6. Paramétrage GridSearchCV
    grid_params = param_grids.get(best_name, {})
    if grid_params:
        tuned_model, best_params, cv_score, _ = tune_classifier(
            clfs[best_name],
            grid_params,
            X_tr_best[:, best_indices],
            y_train,
            metric=metric,
        )
    else:
        tuned_model = clone(clfs[best_name]).fit(X_tr_best[:, best_indices], y_train)
        best_params, cv_score = {}, best_score

    # 7. Construction et sauvegarde du Pipeline final
    pipeline = build_and_save_pipeline(
        best_model=tuned_model,
        selected_indices=best_indices,
        use_scaler=(strategy in ("scaled", "pca")),
        scaler_type=scaler_type,
        use_pca=(strategy == "pca"),
        n_pca_components=n_pca_components,
        X_fit=X_train,
        y_fit=y_train,
        save_path=save_path,
    )

    test_score = evaluate_classifier(
        pipeline, X_test, y_test, name=f"Pipeline final ({best_name})", metric=metric, plot=plot
    )

    return {
        "strategy": strategy,
        "best_name": best_name,
        "best_params": best_params,
        "best_n_features": best_n,
        "selected_features": list(best_feat_names[best_indices]),
        "cv_score": cv_score,
        "test_score": test_score,
        "pipeline": pipeline,
    }


# =============================================================================
# 5. PARTIE I.9 — VALIDATION CROISÉE (10-FOLD CV) & ORCHESTRATION CV
# =============================================================================


def run_classifiers_cv(
    clfs: dict[str, Any],
    X: np.ndarray,
    Y: np.ndarray,
    n_splits: int = 10,
    random_state: int = 0,
    metric: str = "precision",
    use_scaler: bool = False,
    scaler_type: str = "standard",
    use_pca: bool = False,
    n_pca_components: int = 3,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Compare tous les classifieurs de `clfs` par validation croisée à `n_splits` plis.

    Lorsque `use_scaler=True` ou `use_pca=True`, les transformations sont encapsulées
    dans un Pipeline scikit-learn afin d'être apprises uniquement sur chaque pli
    d'entraînement (aucune fuite de données entre train et validation).
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "roc_auc": "roc_auc",
        "business": get_business_scorer(metric=metric),
    }

    rows = []
    for name, base_clf in clfs.items():
        steps: list[tuple[str, Any]] = []
        if use_scaler:
            steps.append(("scaler", _get_scaler(scaler_type)))
        if use_pca:
            steps.append(
                (
                    "pca_concat",
                    FeatureUnion(
                        [
                            ("orig", "passthrough"),
                            ("pca", PCA(n_components=n_pca_components, random_state=1)),
                        ]
                    ),
                )
            )
        steps.append(("clf", clone(base_clf)))
        estimator = Pipeline(steps) if len(steps) > 1 else clone(base_clf)

        t0 = time.time()
        cv_res = cross_validate(estimator, X, Y, cv=kf, scoring=scoring, n_jobs=-1)
        elapsed = time.time() - t0

        acc_m, acc_s = np.mean(cv_res["test_accuracy"]), np.std(cv_res["test_accuracy"])
        auc_m, auc_s = np.mean(cv_res["test_roc_auc"]), np.std(cv_res["test_roc_auc"])
        bus_m, bus_s = np.mean(cv_res["test_business"]), np.std(cv_res["test_business"])

        if verbose:
            print(
                f"{name:<20s} | Acc: {acc_m:.3f} +/- {acc_s:.3f} "
                f"| AUC: {auc_m:.3f} +/- {auc_s:.3f} "
                f"| (Acc+{metric[:4].capitalize()})/2: {bus_m:.3f} +/- {bus_s:.3f} "
                f"| {elapsed:.2f}s"
            )

        rows.append(
            {
                "Modèle": name,
                "Accuracy_mean": round(acc_m, 4),
                "Accuracy_std": round(acc_s, 4),
                "AUC_mean": round(auc_m, 4),
                "AUC_std": round(auc_s, 4),
                "Score_mean": round(bus_m, 4),
                "Score_std": round(bus_s, 4),
                "Temps (s)": round(elapsed, 2),
            }
        )

    return pd.DataFrame(rows).sort_values("Score_mean", ascending=False).reset_index(drop=True)


def select_optimal_features_cv(
    model,
    X: np.ndarray,
    Y: np.ndarray,
    sorted_idx: np.ndarray,
    n_splits: int = 10,
    random_state: int = 0,
    metric: str = "precision",
    use_scaler: bool = False,
    scaler_type: str = "standard",
    plot: bool = True,
) -> tuple[int, np.ndarray, np.ndarray]:
    """
    Sélectionne le nombre optimal de variables en validation croisée 10-fold
    selon le critère métier (accuracy + critère) / 2.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scorer = get_business_scorer(metric=metric)
    n_features = X.shape[1]
    scores = np.zeros(n_features)

    for f in range(n_features):
        cols = sorted_idx[: f + 1]
        if use_scaler:
            estimator = Pipeline([("scaler", _get_scaler(scaler_type)), ("clf", clone(model))])
        else:
            estimator = clone(model)
        cv_scores = cross_validate(estimator, X[:, cols], Y, cv=kf, scoring=scorer, n_jobs=-1)
        scores[f] = np.round(np.mean(cv_scores["test_score"]), 4)

    best_n = int(np.argmax(scores) + 1)
    best_indices = sorted_idx[:best_n]
    print(
        f"[CV] Nombre optimal de variables : {best_n}/{n_features} "
        f"(Score (accuracy+{metric})/2 = {scores[best_n - 1]:.4f})"
    )

    if plot:
        plt.figure(figsize=(8, 4))
        x_axis = np.arange(1, n_features + 1)
        plt.plot(x_axis, scores, marker="o", lw=2)
        plt.axvline(best_n, color="red", linestyle="--", label=f"Optimum = {best_n} variables")
        plt.xticks(x_axis)
        plt.xlabel("Nombre de variables conservées")
        plt.ylabel(f"Score CV (accuracy + {metric}) / 2")
        plt.title("Sélection du nombre optimal de variables (10-fold CV)")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    return best_n, best_indices, scores


def pipeline_generation_cv(
    data_path: str | Path = "credit_scoring.csv",
    clfs: dict[str, Any] | None = None,
    param_grids: dict[str, dict[str, list[Any]]] | None = None,
    scaler_type: str = "standard",
    n_pca_components: int = 3,
    n_splits: int = 10,
    metric: str = "precision",
    save_path: str | Path = "pipeline_cv.pkl",
    plot: bool = False,
) -> dict[str, Any]:
    """
    Orchestre la démarche complète avec validation croisée 10-fold :
      1. Comparaison sur données brutes, normalisées, et normalisées + ACP
      2. Choix de la meilleure stratégie et du meilleur algorithme
      3. Sélection des variables les plus pertinentes
      4. Recherche des meilleurs hyperparamètres (GridSearchCV)
      5. Construction, entraînement sur tout (X, Y) et sauvegarde du Pipeline en pickle
    """
    clfs = clfs or get_extended_classifiers()
    param_grids = param_grids or get_default_param_grids()

    X, Y, _, _, _, _, feature_names = load_credit_scoring(data_path, verbose=False)

    print("=== [Orchestration CV] 1/3 — Données brutes ===")
    df_raw = run_classifiers_cv(clfs, X, Y, n_splits=n_splits, metric=metric, verbose=False)
    print(f"  Meilleur (brut)       : {df_raw.loc[0, 'Modèle']} ({df_raw.loc[0, 'Score_mean']:.4f})")

    print("=== [Orchestration CV] 2/3 — Données normalisées ===")
    df_sc = run_classifiers_cv(
        clfs, X, Y, n_splits=n_splits, metric=metric, use_scaler=True, scaler_type=scaler_type, verbose=False
    )
    print(f"  Meilleur (normalisé)  : {df_sc.loc[0, 'Modèle']} ({df_sc.loc[0, 'Score_mean']:.4f})")

    print("=== [Orchestration CV] 3/3 — Données normalisées + ACP ===")
    df_pca = run_classifiers_cv(
        clfs,
        X,
        Y,
        n_splits=n_splits,
        metric=metric,
        use_scaler=True,
        scaler_type=scaler_type,
        use_pca=True,
        n_pca_components=n_pca_components,
        verbose=False,
    )
    print(f"  Meilleur (norm + ACP) : {df_pca.loc[0, 'Modèle']} ({df_pca.loc[0, 'Score_mean']:.4f})")

    candidates = [
        ("raw", df_raw.loc[0, "Modèle"], df_raw.loc[0, "Score_mean"]),
        ("scaled", df_sc.loc[0, "Modèle"], df_sc.loc[0, "Score_mean"]),
        ("pca", df_pca.loc[0, "Modèle"], df_pca.loc[0, "Score_mean"]),
    ]
    strategy, best_name, best_cv_score = max(candidates, key=lambda c: c[2])
    print(f"--> Stratégie retenue : '{strategy}' | Modèle : '{best_name}' (Score CV={best_cv_score:.4f})")

    # Préparation de la matrice transformée pour le classement d'importance
    use_scaler = strategy in ("scaled", "pca")
    use_pca = strategy == "pca"

    X_work = X.copy()
    feat_work = feature_names.copy()
    if use_scaler:
        X_work = _get_scaler(scaler_type).fit_transform(X_work)
    if use_pca:
        X_work = np.hstack([X_work, PCA(n_components=n_pca_components, random_state=1).fit_transform(X_work)])
        feat_work = np.concatenate([feat_work, [f"PCA_{i + 1}" for i in range(n_pca_components)]])

    sorted_idx, _, _ = compute_feature_importance(
        X_work, Y, feat_work, n_estimators=500, random_state=1, plot=plot
    )
    best_n, best_indices, _ = select_optimal_features_cv(
        clfs[best_name],
        X_work,
        Y,
        sorted_idx,
        n_splits=n_splits,
        metric=metric,
        use_scaler=False,
        plot=plot,
    )

    grid_params = param_grids.get(best_name, {})
    if grid_params:
        tuned_model, best_params, tuned_cv_score, _ = tune_classifier(
            clfs[best_name],
            grid_params,
            X_work[:, best_indices],
            Y,
            metric=metric,
            cv=5,
        )
    else:
        tuned_model = clone(clfs[best_name])
        best_params, tuned_cv_score = {}, best_cv_score

    pipeline = build_and_save_pipeline(
        best_model=tuned_model,
        selected_indices=best_indices,
        use_scaler=use_scaler,
        scaler_type=scaler_type,
        use_pca=use_pca,
        n_pca_components=n_pca_components,
        X_fit=X,
        y_fit=Y,
        save_path=save_path,
    )

    return {
        "strategy": strategy,
        "best_name": best_name,
        "best_params": best_params,
        "best_n_features": best_n,
        "selected_features": list(feat_work[best_indices]),
        "initial_cv_score": float(best_cv_score),
        "tuned_cv_score": float(tuned_cv_score),
        "pipeline": pipeline,
    }


# =============================================================================
# 6. PARTIE II — DONNÉES HÉTÉROGÈNES (`credit.data`)
# =============================================================================

CREDIT_DATA_NUM_COLS = [1, 2, 7, 10, 13, 14]
CREDIT_DATA_CAT_COLS = [0, 3, 4, 5, 6, 8, 9, 11, 12]


def load_credit_data_numeric_clean(
    filepath: str | Path = "credit.data",
    plot: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Partie II.1 : Charge `credit.data`, ne conserve que les 6 variables numériques,
    remplace '?' par NaN, supprime les individus incomplets et binarise la cible
    ('+' -> 1, '-' -> 0).
    """
    df = pd.read_csv(filepath, sep="\t", header=None)
    data = df.values

    X_raw = data[:, :-1]
    Y_raw = data[:, -1]

    X_num = np.copy(X_raw[:, CREDIT_DATA_NUM_COLS])
    X_num[X_num == "?"] = np.nan
    X_num = X_num.astype(float)

    mask_valid = ~np.isnan(X_num).any(axis=1)
    X_clean = X_num[mask_valid]
    Y_bin = np.where(Y_raw[mask_valid] == "+", 1, 0)

    print(f"Jeu de données numérique nettoyé ({filepath}) :")
    print(f"  - Dimensions initiales : {X_raw.shape} -> après suppression des NaN : {X_clean.shape}")
    print(f"  - Positifs (+ / 1) : {np.sum(Y_bin == 1)} ({100.0 * np.mean(Y_bin == 1):.2f}%)")
    print(f"  - Négatifs (- / 0) : {np.sum(Y_bin == 0)} ({100.0 * np.mean(Y_bin == 0):.2f}%)")

    if plot:
        plt.figure(figsize=(5, 3.5))
        plt.hist(Y_bin, bins=[-0.5, 0.5, 1.5], rwidth=0.6, color="steelblue", edgecolor="black")
        plt.xticks([0, 1], ["Refusé (- / 0)", "Accordé (+ / 1)"])
        plt.ylabel("Nombre d'exemples")
        plt.title("Distribution de la cible (credit.data — numérique sans NaN)")
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.show()

    return X_clean, Y_bin


def load_credit_data_full(
    filepath: str | Path = "credit.data",
    scaler_type: str = "standard",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Partie II.2 : Charge l'intégralité de `credit.data` (6 variables numériques +
    9 variables catégorielles, avec valeurs manquantes '?') :
      - Imputation par `most_frequent` pour les variables catégorielles
      - Imputation par `mean` + normalisation pour les variables numériques
      - Encodage `OneHotEncoder` pour les variables catégorielles
      - Concaténation des deux matrices.
    """
    df = pd.read_csv(filepath, sep="\t", header=None)
    data = df.values

    X_raw = data[:, :-1]
    Y_bin = np.where(data[:, -1] == "+", 1, 0)

    # 1. Traitement des variables catégorielles (imputation + One-Hot Encoding)
    X_cat = np.copy(X_raw[:, CREDIT_DATA_CAT_COLS]).astype(object)
    imp_cat = SimpleImputer(missing_values="?", strategy="most_frequent")
    X_cat_imp = imp_cat.fit_transform(X_cat)
    X_cat_bin = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit_transform(X_cat_imp)

    # 2. Traitement des variables numériques (imputation par la moyenne + normalisation)
    X_num = np.copy(X_raw[:, CREDIT_DATA_NUM_COLS])
    X_num[X_num == "?"] = np.nan
    X_num = X_num.astype(float)
    imp_num = SimpleImputer(missing_values=np.nan, strategy="mean")
    X_num_imp = imp_num.fit_transform(X_num)
    X_num_scaled = _get_scaler(scaler_type).fit_transform(X_num_imp)

    # 3. Concaténation
    X_full = np.hstack([X_num_scaled, X_cat_bin])
    print(
        f"Jeu de données complet préparé : X_num={X_num_scaled.shape}, "
        f"X_cat_bin={X_cat_bin.shape} -> X_full={X_full.shape}"
    )

    return X_full, Y_bin
