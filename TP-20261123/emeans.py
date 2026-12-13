"""
Annexe hors-TP : Implémentation from-scratch de l'algorithme e-means
(Meta FAIR, nov. 2026 — "e-means: outperforming k-means (in one-tenth the epochs)",
arXiv:2611.09501 / faiss.contrib.e_means).

Ce module est entièrement autonome et ne modifie aucun fichier du TP principal.
Il fournit :
  1. `EMeans` : estimateur de clustering compatible scikit-learn (fit / predict / transform)
     intégrant :
       - mises à jour EMA sur les statistiques suffisantes (S_j, N_j) par mini-batches
       - cosine schedule sur le taux de décroissance alpha_t
       - lois d'échelle automatiques (batch_size, alpha_0) en fonction de (n, k, n_epochs)
       - revitalisation des clusters morts par split des clusters surchargés
       - étape de finalisation (moyenne exacte de clôture)
  2. `EMeansClassifier` : adaptateur supervisé (prototype / vote majoritaire par cluster)
     compatible avec `utils.run_classifiers_train_test` et `utils.run_classifiers_cv`.
  3. Des fonctions de benchmark comparant `EMeans`, `KMeans` (Lloyd) et `MiniBatchKMeans`.
"""

from __future__ import annotations

import math
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, ClusterMixin, TransformerMixin
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.datasets import make_blobs


def _squared_euclidean_distances(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Calcule efficacement la matrice des distances euclidiennes au carré ||x - c||^2."""
    x_norm = np.sum(X * X, axis=1, keepdims=True)
    c_norm = np.sum(C * C, axis=1, keepdims=True).T
    dists = x_norm + c_norm - 2.0 * (X @ C.T)
    return np.maximum(dists, 0.0)


def _auto_scaling_laws(
    n_samples: int,
    n_clusters: int,
    n_epochs: float,
) -> tuple[int, float]:
    """
    Lois d'échelle automatiques inspirées du papier e-means pour déduire
    `batch_size` et `alpha_0` à partir de (n_samples, n_clusters, n_epochs)
    sans recherche manuelle d'hyperparamètres.
    """
    # Taille de batch proportionnelle à k afin que chaque mini-batch alimente
    # plusieurs points par cluster en moyenne, tout en conservant assez d'itérations.
    target_batches_per_epoch = max(10, min(64, int(round(math.sqrt(n_samples / max(n_clusters, 1)) * 4))))
    batch_size = max(n_clusters * 2, n_samples // target_batches_per_epoch)
    batch_size = int(min(n_samples, max(64, batch_size)))

    n_steps = max(1, int(math.ceil(n_epochs * n_samples / batch_size)))
    # alpha_0 plus grand quand il y a peu de pas, plus modéré quand il y a beaucoup de pas
    alpha_0 = float(np.clip(3.0 / math.sqrt(n_steps), 0.05, 0.5))
    return batch_size, alpha_0


class EMeans(ClusterMixin, TransformerMixin, BaseEstimator):
    """
    Implémentation NumPy de l'algorithme e-means (Meta FAIR, 2026).

    Paramètres
    ----------
    n_clusters : int, default=8
        Nombre de centroïdes k.
    n_epochs : float, default=2.5
        Nombre d'époques (passes sur le jeu de données). e-means converge
        typiquement en 1.5 à 3 époques.
    batch_size : int | None, default=None
        Taille des mini-batches. Si None, déterminée automatiquement via les
        lois d'échelle.
    alpha_0 : float | None, default=None
        Taux EMA initial au début du cosine schedule. Si None, déterminé
        automatiquement.
    alpha_min_ratio : float, default=0.1
        Rapport alpha_min / alpha_0 en fin de cosine schedule (0.1 dans le papier).
    revival_interval : int, default=5
        Fréquence (en nombre de mini-batches) de vérification et revitalisation
        des clusters morts.
    dead_threshold_ratio : float, default=0.1
        Un cluster est considéré mort si N_j < dead_threshold_ratio * moyenne(N).
    finalize : bool, default=True
        Si True, applique la passe de finalisation (moyenne exacte sur le jeu
        de données) pour éliminer le léger retard lié à l'EMA.
    record_history : bool, default=False
        Si True, enregistre l'inertie (distorsion) au fil des époques dans `history_`.
    random_state : int | None, default=1
        Graine aléatoire pour la reproductibilité.
    """

    def __init__(
        self,
        n_clusters: int = 8,
        n_epochs: float = 2.5,
        batch_size: int | None = None,
        alpha_0: float | None = None,
        alpha_min_ratio: float = 0.1,
        revival_interval: int = 5,
        dead_threshold_ratio: float = 0.1,
        finalize: bool = True,
        record_history: bool = False,
        random_state: int | None = 1,
    ):
        self.n_clusters = n_clusters
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.alpha_0 = alpha_0
        self.alpha_min_ratio = alpha_min_ratio
        self.revival_interval = revival_interval
        self.dead_threshold_ratio = dead_threshold_ratio
        self.finalize = finalize
        self.record_history = record_history
        self.random_state = random_state

    def _revive_dead_clusters(
        self,
        S: np.ndarray,
        N: np.ndarray,
        centroids: np.ndarray,
        rng: np.random.Generator,
        data_std: np.ndarray,
    ) -> int:
        """Détecte les clusters morts et les revitalise en splittant les clusters les plus peuplés."""
        mean_n = float(np.mean(N))
        if mean_n <= 0.0:
            return 0

        dead_mask = N < (self.dead_threshold_ratio * mean_n)
        dead_ids = np.where(dead_mask)[0]
        if len(dead_ids) == 0:
            return 0

        alive_ids = np.where(~dead_mask)[0]
        if len(alive_ids) == 0:
            return 0

        # On sélectionne les clusters donneurs les plus chargés proportionnellement à leur masse
        weights = N[alive_ids]
        probs = weights / np.sum(weights)
        n_revived = 0

        for dead_idx in dead_ids:
            donor_idx = int(rng.choice(alive_ids, p=probs))
            if N[donor_idx] <= 2.0 * self.dead_threshold_ratio * mean_n:
                continue

            # Split symétrique du centroïde donneur avec une petite perturbation
            eps = rng.normal(0.0, 0.01, size=centroids.shape[1]) * data_std
            donor_center = centroids[donor_idx].copy()
            half_n = 0.5 * N[donor_idx]

            centroids[donor_idx] = donor_center + eps
            centroids[dead_idx] = donor_center - eps

            N[donor_idx] = half_n
            N[dead_idx] = half_n
            S[donor_idx] = centroids[donor_idx] * half_n
            S[dead_idx] = centroids[dead_idx] * half_n
            n_revived += 1

        return n_revived

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "EMeans":
        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape
        k = min(self.n_clusters, n_samples)
        rng = np.random.default_rng(self.random_state)

        auto_bs, auto_a0 = _auto_scaling_laws(n_samples, k, self.n_epochs)
        batch_size = self.batch_size if self.batch_size is not None else auto_bs
        batch_size = min(batch_size, n_samples)
        alpha_0 = self.alpha_0 if self.alpha_0 is not None else auto_a0
        alpha_min = alpha_0 * self.alpha_min_ratio

        # Initialisation aléatoire uniforme (sans coût k-means++)
        init_idx = rng.choice(n_samples, size=k, replace=False)
        centroids = X[init_idx].copy()

        # Statistiques suffisantes EMA : S_j (somme pondérée) et N_j (effectif pondéré)
        init_weight = max(1.0, batch_size / k)
        N = np.full(k, init_weight, dtype=np.float64)
        S = centroids * init_weight

        data_std = np.std(X, axis=0) + 1e-8
        total_steps = max(1, int(math.ceil(self.n_epochs * n_samples / batch_size)))

        self.history_: list[tuple[float, float]] = []
        self.n_revivals_ = 0

        # Construction d'un flux de mini-batches mélangés par époque
        perm = rng.permutation(n_samples)
        cursor = 0

        for step in range(total_steps):
            if cursor + batch_size <= n_samples:
                batch_idx = perm[cursor : cursor + batch_size]
                cursor += batch_size
            else:
                rem = perm[cursor:]
                perm = rng.permutation(n_samples)
                need = batch_size - len(rem)
                batch_idx = np.concatenate([rem, perm[:need]])
                cursor = need

            X_batch = X[batch_idx]

            # 1. Assignation des points du mini-batch au centroïde le plus proche
            dists = _squared_euclidean_distances(X_batch, centroids)
            labels_b = np.argmin(dists, axis=1)

            # 2. Sommes s_j et effectifs n_j du mini-batch
            n_b = np.bincount(labels_b, minlength=k).astype(np.float64)
            s_b = np.zeros((k, n_features), dtype=np.float64)
            np.add.at(s_b, labels_b, X_batch)

            # 3. Cosine schedule sur alpha_t : décroît de alpha_0 à alpha_min
            progress = step / max(1, total_steps - 1)
            alpha_t = alpha_min + 0.5 * (alpha_0 - alpha_min) * (1.0 + math.cos(math.pi * progress))

            # 4. Mise à jour EMA des statistiques suffisantes et des centroïdes
            S = (1.0 - alpha_t) * S + alpha_t * s_b
            N = (1.0 - alpha_t) * N + alpha_t * n_b

            non_empty = N > 1e-12
            centroids[non_empty] = S[non_empty] / N[non_empty, None]

            # 5. Revitalisation périodique des clusters morts
            if self.revival_interval > 0 and (step + 1) % self.revival_interval == 0:
                self.n_revivals_ += self._revive_dead_clusters(S, N, centroids, rng, data_std)

            if self.record_history:
                epochs_done = (step + 1) * batch_size / n_samples
                if step == 0 or (step + 1) % max(1, total_steps // 15) == 0 or step == total_steps - 1:
                    all_d = _squared_euclidean_distances(X, centroids)
                    self.history_.append((epochs_done, float(np.mean(np.min(all_d, axis=1)))))

        # 6. Étape de finalisation : moyenne exacte de clôture sur les assignations finales
        if self.finalize:
            all_dists = _squared_euclidean_distances(X, centroids)
            final_labels = np.argmin(all_dists, axis=1)
            counts = np.bincount(final_labels, minlength=k)
            sums = np.zeros((k, n_features), dtype=np.float64)
            np.add.at(sums, final_labels, X)
            valid = counts > 0
            centroids[valid] = sums[valid] / counts[valid, None]

        # Calcul final des attributs standards scikit-learn
        final_dists = _squared_euclidean_distances(X, centroids)
        self.cluster_centers_ = centroids
        self.labels_ = np.argmin(final_dists, axis=1)
        self.inertia_ = float(np.sum(np.min(final_dists, axis=1)))
        self.mse_ = self.inertia_ / n_samples
        self.effective_batch_size_ = batch_size
        self.effective_alpha_0_ = alpha_0
        self.n_steps_ = total_steps

        if self.record_history:
            self.history_.append((self.n_epochs + (1.0 if self.finalize else 0.0), self.mse_))

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        dists = _squared_euclidean_distances(X, self.cluster_centers_)
        return np.argmin(dists, axis=1)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Retourne les distances euclidiennes aux k centroïdes (utile en feature engineering)."""
        X = np.asarray(X, dtype=np.float64)
        return np.sqrt(_squared_euclidean_distances(X, self.cluster_centers_))


class EMeansClassifier(ClassifierMixin, BaseEstimator):
    """
    Classifieur supervisé basé sur e-means (méthode des prototypes / clusters).

    Apprend k centroïdes avec `EMeans` sur X_train, estime la probabilité
    a posteriori P(y = 1 | cluster = j) (avec lissage de Laplace) pour chaque
    cluster, puis prédit la classe et les probabilités de tout nouveau point.
    100% compatible avec `utils.run_classifiers_train_test` et `utils.run_classifiers_cv`.
    """

    def __init__(
        self,
        n_clusters: int = 30,
        n_epochs: float = 2.5,
        random_state: int | None = 1,
    ):
        self.n_clusters = n_clusters
        self.n_epochs = n_epochs
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EMeansClassifier":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y)

        self.emeans_ = EMeans(
            n_clusters=self.n_clusters,
            n_epochs=self.n_epochs,
            random_state=self.random_state,
        ).fit(X)

        labels = self.emeans_.labels_
        k = self.emeans_.cluster_centers_.shape[0]
        prior = float(np.mean(y == 1))

        # Probabilité lissée (Laplace) par cluster
        self.cluster_proba_pos_ = np.zeros(k, dtype=np.float64)
        for j in range(k):
            mask = labels == j
            count = int(np.sum(mask))
            if count == 0:
                self.cluster_proba_pos_[j] = prior
            else:
                self.cluster_proba_pos_[j] = (np.sum(y[mask] == 1) + prior) / (count + 1.0)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        clusters = self.emeans_.predict(X)
        p1 = self.cluster_proba_pos_[clusters]
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# =============================================================================
# FONCTIONS DE BENCHMARK POUR LE NOTEBOOK ANNEXE
# =============================================================================


def benchmark_clustering(
    X: np.ndarray,
    n_clusters: int = 20,
    n_epochs_emeans: float = 2.5,
    max_iter_lloyd: int = 25,
    random_state: int = 1,
    dataset_name: str = "Dataset",
) -> pd.DataFrame:
    """
    Compare EMeans, KMeans (Lloyd, random init), KMeans (k-means++) et MiniBatchKMeans
    en termes de distorsion (MSE), inertie totale et temps d'exécution.
    """
    models = {
        f"e-means ({n_epochs_emeans} époques)": EMeans(
            n_clusters=n_clusters, n_epochs=n_epochs_emeans, random_state=random_state
        ),
        f"KMeans Lloyd (init=random, {max_iter_lloyd} it.)": KMeans(
            n_clusters=n_clusters, init="random", n_init=1, max_iter=max_iter_lloyd, random_state=random_state
        ),
        f"KMeans++ ({max_iter_lloyd} it.)": KMeans(
            n_clusters=n_clusters, init="k-means++", n_init=1, max_iter=max_iter_lloyd, random_state=random_state
        ),
        "MiniBatchKMeans (sklearn)": MiniBatchKMeans(
            n_clusters=n_clusters, n_init=1, max_iter=max_iter_lloyd, random_state=random_state
        ),
    }

    rows = []
    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X)
        elapsed = time.perf_counter() - t0
        mse = float(model.inertia_) / len(X)
        rows.append(
            {
                "Algorithme": name,
                "MSE (distorsion)": round(mse, 4),
                "Inertie totale": round(float(model.inertia_), 2),
                "Temps (s)": round(elapsed, 4),
            }
        )

    df = pd.DataFrame(rows).sort_values("MSE (distorsion)").reset_index(drop=True)
    print(f"=== Benchmark Clustering : {dataset_name} (N={X.shape[0]}, D={X.shape[1]}, K={n_clusters}) ===")
    return df


def plot_convergence_comparison(
    X: np.ndarray,
    n_clusters: int = 30,
    n_epochs_emeans: float = 3.0,
    lloyd_epochs: list[int] | None = None,
    random_state: int = 1,
    title: str = "Convergence : e-means vs K-means (Lloyd)",
) -> None:
    """Trace la distorsion (MSE) en fonction du nombre d'époques pour e-means vs Lloyd."""
    lloyd_epochs = lloyd_epochs or [1, 2, 3, 5, 10, 15, 25]

    em = EMeans(
        n_clusters=n_clusters,
        n_epochs=n_epochs_emeans,
        record_history=True,
        random_state=random_state,
    ).fit(X)
    em_x = [h[0] for h in em.history_]
    em_y = [h[1] for h in em.history_]

    lloyd_y = []
    for ep in lloyd_epochs:
        km = KMeans(
            n_clusters=n_clusters, init="random", n_init=1, max_iter=ep, random_state=random_state
        ).fit(X)
        lloyd_y.append(float(km.inertia_) / len(X))

    plt.figure(figsize=(8, 4.5))
    plt.plot(lloyd_epochs, lloyd_y, "o--", label="K-means Lloyd (random init)", lw=2, color="tab:orange")
    plt.plot(em_x, em_y, "s-", label="e-means (EMA + cosine + finalisation)", lw=2.5, color="tab:blue")
    plt.xlabel("Nombre d'époques (passes sur les données)")
    plt.ylabel("Distorsion moyenne (MSE)")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def generate_large_benchmark_data(
    n_samples: int = 30000,
    n_features: int = 32,
    n_clusters: int = 50,
    random_state: int = 1,
) -> np.ndarray:
    """Génère un jeu synthétique haute dimension pour observer le passage à l'échelle."""
    X_syn, _ = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=n_clusters,
        cluster_std=1.5,
        random_state=random_state,
    )
    return X_syn
