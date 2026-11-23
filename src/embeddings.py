"""Thin, seeded wrappers around scikit-learn's Isomap and t-SNE, so every script uses the same settings.

Isomap (Tenenbaum et al. 2000): k-nearest-neighbour graph -> shortest-path (geodesic) distances
-> classical MDS. Parameter: n_neighbors. If the kNN graph is disconnected, scikit-learn (1.9) only
warns and joins the components through their shortest connecting edges, so geodesics between
components are crude. We report the component count; a few large components can still be fine
(spring, k = 4: 2 components, same result as k = 5), many small ones are not (k = 3: 20 components).

t-SNE (van der Maaten & Hinton 2008): perplexity-calibrated Gaussian affinities in the data,
Student-t affinities in the embedding, minimise KL. Parameter: perplexity. Initialised with PCA
(more stable and reproducible than random init). There is no out-of-sample map.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.manifold import TSNE, Isomap
from sklearn.neighbors import kneighbors_graph


def knn_graph_components(X: np.ndarray, n_neighbors: int) -> int:
    """Number of connected components of the symmetrised kNN graph Isomap would build."""
    G = kneighbors_graph(X, n_neighbors=n_neighbors, mode="connectivity")
    return int(connected_components(G, directed=False)[0])


def isomap(X: np.ndarray, n_components: int = 3, n_neighbors: int = 10) -> dict:
    n_comp = knn_graph_components(X, n_neighbors)
    model = Isomap(n_neighbors=n_neighbors, n_components=n_components)
    Y = model.fit_transform(X)
    return {"embedding": Y, "n_graph_components": n_comp, "model": model,
            "reconstruction_error": float(model.reconstruction_error())}


def tsne(X: np.ndarray, n_components: int = 2, perplexity: float = 30.0, seed: int = 0) -> dict:
    model = TSNE(n_components=n_components, perplexity=perplexity, init="pca",
                 learning_rate="auto", random_state=seed)
    Y = model.fit_transform(X)
    return {"embedding": Y, "kl_divergence": float(model.kl_divergence_), "n_iter": int(model.n_iter_)}
