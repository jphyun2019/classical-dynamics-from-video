"""Linear baselines: PCA and classical (Torgerson) MDS.

PCA:  centre the data, X_c = X - mean, and take its SVD  X_c = U S V^T.
      Principal directions = rows of V^T, scores = U S, variance of component i = s_i^2 / (n - 1).

Classical MDS: start only from pairwise distances D_ij = ||x_i - x_j||.
      B = -1/2 J D^2 J  with  J = I - 11^T / n  (double centring) recovers the Gram matrix
      X_c X_c^T. Its top eigenvectors scaled by sqrt(eigenvalue) are the embedding.
      With Euclidean distances, B = X_c X_c^T exactly, so MDS = PCA scores (up to the sign of
      each axis) and eigenvalue_i = s_i^2. Checking this numerically is a sanity test.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh


def pca(X: np.ndarray, n_components: int | None = None) -> dict:
    X = np.asarray(X, dtype=np.float64)
    mean = X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X - mean, full_matrices=False)
    var = s**2 / (len(X) - 1)
    k = len(s) if n_components is None else n_components
    return {
        "scores": U[:, :k] * s[:k],
        "components": Vt[:k],
        "mean": mean,
        "singular_values": s,
        "explained_variance": var,
        "explained_variance_ratio": var / var.sum(),
    }


def n_components_for(explained_variance_ratio: np.ndarray, thresholds=(0.90, 0.95, 0.99)) -> dict:
    """Number of PCs needed to reach each cumulative-variance threshold (a 'PCA dimension')."""
    cum = np.cumsum(explained_variance_ratio)
    return {float(t): int(np.searchsorted(cum, t) + 1) for t in thresholds}


def squared_distances(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    sq = (X**2).sum(axis=1)
    D2 = sq[:, None] + sq[None, :] - 2 * X @ X.T
    np.maximum(D2, 0, out=D2)          # clip tiny negative round-off
    np.fill_diagonal(D2, 0)
    return D2


def classical_mds(D2: np.ndarray, n_components: int = 10) -> dict:
    """Classical MDS from a matrix of SQUARED distances."""
    n = len(D2)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    evals, evecs = eigh(B, subset_by_index=[n - n_components, n - 1])
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    return {"embedding": evecs * np.sqrt(np.maximum(evals, 0)), "eigenvalues": evals}


def compare_mds_to_pca(mds_emb: np.ndarray, pca_scores: np.ndarray) -> dict:
    """Max |difference| between MDS and PCA coordinates after matching each axis' sign."""
    k = min(mds_emb.shape[1], pca_scores.shape[1])
    signs = np.sign((mds_emb[:, :k] * pca_scores[:, :k]).sum(axis=0))
    diff = np.abs(mds_emb[:, :k] * signs - pca_scores[:, :k])
    scale = np.abs(pca_scores[:, :k]).max()
    return {"max_abs_diff": float(diff.max()), "relative_to_max_score": float(diff.max() / scale)}
