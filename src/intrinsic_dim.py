"""Intrinsic-dimension estimators based on nearest-neighbour distances.

Both assume that, at small scales, the data look like a uniform sample from a d-dimensional
manifold, so the number of points within radius r of a point grows like r^d.

TwoNN (Facco et al., 2017)
    For each point, mu = r2 / r1 (distance to 2nd nearest neighbour / to the 1st).
    For a locally uniform d-dimensional sample, mu follows a Pareto law: P(mu <= m) = 1 - m^(-d),
    so  -log(1 - F(mu)) = d * log(mu). Fit that line through the origin to the empirical CDF,
    after discarding the largest 10% of mu (the tail is dominated by noise / curvature).

Levina-Bickel MLE (Levina & Bickel, 2005; MacKay & Ghahramani's correction)
    For a point with neighbour distances T_1 <= ... <= T_k, the local estimate is
        m_k(x) = [ (1 / (k - 1)) * sum_{j=1}^{k-1} log(T_k / T_j) ]^(-1).
    Global estimate: invert the average of 1 / m_k(x) (MacKay & Ghahramani), which is less
    biased than averaging m_k(x) directly. k sets the neighbourhood size, i.e. the SCALE at which
    dimension is measured; plotting the estimate against k shows how it depends on scale.

Exact duplicate points (distance 0) must be removed first (see preprocess.dedupe).
"""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def knn_distances(X: np.ndarray, k: int) -> np.ndarray:
    """Sorted distances from each point to its k nearest OTHER points: (n, k)."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dist, _ = nn.kneighbors(X)
    dist = dist[:, 1:]                     # drop the point itself
    if (dist[:, 0] <= 0).any():
        raise ValueError("zero nearest-neighbour distance: remove duplicate points first")
    return dist


def twonn(X: np.ndarray | None = None, discard_fraction: float = 0.1, dist: np.ndarray | None = None) -> dict:
    if dist is None:
        dist = knn_distances(X, 2)
    mu = np.sort(dist[:, 1] / dist[:, 0])
    n = len(mu)
    F = np.arange(1, n + 1) / n            # empirical CDF at the sorted mu
    keep = slice(0, int(np.floor(n * (1 - discard_fraction))))
    x, y = np.log(mu[keep]), -np.log(1 - F[keep])
    d = float((x * y).sum() / (x * x).sum())   # least squares line through the origin
    return {"dimension": d, "log_mu": x, "neg_log_survival": y}


def levina_bickel(X: np.ndarray | None = None, k: int = 20, dist: np.ndarray | None = None) -> dict:
    if dist is None:
        dist = knn_distances(X, k)
    T = dist[:, :k]
    inv_local = np.log(T[:, -1:] / T[:, :-1]).mean(axis=1)   # = 1 / m_k(x)
    return {
        "dimension": float(1.0 / inv_local.mean()),          # MacKay-Ghahramani global estimate
        "dimension_lb_average": float((1.0 / inv_local).mean()),  # original Levina-Bickel average
        "local": 1.0 / inv_local,
    }


def mle_vs_k(X: np.ndarray, ks=(5, 10, 20, 40, 80)) -> dict:
    """Levina-Bickel estimate at several neighbourhood sizes (one kNN query)."""
    dist = knn_distances(X, max(ks))
    return {int(k): levina_bickel(dist=dist, k=k)["dimension"] for k in ks}
