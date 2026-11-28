"""Fit an embedding on training frame pairs, then place NEW frame pairs into it (for Phase 3+).

All three methods used for dynamics have an out-of-sample map:
  PCA            projection onto the training components
  Isomap         scikit-learn's transform (geodesic distances through the training kNN graph)
  DiffusionMap   Nystrom extension; coordinates = the d eigenvectors with the largest Dsilva r_k,
                 skipping spike-like eigenvectors and capping r_k at 1 (guard added in Phase 4)

Usage:
    emb = make_embedder("dm", d=4).fit(X_train)
    Y_train = emb.Y_train                # (n_train, d)
    Y_new = emb.transform(X_new)         # (n_new, d), chunked
"""
from __future__ import annotations

import numpy as np
from sklearn.manifold import Isomap

from . import diffusion_maps as dmap
from .linear import squared_distances


class _Base:
    name = ""

    def transform(self, X: np.ndarray, chunk: int = 4000) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return np.concatenate([self._transform(X[a:a + chunk]) for a in range(0, len(X), chunk)], axis=0)

    def info(self) -> dict:
        return {"method": self.name, "d": self.d}


class PCAEmbedder(_Base):
    name = "PCA"

    def __init__(self, d: int = 3):
        self.d = d

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        self.mean = X.mean(0)
        _, s, Vt = np.linalg.svd(X - self.mean, full_matrices=False)
        self.V = Vt[:self.d]
        self.Y_train = (X - self.mean) @ self.V.T
        self.explained_variance_ratio = (s[:self.d] ** 2) / (s ** 2).sum()
        return self

    def _transform(self, X):
        return (X - self.mean) @ self.V.T


class IsomapEmbedder(_Base):
    name = "Isomap"

    def __init__(self, d: int = 3, n_neighbors: int = 5):
        self.d, self.k = d, n_neighbors

    def fit(self, X: np.ndarray):
        # eigen_solver="dense": scikit-learn's default ARPACK solver takes an unseeded random start
        # vector, so re-runs were not bit-reproducible (Phase 3 review). A dense eigensolve of the
        # 4000 x 4000 centred geodesic kernel is deterministic and takes a few seconds.
        self.model = Isomap(n_neighbors=self.k, n_components=self.d, eigen_solver="dense")
        self.Y_train = self.model.fit_transform(np.asarray(X, dtype=np.float64))
        return self

    def _transform(self, X):
        return self.model.transform(X)

    def info(self) -> dict:
        return {**super().info(), "n_neighbors": self.k}


class DiffusionMapEmbedder(_Base):
    name = "Diffusion map"

    def __init__(self, d: int = 2, n_evecs: int = 40, n_check: int = 40, eps_scale: float = 1.0,
                 guard: bool = True):
        """eps_scale multiplies the rule-B bandwidth (Phase 4 bandwidth sweep); 1.0 = rule B exactly.

        guard (default since Phase 4): select coordinates with dmap.select_coordinates_guarded, which
        skips spike-like eigenvectors and caps r_k at 1. It selects the same eigenvectors as the plain
        rule in every Phase 2-3 setting; guard=False restores the plain rule.
        """
        self.d, self.n_evecs, self.n_check, self.eps_scale = d, n_evecs, n_check, float(eps_scale)
        self.guard = bool(guard)

    def fit(self, X: np.ndarray):
        self.X_train = np.asarray(X, dtype=np.float64)
        D2 = squared_distances(self.X_train)
        eps = dmap.knn_bandwidth(D2, k=10) * self.eps_scale    # = what eps="knn" uses when scale is 1
        self.dm = dmap.diffusion_map(D2=D2, n_evecs=self.n_evecs, eps=eps)
        self.r = dmap.local_linear_residuals(self.dm["psi"], n_check=self.n_check)
        if self.guard:                                                     # 0-based into psi[:, 1:]
            self.selected, self.guard_info = dmap.select_coordinates_guarded(self.r, self.dm["psi"][:, 1:], self.d)
        else:
            self.selected, self.guard_info = dmap.select_coordinates(self.r, self.d), None
        self.Y_train = self.dm["psi"][:, 1:][:, self.selected]
        return self

    def _transform(self, X):
        return dmap.nystrom(self.dm, self.X_train, X)[:, 1:][:, self.selected]

    def info(self) -> dict:
        return {**super().info(), "eps": self.dm["eps"], "eps_scale": self.eps_scale,
                "guard": self.guard, "guard_info": self.guard_info,
                "selected_eigenvectors": (self.selected + 1).tolist(),
                "r_selected": self.r[self.selected].tolist(), "lambda_selected": self.dm["lam"][1:][self.selected].tolist()}


def make_embedder(method: str, d: int, **kw):
    method = method.lower()
    if method == "pca":
        return PCAEmbedder(d)
    if method == "isomap":
        return IsomapEmbedder(d, **kw)
    if method in ("dm", "diffusion", "diffusion_map", "diffusion map"):
        return DiffusionMapEmbedder(d, **kw)
    raise ValueError(method)
