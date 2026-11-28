"""Shared evaluation: how well does an embedding capture the true state?

R^2 of predicting each true state variable from the embedding coordinates (5-fold CV):
  * linear R^2  - is the state a LINEAR function of the embedding? (what linear DMD needs)
  * kNN R^2     - is the state recoverable AT ALL from the embedding (any smooth function)?
A good embedding has high kNN R^2; high linear R^2 additionally means the coordinates are
'aligned' with the physical variables.

Angles are periodic, so an angle theta is replaced by the two targets sin(theta), cos(theta)
(this avoids the artificial jump at +-pi).

Trustworthiness (sklearn; Venna & Kaski): are the k nearest neighbours of a point in the
embedding also near it in the original space? 1 = no false neighbours introduced.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.manifold import trustworthiness as _trustworthiness
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor

from .data import get_info


def state_targets(name: str, states: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Regression targets: angles -> (sin, cos); other variables as-is."""
    info = get_info(name)
    cols, labels = [], []
    for j, label in enumerate(info.state_names):
        if j in info.angle_cols:
            cols += [np.sin(states[:, j]), np.cos(states[:, j])]
            labels += [f"sin {label}", f"cos {label}"]
        else:
            cols.append(states[:, j])
            labels.append(label)
    return np.column_stack(cols), labels


def _r2(y_true, y_pred):
    ss_res = ((y_true - y_pred) ** 2).sum(axis=0)
    ss_tot = ((y_true - y_true.mean(axis=0)) ** 2).sum(axis=0)
    return 1 - ss_res / ss_tot


def r2_scores(Y: np.ndarray, T: np.ndarray, labels: list[str], n_neighbors: int = 10, seed: int = 0) -> dict:
    """Cross-validated R^2 of each target column of T predicted from embedding Y.

    NaN targets (double-pendulum frames without a reference value) are handled per column: each
    target is scored only on the rows where it is finite, and "n_valid" reports how many that was.
    Without NaNs the original all-columns-at-once path runs, so earlier results are unchanged.
    """
    cv = KFold(5, shuffle=True, random_state=seed)
    Ys = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)        # kNN needs comparable axis scales
    if np.isnan(T).any():
        lin, knn, n_valid = [], [], []
        for j in range(T.shape[1]):
            m = np.isfinite(T[:, j])
            t = T[m, j]
            lin.append(_r2(t, cross_val_predict(LinearRegression(), Y[m], t, cv=cv)))
            knn.append(_r2(t, cross_val_predict(KNeighborsRegressor(n_neighbors=n_neighbors), Ys[m], t, cv=cv)))
            n_valid.append(int(m.sum()))
        lin, knn = np.array(lin), np.array(knn)
        return {
            "linear": {l: float(v) for l, v in zip(labels, lin)}, "linear_mean": float(lin.mean()),
            "knn": {l: float(v) for l, v in zip(labels, knn)}, "knn_mean": float(knn.mean()),
            "n_valid": {l: v for l, v in zip(labels, n_valid)},
        }
    pred_lin = cross_val_predict(LinearRegression(), Y, T, cv=cv)
    pred_knn = cross_val_predict(KNeighborsRegressor(n_neighbors=n_neighbors), Ys, T, cv=cv)
    lin, knn = _r2(T, pred_lin), _r2(T, pred_knn)
    return {
        "linear": {l: float(v) for l, v in zip(labels, lin)}, "linear_mean": float(lin.mean()),
        "knn": {l: float(v) for l, v in zip(labels, knn)}, "knn_mean": float(knn.mean()),
    }


def trustworthiness(X: np.ndarray, Y: np.ndarray, n_neighbors: int = 10) -> float:
    return float(_trustworthiness(X, Y, n_neighbors=n_neighbors))
