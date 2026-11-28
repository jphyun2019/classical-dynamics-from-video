"""Diffusion maps (Coifman & Lafon 2006) with alpha = 1, plus the tools Phase 2-4 need.

Pipeline for n points x_1..x_n (rows of X):

1. Gaussian kernel      K_ij = exp(-|x_i - x_j|^2 / eps)          (eps has units of squared distance)
2. alpha-normalisation  q_i = sum_j K_ij,   K1_ij = K_ij / (q_i^alpha q_j^alpha)
       alpha = 1 divides out the sampling density, so the result depends only on the
       geometry of the manifold (it approximates the Laplace-Beltrami operator) and not on
       where the data happen to be dense (e.g. near the turning points of an oscillator).
3. Markov matrix        d_i = sum_j K1_ij,  P = D^-1 K1             (rows sum to 1)
4. Eigenvectors         P is not symmetric, but S = D^-1/2 K1 D^-1/2 is, and has the same
       eigenvalues. If S v = lam v then P psi = lam psi with psi = D^-1/2 v. We solve the
       symmetric problem (stable, real) and convert.
       psi_0 is constant with lam_0 = 1 (trivial); the coordinates are psi_1, psi_2, ...
       Normalisation: sum_i pi_i psi_k(i)^2 = 1 with pi = d / sum(d) (stationary distribution).
5. Diffusion coordinates  Psi_t(x) = (lam_1^t psi_1(x), lam_2^t psi_2(x), ...).

Small-eps limit (used to interpret eigenvalues): with this kernel, (P - I) / eps -> (1/4) Laplacian,
so lam_k ~ exp(-eps mu_k / 4), where mu_k is the k-th Laplacian eigenvalue (the "frequency^2" of
the k-th vibration mode of the manifold). laplacian_eigenvalues() inverts this.

Bandwidth. DEFAULT (decided after Phase 1, "rule B"): eps = median over points of the squared
distance to the 10th-nearest neighbour, i.e. eps is tied to the local spacing of the samples.
The textbook kernel-sum method (Coifman et al. 2008, Singer 2006) is kept as a diagnostic:
S(eps) = sum_ij K_ij(eps) ~ eps^(d/2) on a d-dimensional manifold for eps between the point spacing
and the data's size, so the log-log slope is d/2 and one picks eps where the slope is largest.
On most video frame-pair sets the slope never plateaus: pixel distances saturate (non-overlapping
frames are all about equally far apart), so it spikes (2 x slope up to 5.6) at the saturation
scale, and the max-slope eps lands on that spike (1.6x to 13x rule B). How much that costs depends
on the case (Phase 2 review): pendulum lag 8, max-slope eps = 1.6x rule B, the right eigenvectors
(psi_1, psi_2, psi_5) give kNN R^2(omega) 0.88 vs 0.94 at rule B; the dramatic 0.14 seen there
came from the r > 0.1 harmonic-selection threshold picking the harmonic psi_4, not from the
embedding. Spring lag 1 (max-slope = 12x rule B): kNN R^2(v) 0.38-0.54 vs 0.77. Spring lag 8:
no difference. So rule B is never worse and sometimes clearly better, not a rescue from total
failure. Phase 4 sweeps eps around rule B.

Harmonics (Dsilva et al. 2018): psi_k can be a mere function of earlier eigenvectors (e.g.
psi_2 = cos(2 * angle) when psi_1 = cos(angle)), which adds no new direction. For each k we fit
psi_k from (psi_1 .. psi_{k-1}) by leave-one-out local linear regression; the normalised
residual r_k is ~0 for a harmonic and ~1 for a genuinely new coordinate. Phase 4 found that r_k also
rewards junk: spikes on a few points (tiny bandwidth) score ~1 and pure noise can score > 1, beating
psi_1. select_coordinates_guarded (used by embedders.DiffusionMapEmbedder) skips spike-like
eigenvectors and caps r_k at 1; it changes no selection in any Phase 2-3 setting.

Nystrom extension: a new point y gets psi_k(y) = (1 / lam_k) sum_j p(y, x_j) psi_k(x_j), using the
same kernel, the same alpha-normalisation (with the training q_j) and row normalisation. For a
training point this reproduces psi_k exactly, since P psi = lam psi.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from .linear import squared_distances


# --- distances --------------------------------------------------------------
def cross_squared_distances(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """|y_i - x_j|^2 for every row of Y and X: (len(Y), len(X)), float64."""
    Y = np.asarray(Y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    D2 = (Y**2).sum(1)[:, None] + (X**2).sum(1)[None, :] - 2 * Y @ X.T
    return np.maximum(D2, 0, out=D2)


# --- bandwidth ---------------------------------------------------------------
def kernel_sum_curve(D2: np.ndarray, eps_grid: np.ndarray | None = None, n_grid: int = 61) -> dict:
    """log S(eps) vs log eps, with S(eps) = sum_ij exp(-D2_ij / eps), and its local slope."""
    if eps_grid is None:
        med = float(np.median(D2[np.triu_indices_from(D2, k=1)]))
        eps_grid = med * np.logspace(-4, 1, n_grid)
    eps_grid = np.asarray(eps_grid, dtype=float)
    log_S = np.array([np.log(np.exp(-D2 / e).sum()) for e in eps_grid])
    slope = np.gradient(log_S, np.log(eps_grid))
    return {"eps": eps_grid, "log_S": log_S, "slope": slope}


def knn_bandwidth(D2: np.ndarray, k: int = 10) -> float:
    """Rule B: median over points of the squared distance to the k-th nearest other point."""
    # column 0 of each sorted row is the point itself (distance 0), so column k is the k-th neighbour
    return float(np.median(np.partition(D2, k, axis=1)[:, k]))


def choose_bandwidth(D2: np.ndarray, eps_grid: np.ndarray | None = None) -> dict:
    """eps at the steepest point of the kernel-sum curve; 2 * max slope estimates the dimension."""
    c = kernel_sum_curve(D2, eps_grid)
    i = int(np.argmax(c["slope"]))
    if i in (0, len(c["eps"]) - 1):
        raise RuntimeError("kernel-sum slope peaks at the edge of the eps grid; widen the grid")
    return {"eps": float(c["eps"][i]), "max_slope": float(c["slope"][i]),
            "dimension_estimate": float(2 * c["slope"][i]), "curve": c}


# --- the diffusion map ---------------------------------------------------------
def _sign_fix(psi: np.ndarray) -> np.ndarray:
    """Deterministic sign: the entry of largest magnitude in each column is positive."""
    idx = np.argmax(np.abs(psi), axis=0)
    signs = np.sign(psi[idx, np.arange(psi.shape[1])])
    signs[signs == 0] = 1
    return psi * signs


def diffusion_map(X: np.ndarray | None = None, n_evecs: int = 20, eps: float | str = "knn",
                  alpha: float = 1.0, D2: np.ndarray | None = None) -> dict:
    """Diffusion map of the rows of X (or of a precomputed squared-distance matrix D2).

    eps: a number, "knn" (rule B, default), "kernel_sum" (textbook max-slope rule; diagnostic only)
    or "median" (median pairwise squared distance).
    Returns the eigenvalues lam (descending, lam[0] = 1), right eigenvectors psi (n, n_evecs + 1;
    column 0 is the constant), eps, and what Nystrom needs to embed new points later.
    """
    if D2 is None:
        D2 = squared_distances(X)
    n = len(D2)
    bw = None
    if eps == "knn":
        eps = knn_bandwidth(D2, k=10)
    elif eps == "kernel_sum":
        bw = choose_bandwidth(D2)
        eps = bw["eps"]
    elif eps == "median":
        eps = float(np.median(D2[np.triu_indices(n, k=1)]))
    eps = float(eps)

    K = np.exp(-D2 / eps)
    q = K.sum(axis=1)
    K1 = K / np.outer(q**alpha, q**alpha)
    d = K1.sum(axis=1)
    s = 1.0 / np.sqrt(d)
    S = K1 * np.outer(s, s)
    S = 0.5 * (S + S.T)                                   # remove round-off asymmetry

    m = min(n_evecs + 1, n)
    lam, V = eigh(S, subset_by_index=[n - m, n - 1])
    lam, V = lam[::-1], V[:, ::-1]                        # descending
    psi = np.sqrt(d.sum()) * V * s[:, None]               # right eigenvectors of P, pi-normalised
    psi = _sign_fix(psi)
    psi[:, 0] = np.sign(psi[0, 0]) * psi[:, 0]            # constant column, made positive

    return {
        "lam": lam, "psi": psi, "eps": eps, "alpha": alpha,
        "q": q, "d": d, "bandwidth": bw,
        "trivial_check": float(np.abs(psi[:, 0] - psi[:, 0].mean()).max()),  # ~0 if psi_0 constant
    }


def diffusion_coordinates(dm: dict, t: float = 1.0, drop_trivial: bool = True) -> np.ndarray:
    """lam_k^t psi_k(x) for every point (columns k = 1, 2, ... if drop_trivial)."""
    psi, lam = dm["psi"], dm["lam"]
    coords = psi * lam[None, :] ** t
    return coords[:, 1:] if drop_trivial else coords


def laplacian_eigenvalues(dm: dict) -> np.ndarray:
    """mu_k = -4 ln(lam_k) / eps: estimates of the manifold's Laplacian eigenvalues."""
    return -4.0 * np.log(np.clip(dm["lam"], 1e-300, None)) / dm["eps"]


# --- Nystrom out-of-sample extension -----------------------------------------
def nystrom(dm: dict, X_train: np.ndarray, Y: np.ndarray, chunk: int = 2000) -> np.ndarray:
    """psi_k(y) for new points y (rows of Y): (len(Y), n_evecs + 1), same columns as dm['psi']."""
    eps, alpha, q, lam, psi = dm["eps"], dm["alpha"], dm["q"], dm["lam"], dm["psi"]
    out = np.empty((len(Y), psi.shape[1]))
    for a in range(0, len(Y), chunk):
        Ky = np.exp(-cross_squared_distances(Y[a:a + chunk], X_train) / eps)
        qy = Ky.sum(axis=1)
        if (qy <= 0).any():
            raise RuntimeError("a new point is too far from all training points (kernel row is 0)")
        K1 = Ky / np.outer(qy**alpha, q**alpha)
        p = K1 / K1.sum(axis=1, keepdims=True)
        out[a:a + chunk] = (p @ psi) / lam[None, :]
    return out


# --- harmonics: Dsilva et al. (2018) local linear regression -------------------
def local_linear_residuals(psi: np.ndarray, n_check: int | None = None, scale_factor: float = 3.0,
                           ridge: float = 1e-8) -> np.ndarray:
    """r_k for k = 1 .. n_check (psi columns, constant column 0 excluded). r_1 = 1 by definition.

    For each k >= 2, psi_k is predicted at every point i from its neighbours' values via a
    weighted linear fit in the space of (psi_1 .. psi_{k-1}), with Gaussian weights
    w_ij = exp(-|Phi_i - Phi_j|^2 / eps_reg^2), eps_reg = median pairwise distance / scale_factor,
    and point i itself left out. r_k = sqrt( sum_i (psi_k - fit)^2 / sum_i psi_k^2 ).
    """
    Phi_all = psi[:, 1:]
    n_check = Phi_all.shape[1] if n_check is None else min(n_check, Phi_all.shape[1])
    n = len(Phi_all)
    r = np.ones(n_check)
    for k in range(1, n_check):                     # column k of Phi_all is psi_{k+1}
        Phi = Phi_all[:, :k]
        target = Phi_all[:, k]
        D2 = squared_distances(Phi)
        med = np.sqrt(np.median(D2[np.triu_indices(n, k=1)]))
        eps_reg = med / scale_factor
        W = np.exp(-D2 / eps_reg**2)
        np.fill_diagonal(W, 0.0)                    # leave-one-out
        A = np.hstack([np.ones((n, 1)), Phi])       # (n, k + 1) design rows [1, Phi_j]
        # Weighted normal equations for every point i at once:
        #   (sum_j w_ij a_j a_j^T) beta_i = sum_j w_ij a_j target_j
        G = (W @ (A[:, :, None] * A[:, None, :]).reshape(n, -1)).reshape(n, k + 1, k + 1)
        b = W @ (A * target[:, None])
        G += ridge * np.eye(k + 1)[None]
        beta = np.linalg.solve(G, b[..., None])[..., 0]
        fit = (A * beta).sum(axis=1)
        r[k] = np.sqrt(((target - fit) ** 2).sum() / (target**2).sum())
    return r


def select_coordinates(r: np.ndarray, d: int, method: str = "top", threshold: float = 0.1) -> np.ndarray:
    """Indices (0-based into psi[:, 1:]), in eigenvector order, of the d chosen non-harmonic coordinates.

    method="top" (DEFAULT since Phase 2): the d eigenvectors with the LARGEST r_k among those checked.
    method="threshold" (Phase 2 sweeps): the first d with r_k > threshold. The Phase 2 review showed
    this is fragile: for the pendulum at lag 8 the 2-theta harmonic psi_4 has r = 0.092, just under
    0.1, and any bandwidth >= 1.5x rule B pushes it over, so psi_4 replaces the velocity coordinate
    psi_5 (r ~ 0.9) and kNN R^2(omega) falls from ~0.9 to ~0.1. "top" picks psi_5 at every tested
    bandwidth >= 0.5x rule B. At rule B both rules pick the same eigenvectors at every lag for both
    systems. Always report the full r_k list next to the chosen indices.
    """
    if method == "top":
        if d > len(r):
            raise ValueError(f"asked for {d} coordinates but only {len(r)} r_k values")
        return np.sort(np.argsort(-np.asarray(r), kind="stable")[:d])
    if method == "threshold":
        keep = np.flatnonzero(r > threshold)
        if len(keep) < d:
            raise RuntimeError(f"only {len(keep)} eigenvectors pass r > {threshold}; need {d}")
        return keep[:d]
    raise ValueError(method)


# --- guard against junk eigenvectors (Phase 4, user decision 2026-11-27) ------------------------
LOCALIZATION_MAX = 30.0   # skip eigenvectors concentrated on fewer than about n / 30 points


def localization(psi_cols: np.ndarray) -> np.ndarray:
    """n * sum(p^4) / (sum p^2)^2 per column of the centered eigenvectors.

    About 1.5 for a smooth wave (cos), 3 for Gaussian noise, and n / m for a vector concentrated on
    m of the n points. Measured (Phase 4): every eigenvector ever selected in Phases 2-3 and on the
    double pendulum has <= 6.3; the spikes that broke the noise and small-bandwidth sweeps have
    266 to 4000.
    """
    p = np.asarray(psi_cols, dtype=np.float64)
    p = p - p.mean(axis=0)
    return len(p) * (p**4).sum(axis=0) / (p**2).sum(axis=0) ** 2


def select_coordinates_guarded(r: np.ndarray, psi_cols: np.ndarray, d: int,
                               max_localization: float = LOCALIZATION_MAX) -> tuple[np.ndarray, dict]:
    """Top-r_k selection (select_coordinates "top") with two guards against junk eigenvectors.

    The Dsilva score r_k measures how hard psi_k is to predict from earlier eigenvectors, so it also
    rewards vectors that are unpredictable for the wrong reason (Phase 4 review):
      1. Spikes: a vector living on a handful of points (tiny bandwidth, or one noise-isolated pair)
         gets r ~ 1. Guard: skip eigenvectors with localization() > max_localization.
      2. Noise: the leave-one-out fit of an unpredictable vector is worse than predicting 0, so pure
         noise can score r > 1 and beat psi_1 (r = 1 by definition). Guard: cap r at 1, ties going
         to the earlier (slower) eigenvector.
    Checked on every Phase 2-3 setting and both double-pendulum lags: the selected eigenvectors are
    unchanged. If fewer than d eigenvectors pass guard 1, the rest are filled with the best of the
    skipped ones (by raw r) and info["n_ineligible_selected"] says how many.

    psi_cols: the eigenvector columns matching r (psi[:, 1:], constant column excluded).
    Returns (0-based indices in eigenvector order, info dict).
    """
    r = np.asarray(r, dtype=np.float64)
    K = localization(np.asarray(psi_cols)[:, :len(r)])
    eligible = K <= max_localization
    if d > len(r):
        raise ValueError(f"asked for {d} coordinates but only {len(r)} r_k values")
    key = np.where(eligible, np.minimum(r, 1.0), r)
    order = np.lexsort((np.arange(len(r)), -key, ~eligible))   # eligible first, then score, then index
    sel = np.sort(order[:d])
    info = {"max_localization": float(max_localization), "localization_selected": K[sel].tolist(),
            "n_eligible": int(eligible.sum()), "n_ineligible_selected": int((~eligible[sel]).sum()),
            "n_r_above_1": int((r > 1).sum())}
    return sel, info
