"""Dynamic mode decomposition (Schmid 2010; Tu et al. 2014) on embedding trajectories.

Two code paths:
  affine=True (used by every Phase 3 script): truncated, PROJECTED DMD with an affine term, see
      _affine_dmd. The propagator is A = U_r K U_r^T (+ offset) on the r-dimensional POD subspace
      of the centred data; components outside that subspace are dropped from forecasts. With full
      rank this equals the least-squares fit X' X^+ exactly.
  affine=False: exact DMD as described below (Tu et al.).

Data. Each clip gives a trajectory y_0, ..., y_{T-1} (rows) in an embedding, one row per frame pair,
consecutive rows one frame (dt = 1/60 s) apart. Snapshot pairs (y_k, y_{k+1}) are pooled over clips,
never across a clip boundary:  X = [y_k ...] (d x N),  X' = [y_{k+1} ...] (d x N).

Affine term. Embedding coordinates have an arbitrary offset: the rest state of an oscillator is
some point y*, not the origin, and a purely linear map y' = A y can only have the origin as its
fixed point. We therefore append a constant 1 to every snapshot, so the model is
y' = A y + b; this adds one eigenvalue lambda = 1 (the constant mode), which is reported and
excluded from the list of oscillation frequencies.

Exact DMD. X ~ U_r S_r V_r^T (rank r);  A~ = U_r^T X' V_r S_r^-1;  A~ W = W Lambda;
modes Phi = X' V_r S_r^-1 W. The full-state propagator used for forecasting is
A = X' V_r S_r^-1 U_r^T (it equals the least-squares fit X' X^+ when r = rank(X)).

Rank (Gavish & Donoho 2014, unknown noise level). For an m x n matrix with beta = min/max <= 1,
keep singular values above tau = omega(beta) * median(s), with
omega(beta) ~ 0.56 beta^3 - 0.95 beta^2 + 1.82 beta + 1.43.
Two practical points. (1) The rule is applied to the CENTRED data without the constant row (the
constant row would dominate the spectrum); the constant direction is then always kept, r = r_GD + 1.
(2) The rule assumes most singular values are noise, so the median estimates the noise level. That
holds for Hankel matrices with many delay rows, NOT for a handful (2-4) of embedding coordinates,
where the median singular value is signal and the rule would cut real dimensions. For plain DMD on
d <= 4 coordinates use rank=None (full) and report the GD rank only for information. The same
failure applies to Hankel matrices with few rows (q*d small, e.g. q = 2 with d = 2: 4 rows); the
Phase 3 review found GD cutting the fundamental there (spring PCA-2 at q = 2: -12.9% vs +0.2% at
full rank). Treat GD-ranked results with q*d < ~20 rows as unreliable.

Frequencies. A discrete eigenvalue lambda = exp((sigma + i omega) dt) gives
omega = arg(lambda) / dt [rad/s], sigma = ln|lambda| / dt [1/s], f = omega / (2 pi).
Eigenvalues come in conjugate pairs for real data; we report omega >= 0.

Hankel (time-delay) DMD. Replace y_k by h_k = [y_k; y_{k+1}; ...; y_{k+q-1}] (q delays) inside each
clip, then run the same DMD. Delays add observables, which helps when the embedding coordinates
alone are not a closed linear system (Arbabi & Mezic 2017).
"""
from __future__ import annotations

import numpy as np


def gd_omega(beta: float) -> float:
    return 0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43


def gavish_donoho_rank(s: np.ndarray, shape: tuple[int, int]) -> dict:
    """Optimal hard threshold for singular values s of a matrix of the given shape (noise unknown)."""
    m, n = shape
    beta = min(m, n) / max(m, n)
    tau = gd_omega(beta) * float(np.median(s))
    return {"rank": int((s > tau).sum()), "tau": tau, "beta": beta, "omega_beta": gd_omega(beta)}


def hankel(traj: np.ndarray, q: int) -> np.ndarray:
    """(T, d) trajectory -> (T - q + 1, q * d) delay vectors [y_k, y_{k+1}, ..., y_{k+q-1}]."""
    T = len(traj)
    if q < 1 or q > T:
        raise ValueError(f"q = {q} for a trajectory of length {T}")
    return np.concatenate([traj[j:T - q + 1 + j] for j in range(q)], axis=1)


def snapshot_pairs(trajs: list[np.ndarray], affine: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Pool (y_k, y_{k+1}) within each trajectory -> X, X' of shape (d [+1], N)."""
    X = np.concatenate([t[:-1] for t in trajs], axis=0).T
    Xp = np.concatenate([t[1:] for t in trajs], axis=0).T
    if affine:
        ones = np.ones((1, X.shape[1]))
        X, Xp = np.vstack([X, ones]), np.vstack([Xp, ones])
    return X, Xp


def _affine_dmd(X: np.ndarray, Xp: np.ndarray, rank: int | str | None) -> dict:
    """Affine DMD y' = A y + b with truncation done on the CENTRED data.

    Truncating the SVD of the uncentred matrix [Y; 1] can cut part of the constant direction when
    the coordinates are large (e.g. Isomap, spread ~ 40), so the constant eigenvalue drifts from 1
    and forecasts lose their offset (found in Phase 3). Here:
      mu = mean of the snapshots, Yc = Y - mu = U S V^T, keep r_c columns (GD or given),
      z = U_r^T (y - mu),  fit [z'; 1] = K [z; 1] by least squares (K is (r_c+1) x (r_c+1)),
    so the constant mode is represented exactly (its eigenvalue is 1 to round-off), and the
    oscillatory part lives in the r_c-dimensional POD subspace of the centred data.
    """
    Y, Yp = X[:-1], Xp[:-1]
    mu = Y.mean(axis=1, keepdims=True)
    U, sc, _ = np.linalg.svd(Y - mu, full_matrices=False)
    gd = gavish_donoho_rank(sc, (Y.shape[0], Y.shape[1]))
    gd["rank_with_constant"] = gd["rank"] + 1
    gd["singular_values_centred"] = sc
    if rank == "gd":
        rc = max(gd["rank"], 1)
    elif rank is None:
        rc = int((sc > sc[0] * max(Y.shape) * np.finfo(float).eps).sum())
    else:
        rc = int(rank) - 1                       # caller's rank counts the constant direction
        if rc < 1:
            raise ValueError("rank must be >= 2 for an affine model")
    Ur = U[:, :rc]
    Z, Zp = Ur.T @ (Y - mu), Ur.T @ (Yp - mu)
    ones = np.ones((1, Z.shape[1]))
    Za, Zpa = np.vstack([Z, ones]), np.vstack([Zp, ones])
    K = Zpa @ np.linalg.pinv(Za)                 # least squares, (rc+1) x (rc+1)
    K[-1] = 0.0
    K[-1, -1] = 1.0                              # the constant stays 1 exactly
    lam, W = np.linalg.eig(K)
    order = np.argsort(-np.abs(lam))
    lam, W = lam[order], W[:, order]
    Kzz, kz = K[:rc, :rc], K[:rc, -1:]
    # full-state propagator on [y; 1]:  y' = mu + U_r (Kzz U_r^T (y - mu) + kz)
    d = Y.shape[0]
    A = np.zeros((d + 1, d + 1))
    A[:d, :d] = Ur @ Kzz @ Ur.T
    A[:d, -1:] = mu - Ur @ Kzz @ Ur.T @ mu + Ur @ kz
    A[-1, -1] = 1.0
    # modes in original coordinates [y; 1]: y-part = U_r w_z + mu w_1. Oscillatory modes have w_1 = 0
    # (the last row of K is e_last, so K w = lam w forces w_1 = lam w_1); the constant mode's y-part
    # is the fixed point and needs the mean (pointed out in Phase 3).
    Phi = np.vstack([Ur @ W[:rc] + mu @ W[-1:], W[-1:]])
    resid = np.linalg.norm(Xp - A @ X) / np.linalg.norm(Xp)
    return {"lam": lam, "modes": Phi, "A": A, "Atilde": K, "rank": rc + 1, "singular_values": sc,
            "gd": gd, "relative_residual": float(resid), "mean": mu.ravel()}


def exact_dmd(X: np.ndarray, Xp: np.ndarray, rank: int | str | None = "gd", affine: bool = True) -> dict:
    """Exact DMD of X' ~ A X. rank: int, 'gd' (Gavish-Donoho), or None (full numerical rank).

    affine=True means the last row of X and X' is the constant 1 (see snapshot_pairs). The model is
    then fitted by _affine_dmd: truncation (GD or given rank) on the centred data, the constant
    direction kept exactly, and 'rank' reported INCLUDING the constant direction.
    """
    if affine:
        return _affine_dmd(X, Xp, rank)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)      # plain (non-affine) exact DMD
    gd = gavish_donoho_rank(s, X.shape)
    gd["rank_with_constant"] = gd["rank"]
    if rank == "gd":
        r = max(gd["rank"], 1)
    elif rank is None:
        r = int((s > s[0] * max(X.shape) * np.finfo(float).eps).sum())
    else:
        r = int(rank)
    Ur, sr, Vr = U[:, :r], s[:r], Vt[:r].T
    B = Xp @ Vr / sr                      # X' V_r S_r^-1
    Atil = Ur.T @ B
    lam, W = np.linalg.eig(Atil)
    order = np.argsort(-np.abs(lam))
    lam, W = lam[order], W[:, order]
    Phi = B @ W
    A = B @ Ur.T                          # full-state propagator (d x d)
    resid = np.linalg.norm(Xp - A @ X) / np.linalg.norm(Xp)
    return {"lam": lam, "modes": Phi, "A": A, "Atilde": Atil, "rank": r, "singular_values": s,
            "gd": gd, "relative_residual": float(resid)}


def continuous_spectrum(lam: np.ndarray, dt: float) -> dict:
    """omega (rad/s), sigma (1/s), f (Hz) for each discrete eigenvalue."""
    mu = np.log(lam.astype(complex)) / dt
    return {"omega": np.abs(mu.imag), "sigma": mu.real, "f": np.abs(mu.imag) / (2 * np.pi),
            "abs_lambda": np.abs(lam)}


def oscillation_frequencies(lam: np.ndarray, dt: float, tol_const: float = 1e-3) -> np.ndarray:
    """Distinct positive angular frequencies of the OSCILLATORY modes, one per conjugate pair.

    Excluded: the affine/constant mode (lambda ~ 1) and purely real eigenvalues (|Im lambda| ~ 0),
    which are non-oscillating decays (omega = 0) or period-2 sign flips (omega = Nyquist), not
    oscillations. (Before the Phase 3 review, real modes were listed with omega = 0.)
    """
    sp = continuous_spectrum(lam, dt)
    lam = np.asarray(lam, dtype=complex)
    keep = ~(np.abs(lam - 1) < tol_const) & (np.abs(lam.imag) > 1e-10 * np.maximum(np.abs(lam), 1e-300))
    om = np.sort(sp["omega"][keep])
    out = []
    for w in om:
        if not out or abs(w - out[-1]) > 1e-6 * max(1.0, w):
            out.append(w)
    return np.array(out)


def forecast(A: np.ndarray, y0: np.ndarray, steps: int, affine: bool = True) -> np.ndarray:
    """Iterate y_{k+1} = A [y_k; 1] (affine) or A y_k from y0; returns (steps + 1, d) incl. y0."""
    d = len(y0)
    z = np.r_[y0, 1.0] if affine else np.asarray(y0, float).copy()
    out = [z[:d].copy()]
    for _ in range(steps):
        z = A @ z
        if affine:
            z[-1] = 1.0                    # keep the constant exactly 1 (it is, up to round-off)
        out.append(z[:d].copy())
    return np.array(out)


def hankel_forecast(A: np.ndarray, h0: np.ndarray, steps: int, d: int, affine: bool = True) -> np.ndarray:
    """Forecast with a Hankel-DMD propagator from the delay vector h0 = [y_k, ..., y_{k+q-1}].

    Returns (steps + 1, d): the LAST block (y_{k+q-1+j}) of each iterated delay vector, i.e. the
    newest frame pair, starting with the one already known (j = 0).
    """
    H = forecast(A, h0, steps, affine=affine)
    return H[:, -d:]
