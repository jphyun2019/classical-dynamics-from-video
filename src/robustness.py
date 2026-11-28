"""Shared evaluation for the Phase 4 robustness sweeps on the single pendulum.

Each sweep (sample size n, neighborhood size, pixel noise) changes ONE thing and re-measures the same
quantities with these functions, so the three sweeps are directly comparable with each other and with
Phases 2-3.

full_pendulum_metrics   dataset single_pendulum, lag 8, n random training pairs (seeded).
    Per method, at the Table II settings (PCA d=3; Isomap d=3, k=5; diffusion map d=3, rule-B bandwidth,
    top-r_k coordinates): 5-fold cross-validated R^2 of theta (mean of the sin and cos targets) and of
    omega, linear and kNN (k=10); trustworthiness (k=10); optionally the TwoNN and Levina-Bickel (k=5, 10,
    20) dimension of the frame pairs themselves. At the defaults (n=4000, seed 0, clean frames) this
    reproduces results/phase2/comparison.json (pendulum, d=3).

small_angle_frequency   dataset single_pendulum_small, lag 8.
    Per method (d=2: PCA; Isomap k=5; diffusion map rule B): fit the embedding on n random training
    pairs, embed all 960 training clips (out-of-sample), fit Hankel DMD with q=20 delays and the
    Gavish-Donoho rank, and report the dominant oscillation frequency (largest-energy oscillatory mode)
    and its error against the A^2-weighted exact value (5.3969 rad/s). At the defaults this reproduces
    Phase 3's q=20 column (results/phase3/pendulum_small/summary.json: PCA-2 +0.087 %, Isomap-2
    -0.005 %, DM-2 +0.043 %).

add_pixel_noise
    i.i.d. Gaussian noise on every pixel of every PROCESSED (32x32 gray) frame, sigma = level * ROD_CONTRAST.
    Each frame gets its own noise once, so a frame that appears in two pairs carries the same noise in
    both, as in a real video. Apply it to the frame array before anything else (pairs and clips).

Run heavy loops under threadpoolctl.threadpool_limits (several sweeps run in parallel on one machine).
"""
from __future__ import annotations

import time

import numpy as np
from scipy.special import ellipk

from . import data, dmd, evaluate, settings
from .embedders import make_embedder
from .embeddings import knn_graph_components
from .intrinsic_dim import knn_distances, levina_bickel, twonn
from .preprocess import build_pairs, clip_pairs, dedupe, sample_pair_index, states_mid

FULL, SMALL, LAG = settings.PENDULUM, settings.PENDULUM_SMALL, settings.MAIN_LAG
METHODS = ("pca", "isomap", "dm")
D_FULL, D_SMALL = 3, 2
ISOMAP_K = 5
Q = 20
OMEGA_MIN = 0.5          # rad/s; slower "oscillations" are not counted (as in Phase 3)
TOL_CONST = 1e-3         # |lambda - 1| below this = constant mode
DT = data.get_info(SMALL).dt
W0 = data.get_info(SMALL).params["omega0_small_angle"]

# Typical |rod - background| gray level of the rendered pendulum at full resolution: median over the
# ~750 object pixels per frame (100 random frames of each pendulum set; background 0.81, darkest pixel
# 0.81 below it, 90th percentile 0.61). Same renderer for single_pendulum and single_pendulum_small.
ROD_CONTRAST = 0.47


def fit_embedder(method: str, d: int, X: np.ndarray, **kw):
    """make_embedder with the project defaults (Isomap k=5, seeded as in Phases 2-3)."""
    if method == "isomap":
        kw.setdefault("n_neighbors", ISOMAP_K)
        np.random.seed(settings.SEED)
    return make_embedder(method, d, **kw).fit(X)


def add_pixel_noise(frames: np.ndarray, level: float, seed: int = 0, contrast: float = ROD_CONTRAST) -> np.ndarray:
    """frames + N(0, (level * contrast)^2) per pixel, as a new float32 array (level 0: a plain copy)."""
    out = np.array(frames, dtype=np.float32, copy=True)
    if level > 0:
        rng = np.random.default_rng(seed)
        out += rng.normal(0.0, level * contrast, size=out.shape).astype(np.float32)
    return out


def pair_set(name: str, frames: np.ndarray, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """n random training pairs (lag 8) built from the GIVEN frames (clean or noisy): (X float64, index)."""
    index = sample_pair_index(name, n, seed=seed)
    return build_pairs(frames, index, LAG).astype(np.float64), index


def dimension_estimates(X: np.ndarray) -> dict:
    Xu, _, n_dup = dedupe(X)
    dist = knn_distances(Xu, 20)
    return {"twonn": twonn(dist=dist)["dimension"],
            "mle": {k: levina_bickel(dist=dist, k=k)["dimension"] for k in (5, 10, 20)},
            "n_duplicates_removed": int(n_dup)}


def full_pendulum_metrics(frames: np.ndarray, n: int = settings.N_POINTS, seed: int = settings.SEED,
                          methods=METHODS, emb_kw: dict | None = None, dims: bool = False,
                          trust: bool = True) -> dict:
    """R^2 / trustworthiness of each embedding of n full-pendulum pairs (see module docstring).

    emb_kw: per-method keyword arguments, e.g. {"isomap": {"n_neighbors": 10}, "dm": {"eps_scale": 2.0}}.
    """
    emb_kw = emb_kw or {}
    X, index = pair_set(FULL, frames, n, seed)
    T, labels = evaluate.state_targets(FULL, states_mid(FULL, index, LAG))
    out = {"dataset": FULL, "n": int(n), "seed": int(seed), "lag": LAG, "d": D_FULL}
    if dims:
        out["dimension"] = dimension_estimates(X)
    for m in methods:
        t0 = time.time()
        e = fit_embedder(m, D_FULL, X, **emb_kw.get(m, {}))
        t_fit = time.time() - t0
        r = evaluate.r2_scores(e.Y_train, T, labels, n_neighbors=10, seed=settings.SEED)
        res = {"theta_linear": 0.5 * (r["linear"]["sin theta"] + r["linear"]["cos theta"]),
               "theta_knn": 0.5 * (r["knn"]["sin theta"] + r["knn"]["cos theta"]),
               "omega_linear": r["linear"]["omega"], "omega_knn": r["knn"]["omega"],
               "r2": r, "fit_s": t_fit, "info": e.info()}
        if m == "isomap":
            res["knn_graph_components"] = knn_graph_components(X, e.k)
        if trust:
            res["trustworthiness"] = evaluate.trustworthiness(X, e.Y_train, n_neighbors=10)
        out[m] = res
    return out


# --- small-angle frequency test ---------------------------------------------------------------
def small_angle_reference(split_seed: int = settings.SPLIT_SEED) -> float:
    """A^2-weighted mean of the exact frequency 2 pi / T(A) over the training clips (Phase 3's reference)."""
    states = data.load_states(SMALL)
    train = sorted(data.get_split(SMALL, split_seed)["train"])
    E = 0.5 * states[..., 1] ** 2 - W0**2 * np.cos(states[..., 0])
    A = np.arccos(np.clip(-E.mean(axis=1) / W0**2, -1.0, 1.0))[train]
    w = np.pi * W0 / (2.0 * ellipk(np.sin(A / 2.0) ** 2))
    return float((A**2 * w).sum() / (A**2).sum())


def embed_clips(emb, frames: np.ndarray, clips, batch: int = 75) -> np.ndarray:
    """Out-of-sample embedding of every frame pair of each clip: (n_clips, n_frames - lag, d)."""
    clips = np.asarray(clips)
    parts = []
    for a in range(0, len(clips), batch):
        cs = clips[a:a + batch]
        Xb = np.concatenate([clip_pairs(frames, int(c), LAG) for c in cs], axis=0)
        parts.append(emb.transform(Xb).reshape(len(cs), -1, emb.d))
    return np.concatenate(parts, axis=0)


def dominant_frequency(res: dict, X: np.ndarray) -> dict | None:
    """Largest-energy oscillatory DMD mode (same rule as Phase 3's analyse()); None if there is none."""
    lam, Phi = res["lam"], res["modes"]
    eig_err = np.abs(res["A"] @ Phi - Phi * lam[None, :]).max() / np.abs(Phi).max()
    if eig_err > 1e-8:
        raise RuntimeError(f"DMD modes are not eigenvectors of A on [y; 1] (err {eig_err:.1e})")
    sp = dmd.continuous_spectrum(lam, DT)
    C = X @ X.T / X.shape[1]
    Pinv = np.linalg.pinv(Phi)
    mean_b2 = np.real(np.einsum("ij,jk,ik->i", Pinv, C, Pinv.conj()))
    energy = (np.abs(Phi[:-1]) ** 2).sum(0) * mean_b2
    const = np.abs(lam - 1) < TOL_CONST
    if not const.any():
        const[np.argmin(np.abs(lam - 1))] = True
    osc = np.flatnonzero((lam.imag > 0) & (sp["omega"] >= OMEGA_MIN) & ~const)
    if not len(osc):
        return None
    j = int(osc[np.argmax(energy[osc])])
    return {"omega": float(sp["omega"][j]), "sigma": float(sp["sigma"][j]), "abs_lambda": float(abs(lam[j])),
            "energy_frac_pair": float(2 * energy[j] / energy[~const].sum()),
            "n_oscillatory_pairs": int(len(osc))}


def small_angle_frequency(frames: np.ndarray, n: int = settings.N_POINTS, seed: int = settings.SEED,
                          methods=METHODS, emb_kw: dict | None = None, q: int = Q, rank="gd") -> dict:
    """Dominant Hankel-DMD frequency of each embedding of the small-angle pendulum (see module docstring).

    frames: the single_pendulum_small frame array (clean or noisy) used for BOTH the n fitting pairs and
    the clip trajectories.
    """
    emb_kw = emb_kw or {}
    X, _ = pair_set(SMALL, frames, n, seed)
    train = np.array(sorted(data.get_split(SMALL, settings.SPLIT_SEED)["train"]))
    ref = small_angle_reference()
    out = {"dataset": SMALL, "n": int(n), "seed": int(seed), "lag": LAG, "d": D_SMALL, "q": q,
           "rank_rule": rank, "omega_reference": ref}
    for m in methods:
        t0 = time.time()
        e = fit_embedder(m, D_SMALL, X, **emb_kw.get(m, {}))
        trajs = embed_clips(e, frames, train)
        H = [dmd.hankel(t, q) for t in trajs] if q > 1 else list(trajs)
        Xs, Xp = dmd.snapshot_pairs(H)
        res = dmd.exact_dmd(Xs, Xp, rank=rank)
        f = dominant_frequency(res, Xs)
        out[m] = {"omega": None if f is None else f["omega"],
                  "err_pct": None if f is None else 100.0 * (f["omega"] / ref - 1.0),
                  "rank": int(res["rank"]), "fundamental": f, "info": e.info(), "time_s": time.time() - t0}
    return out
