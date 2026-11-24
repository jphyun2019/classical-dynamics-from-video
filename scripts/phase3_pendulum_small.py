"""Phase 3: DMD frequency test on the SMALL-ANGLE pendulum (dataset single_pendulum_small).

Physics. Rigid-rod pendulum theta'' = -(3g / 2L) sin theta, omega0 = sqrt(3g / 2L) = 5.4249 rad/s
(T0 = 1.158 s = 69.5 frames; a 60-frame clip is less than one period). At amplitude A the exact
period is T(A) = 4 K(m) / omega0 with m = sin^2(A / 2) (scipy.special.ellipk takes m); at A = 20 deg
it is 0.77 % longer than T0. Each clip's amplitude follows from its energy
E = omega^2 / 2 - omega0^2 cos theta via cos A = -E / omega0^2. Because the pooled clips mix
amplitudes, the DMD frequency should sit slightly below omega0.

Frequency reference (PRIMARY = A^2-weighted). The reference "corrected" value is the A^2-weighted
mean of 2 pi / T(A_i) over the 960 TRAINING clips, sum A_i^2 w(A_i) / sum A_i^2. Reason: DMD is a
pooled least-squares fit over all snapshot pairs, and a clip of amplitude A contributes residuals
(and signal) of size ~A, i.e. weight ~A^2, so large swings pull the fitted frequency towards their
(lower) 2 pi / T(A). Check: the ORACLE embedding (true theta, omega / omega0; no embedding error)
through plain DMD gives omega = 5.396916, which is +0.0002 % from the A^2-weighted mean (5.396903)
but -0.130 % from the unweighted mean (5.403944); the unweighted reference would therefore charge
even a perfect linear fit with a -0.13 % "error". The unweighted mean is kept as a clearly labelled
SECONDARY reference ("corrected_unweighted"). The same applies per amplitude bin: each bin's
reference is the A^2-weighted mean of 2 pi / T(A_i) over that bin's training clips (not omega at
the bin's mean A), and each bin sits on the A^2 axis at its A^2-weighted mean of A^2
(sum A^4 / sum A^2), so that the theory slope d omega / d(A^2) is the physical one (about
-omega0 / 16); the theory slope, top-minus-bottom difference and all theory_inside_* flags use
these references.

Steps (numbering follows the task):
  0  dimension check on the 4000 training pairs at lag 8: diffusion-map Dsilva r_k (first 20),
     Isomap (k = 5) residual variance d = 1..4, CV R^2 (linear / kNN, midpoint labels) of theta
     and omega (theta itself, not sin/cos: |theta| <= 20 deg) at d = 2, 3 (PCA: d = 1..10).
     Rule for "d = 2 is wrong": the smallest d with kNN R^2 >= 0.95 for BOTH theta and omega is
     not 2. That method is then also run at that d.
  1  embed every clip (960 train, 120 val, 120 test; 52 pairs each) with .transform.
  2  plain DMD (affine, rank = None) per embedding.
  3  Hankel DMD, q in Q_LIST, Gavish-Donoho rank.
  4  frequency against amplitude: training clips in amplitude quartiles, Hankel DMD (selected q) per bin,
     bootstrap over clips (N_BOOT) for error bars, compared to 2 pi / T(A).
  5  forecasts of the TEST clips: embedding-space and state-space (kNN read-out) error vs horizon,
     persistence and embedding-floor baselines, threshold-crossing horizons.
  6  nearest-neighbour image lookup of forecast points (Isomap, diffusion map).
  7  figures;  8  summary.json and npz files.

Choices made here (the task leaves them open; none of them looks at omega0):
  * "fundamental" = the oscillatory DMD mode (Im lambda > 0, omega >= OMEGA_MIN, not the constant
    mode) carrying the largest energy ||phi_j||^2 * mean_n |b_jn|^2, where b are the least-squares
    amplitudes of all training snapshots [y; 1] on the DMD modes.
  * uses the fixed src.dmd (affine fit truncated on the centred data; returned rank INCLUDES the
    constant direction, and an integer rank passed in is read the same way; the constant mode's
    column includes the mean, so every mode satisfies A phi = lambda phi on [y; 1]; checked).
  * "selected q" per embedding = lowest embedding-space forecast error on the 120 VALIDATION clips,
    averaged over horizons 1..H_SELECT (32, the longest horizon every q in Q_LIST can reach). It is
    the best TESTED q, not an optimum: when it is the largest q in Q_LIST the validation error was
    still falling, and summary.json flags this (q_selection[...]["at_largest_tested_q"]). Fixed
    q = 10 and q = 20 results are reported side by side with plain DMD and the selected q.
  * Gavish-Donoho ranks need many Hankel rows (see src/dmd.py). Every Hankel GD result records
    n_rows = q * d + 1 (with the constant row) and gd_reliable = (q * d >= 20); unreliable points
    are drawn hollow in dmd_frequencies.png. Plain DMD uses the full rank (rank = None).
  * forecasts start from the first q pairs of a clip (q = 1 for plain DMD), so horizon h counts
    frame-pair steps after the last observed pair; clips have random phase, so the error statistics
    at a given h are comparable across q even though the start index differs.
  * horizon convention: first_exceed[thr][part] is the FIRST h at which the error EXCEEDS thr;
    null means the error never exceeded thr within the forecast window h = 0..max_h (max_h = 52 - q,
    stored per method as window_h_max, so a null is "> window_h_max", not "infinite"). With pairs
    (frame t, frame t + 8), the target pair at h <= 8 starts on a frame that was already seen as
    the second frame of an observed pair, so very short horizons are not pure forecasts.
  * the kNN read-out (k = 10, standardised coordinates) is fitted on the 4000 fitted training pairs
    (emb.Y_train -> states_mid), as in the Phase 2 evaluation.
  * an ORACLE "embedding" (true midpoint states theta, omega / omega0) goes through the same DMD
    pipeline, to show what linear DMD can do with perfect coordinates.
  * Isomap uses the deterministic dense eigensolver (src/embedders.py); the np.random.seed(SEED)
    call before each Isomap fit is kept but is no longer needed for reproducibility.
  * src.dmd.oscillation_frequencies() excludes purely real eigenvalues; the fundamental rule below
    uses Im lambda > 0 directly and does not depend on it.

Outputs: results/phase3/pendulum_small/{summary.json, index.npz, <embedding>.npz}
         figures/phase3/pendulum_small/*.png

Usage:  python -I scripts/phase3_pendulum_small.py
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from scipy.spatial.distance import pdist, squareform  # noqa: E402
from scipy.special import ellipk  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from src import data, dmd, evaluate, plotting, settings  # noqa: E402
from src import diffusion_maps as dmap  # noqa: E402
from src.embedders import make_embedder  # noqa: E402
from src.embeddings import knn_graph_components  # noqa: E402
from src.paths import FIGURES, RESULTS  # noqa: E402
from src.preprocess import clip_pairs, load_processed_frames, make_point_set, states_mid  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

NAME = settings.PENDULUM_SMALL
LAG = settings.MAIN_LAG
SEED = settings.SEED
INFO = data.get_info(NAME)
DT = INFO.dt
G, L = INFO.params["g"], INFO.params["l"]
W0 = float(np.sqrt(3 * G / (2 * L)))
N_PAIRS = INFO.n_frames - LAG                 # 52 frame pairs per clip
Q_LIST = (2, 4, 6, 10, 15, 20)
Q_FIXED = (10, 20)                            # reported side by side with the selected q
W_RATIO_MAX = 5.2                             # omega / omega0 range of the eigenvalue plot
GD_MIN_ROWS = 20                              # GD rank trusted only when q * d >= this (src/dmd.py)
H_SELECT = N_PAIRS - max(Q_LIST)             # 32
OMEGA_MIN = 0.5                               # rad/s; slower "oscillations" are not counted
TOL_CONST = 1e-3                              # |lambda - 1| below this = constant / invariant mode
N_BINS, N_BOOT = 4, 200
K_READOUT = 10
LOOKUP_H = (0, 8, 16, 24, 32, 40, 48)
THRESHOLDS = (0.25, 0.5)
R2_PASS = 0.95
BLAS_THREADS_EMBED, BLAS_THREADS_DMD = 3, 1   # thousands of small DMD fits: 1 thread is ~30x faster
                                              # than OpenBLAS's default when other jobs share the CPU

OUT_RES = RESULTS / "phase3" / "pendulum_small"
OUT_FIG = FIGURES / "phase3" / "pendulum_small"

# method colours (validated reference palette, light mode): fixed meaning in every figure
C_PLAIN, C_HANKEL, C_PERSIST, C_FLOOR = "#2a78d6", "#eb6834", "#52514e", "#1baf7a"
C_TRUE, C_REF0, C_REFC, C_REFU = "#0b0b0b", "#0b0b0b", "#6250d6", "#a39ae8"   # REFC primary, REFU secondary


# --- helpers ----------------------------------------------------------------------------------
def to_json(o):
    if isinstance(o, dict):
        return {str(k): to_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_json(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, (complex, np.complexfloating)):
        return [float(o.real), float(o.imag)]
    return o


def omega_exact(A):
    """2 pi / T(A) with T(A) = 4 K(m) / omega0, m = sin^2(A / 2)."""
    return np.pi * W0 / (2.0 * ellipk(np.sin(np.asarray(A, dtype=float) / 2.0) ** 2))


def a2_mean(A: np.ndarray, v: np.ndarray) -> float:
    """A^2-weighted mean of v over clips of amplitude A (the weighting a pooled least-squares fit uses)."""
    A = np.asarray(A, dtype=float)
    return float((A**2 * np.asarray(v, dtype=float)).sum() / (A**2).sum())


def gd_reliability(q: int, d: int) -> dict:
    """Hankel-matrix size behind a Gavish-Donoho rank, and whether the rank can be trusted."""
    return {"n_rows": q * d + 1, "n_rows_without_constant": q * d, "gd_reliable": bool(q * d >= GD_MIN_ROWS)}


def mark_offscale(ax, x, y, lo, hi, color, text=None, level=0, fontsize=6.5):
    """Draw a triangle at the axis edge for a value outside [lo, hi], with its value as a note inside the
    axes (level > 0 moves the note further in, to keep neighbouring notes apart)."""
    up = y > hi
    yy = hi if up else lo
    x0, x1 = ax.get_xlim()
    frac = (x - x0) / (x1 - x0)
    ha = "right" if frac > 0.85 else ("left" if frac < 0.15 else "center")
    dx = {"right": 4, "left": -4, "center": 0}[ha]
    ax.plot([x], [yy], marker="^" if up else "v", color=color, ms=7, clip_on=False, zorder=5)
    if text is False:
        return
    ax.annotate(text if text is not None else f"{y:.3f}", (x, yy), xytext=(dx, -(7 + 8 * level) if up else 6 + 8 * level),
                textcoords="offset points", fontsize=fontsize, color=color, annotation_clip=False,
                ha=ha, va="top" if up else "bottom", zorder=6)


def clip_amplitudes(states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Amplitude of every clip from its mean energy, and the relative energy drift (std / omega0^2)."""
    E = 0.5 * states[..., 1] ** 2 - W0**2 * np.cos(states[..., 0])
    return np.arccos(np.clip(-E.mean(axis=1) / W0**2, -1.0, 1.0)), E.std(axis=1) / W0**2


def first_exceed(err: np.ndarray, thr: float):
    idx = np.flatnonzero(err > thr)
    return int(idx[0]) if len(idx) else None


def clip_index(clips: np.ndarray) -> np.ndarray:
    return np.stack(np.meshgrid(clips, np.arange(N_PAIRS), indexing="ij"), -1).reshape(-1, 2)


def r2(Y, T):
    r = evaluate.r2_scores(Y, T, ["theta", "omega"], n_neighbors=10, seed=SEED)
    return {"linear": r["linear"], "knn": r["knn"]}


def passes(r) -> bool:
    return min(r["knn"]["theta"], r["knn"]["omega"]) >= R2_PASS


def residual_variance(D_geo, Y, dims) -> dict:
    """Tenenbaum et al. (2000): 1 - corr^2(geodesic, embedding distances) over all pairs."""
    g = squareform(np.asarray(D_geo, dtype=np.float64), checks=False)
    return {d: float(1.0 - np.corrcoef(g, pdist(Y[:, :d]))[0, 1] ** 2) for d in dims}


class Readout:
    """kNN (k = 10) from standardised embedding coordinates to (theta, omega)."""

    def __init__(self, Y: np.ndarray, S: np.ndarray):
        self.mu, self.sd = Y.mean(0), Y.std(0)
        self.knn = KNeighborsRegressor(n_neighbors=K_READOUT).fit((Y - self.mu) / self.sd, S)

    def __call__(self, Y: np.ndarray) -> np.ndarray:
        d = Y.shape[-1]
        return self.knn.predict((Y.reshape(-1, d) - self.mu) / self.sd).reshape(*Y.shape[:-1], 2)


def oracle_readout(Y: np.ndarray) -> np.ndarray:
    return np.stack([Y[..., 0], Y[..., 1] * W0], axis=-1)


# --- DMD wrappers ----------------------------------------------------------------------------
def fit_dmd(trajs, q: int, rank):
    H = [dmd.hankel(t, q) for t in trajs] if q > 1 else list(trajs)
    X, Xp = dmd.snapshot_pairs(H)
    return dmd.exact_dmd(X, Xp, rank=rank), X


def analyse(res: dict, X: np.ndarray, refs: dict, brief: bool = False) -> dict:
    """Eigenvalues, mode energies, the fundamental (largest-energy oscillatory mode) and harmonics."""
    lam = res["lam"]
    sp = dmd.continuous_spectrum(lam, DT)
    Phi = res["modes"]
    # The modes must be eigenvectors of the propagator on the UNCENTRED [y; 1] (true for the fixed
    # src.dmd, whose constant mode carries the mean); otherwise projecting X onto them is wrong.
    eig_err = np.abs(res["A"] @ Phi - Phi * lam[None, :]).max() / np.abs(Phi).max()
    if eig_err > 1e-8:
        raise RuntimeError(f"DMD modes are not eigenvectors of A on [y; 1] (err {eig_err:.1e})")
    # Mean squared least-squares amplitude of each mode, via the Gram matrix (= pinv(Phi) @ X):
    C = X @ X.T / X.shape[1]
    Pinv = np.linalg.pinv(Phi)
    mean_b2 = np.real(np.einsum("ij,jk,ik->i", Pinv, C, Pinv.conj()))
    energy = (np.abs(Phi[:-1]) ** 2).sum(0) * mean_b2
    const = np.abs(lam - 1) < TOL_CONST
    if not const.any():
        const[np.argmin(np.abs(lam - 1))] = True
    efrac = energy / energy[~const].sum()
    osc = np.flatnonzero((lam.imag > 0) & (sp["omega"] >= OMEGA_MIN) & ~const)
    fund = None
    if len(osc):
        j = int(osc[np.argmax(energy[osc])])
        w = float(sp["omega"][j])
        fund = {"index": j, "omega": w, "f_hz": w / (2 * np.pi), "period_s": 2 * np.pi / w,
                "sigma": float(sp["sigma"][j]), "abs_lambda": float(abs(lam[j])),
                "energy_frac_pair": float(2 * efrac[j]),
                "err_pct": {k: 100.0 * (w / v - 1.0) for k, v in refs.items()}}
    if brief:
        return {"fundamental": fund, "rank": res["rank"]}
    harm = []
    if fund is not None:
        for k in sorted(osc, key=lambda k: sp["omega"][k]):
            if k == fund["index"]:
                continue
            ratio = sp["omega"][k] / fund["omega"]
            harm.append({"omega": float(sp["omega"][k]), "ratio_to_fundamental": float(ratio),
                         "sigma": float(sp["sigma"][k]), "energy_frac_pair": float(2 * efrac[k]),
                         "near_integer": bool(round(ratio) >= 2 and abs(ratio - round(ratio)) < 0.05)})
    eig = [{"re": float(l.real), "im": float(l.imag), "abs": float(abs(l)), "omega": float(o),
            "sigma": float(s), "energy_frac": float(e), "constant_or_invariant": bool(c)}
           for l, o, s, e, c in zip(lam, sp["omega"], sp["sigma"], efrac, const)]
    gd = res["gd"]
    return {"rank": res["rank"], "relative_residual": res["relative_residual"],
            "gd_rank": gd["rank"], "gd_rank_with_constant": gd["rank_with_constant"],
            "gd_tau": gd["tau"], "gd_beta": gd["beta"],
            "singular_values_centred": gd["singular_values_centred"],
            "eigenvalues": eig, "oscillation_frequencies": dmd.oscillation_frequencies(lam, DT),
            "n_oscillatory_pairs": int(len(osc)), "fundamental": fund, "harmonics": harm}


def forecast_clips(A: np.ndarray, trajs: np.ndarray, q: int) -> np.ndarray:
    """Forecast each clip from its first q pairs: (n_clips, N_PAIRS - q + 1, d) = y_{q-1+h}, h >= 0."""
    d, steps = trajs.shape[2], N_PAIRS - q
    out = np.empty((len(trajs), steps + 1, d))
    for i, t in enumerate(trajs):
        if q == 1:
            out[i] = dmd.forecast(A, t[0], steps)
        else:
            out[i] = dmd.hankel_forecast(A, dmd.hankel(t, q)[0], steps, d)
    return out


def emb_error(pred, true, spread):
    return np.sqrt(((pred - true) ** 2).sum(-1).mean(0)) / spread


def state_error(S_hat, S_true, sd):
    return np.sqrt(((S_hat - S_true) ** 2).mean(0)) / sd      # (H, 2): theta, omega


# --- step 0 -----------------------------------------------------------------------------------
def step0(P: dict) -> tuple[dict, dict]:
    X = P["X"]
    S = P["states_mid"]
    T = S[:, :2]
    out = {}

    pca = make_embedder("pca", 10).fit(X)
    Y = pca.Y_train
    feats = {"theta": S[:, 0], "omega": S[:, 1], "theta^2": S[:, 0] ** 2, "theta*omega": S[:, 0] * S[:, 1]}
    out["pca"] = {
        "explained_variance_ratio": pca.explained_variance_ratio,
        "pc_correlations": {f"PC{j + 1}": {k: float(np.corrcoef(Y[:, j], v)[0, 1]) for k, v in feats.items()}
                            for j in range(6)},
        "r2": {d: r2(Y[:, :d], T) for d in range(1, 11)},
    }
    out["pca"]["better_d"] = next((d for d in range(2, 11) if passes(out["pca"]["r2"][d])), None)

    np.random.seed(SEED)
    iso = make_embedder("isomap", 4, n_neighbors=5).fit(X)
    out["isomap"] = {"n_neighbors": 5, "knn_graph_components": int(knn_graph_components(X, 5)),
                     "residual_variance": residual_variance(iso.model.dist_matrix_, iso.Y_train, (1, 2, 3, 4)),
                     "r2": {d: r2(iso.Y_train[:, :d], T) for d in (2, 3, 4)}}
    out["isomap"]["better_d"] = next((d for d in (2, 3, 4) if passes(out["isomap"]["r2"][d])), None)

    dm = make_embedder("dm", 2).fit(X)
    psi = dm.dm["psi"][:, 1:]
    sel3 = dmap.select_coordinates(dm.r, 3)
    out["dm"] = {"eps": dm.dm["eps"], "lambda_1_20": dm.dm["lam"][1:21], "r_1_20": dm.r[:20],
                 "selected_d2": (dm.selected + 1).tolist(), "selected_d3": (sel3 + 1).tolist(),
                 "r2": {2: r2(dm.Y_train, T), 3: r2(psi[:, sel3], T)},
                 "r2_first_two_eigenvectors": r2(psi[:, :2], T)}
    out["dm"]["better_d"] = next((d for d in (2, 3) if passes(out["dm"]["r2"][d])), None)
    return out, {"pca10_step0": pca, "isomap4_step0": iso, "dm2": dm}


# --- figures ----------------------------------------------------------------------------------
def fig_eigenvalues(keys, labels, plain, hank, best_q):
    n = len(keys)
    fig, axes = plt.subplots(2, n, figsize=(3.4 * n, 7.0))
    th = np.linspace(0, 2 * np.pi, 400)
    for c, k in enumerate(keys):
        ax = axes[0, c]
        ax.plot(np.cos(th), np.sin(th), color="#adb5bd", lw=1)
        for an, col, mk, lab in ((plain[k], C_PLAIN, "o", "plain"), (hank[k][best_q[k]], C_HANKEL, "x", f"Hankel q={best_q[k]}")):
            ev = an["eigenvalues"]
            ax.scatter([e["re"] for e in ev], [e["im"] for e in ev], s=28, marker=mk, color=col, label=lab, zorder=3,
                       linewidths=1.5 if mk == "x" else 0.8, edgecolors="white" if mk == "o" else None)
        z0 = np.exp(1j * W0 * DT)
        ax.scatter([z0.real], [z0.imag], marker="*", s=90, color=C_REF0, zorder=4, label=r"$e^{i\omega_0\Delta t}$")
        ax.set_aspect("equal")
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-1.15, 1.15)
        ax.set_title(f"{labels[k]}\nHankel q = {best_q[k]}", fontsize=10)
        ax.set_xlabel(r"Re $\lambda$")
        if c == 0:
            ax.set_ylabel(r"Im $\lambda$")
        ax = axes[1, c]
        for m in (1, 2, 3):
            ax.axhline(m, color="#ced4da", lw=1, ls="--", zorder=0)
        n_above = 0
        for an, col, mk in ((plain[k], C_PLAIN, "o"), (hank[k][best_q[k]], C_HANKEL, "x")):
            ev = [e for e in an["eigenvalues"] if e["im"] >= 0 and not e["constant_or_invariant"]]
            s = [10 + 200 * np.sqrt(max(e["energy_frac"], 0)) for e in ev]
            ax.scatter([e["sigma"] for e in ev], [e["omega"] / W0 for e in ev], s=s, marker=mk, color=col, zorder=3,
                       linewidths=1.5 if mk == "x" else 0.8, edgecolors="white" if mk == "o" else None)
            hi_ev = [e for e in ev if e["omega"] / W0 > W_RATIO_MAX]          # above the plotted range
            n_above += len(hi_ev)
            ax.scatter([e["sigma"] for e in hi_ev], [W_RATIO_MAX] * len(hi_ev), marker="^", s=18, color=col,
                       clip_on=False, zorder=4)
        ax.set_ylim(-0.2, W_RATIO_MAX)
        if n_above:
            ax.text(0.03, 0.97, f"{n_above} modes with ω/ω0 > {W_RATIO_MAX:g}\n(▲ on the top edge)", transform=ax.transAxes,
                    fontsize=7, va="top", ha="left", bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.85))
        ax.set_xlabel(r"growth rate $\sigma$ (1/s)")
        if c == 0:
            ax.set_ylabel(r"$\omega / \omega_0$  (marker area ~ energy)")
    from matplotlib.lines import Line2D
    leg = [Line2D([], [], color=C_PLAIN, marker="o", ls="", ms=6, label="plain DMD"),
           Line2D([], [], color=C_HANKEL, marker="x", ls="", ms=7, mew=1.5, label="Hankel DMD, selected q (see top-row title)"),
           Line2D([], [], color=C_REF0, marker="*", ls="", ms=10, label=r"$e^{i\omega_0\Delta t}$")]
    fig.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=3, fontsize=9, frameon=False)
    fig.suptitle("DMD eigenvalues, small-angle pendulum. Top: discrete λ on the unit circle. "
                 "Bottom: continuous-time (σ, ω/ω0), non-constant modes with ω ≥ 0", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT_FIG / "dmd_eigenvalues.png", dpi=150)
    plt.close(fig)


def _near(vals, lo_ref, hi_ref, cap):
    """Finite values inside [lo_ref - cap, hi_ref + cap] (used to pick a y-range that ignores wild outliers)."""
    v = np.asarray(vals, dtype=float).ravel()
    return v[np.isfinite(v) & (v >= lo_ref - cap) & (v <= hi_ref + cap)]


def fig_frequencies(keys, labels, plain, hank, best_q, refs):
    n = len(keys)
    fig, axes = plt.subplots(2, n, figsize=(3.4 * n, 8.0))
    R, RU = refs["corrected"], refs["corrected_unweighted"]
    qx = np.array(Q_LIST)
    for c, k in enumerate(keys):
        ax = axes[0, c]
        bq = best_q[k]
        wq = np.array([hank[k][q]["fundamental"]["omega"] if hank[k][q]["fundamental"] else np.nan for q in Q_LIST])
        ok = np.array([hank[k][q]["gd_reliable"] for q in Q_LIST])
        wp = plain[k]["fundamental"]["omega"] if plain[k]["fundamental"] else np.nan
        # y-range: the references and every fundamental within +-4 % of the primary reference;
        # fundamentals further out are drawn as triangles on the axis edge with their value.
        near = _near(np.concatenate([[W0, R, RU, wp], wq]), R, R, 0.04 * R)
        pad = 0.08 * (near.max() - near.min())
        lo, hi = near.min() - pad, near.max() + pad
        ax.axhline(W0, color=C_REF0, lw=1.0)
        ax.axhline(RU, color=C_REFU, lw=1.2, ls=":")
        ax.axhline(R, color=C_REFC, lw=1.6, ls="--")
        ax.plot(qx, wq, "-", color=C_HANKEL, lw=1.2, zorder=2)
        ax.plot(qx[ok], wq[ok], "o", color=C_HANKEL, ms=6, zorder=3)
        ax.plot(qx[~ok], wq[~ok], "o", mfc="white", mec=C_HANKEL, mew=1.5, ms=6, zorder=3)
        ax.plot([1], [wp], "s", color=C_PLAIN, ms=8, zorder=3)
        ax.plot([bq], [wq[Q_LIST.index(bq)]], "o", ms=14, mfc="none", mec=C_HANKEL, mew=2, zorder=3)
        ax.set_xlim(0, max(Q_LIST) + 1.5)
        ax.set_ylim(lo, hi)
        n_off = 0
        for x, y in zip((1,) + Q_LIST, np.concatenate([[wp], wq])):
            if np.isfinite(y) and not lo <= y <= hi:
                mark_offscale(ax, x, y, lo, hi, C_PLAIN if x == 1 else C_HANKEL, level=n_off % 2)
                n_off += 1
        if not np.isfinite(wp):
            ax.annotate("plain: no oscillatory mode", (1, lo), xytext=(-2, 4), textcoords="offset points",
                        fontsize=6.5, color=C_PLAIN)
        ax.set_xlabel("delays q (1 = plain DMD)")
        sel = f"selected q = {bq}" + (" (largest tested)" if bq == max(Q_LIST) else "")
        ax.set_title(f"{labels[k]}\n{sel}", fontsize=9.5)
        if c == 0:
            ax.set_ylabel("fundamental ω (rad/s)")
        sec = ax.secondary_yaxis("right", functions=(lambda y: 100 * (y / R - 1), lambda p: R * (1 + p / 100)))
        sec.set_ylabel("% vs A²-weighted reference", fontsize=8)

        ax = axes[1, c]
        for m in (1, 2, 3, 4, 5):
            ax.axvline(m, color="#ced4da", lw=1, ls="--", zorder=0)
        for an, col, mk in ((plain[k], C_PLAIN, "s"), (hank[k][bq], C_HANKEL, "o")):
            ev = [e for e in an["eigenvalues"] if e["im"] > 0 and e["omega"] >= OMEGA_MIN and not e["constant_or_invariant"]]
            x = [e["omega"] / W0 for e in ev]
            y = [max(2 * e["energy_frac"], 1e-6) for e in ev]
            ax.vlines(x, 1e-6, y, color=col, lw=1.5, alpha=0.7)
            ax.scatter(x, y, color=col, marker=mk, s=36, zorder=3, edgecolors="white", linewidths=0.8)
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 2)
        ax.set_xlim(0, max(6, ax.get_xlim()[1]))
        ax.set_xlabel(r"$\omega / \omega_0$")
        if c == 0:
            ax.set_ylabel("energy fraction of mode pair")
    from matplotlib.lines import Line2D
    top = [Line2D([], [], color=C_REFC, lw=1.6, ls="--", label=f"A²-weighted mean of 2π/T(A) = {R:.4f} (primary reference)"),
           Line2D([], [], color=C_REFU, lw=1.2, ls=":", label=f"unweighted mean = {RU:.4f} (secondary)"),
           Line2D([], [], color=C_REF0, lw=1.0, label=rf"$\omega_0$ = {W0:.4f}"),
           Line2D([], [], color=C_PLAIN, marker="s", ls="", ms=7, label="plain DMD (q = 1, full rank)"),
           Line2D([], [], color=C_HANKEL, marker="o", ls="-", lw=1.2, ms=6, label=f"Hankel, GD rank, q·d ≥ {GD_MIN_ROWS}"),
           Line2D([], [], color=C_HANKEL, marker="o", mfc="white", mew=1.5, ls="", ms=6,
                  label=f"Hankel, GD rank unreliable (q·d < {GD_MIN_ROWS})"),
           Line2D([], [], color=C_HANKEL, marker="o", mfc="none", mew=2, ls="", ms=12, label="selected q (validation)"),
           Line2D([], [], color=C_HANKEL, marker="^", ls="", ms=7, label="off-scale (value noted)")]
    fig.legend(handles=top, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=4, fontsize=8, frameon=False)
    bot = [Line2D([], [], color=C_PLAIN, marker="s", ls="", ms=7, label="plain DMD"),
           Line2D([], [], color=C_HANKEL, marker="o", ls="", ms=7, label="Hankel DMD at the selected q")]
    fig.legend(handles=bot, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Fundamental frequency vs number of delays (top) and oscillatory spectrum at the selected q (bottom)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 0.905))
    fig.savefig(OUT_FIG / "dmd_frequencies.png", dpi=150)
    plt.close(fig)


def fig_freq_amp(keys, labels, amp, best_q):
    from matplotlib.lines import Line2D
    n = len(keys)
    fig, axes = plt.subplots(2, n, figsize=(3.4 * n, 7.8))
    bins = amp["bins"]
    Ae = np.array([b["A_eff_deg"] for b in bins])
    Alo = np.array([b["A_min_deg"] for b in bins])
    Ahi = np.array([b["A_max_deg"] for b in bins])
    Agrid = np.linspace(0, 21, 200)
    wex = omega_exact(np.radians(Agrid))
    wref = np.array([b["omega_reference"] for b in bins])
    rref = 100 * (wref / wref[0] - 1)
    rex = 100 * (wex / wref[0] - 1)
    in_span = Agrid <= Ahi.max()
    for c, k in enumerate(keys):
        ax, rel_ax = axes[0, c], axes[1, c]
        for axx in (ax, rel_ax):
            axx.set_xlim(0, 21)
        ax.plot(Agrid, wex, color=C_REF0, lw=1.5, zorder=1)
        ax.axhline(W0, color="#adb5bd", lw=1, ls=":", zorder=1)
        ax.hlines(wref, Alo, Ahi, color=C_REFC, lw=2.4, zorder=2)
        ax.plot(Ae, wref, "D", color=C_REFC, ms=4, zorder=2)
        rel_ax.plot(Agrid, rex, color=C_REF0, lw=1.5, zorder=1)
        rel_ax.hlines(rref, Alo, Ahi, color=C_REFC, lw=2.4, zorder=2)
        rel_ax.plot(Ae, rref, "D", color=C_REFC, ms=4, zorder=2)
        rel_ax.axhline(0, color="#adb5bd", lw=1, zorder=0)
        pts = {}
        for lab in ("hankel", "plain"):
            r = amp["results"][k][lab]
            w = np.array(r["omega"], dtype=float)
            lo_, hi_ = np.array(r["boot_ci95"], dtype=float).T
            boot = np.array(r["boot_omega"], dtype=float)                 # (bins, N_BOOT)
            rel = 100 * (w / w[0] - 1)
            with np.errstate(invalid="ignore"):
                rlo, rhi = np.nanpercentile(100 * (boot / boot[0][None, :] - 1), [2.5, 97.5], axis=1)
            pts[lab] = (w, lo_, hi_, rel, rlo, rhi)
        # y-ranges: exact curve over the binned amplitudes, bin references, Hankel points and their CIs
        # (anything more than 1.5 % / 1.5 points beyond the exact curve is left off-scale and marked)
        w, lo_, hi_, rel, rlo, rhi = pts["hankel"]
        e_lo, e_hi = wex[in_span].min(), wex[in_span].max()
        core = np.concatenate([[e_lo, e_hi, W0], wref, _near(np.concatenate([w, lo_, hi_]), e_lo, e_hi, 0.015 * W0)])
        pad = 0.1 * (core.max() - core.min())
        ylim = (core.min() - pad, core.max() + pad)
        r_lo, r_hi = rex[in_span].min(), rex[in_span].max()
        rcore = np.concatenate([[r_lo, r_hi, 0.0], rref, _near(np.concatenate([rel, rlo, rhi]), r_lo, r_hi, 1.5)])
        rpad = 0.1 * (rcore.max() - rcore.min())
        rlim = (rcore.min() - rpad, rcore.max() + rpad)
        notes = {0: [], 1: []}
        for lab, col, mk, dx in (("hankel", C_HANKEL, "o", 0.3), ("plain", C_PLAIN, "s", -0.3)):
            w, lo_, hi_, rel, rlo, rhi = pts[lab]
            for a_x, (yv, ylo, yhi, lim, axx, fmt) in (
                    (0, (w, lo_, hi_, ylim, ax, "{:.3f}")), (1, (rel, rlo, rhi, rlim, rel_ax, "{:+.2f}%"))):
                with np.errstate(invalid="ignore"):          # a point can sit outside its percentile CI
                    yerr = [np.fmax(yv - ylo, 0), np.fmax(yhi - yv, 0)]
                axx.errorbar(Ae + dx, yv, yerr=yerr, fmt=mk, color=col, ms=6, capsize=3, zorder=3)
                for i in range(N_BINS):
                    x = Ae[i] + dx
                    if not np.isfinite(yv[i]):
                        continue
                    # off-scale: triangle on the edge; the value is listed in the panel's lower-left corner
                    if not lim[0] <= yv[i] <= lim[1]:
                        mark_offscale(axx, x, yv[i], *lim, col, text=False)
                        notes[a_x].append((col, f"{'▲' if yv[i] > lim[1] else '▼'} bin {i + 1}: {fmt.format(yv[i])}"))
                    elif ylo[i] < lim[0] or yhi[i] > lim[1]:
                        far = ylo[i] if ylo[i] < lim[0] else yhi[i]
                        mark_offscale(axx, x, far, *lim, col, text=False)
                        notes[a_x].append((col, f"{'▲' if far > lim[1] else '▼'} bin {i + 1} CI: {fmt.format(far)}"))
        for a_x, axx in ((0, ax), (1, rel_ax)):
            for j, (col, txt) in enumerate(reversed(notes[a_x])):
                axx.annotate(txt, (0.02, 0.03), xycoords="axes fraction", xytext=(0, 8 * j), textcoords="offset points",
                             fontsize=6, color=col, ha="left", va="bottom", zorder=6,
                             bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
        ax.set_ylim(*ylim)
        rel_ax.set_ylim(*rlim)
        for axx in (ax, rel_ax):
            for a0, a1 in zip(Alo, Ahi):
                axx.axvspan(a0, a1, color="#f1f3f5", zorder=0)
            axx.set_xlabel("amplitude A (deg)")
        ax.set_title(f"{labels[k]}\nHankel q = {best_q[k]}", fontsize=9.5)
        if c == 0:
            ax.set_ylabel("fundamental ω (rad/s)")
            rel_ax.set_ylabel("% change vs lowest-amplitude bin")
    leg = [Line2D([], [], color=C_REF0, lw=1.5, label=r"exact $2\pi/T(A)$"),
           Line2D([], [], color="#adb5bd", lw=1, ls=":", label=r"$\omega_0$"),
           Line2D([], [], color=C_REFC, lw=2.4, marker="D", ms=4,
                  label="bin reference: A²-weighted mean of 2π/T(A) (at A²-weighted RMS amplitude)"),
           Line2D([], [], color=C_HANKEL, marker="o", ls="", ms=6, label="Hankel DMD, selected q (95% bootstrap CI)"),
           Line2D([], [], color=C_PLAIN, marker="s", ls="", ms=6, label="plain DMD (95% bootstrap CI)"),
           Line2D([], [], color="#52514e", marker="^", ls="", ms=6, label="off-scale point or CI end (value listed lower left)")]
    fig.legend(handles=leg, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Frequency vs amplitude (training clips in amplitude quartiles, shaded). Top: absolute. "
                 "Bottom: relative to the first bin (removes each method's constant bias)", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(OUT_FIG / "frequency_vs_amplitude.png", dpi=150)
    plt.close(fig)


def fig_gd(keys, labels, hank, best_q):
    n = len(keys)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 5.6))
    cmap = plt.get_cmap("Blues")
    for c, k in enumerate(keys):
        ax = axes[c]
        n_sv = max(len(hank[k][q]["singular_values_centred"]) for q in Q_LIST)
        kept = max(hank[k][q]["gd_rank"] for q in Q_LIST)
        xmax = min(n_sv + 0.5, max(45, 1.12 * kept + 2))      # every kept rank stays on the axis
        for i, q in enumerate(Q_LIST):
            an = hank[k][q]
            s = np.asarray(an["singular_values_centred"])
            col = cmap(0.35 + 0.65 * i / (len(Q_LIST) - 1))
            bold = q == best_q[k]
            cc = C_HANKEL if bold else col
            lab = f"q={q}: GD rank {an['gd_rank']}, {an['n_rows_without_constant']} rows"
            lab += "" if an["gd_reliable"] else " (unreliable)"
            lab += " (selected)" if bold else ""
            ax.semilogy(np.arange(1, len(s) + 1), s / s[0], "-", color=cc, lw=2.2 if bold else 1.0,
                        marker="o" if bold else None, ms=3, label=lab, zorder=3 if bold else 2)
            ax.hlines(an["gd_tau"] / s[0], 0.5, len(s), color=cc, lw=1.6 if bold else 0.8, ls="--")
            r = an["gd_rank"]
            if 1 <= r <= len(s):                                     # last kept singular value
                ax.plot([r], [s[r - 1] / s[0]], "|", color=cc, ms=12, mew=2, zorder=4)
        ax.set_xlim(0.5, xmax)
        ax.set_xlabel("index")
        if c == 0:
            ax.set_ylabel("singular value / largest (centred)")
        ax.set_title(labels[k], fontsize=10)
        ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)
    fig.suptitle("Hankel-matrix singular values and Gavish–Donoho thresholds (dashed), per q; "
                 "| marks the last kept value", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "gd_singular_values.png", dpi=150)
    plt.close(fig)


def fig_forecast_error(keys, labels, fc, best_q):
    n = len(keys)
    fig, axes = plt.subplots(n, 3, figsize=(13.5, 2.7 * n), sharex=True)
    titles = ("embedding space: RMSE / RMS spread", "θ: RMSE / std(θ)", "ω: RMSE / std(ω)")
    for r, k in enumerate(keys):
        f = fc[k]
        for c, part in enumerate(("emb", "theta", "omega")):
            ax = axes[r, c]
            for thr in THRESHOLDS:
                ax.axhline(thr, color="#ced4da", lw=1, ls="--", zorder=0)
            ax.plot(np.arange(len(f["persistence"][part])), f["persistence"][part], color=C_PERSIST, ls="--", lw=1.5, label="persistence")
            if part != "emb":
                ax.plot(np.arange(len(f["floor"][part])), f["floor"][part], color=C_FLOOR, ls=":", lw=2, label="floor (read-out of true embedding)")
            ax.plot(np.arange(len(f["plain"][part])), f["plain"][part], color=C_PLAIN, lw=2, label="plain DMD")
            ax.plot(np.arange(len(f["hankel"][part])), f["hankel"][part], color=C_HANKEL, lw=2, label=f"Hankel q={best_q[k]}")
            ax.set_ylim(0, max(1.6, min(3.0, 1.05 * max(np.nanmax(f["plain"][part]), np.nanmax(f["persistence"][part])))))
            if r == 0:
                ax.set_title(titles[c], fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{labels[k]}\nHankel q = {best_q[k]}", fontsize=9)
            if r == n - 1:
                ax.set_xlabel("horizon h (frame pairs; 60 = 1 s)")
    from matplotlib.lines import Line2D
    leg = [Line2D([], [], color=C_PERSIST, ls="--", lw=1.5, label="persistence"),
           Line2D([], [], color=C_FLOOR, ls=":", lw=2, label="floor (read-out of true embedding)"),
           Line2D([], [], color=C_PLAIN, lw=2, label="plain DMD"),
           Line2D([], [], color=C_HANKEL, lw=2, label="Hankel DMD, selected q (see row label)")]
    fig.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=4, fontsize=9, frameon=False)
    fig.suptitle("Forecast error on the 120 TEST clips vs horizon (dashed grey lines: 0.25 and 0.5)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT_FIG / "forecast_error.png", dpi=150)
    plt.close(fig)


def fig_forecast_traj(keys, labels, emb_data, fc_pred, best_q, show_pos, test_clips, S_test, readouts, train_cloud):
    n = len(keys)
    fig, axes = plt.subplots(n, 6, figsize=(22, 3.0 * n))
    t = np.arange(N_PAIRS)
    for r, k in enumerate(keys):
        q = best_q[k]
        for b, pos in enumerate(show_pos):
            Yt = emb_data[k]["test"][pos]
            P_pl = fc_pred[k]["plain"][pos]
            P_hk = fc_pred[k]["hankel"][pos]
            ax = axes[r, 3 * b]
            cl = train_cloud[k]
            ax.scatter(cl[:, 0], cl[:, 1], s=1, color="#ced4da", zorder=0)
            ax.plot(Yt[:, 0], Yt[:, 1], color=C_TRUE, lw=2, label="true (embedded)")
            ax.plot(P_pl[:, 0], P_pl[:, 1], color=C_PLAIN, lw=1.5, label="plain DMD")
            ax.plot(P_hk[:, 0], P_hk[:, 1], color=C_HANKEL, lw=1.5, label=f"Hankel q={q}")
            ax.plot(Yt[0, 0], Yt[0, 1], "o", color=C_TRUE, ms=6)
            ax.set_xlabel("coord 1", fontsize=8)
            ax.set_ylabel("coord 2", fontsize=8)
            if r == 0:
                ax.set_title(f"test clip {test_clips[pos]}: embedding", fontsize=10)
            if b == 0:
                ax.text(-0.32, 0.5, labels[k], transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=9)
            ro = readouts[k]
            for c, (j, nm) in enumerate(((0, "θ (deg)"), (1, "ω (rad/s)"))):
                ax = axes[r, 3 * b + 1 + c]
                scale = np.degrees(1) if j == 0 else 1.0
                ax.plot(t, S_test[pos, :, j] * scale, color=C_TRUE, lw=2.5, label="ground truth")
                ax.plot(t, ro(Yt)[:, j] * scale, color=C_FLOOR, lw=1.5, ls=":", label="read-out of true embedding")
                ax.plot(t, ro(P_pl)[:, j] * scale, color=C_PLAIN, lw=1.5, label="plain DMD")
                ax.plot(np.arange(q - 1, N_PAIRS), ro(P_hk)[:, j] * scale, color=C_HANKEL, lw=1.5, label=f"Hankel (from pair {q - 1})")
                ax.set_xlabel("pair index (frames)", fontsize=8)
                if r == 0:
                    ax.set_title(f"clip {test_clips[pos]}: {nm}", fontsize=10)
    from matplotlib.lines import Line2D
    leg = [Line2D([], [], color=C_TRUE, lw=2.2, label="truth (embedded test clip / ground-truth θ, ω)"),
           Line2D([], [], color=C_FLOOR, lw=1.5, ls=":", label="kNN read-out of the true embedding"),
           Line2D([], [], color=C_PLAIN, lw=1.5, label="plain DMD (from pair 0)"),
           Line2D([], [], color=C_HANKEL, lw=1.5, label="Hankel DMD, selected q (from pair q−1)"),
           Line2D([], [], color="#ced4da", marker="o", ls="", ms=3, label="training points (embedding)")]
    fig.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, 0.97), ncol=5, fontsize=9, frameon=False)
    fig.suptitle("Forecasts of two test clips: embedding trajectories and kNN read-out of θ and ω "
                 "(plain DMD starts at pair 0, Hankel at pair q−1)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(OUT_FIG / "forecast_trajectories.png", dpi=150)
    plt.close(fig)


def fig_frames(lookup_show, states):
    rows = []
    for item in lookup_show:
        rows.append(("true", item["clip"], item["true_frames"], item["true_theta_deg"], None))
        for k, lab in (("isomap2", "Isomap"), ("dm2", "Diffusion map")):
            rows.append((lab, item["clip"], item["lookup"][k]["frames"], item["lookup"][k]["theta_deg"],
                         item["lookup"][k]["err_deg"]))
    nr, nc = len(rows), len(LOOKUP_H)
    fig, axes = plt.subplots(nr, nc, figsize=(1.75 * nc + 0.8, 1.95 * nr))
    for r, (lab, clip, frames, thetas, errs) in enumerate(rows):
        for c, h in enumerate(LOOKUP_H):
            ax = axes[r, c]
            ax.imshow(data.load_frame(NAME, frames[c][0], frames[c][1]))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_color("#adb5bd")
            if errs is None:
                ax.set_title(f"h={h}: θ={thetas[c]:+.1f}°", fontsize=8)
            else:
                ax.set_title(f"θ={thetas[c]:+.1f}°  Δ={errs[c]:+.1f}°", fontsize=8)
            if c == 0:
                ax.set_ylabel(f"clip {clip}\n{lab}" if lab == "true" else f"{lab}\nlookup", fontsize=8)
    fig.suptitle("Plain-DMD forecasts turned into images: nearest training-trajectory point in the embedding "
                 "(first frame of that pair) vs the true frame", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "forecast_frames.png", dpi=150)
    plt.close(fig)


# --- main ---------------------------------------------------------------------------------------
def main():
    t_start = time.time()
    timing = {}
    OUT_RES.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    plotting.set_style()
    threadpool_limits(limits=BLAS_THREADS_EMBED)

    # physics and split
    split = data.load_split(NAME, settings.SPLIT_SEED)
    clips = {s: np.array(sorted(split[s])) for s in ("train", "val", "test")}
    states = data.load_states(NAME)
    amp_all, drift = clip_amplitudes(states)
    A_tr = amp_all[clips["train"]]
    w_tr = omega_exact(A_tr)
    # PRIMARY reference: A^2-weighted mean (see module docstring); unweighted mean = secondary.
    refs = {"omega0": W0, "corrected": a2_mean(A_tr, w_tr), "corrected_unweighted": float(w_tr.mean())}
    physics = {
        "g": G, "L": L, "omega0": W0, "f0_hz": W0 / (2 * np.pi), "T0_s": 2 * np.pi / W0, "T0_frames": 2 * np.pi / W0 / DT,
        "dt": DT, "amplitude_deg_train": {"min": np.degrees(A_tr.min()), "mean": np.degrees(A_tr.mean()),
                                          "max": np.degrees(A_tr.max())},
        "max_period_lengthening_pct_train": 100 * (W0 / w_tr.min() - 1),
        "period_lengthening_pct_at_20deg": 100 * (W0 / omega_exact(np.radians(20.0)) - 1),
        "omega_reference_corrected": refs["corrected"],
        "omega_reference_corrected_definition": "PRIMARY: A^2-weighted mean of 2 pi / T(A_i) over training clips",
        "omega_reference_corrected_unweighted": refs["corrected_unweighted"],
        "omega_reference_corrected_unweighted_definition": "SECONDARY: plain mean of 2 pi / T(A_i) over training clips",
        "corrected_vs_omega0_pct": 100 * (refs["corrected"] / W0 - 1),
        "corrected_unweighted_vs_omega0_pct": 100 * (refs["corrected_unweighted"] / W0 - 1),
        "energy_drift_max_rel": float(drift.max()),
    }
    print(f"omega0 = {W0:.4f}; corrected (A^2-weighted, primary) = {refs['corrected']:.6f} "
          f"({physics['corrected_vs_omega0_pct']:+.3f} %); unweighted (secondary) {refs['corrected_unweighted']:.6f}",
          flush=True)

    # step 0
    t = time.time()
    P = make_point_set(NAME, LAG, settings.RES, settings.N_POINTS, SEED)
    X = np.asarray(P["X"], dtype=np.float64)
    S_fit = P["states_mid"][:, :2]
    dimcheck, fitted = step0(P)
    timing["step0_s"] = time.time() - t
    print("step0:", {m: dimcheck[m]["better_d"] for m in ("pca", "isomap", "dm")},
          "DM r_1..10", np.round(dimcheck["dm"]["r_1_20"][:10], 3), flush=True)

    # embedders used for DMD
    t = time.time()
    pca_dims = sorted({2, 10} | ({dimcheck["pca"]["better_d"]} if dimcheck["pca"]["better_d"] else set()))
    embedders, labels = {}, {}
    for d in pca_dims:
        embedders[f"pca{d}"] = make_embedder("pca", d).fit(X)
        labels[f"pca{d}"] = f"PCA d={d}"
    for d in sorted({2} | ({dimcheck["isomap"]["better_d"]} if dimcheck["isomap"]["better_d"] else set())):
        np.random.seed(SEED)
        embedders[f"isomap{d}"] = make_embedder("isomap", d, n_neighbors=5).fit(X)
        labels[f"isomap{d}"] = f"Isomap d={d} (k=5)"
    for d in sorted({2} | ({dimcheck["dm"]["better_d"]} if dimcheck["dm"]["better_d"] else set())):
        embedders[f"dm{d}"] = fitted["dm2"] if d == 2 else make_embedder("dm", d).fit(X)
        sel = ", ".join(f"ψ{i}" for i in embedders[f"dm{d}"].info()["selected_eigenvectors"])
        labels[f"dm{d}"] = f"Diffusion map d={d} ({sel})"
    emb_keys = list(embedders)
    keys = emb_keys + ["oracle"]
    labels["oracle"] = "ORACLE: true (θ, ω/ω0)"

    checks = {}
    iso4 = fitted["isomap4_step0"].Y_train[:, :2]
    iso2 = embedders["isomap2"].Y_train
    sgn = np.sign((iso4 * iso2).sum(0))
    checks["isomap_d2_vs_first2_of_d4_maxabs_rel"] = float(np.abs(iso4 * sgn - iso2).max() / np.abs(iso2).max())
    for k, e in embedders.items():
        Yc = e.transform(X[:300])
        checks[f"{k}_transform_vs_fit_maxabs_rel"] = float(np.abs(Yc - e.Y_train[:300]).max() / np.abs(e.Y_train).max())

    # step 1: embed every clip
    frames = load_processed_frames(NAME, settings.RES)
    emb_data = {k: {} for k in keys}
    for sub, cl in clips.items():
        parts = {k: [] for k in emb_keys}
        for a in range(0, len(cl), 75):
            cs = cl[a:a + 75]
            Xb = np.concatenate([clip_pairs(frames, int(c), LAG) for c in cs], axis=0)
            for k in emb_keys:
                parts[k].append(embedders[k].transform(Xb).reshape(len(cs), N_PAIRS, -1))
        for k in emb_keys:
            emb_data[k][sub] = np.concatenate(parts[k], axis=0)
        Smid = states_mid(NAME, clip_index(cl), LAG)[:, :2].reshape(len(cl), N_PAIRS, 2)
        emb_data["oracle"][sub] = np.stack([Smid[..., 0], Smid[..., 1] / W0], axis=-1)
    S_true = {sub: oracle_readout(emb_data["oracle"][sub]) for sub in clips}
    timing["embed_s"] = time.time() - t
    print(f"embedded all clips in {timing['embed_s']:.0f} s; checks {checks}", flush=True)

    # steps 2-3: plain and Hankel DMD on the training clips
    threadpool_limits(limits=BLAS_THREADS_DMD)
    t = time.time()
    plain, hank, models = {}, {}, {}
    for k in keys:
        tr = emb_data[k]["train"]
        res, Xs = fit_dmd(tr, 1, None)
        plain[k] = analyse(res, Xs, refs)
        plain[k]["rank_rule"] = "full rank (rank=None); GD rank reported for information only"
        models[(k, 1)] = res["A"]
        hank[k] = {}
        for q in Q_LIST:
            res, Xs = fit_dmd(tr, q, "gd")
            hank[k][q] = analyse(res, Xs, refs)
            hank[k][q].update(gd_reliability(q, tr.shape[2]))
            models[(k, q)] = res["A"]
        f = plain[k]["fundamental"]
        print(f"{k:8s} plain: fund {f['omega'] if f else None}  resid {plain[k]['relative_residual']:.4f}  | Hankel " +
              " ".join(f"q{q}:r{hank[k][q]['rank']}:{hank[k][q]['fundamental']['omega']:.4f}" if hank[k][q]['fundamental'] else f"q{q}:none"
                       for q in Q_LIST), flush=True)
    timing["dmd_s"] = time.time() - t

    # selected q per embedding: validation forecast error in embedding space, horizons 1..H_SELECT
    spread = {k: float(np.sqrt(((embedders[k].Y_train - embedders[k].Y_train.mean(0)) ** 2).sum(1).mean()))
              for k in emb_keys}
    Ytr_or = emb_data["oracle"]["train"].reshape(-1, 2)
    spread["oracle"] = float(np.sqrt(((Ytr_or - Ytr_or.mean(0)) ** 2).sum(1).mean()))
    val_err, best_q = {}, {}
    for k in keys:
        val_err[k] = {}
        for q in (1,) + Q_LIST:
            pred = forecast_clips(models[(k, q)], emb_data[k]["val"], q)
            e = emb_error(pred, emb_data[k]["val"][:, q - 1:], spread[k])
            val_err[k][q] = float(e[1:H_SELECT + 1].mean())
        best_q[k] = min(Q_LIST, key=lambda q: val_err[k][q])
    q_selection = {}
    for k in keys:
        at_max = best_q[k] == max(Q_LIST)
        q_selection[k] = {
            "selected_q": best_q[k], "largest_tested_q": max(Q_LIST), "at_largest_tested_q": at_max,
            "validation_error_still_falling": bool(at_max and val_err[k][Q_LIST[-1]] < val_err[k][Q_LIST[-2]]),
            "note": ("largest q tested; validation error was still falling, so this is the best TESTED q, "
                     "not an optimum") if at_max else "interior minimum of the validation error over Q_LIST"}
    print("selected q:", best_q, "| at largest tested q:", [k for k in keys if q_selection[k]["at_largest_tested_q"]],
          flush=True)

    # fundamental side by side: plain, selected q, fixed q = 10 and q = 20
    def fund_row(k, an, q, d):
        f = an["fundamental"]
        row = {"q": q, "rank": an["rank"], "omega": f["omega"] if f else None,
               "err_pct_vs_corrected": f["err_pct"]["corrected"] if f else None,
               "err_pct_vs_corrected_unweighted": f["err_pct"]["corrected_unweighted"] if f else None,
               "err_pct_vs_omega0": f["err_pct"]["omega0"] if f else None,
               "validation_forecast_error": val_err[k][q]}
        if q > 1:
            row.update(gd_reliability(q, d))
        return row

    fund_side = {}
    for k in keys:
        d = emb_data[k]["train"].shape[2]
        fund_side[k] = {"plain": fund_row(k, plain[k], 1, d), "selected": fund_row(k, hank[k][best_q[k]], best_q[k], d),
                        **{f"q{q}": fund_row(k, hank[k][q], q, d) for q in Q_FIXED}}
        print(f"{k:8s} fundamental % vs A^2-weighted ref: " + "  ".join(
            f"{lab}(q={r['q']}) {r['err_pct_vs_corrected']:+.3f}" if r["omega"] is not None else f"{lab}(q={r['q']}) none"
            for lab, r in fund_side[k].items()), flush=True)
    ofund = plain["oracle"]["fundamental"]
    reference_check = {
        "oracle_plain_omega": ofund["omega"] if ofund else None,
        "oracle_plain_err_pct_vs_corrected": ofund["err_pct"]["corrected"] if ofund else None,
        "oracle_plain_err_pct_vs_corrected_unweighted": ofund["err_pct"]["corrected_unweighted"] if ofund else None,
        "note": "the oracle (true states) should match the primary A^2-weighted reference, not the unweighted one"}
    print("oracle check:", reference_check, flush=True)

    # step 4: frequency against amplitude
    t = time.time()
    edges = np.quantile(A_tr, np.linspace(0, 1, N_BINS + 1))
    bin_of = np.clip(np.searchsorted(edges[1:-1], A_tr, side="right"), 0, N_BINS - 1)
    bins = []
    for b in range(N_BINS):
        Ab = A_tr[bin_of == b]
        A2w = a2_mean(Ab, Ab**2)
        bins.append({"n_clips": int(len(Ab)), "A_min_deg": np.degrees(Ab.min()), "A_max_deg": np.degrees(Ab.max()),
                     "A_mean_deg": np.degrees(Ab.mean()), "A2_mean": float((Ab**2).mean()),
                     "A2_weighted_mean": A2w, "A_eff_deg": float(np.degrees(np.sqrt(A2w))),
                     "omega_reference": a2_mean(Ab, omega_exact(Ab)),
                     "omega_reference_definition": "PRIMARY: A^2-weighted mean of 2 pi / T(A_i) over the bin's training clips",
                     "omega_reference_unweighted": float(omega_exact(Ab).mean()),
                     "omega_exact_at_mean_A": float(omega_exact(Ab.mean()))})
    w_ex = np.array([b["omega_reference"] for b in bins])               # primary (A^2-weighted)
    w_ex_unw = np.array([b["omega_reference_unweighted"] for b in bins])  # secondary
    A2 = np.array([b["A2_weighted_mean"] for b in bins])                # bin position on the A^2 axis
    theory_slope = float(np.polyfit(A2, w_ex, 1)[0])
    theory_diff = float(w_ex[-1] - w_ex[0])
    theory_secondary = {"slope_vs_A2_mean_unweighted_refs": float(np.polyfit([b["A2_mean"] for b in bins], w_ex_unw, 1)[0]),
                        "diff_unweighted_refs": float(w_ex_unw[-1] - w_ex_unw[0]),
                        "omega0_over_16_small_angle_slope": -W0 / 16}
    print("bin references (A^2-weighted):", np.round(w_ex, 5), f"theory slope {theory_slope:.4f} diff {theory_diff:+.5f}",
          flush=True)
    amp_res = {}
    for k in keys:
        amp_res[k] = {}
        d_k = emb_data[k]["train"].shape[2]
        for lab, q, rank in (("hankel", best_q[k], "gd"), ("plain", 1, None)):
            w_pt, sig_pt, ranks, boot = [], [], [], []
            for b in range(N_BINS):
                tb = emb_data[k]["train"][bin_of == b]
                res, Xs = fit_dmd(tb, q, rank)
                an = analyse(res, Xs, refs, brief=True)
                w_pt.append(an["fundamental"]["omega"] if an["fundamental"] else np.nan)
                sig_pt.append(an["fundamental"]["sigma"] if an["fundamental"] else np.nan)
                ranks.append(res["rank"])
                rfix = res["rank"] if rank == "gd" else None
                rng = np.random.default_rng([SEED, keys.index(k), b, q])
                wb = []
                for _ in range(N_BOOT):
                    idx = rng.integers(0, len(tb), len(tb))
                    rb, Xb_ = fit_dmd(tb[idx], q, rfix)
                    fb = analyse(rb, Xb_, refs, brief=True)["fundamental"]
                    wb.append(fb["omega"] if fb else np.nan)
                boot.append(wb)
            w_pt, boot = np.array(w_pt), np.array(boot)
            with np.errstate(invalid="ignore"):
                sd = np.nanstd(boot, axis=1) if np.isfinite(boot).any() else np.full(N_BINS, np.nan)
            fin_frac = np.isfinite(boot).mean(axis=1)            # share of bootstrap fits with a fundamental
            ok = bool(np.isfinite(w_pt).all() and np.isfinite(sd).all() and (sd > 0).all())
            slope, slope_ci, diff_ci = None, None, np.array([np.nan, np.nan])
            if ok:
                slope = float(np.polyfit(A2, w_pt, 1, w=1 / sd)[0])
                good = np.isfinite(boot).all(axis=0)
                slope_boot = np.array([np.polyfit(A2, boot[:, i], 1, w=1 / sd)[0] for i in np.flatnonzero(good)])
                slope_ci = np.percentile(slope_boot, [2.5, 97.5]) if len(slope_boot) else None
                diff_ci = np.nanpercentile(boot[-1] - boot[0], [2.5, 97.5])
            with np.errstate(invalid="ignore"):
                ci95 = (np.nanpercentile(boot, [2.5, 97.5], axis=1).T if np.isfinite(boot).any()
                        else np.full((N_BINS, 2), np.nan))
            amp_res[k][lab] = {
                "q": q, "rank_per_bin": ranks, "omega": w_pt, "sigma": sig_pt, "boot_sd": sd,
                "boot_fraction_with_fundamental": fin_frac,
                "boot_ci95": ci95, "boot_omega": boot,
                "err_pct_vs_bin_reference": 100 * (w_pt / w_ex - 1),
                "err_pct_vs_bin_reference_unweighted": 100 * (w_pt / w_ex_unw - 1),
                "slope_vs_A2": slope, "slope_ci95": slope_ci, "slope_theory": theory_slope,
                "diff_top_minus_bottom": float(w_pt[-1] - w_pt[0]), "diff_ci95": diff_ci,
                "diff_theory": theory_diff,
                "trend_resolved": bool(ok and diff_ci[1] < 0),
                "theory_inside_slope_ci": bool(ok and slope_ci is not None
                                               and slope_ci[0] <= theory_slope <= slope_ci[1]),
                "theory_inside_diff_ci": bool(ok and diff_ci[0] <= theory_diff <= diff_ci[1]),
                **(gd_reliability(q, d_k) if rank == "gd" else {"rank_rule": "full rank (rank=None)"}),
            }
        # fixed q = 10 and q = 20 per bin (point estimates only, no bootstrap), side by side with the selected q
        for qf in Q_FIXED:
            w_f, r_f = [], []
            for b in range(N_BINS):
                res, Xs = fit_dmd(emb_data[k]["train"][bin_of == b], qf, "gd")
                fb = analyse(res, Xs, refs, brief=True)["fundamental"]
                w_f.append(fb["omega"] if fb else np.nan)
                r_f.append(res["rank"])
            w_f = np.array(w_f)
            fin = bool(np.isfinite(w_f).all())
            amp_res[k][f"hankel_q{qf}_point"] = {
                "q": qf, "rank_per_bin": r_f, "omega": w_f, "err_pct_vs_bin_reference": 100 * (w_f / w_ex - 1),
                "slope_vs_A2_unweighted_fit": float(np.polyfit(A2, w_f, 1)[0]) if fin else None,
                "slope_theory": theory_slope,
                "diff_top_minus_bottom": float(w_f[-1] - w_f[0]), "diff_theory": theory_diff,
                "note": "point estimates only (no bootstrap)", **gd_reliability(qf, d_k)}
        h = amp_res[k]["hankel"]
        print(f"{k:8s} amp-bins Hankel q={h['q']}: " + " ".join(f"{w:.4f}±{s:.4f}" for w, s in zip(h["omega"], h["boot_sd"])) +
              f" | err% {np.round(h['err_pct_vs_bin_reference'], 3)} | slope {h['slope_vs_A2']} CI {h['slope_ci95']} "
              f"theory {theory_slope:.4f} | diff {h['diff_top_minus_bottom']:+.4f} CI {np.round(h['diff_ci95'], 4)} "
              f"theory {theory_diff:+.4f} [{time.time() - t:.0f} s]", flush=True)
    timing["amplitude_s"] = time.time() - t

    # step 5: forecasting the test clips
    t = time.time()
    sd_state = S_fit.std(0)
    readouts = {k: Readout(embedders[k].Y_train, S_fit) for k in emb_keys}
    readouts["oracle"] = oracle_readout
    fc, fc_pred = {}, {}
    St = S_true["test"]
    for k in keys:
        Yt = emb_data[k]["test"]
        ro = readouts[k]
        out, preds = {}, {}
        for lab, q in (("plain", 1), ("hankel", best_q[k])) + tuple((f"hankel_q{qf}", qf) for qf in Q_FIXED):
            pred = forecast_clips(models[(k, q)], Yt, q)
            if lab in ("plain", "hankel"):
                preds[lab] = pred
            se = state_error(ro(pred), St[:, q - 1:], sd_state)
            out[lab] = {"q": q, "t0": q - 1, "emb": emb_error(pred, Yt[:, q - 1:], spread[k]),
                        "theta": se[:, 0], "omega": se[:, 1]}
        pers = np.repeat(Yt[:, :1], N_PAIRS, axis=1)
        se = state_error(ro(pers), St, sd_state)
        out["persistence"] = {"q": 1, "t0": 0, "emb": emb_error(pers, Yt, spread[k]), "theta": se[:, 0], "omega": se[:, 1]}
        se = state_error(ro(Yt), St, sd_state)
        out["floor"] = {"theta": se[:, 0], "omega": se[:, 1], "theta_mean": float(se[:, 0].mean()),
                        "omega_mean": float(se[:, 1].mean())}
        for lab in ("plain", "hankel", "persistence") + tuple(f"hankel_q{qf}" for qf in Q_FIXED):
            out[lab]["max_h"] = out[lab]["window_h_max"] = len(out[lab]["emb"]) - 1
            out[lab]["window_n_horizons"] = len(out[lab]["emb"])          # h = 0..window_h_max
            out[lab]["first_exceed"] = {str(thr): {p: first_exceed(out[lab][p], thr) for p in ("emb", "theta", "omega")}
                                        for thr in THRESHOLDS}
            out[lab]["mean_h1_to_32"] = {p: float(np.mean(out[lab][p][1:H_SELECT + 1])) for p in ("emb", "theta", "omega")}
        fc[k], fc_pred[k] = out, preds
        print(f"{k:8s} forecast exceed(0.25/0.5) [window] plain {out['plain']['first_exceed']} [{out['plain']['window_h_max']}]"
              f"  hankel q={best_q[k]} {out['hankel']['first_exceed']} [{out['hankel']['window_h_max']}]", flush=True)
    timing["forecast_s"] = time.time() - t

    # step 6: image lookup
    t = time.time()
    A_te = amp_all[clips["test"]]
    show_pos = [int(np.argmax(A_te)), int(np.argmin(np.abs(A_te - np.median(A_te))))]
    lookup_stats, lookup_show = {}, [{"clip": int(clips["test"][p]), "pos": p, "A_deg": float(np.degrees(A_te[p]))}
                                     for p in show_pos]
    for item in lookup_show:
        c = item["clip"]
        item["true_frames"] = [(c, h) for h in LOOKUP_H]
        item["true_theta_deg"] = [float(np.degrees(states[c, h, 0])) for h in LOOKUP_H]
        item["lookup"] = {}
    th_test_frame = states[clips["test"], :, 0]
    for k in [k for k in ("isomap2", "dm2") if k in emb_data]:
        Ytr = emb_data[k]["train"]
        d = Ytr.shape[2]
        nn = NearestNeighbors(n_neighbors=1).fit(Ytr.reshape(-1, d))

        def look(points):
            i = nn.kneighbors(points.reshape(-1, d), return_distance=False)[:, 0]
            pos, j = np.divmod(i, N_PAIRS)
            return clips["train"][pos].reshape(points.shape[:-1]), j.reshape(points.shape[:-1])

        stats = {}
        for lab, src_traj, t0 in (("plain", fc_pred[k]["plain"], 0), ("hankel", fc_pred[k]["hankel"], best_q[k] - 1),
                                  ("floor_true_embedding", emb_data[k]["test"], 0)):
            hs = [h for h in LOOKUP_H if t0 + h < N_PAIRS]
            tc, tj = look(src_traj[:, hs])
            th_lk = states[tc, tj, 0]
            th_true = th_test_frame[:, [t0 + h for h in hs]]
            err = np.degrees(th_lk - th_true)
            stats[lab] = {"t0": t0, "h": hs, "mean_abs_deg_per_h": np.abs(err).mean(0),
                          "median_abs_deg_per_h": np.median(np.abs(err), 0),
                          "mean_abs_deg_all": float(np.abs(err).mean()),
                          "p90_abs_deg_all": float(np.percentile(np.abs(err), 90))}
            if lab == "plain":
                for item in lookup_show:
                    p = item["pos"]
                    item["lookup"][k] = {"frames": [(int(a), int(b)) for a, b in zip(tc[p], tj[p])],
                                         "theta_deg": np.degrees(th_lk[p]).tolist(), "err_deg": err[p].tolist()}
        lookup_stats[k] = stats
        print(f"{k:8s} lookup mean|dtheta| plain {stats['plain']['mean_abs_deg_all']:.2f} deg, hankel "
              f"{stats['hankel']['mean_abs_deg_all']:.2f}, floor {stats['floor_true_embedding']['mean_abs_deg_all']:.2f}", flush=True)
    timing["lookup_s"] = time.time() - t

    # step 7: figures
    t = time.time()
    fig_eigenvalues(keys, labels, plain, hank, best_q)
    fig_frequencies(keys, labels, plain, hank, best_q, refs)
    fig_freq_amp(keys, labels, {"bins": bins, "results": amp_res}, best_q)
    fig_gd(keys, labels, hank, best_q)
    fig_forecast_error(keys, labels, fc, best_q)
    rng = np.random.default_rng(SEED)
    train_cloud = {k: emb_data[k]["train"].reshape(-1, emb_data[k]["train"].shape[2])[
        rng.choice(len(clips["train"]) * N_PAIRS, 3000, replace=False)] for k in keys}
    fig_forecast_traj(keys, labels, emb_data, fc_pred, best_q, show_pos, clips["test"], S_true["test"], readouts, train_cloud)
    fig_frames(lookup_show, states)
    timing["figures_s"] = time.time() - t

    # step 8: save
    np.savez_compressed(OUT_RES / "index.npz", fit_index=P["index"], train_clips=clips["train"], val_clips=clips["val"],
                        test_clips=clips["test"], amplitude_rad=amp_all, train_amplitude_bin=bin_of, bin_edges_rad=edges)
    for k in keys:
        extra = {"Y_train_fit": embedders[k].Y_train} if k in embedders else {}
        np.savez_compressed(OUT_RES / f"{k}.npz", traj_train=emb_data[k]["train"], traj_val=emb_data[k]["val"],
                            traj_test=emb_data[k]["test"], forecast_test_plain=fc_pred[k]["plain"],
                            forecast_test_hankel=fc_pred[k]["hankel"], best_q=best_q[k],
                            A_plain=models[(k, 1)], A_hankel=models[(k, best_q[k])],
                            states_mid_test=S_true["test"], **extra)

    summary = {
        "settings": {"dataset": NAME, "lag": LAG, "res": settings.RES, "n_points_fit": settings.N_POINTS, "seed": SEED,
                     "split_seed": settings.SPLIT_SEED, "n_clips": {s: len(c) for s, c in clips.items()},
                     "pairs_per_clip": N_PAIRS, "dt": DT, "q_list": Q_LIST, "h_select": H_SELECT,
                     "omega_min_oscillatory": OMEGA_MIN, "tol_constant_mode": TOL_CONST, "n_bins": N_BINS,
                     "n_boot": N_BOOT, "k_readout": K_READOUT, "lookup_h": LOOKUP_H, "thresholds": THRESHOLDS,
                     "dimension_pass_rule": f"smallest d with kNN R^2 >= {R2_PASS} for both theta and omega",
                     "fundamental_rule": "largest-energy oscillatory mode (Im lambda > 0, omega >= omega_min, not constant)",
                     "best_q_rule": "selected q = lowest validation embedding-space forecast error, mean over h = 1..32; "
                                    "the best TESTED q (if it is the largest tested, the error was still falling)",
                     "q_fixed_side_by_side": Q_FIXED,
                     "reference_weighting": "PRIMARY 'corrected' = A^2-weighted mean of 2 pi / T(A_i) over training clips "
                                            "(per bin: over the bin's training clips); 'corrected_unweighted' = secondary",
                     "amplitude_axis": "bin position = A^2-weighted mean of A^2 (sum A^4 / sum A^2)",
                     "gd_reliability_rule": f"gd_reliable = (q * d >= {GD_MIN_ROWS}); n_rows = q * d + 1 (constant row)",
                     "horizon_convention": "first_exceed = first h (frame-pair steps after the last observed pair) at "
                                           "which the error EXCEEDS the threshold; null = never within h = 0..window_h_max "
                                           "(window_h_max = 52 - q, stored per method). For h <= 8 the first frame of the "
                                           "target pair was already seen (lag 8), so very short horizons are not pure forecasts.",
                     "readout": "kNN k=10 on standardised emb.Y_train (4000 fitted pairs) -> states_mid",
                     "state_error_normalisation": "RMSE / std of the 4000 training midpoint labels",
                     "embedding_error_normalisation": "RMSE / RMS distance of emb.Y_train from its mean",
                     "isomap_rng": "dense eigensolver (deterministic); np.random.seed(SEED) kept before each fit",
                     "blas_threads": {"embedding": BLAS_THREADS_EMBED, "dmd_and_later": BLAS_THREADS_DMD}},
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__},
        "physics": physics, "references": refs, "reference_check_oracle": reference_check,
        "step0_dimension_check": dimcheck,
        "embeddings": {k: {"label": labels[k], **(embedders[k].info() if k in embedders else {}),
                           "rms_spread": spread[k]} for k in keys},
        "consistency_checks": checks,
        "plain_dmd": plain,
        "hankel_dmd": hank,
        "validation_forecast_error_by_q": val_err, "best_q": best_q, "q_selection": q_selection,
        "fundamental_side_by_side": fund_side,
        "frequency_vs_amplitude": {"bins": bins, "theory_slope_vs_A2": theory_slope, "theory_diff_top_minus_bottom": theory_diff,
                                   "theory_secondary_unweighted": theory_secondary,
                                   "results": {k: {lab: {kk: vv for kk, vv in r.items() if kk != "boot_omega"}
                                                   for lab, r in amp_res[k].items()} for k in keys}},
        "forecast_test": fc, "image_lookup": {"stats": lookup_stats, "shown": lookup_show},
        "runtime_s": {**timing, "total": time.time() - t_start},
    }
    with open(OUT_RES / "summary.json", "w") as f:
        json.dump(to_json(summary), f, indent=1)
    print(f"done in {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
