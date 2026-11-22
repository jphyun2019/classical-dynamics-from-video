#!/usr/bin/env python
"""Phase 1 -- single_pendulum: preprocessing check, linear baselines (PCA, classical MDS) and
intrinsic-dimension (ID) estimates on frame-pair data points.

True state (theta, omega), theta periodic: the state space is the cylinder S^1 x R (dimension 2).

Run from the project root (seeds are fixed, so the run is reproducible):
    python scripts/phase1_single_pendulum.py

Outputs
    results/phase1/single_pendulum/summary.json
    results/phase1/single_pendulum/pca_lag{L}_res{R}.npz   top-10 PCA scores, explained-variance
                                                            ratio (all PCs), index (clip, k), states
    figures/phase1/single_pendulum/*.png                    5 figures, 150 dpi
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data, evaluate, linear, plotting, preprocess  # noqa: E402
from src import intrinsic_dim as idm  # noqa: E402
from src.paths import FIGURES, RESULTS  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (src.plotting has already selected the Agg backend)
import matplotlib.ticker  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
import skdim  # noqa: E402
from scipy.linalg import orthogonal_procrustes  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.model_selection import KFold, cross_val_predict  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

NAME = "single_pendulum"
LAGS = (1, 4, 8)
RESS = (32, 64)
MAIN_RES = 32
N = 4000
SEED = 0
N_PCS_SAVE = 10
N_EVR_REPORT = 50
R2_DIMS = {32: (2, 3, 5, 10), 64: (3,)}
MLE_KS = (5, 10, 20, 40, 80, 160)
LB_K = 20
TRUST_K = 10
MDS_FIGURE_LAG = 4
TWONN_FIGURE = (4, 32)          # (lag, res) of the TwoNN diagnostic panel
MOTION_COLORS = {"librating": "#2f9e44", "rotating": "#ae3ec9"}

INFO = data.get_info(NAME)
C_GRAV = 3 * INFO.params["g"] / (2 * INFO.params["l"])     # 3g / 2l  [1/s^2]
OMEGA0 = float(np.sqrt(C_GRAV))                              # small-angle angular frequency
E_SEP = C_GRAV                                               # separatrix energy (inverted rest)

OUT_RES = RESULTS / "phase1" / NAME
OUT_FIG = FIGURES / "phase1" / NAME


# --- helpers ------------------------------------------------------------------
def energy(states: np.ndarray) -> np.ndarray:
    """E = omega^2 / 2 - (3g / 2l) cos(theta)  (per unit moment of inertia)."""
    return 0.5 * states[:, 1] ** 2 - C_GRAV * np.cos(states[:, 0])


def is_rotating(states: np.ndarray) -> np.ndarray:
    """True above the separatrix (goes over the top), False for libration."""
    return energy(states) > E_SEP


def true_state_cloud(states: np.ndarray) -> np.ndarray:
    """The cylinder embedded in R^3: (cos theta, sin theta, omega / omega0)."""
    return np.column_stack([np.cos(states[:, 0]), np.sin(states[:, 0]), states[:, 1] / OMEGA0])


def id_estimates(X: np.ndarray) -> dict:
    """Dedupe, then TwoNN, Levina-Bickel (k = LB_K) and the MLE at every k in MLE_KS.

    One kNN query (k = max(MLE_KS)) is shared by all estimators; this is exactly what
    idm.mle_vs_k does internally (it calls levina_bickel(dist=..., k=k) on one query).
    """
    Xd, keep, n_removed = preprocess.dedupe(X)
    dist = idm.knn_distances(Xd, max(MLE_KS))
    tw = idm.twonn(dist=dist[:, :2])
    lb = idm.levina_bickel(dist=dist, k=LB_K)
    mle = {k: idm.levina_bickel(dist=dist, k=k)["dimension"] for k in MLE_KS}
    mu_all = np.sort(dist[:, 1] / dist[:, 0])
    return {
        "Xd": Xd, "keep": keep, "mu_all": mu_all, "twonn_fit": tw,
        "summary": {
            "n_duplicates_removed": int(n_removed),
            "n_used": int(len(Xd)),
            "twonn": tw["dimension"],
            "levina_bickel_k20": lb["dimension"],
            "levina_bickel_k20_plain_average": lb["dimension_lb_average"],
            "mle_vs_k": {str(k): v for k, v in mle.items()},
            "nn1_distance_median": float(np.median(dist[:, 0])),
            "nn20_distance_median": float(np.median(dist[:, LB_K - 1])),
        },
    }


def motion_type_accuracy(Y: np.ndarray, rotating: np.ndarray, seed: int = SEED) -> float:
    """5-fold CV balanced accuracy of a 10-NN classifier: librating vs rotating from Y."""
    Ys = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    cv = KFold(5, shuffle=True, random_state=seed)
    pred = cross_val_predict(KNeighborsClassifier(n_neighbors=10), Ys, rotating, cv=cv)
    tpr = (pred[rotating] == 1).mean()
    tnr = (pred[~rotating] == 0).mean()
    return float(0.5 * (tpr + tnr))


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# --- preprocessing check --------------------------------------------------------
def check_preprocessing(res: int, frames: np.ndarray, ps: dict, rng: np.random.Generator) -> dict:
    """Cache == fresh preprocessing of raw PNGs; pair layout; states alignment; rod 'mass'."""
    index, X, lag = ps["index"], ps["X"], ps["lag"]
    P = res * res
    out = {}
    # (a) cached frames equal a fresh grayscale + block-average of the raw PNGs
    tf = preprocess.make_transform(res, "gray")
    picks = rng.choice(len(index), size=6, replace=False)
    out["cache_vs_raw_max_abs_diff"] = float(max(
        np.abs(np.asarray(frames[c, k]) - tf(data.load_frame(NAME, int(c), int(k)))).max()
        for c, k in index[picks]))
    # (b) row i of X = [frame (clip, k), frame (clip, k + lag)]
    a = np.asarray(frames[index[:, 0], index[:, 1]]).reshape(len(index), P)
    b = np.asarray(frames[index[:, 0], index[:, 1] + lag]).reshape(len(index), P)
    out["pair_layout_ok"] = bool(np.array_equal(X[:, :P], a) and np.array_equal(X[:, P:], b))
    # (c) clips are training clips; k leaves room for the largest lag; states are aligned
    train = set(data.load_split(NAME, preprocess.DEFAULT_SPLIT_SEED)["train"])
    out["all_clips_in_train_split"] = bool(all(int(c) in train for c in index[:, 0]))
    out["n_distinct_clips"] = int(len(np.unique(index[:, 0])))
    out["k_range"] = [int(index[:, 1].min()), int(index[:, 1].max())]
    full = data.load_states(NAME)
    out["states_aligned"] = bool(np.array_equal(ps["states"], full[index[:, 0], index[:, 1]]))
    # (d) pixel range and the rod's total 'darkness' (block averaging conserves it exactly)
    bg = float(np.median(np.asarray(frames[:, 0, 0, 0])))
    dark = (bg - a).sum(axis=1) * (128 // res) ** 2          # in units of full-res pixels
    out["pixel_min_max"] = [float(X.min()), float(X.max())]
    out["background_gray"] = bg
    out["rod_darkness_fullres_px_mean"] = float(dark.mean())
    out["rod_darkness_cv"] = float(dark.std() / dark.mean())
    return out


# --- main -----------------------------------------------------------------------
def main():
    t0 = time.time()
    plotting.set_style()
    OUT_RES.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    summary = {
        "dataset": NAME,
        "settings": {
            "lags": LAGS, "resolutions": RESS, "main_resolution": MAIN_RES, "n_points": N,
            "seed": SEED, "split_seed": preprocess.DEFAULT_SPLIT_SEED, "subset": "train",
            "max_lag_for_k_range": preprocess.MAX_LAG, "mle_ks": MLE_KS, "lb_k": LB_K,
            "trustworthiness_k": TRUST_K, "r2_dims": R2_DIMS,
            "r2_note": "5-fold CV; kNN regressor k=10 on standardised PCs; theta -> (sin, cos)",
        },
        "physics": {"three_g_over_two_l": C_GRAV, "omega0": OMEGA0, "separatrix_energy": E_SEP,
                    "energy_definition": "E = omega^2/2 - (3g/2l) cos(theta); rotating iff E > 3g/2l"},
        "software": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                     "skdim": getattr(skdim, "__version__", "?")},
        "preprocessing_check": {}, "per_setting": {}, "mds": {}, "skdim_crosscheck": {},
    }

    keep_for_figs = {}          # (lag, res) -> dict of small arrays used by the figures
    ref_index = None
    for res in RESS:
        frames = preprocess.load_processed_frames(NAME, res)
        for lag in LAGS:
            ts = time.time()
            key = f"lag{lag}_res{res}"
            ps = preprocess.make_point_set(NAME, lag, res, n=N, seed=SEED)
            X, index, states = ps["X"], ps["index"], ps["states"]
            if ref_index is None:
                ref_index = index
            assert np.array_equal(index, ref_index), "point sets differ across (lag, res)"
            summary["preprocessing_check"][key] = check_preprocessing(res, frames, ps, rng)
            rotating = is_rotating(states)
            T, labels = evaluate.state_targets(NAME, states)
            entry = {}

            # 1. PCA -------------------------------------------------------------
            p = linear.pca(X, n_components=N_PCS_SAVE)
            evr = p["explained_variance_ratio"]
            entry["pca"] = {
                "explained_variance_ratio_first50": evr[:N_EVR_REPORT],
                "cumulative_at": {str(d): float(evr[:d].sum()) for d in (1, 2, 3, 5, 10, 20)},
                "n_pcs_for": {f"{int(t * 100)}%": v for t, v in linear.n_components_for(evr).items()},
            }
            scores = p["scores"]
            np.savez(OUT_RES / f"pca_lag{lag}_res{res}.npz", scores=scores.astype(np.float32),
                     explained_variance_ratio=evr, index=index, states=states)

            # 3. R^2, trustworthiness, motion-type separability -----------------
            entry["r2"] = {str(d): evaluate.r2_scores(scores[:, :d], T, labels, seed=SEED)
                           for d in R2_DIMS[res]}
            entry["trustworthiness_k10"] = {
                "2d": evaluate.trustworthiness(X, scores[:, :2], TRUST_K),
                "3d": evaluate.trustworthiness(X, scores[:, :3], TRUST_K)}
            entry["motion_type_balanced_acc_knn10"] = {
                str(d): motion_type_accuracy(scores[:, :d], rotating) for d in (2, 3, 10)}
            # PC1-PC2 geometry: polar angle vs the mid-angle of the two frames, radius vs |omega|
            theta_k = states[:, 0]
            theta_kl = data.load_states(NAME)[index[:, 0], index[:, 1] + lag, 0]
            ang = np.arctan2(scores[:, 1], scores[:, 0])
            mid = 0.5 * (theta_k + theta_kl)
            # circular correlation |<exp(i(ang -/+ mid))>| (1 = PC1-PC2 angle is mid-angle + const)
            radius = np.hypot(scores[:, 0], scores[:, 1])
            entry["pc12_geometry"] = {
                "circ_alignment_with_mid_angle": float(max(np.abs(np.exp(1j * (ang - mid)).mean()),
                                                           np.abs(np.exp(1j * (ang + mid)).mean()))),
                "circ_alignment_with_theta_k": float(max(np.abs(np.exp(1j * (ang - theta_k)).mean()),
                                                         np.abs(np.exp(1j * (ang + theta_k)).mean()))),
                "spearman_radius_vs_abs_omega": float(spearmanr(radius, np.abs(states[:, 1]))[0]),
                "spearman_radius_vs_abs_dtheta": float(spearmanr(radius, np.abs(theta_kl - theta_k))[0]),
            }

            # 4. classical MDS (main resolution only) ------------------------------
            if res == MAIN_RES:
                D2 = linear.squared_distances(X)
                mds = linear.classical_mds(D2, N_PCS_SAVE)
                del D2
                emb, s10 = mds["embedding"], p["singular_values"][:N_PCS_SAVE]
                R, _ = orthogonal_procrustes(emb, scores)
                rel_gap = -np.diff(p["singular_values"][:N_PCS_SAVE + 1] ** 2) / s10[0] ** 2
                summary["mds"][f"lag{lag}"] = {
                    **linear.compare_mds_to_pca(emb, scores),
                    "eigenvalue_over_singular_value_sq": mds["eigenvalues"] / s10 ** 2,
                    "max_abs_ratio_minus_1": float(np.abs(mds["eigenvalues"] / s10 ** 2 - 1).max()),
                    "abs_corr_per_axis": [float(abs(np.corrcoef(emb[:, i], scores[:, i])[0, 1]))
                                          for i in range(N_PCS_SAVE)],
                    "procrustes_rel_residual": float(np.linalg.norm(emb @ R - scores)
                                                     / np.linalg.norm(scores)),
                    "relative_eigen_gaps": rel_gap,
                }
                if lag == MDS_FIGURE_LAG:
                    keep_for_figs["mds"] = {"emb": emb, "scores": scores}

            # 5. intrinsic dimension ---------------------------------------------
            ide = id_estimates(X)
            entry["intrinsic_dim"] = ide["summary"]
            if res == MAIN_RES:   # one cross-check per lag against scikit-dimension
                tcs = time.time()
                summary["skdim_crosscheck"][key] = {
                    "ours_twonn": ide["summary"]["twonn"],
                    "skdim_twonn": float(skdim.id.TwoNN().fit(ide["Xd"]).dimension_),
                    "ours_lb_k20": ide["summary"]["levina_bickel_k20"],
                    "skdim_mle_k20": float(skdim.id.MLE().fit(ide["Xd"], n_neighbors=LB_K).dimension_),
                    "seconds": time.time() - tcs,
                }
            if (lag, res) == TWONN_FIGURE:
                keep_for_figs["twonn"] = {"fit": ide["twonn_fit"], "mu_all": ide["mu_all"]}

            entry["seconds"] = time.time() - ts
            summary["per_setting"][key] = entry
            keep_for_figs[(lag, res)] = {"scores": scores, "evr": evr, "states": states,
                                         "rotating": rotating}
            print(f"[{key}] PCs95={entry['pca']['n_pcs_for']['95%']}  "
                  f"TwoNN={ide['summary']['twonn']:.2f}  LB20={ide['summary']['levina_bickel_k20']:.2f}  "
                  f"dups={ide['summary']['n_duplicates_removed']}  ({entry['seconds']:.1f}s)", flush=True)
            del X, ps, ide

    # 6. control: ID of the true state cloud on the cylinder --------------------------
    states = keep_for_figs[(LAGS[0], MAIN_RES)]["states"]
    Z = true_state_cloud(states)
    ctrl = id_estimates(Z)
    rot = keep_for_figs[(LAGS[0], MAIN_RES)]["rotating"]
    summary["control_true_state"] = {
        "embedding": "(cos theta, sin theta, omega / omega0), omega0 = sqrt(3g/2l)",
        **ctrl["summary"],
        "motion_type_balanced_acc_knn10": motion_type_accuracy(Z, rot),
    }
    summary["motion_type_counts"] = {"rotating": int(rot.sum()), "librating": int((~rot).sum()),
                                     "n_clips_rotating": int(len(np.unique(ref_index[rot, 0]))),
                                     "n_clips_librating": int(len(np.unique(ref_index[~rot, 0])))}

    # --- figures ----------------------------------------------------------------------
    fig_pca_scatter(keep_for_figs)
    fig_pca_variance(keep_for_figs)
    fig_r2(summary)
    fig_mds(keep_for_figs["mds"], summary["mds"])
    fig_intrinsic_dim(summary, keep_for_figs["twonn"], ctrl)

    summary["runtime_s"] = time.time() - t0
    with open(OUT_RES / "summary.json", "w") as f:
        json.dump(to_jsonable(summary), f, indent=2)
    print(f"done in {summary['runtime_s']:.0f}s")


# --- figures --------------------------------------------------------------------------
def fig_pca_scatter(kf):
    fig = plt.figure(figsize=(18, 4.2 * len(LAGS)))
    for r, lag in enumerate(LAGS):
        d = kf[(lag, MAIN_RES)]
        Y, st, rot = d["scores"], d["states"], d["rotating"]
        theta_spec, omega_spec = plotting.state_color_specs(NAME, st)
        ax = fig.add_subplot(len(LAGS), 4, 4 * r + 1)
        plotting.scatter(ax, Y, theta_spec[1], theta_spec[2], title=f"lag {lag}: colour = θ (wrapped)",
                         xlabel="PC1", ylabel=f"lag {lag}\nPC2")
        ax = fig.add_subplot(len(LAGS), 4, 4 * r + 2)
        plotting.scatter(ax, Y, omega_spec[1], omega_spec[2], title=f"lag {lag}: colour = ω [rad/s]",
                         xlabel="PC1", ylabel="PC2")
        ax = fig.add_subplot(len(LAGS), 4, 4 * r + 3)
        order = np.random.default_rng(SEED).permutation(len(Y))   # no colour hides the other
        cols = np.where(rot, MOTION_COLORS["rotating"], MOTION_COLORS["librating"])
        ax.scatter(Y[order, 0], Y[order, 1], c=cols[order], s=4, linewidths=0)
        for lab, c in MOTION_COLORS.items():
            ax.scatter([], [], c=c, s=20, label=f"{lab} (n={int((rot if lab == 'rotating' else ~rot).sum())})")
        ax.legend(loc="upper right", markerscale=1, framealpha=0.9)
        ax.set_title(f"lag {lag}: motion type (energy vs separatrix)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax = fig.add_subplot(len(LAGS), 4, 4 * r + 4, projection="3d")
        m = np.abs(st[:, 1]).max()
        sc = ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2], c=st[:, 1], cmap="coolwarm", vmin=-m, vmax=m,
                        s=2, linewidths=0)
        ax.view_init(elev=22, azim=-55)
        ax.set_xlabel("PC1", labelpad=-4)
        ax.set_ylabel("PC2", labelpad=-4)
        ax.set_zlabel("PC3", labelpad=-4)
        ax.tick_params(labelsize=7, pad=-2)
        ax.set_title(f"lag {lag}: PC1-PC3, colour = ω")
        plt.colorbar(sc, ax=ax, fraction=0.03, pad=0.08)
    fig.suptitle(f"single pendulum, res {MAIN_RES}: PCA of frame pairs (k, k+lag), n = {N}", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "pca_scatter_res32.png")
    plt.close(fig)


def fig_pca_variance(kf):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for lag in LAGS:
        for res, ls in ((32, "-"), (64, "--")):
            evr = kf[(lag, res)]["evr"]
            kw = dict(color=plotting.LAG_COLORS[lag], ls=ls, lw=1.6, label=f"lag {lag}, res {res}")
            axes[0].semilogy(np.arange(1, N_EVR_REPORT + 1), evr[:N_EVR_REPORT], **kw)
            n = min(len(evr), 1000)
            axes[1].semilogx(np.arange(1, n + 1), np.cumsum(evr)[:n], **kw)
    axes[0].set_xlabel("component")
    axes[0].set_ylabel("explained variance ratio")
    axes[0].set_title("PCA spectrum (first 50)")
    for t in (0.90, 0.95, 0.99):
        axes[1].axhline(t, color="k", lw=0.8, ls=":")
    axes[1].axvline(2, color="k", lw=1.0, ls="-", alpha=0.5)
    axes[1].text(2.1, 0.12, "true dim = 2", fontsize=9)
    axes[1].set_xlabel("number of PCs")
    axes[1].set_ylabel("cumulative explained variance")
    axes[1].set_title("cumulative variance (dotted: 90 / 95 / 99%)")
    axes[1].legend(ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "pca_variance.png")
    plt.close(fig)


def fig_r2(summary):
    targets = ["sin theta", "cos theta", "omega"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0), sharey=True)
    dims = R2_DIMS[MAIN_RES]
    for ax, t in zip(axes, targets):
        for lag in LAGS:
            r2 = summary["per_setting"][f"lag{lag}_res{MAIN_RES}"]["r2"]
            c = plotting.LAG_COLORS[lag]
            ax.plot(dims, [r2[str(d)]["knn"][t] for d in dims], "-o", color=c, label=f"lag {lag} kNN")
            ax.plot(dims, [r2[str(d)]["linear"][t] for d in dims], "--s", color=c, mfc="white",
                    label=f"lag {lag} linear")
            r64 = summary["per_setting"][f"lag{lag}_res64"]["r2"]["3"]
            ax.plot([3], [r64["knn"][t]], "*", color=c, ms=11, mec="k", mew=0.5)
            ax.plot([3], [r64["linear"][t]], "*", color=c, ms=11, mec="k", mew=0.5, mfc="white")
        ax.set_xscale("log")
        ax.set_xticks(dims)
        ax.set_xticklabels([str(d) for d in dims])
        ax.set_xlabel("number of PCs d")
        ax.set_title(t.replace("theta", "θ").replace("omega", "ω"))
        ax.axhline(0, color="k", lw=0.6)
    axes[0].set_ylabel("5-fold CV R²")
    axes[0].set_ylim(-0.12, 1.02)          # lag-1 kNN omega is slightly negative; keep it visible
    for ax in axes:
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[2].plot([], [], "*", color="grey", ms=11, mec="k", mew=0.5, label="res 64, d = 3")
    axes[2].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle(f"state recovery from top-d PCs (res {MAIN_RES}); solid = kNN, dashed = linear", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "r2_vs_npcs.png")
    plt.close(fig)


def fig_mds(m, mds_summary):
    emb, sc = m["emb"], m["scores"]
    signs = np.sign((emb * sc).sum(axis=0))
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for i in range(3):
        ax = axes[i]
        ax.scatter(sc[:, i], emb[:, i] * signs[i], s=3, color=plotting.LAG_COLORS[MDS_FIGURE_LAG],
                   linewidths=0)
        lim = np.abs(sc[:, i]).max() * 1.05
        ax.plot([-lim, lim], [-lim, lim], "k-", lw=0.7)
        ax.set_xlabel(f"PCA score {i + 1}")
        ax.set_ylabel(f"MDS coord {i + 1} (sign-matched)")
        ax.set_title(f"axis {i + 1}, lag {MDS_FIGURE_LAG}")
    ax = axes[3]
    for lag in LAGS:
        r = np.asarray(mds_summary[f"lag{lag}"]["eigenvalue_over_singular_value_sq"])
        ax.semilogy(np.arange(1, len(r) + 1), np.abs(r - 1) + 1e-17, "-o", color=plotting.LAG_COLORS[lag],
                    label=f"lag {lag}", ms=4)
    ax.set_xlabel("component")
    ax.set_ylabel("|MDS eigenvalue / s² − 1|")
    ax.set_title("eigenvalue agreement (res 32)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_FIG / f"mds_vs_pca_lag{MDS_FIGURE_LAG}.png")
    plt.close(fig)


def fig_intrinsic_dim(summary, tw, ctrl):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    for lag in LAGS:
        c = plotting.LAG_COLORS[lag]
        for res, ls, mfc in ((32, "-", c), (64, "--", "white")):
            s = summary["per_setting"][f"lag{lag}_res{res}"]["intrinsic_dim"]
            ks = [int(k) for k in s["mle_vs_k"]]
            ax.plot(ks, list(s["mle_vs_k"].values()), ls, marker="o", ms=4, color=c, mfc=mfc,
                    label=f"lag {lag}, res {res}")
            ax.plot([2], [s["twonn"]], marker="D", ms=7, color=c, mfc=mfc, ls="none")
    cs = summary["control_true_state"]
    ks = [int(k) for k in cs["mle_vs_k"]]
    ax.plot(ks, list(cs["mle_vs_k"].values()), "-", marker="o", ms=4, color="k",
            label="control: true state (cos θ, sin θ, ω/ω₀)")
    ax.plot([2], [cs["twonn"]], marker="D", ms=7, color="k", ls="none")
    ax.axhline(2, color="k", lw=1, ls=":")
    ax.set_xscale("log")
    ax.set_xticks([2] + list(MLE_KS))
    ax.set_xticklabels(["TwoNN"] + [str(k) for k in MLE_KS])
    ax.set_xlabel("neighbourhood size k (Levina–Bickel MLE); diamonds at left = TwoNN")
    ax.set_ylabel("intrinsic-dimension estimate")
    ax.set_title("ID vs scale (solid res 32, dashed/open res 64)")
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    ax.set_ylim(0, None)

    ax = axes[1]
    fit = tw["fit"]
    mu = tw["mu_all"]
    n = len(mu)
    F = np.arange(1, n + 1) / n
    x_all = np.log(mu[:-1])
    y_all = -np.log(1 - F[:-1])
    ax.scatter(x_all, y_all, s=3, color="#adb5bd", linewidths=0, label="discarded top 10% of μ")
    ax.scatter(fit["log_mu"], fit["neg_log_survival"], s=3, color=plotting.LAG_COLORS[TWONN_FIGURE[0]],
               linewidths=0, label="used in fit")
    xx = np.linspace(0, x_all.max(), 50)
    ax.plot(xx, fit["dimension"] * xx, "k-", lw=1.2, label=f"fit: slope d = {fit['dimension']:.2f}")
    ax.plot(xx, 2 * xx, "k:", lw=1.0, label="slope 2 (true dimension)")
    ax.set_ylim(0, y_all.max() * 1.05)
    ax.set_xlabel("log μ,  μ = r₂ / r₁")
    ax.set_ylabel("−log(1 − F(μ))")
    ax.set_title(f"TwoNN diagnostic, lag {TWONN_FIGURE[0]}, res {TWONN_FIGURE[1]}")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "intrinsic_dimension.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
