"""Phase 4A, steps 1-2: data, dimension and embeddings of the DOUBLE PENDULUM (real footage), one lag.

Data: settings.DOUBLE_COLOR = "redgray" frames, (4R - B)/3, block-averaged to 32 x 32; a data point is a
frame pair [frame k, frame k + lag] (2048 numbers) from the TRAINING recordings (split by recording,
80/10/10, data.get_split). Labels: the lab's image-estimated REFERENCE values at the pair midpoint
k + lag/2 (preprocess.states_mid); NaN where the lab rejected the frame or removed the velocity, and every
score is computed on the finite rows only (n_valid is reported).

Step 1 (Phase 1 analogue)
  * PCA spectrum of n = 4000 pairs (and 16000 as a check): number of PCs for 90/95/99 % variance.
  * Sum/difference test on the top 20 PCs: each loading v = [u_a; u_b] (first frame, second frame);
    Pearson correlation of u_a and u_b (+1 = pure "sum" [u; u], -1 = pure "difference" [u; -u]) and the
    sum fraction |u_a + u_b|^2 / (2 |v|^2). Also the swap asymmetry of the covariance,
    ||C - P C P||_F / ||C||_F with P = swap of the two frames (0 if the pair distribution is symmetric
    under time reversal, which is what made every PC pure sum or difference in Phase 1).
  * Intrinsic dimension: TwoNN and Levina-Bickel MLE (k = 5, 10, 20, 40, 80) on n = 4000, 8000, 16000
    pairs (preprocess.dedupe first), (a) with all neighbors (as in Phases 1-2), (b) with neighbors
    restricted to OTHER recordings (a "Theiler window" of a whole recording: consecutive frames of one
    trajectory are near each other and pull estimates toward 1), (c) on the reference states of the same
    pairs (rows with all four values finite; features cos/sin theta1, cos/sin theta2, omega1/sd, omega2/sd;
    expected 4), and (d) on the frame pairs of exactly those labeled rows. Plus nearest-neighbor
    diagnostics (how often the nearest neighbor is the same recording a few frames away).
    Result (both lags; always name the estimator): frame pairs TwoNN 4.70-5.75, Levina-Bickel MLE at k = 10
    5.19-7.39 and up to ~10.8 at k = 80 (all neighbors; restricting to other recordings raises them a little),
    falling with n; reference states 3.7-4.1 (TwoNN and MLE, all k), flat in n, not falling.
Step 2 (Phase 2 analogue), n = 4000 training pairs, seed 0
  * PCA (d up to 20), Isomap k = 5 and 10 (residual variance d = 1..10; R^2 at d = 2, 4, 6, 8, 10),
    t-SNE (2-D, perplexity 30), diffusion map (n_evecs = n_check = 60, rule-B bandwidth, top-r_k
    selection for d = 4, 6, 8).
  * For every embedding: linear and kNN R^2 (evaluate.r2_scores, shuffled 5-fold CV as in Phases 1-2)
    of theta1, theta2 (mean of sin and cos), omega1, omega2 and the relative angle theta2 - theta1;
    n_valid; trustworthiness (k = 10); and kNN R^2 with 5-fold CV GROUPED BY RECORDING (added here:
    neighbors must come from other recordings, see common.grouped_knn_r2). Shuffled minus grouped kNN R^2:
    at tau = 4 at most 0.028 (any embedding / variable); at tau = 8 up to 0.056 (PCA-3, relative angle) and
    0.03-0.05 in the sampling-density runs, not shrinking with n. See geometry.json "notes".
  * Sampling density: kNN R^2 of PCA-20 (n = 2000, 4000, 8000, 16000) and Isomap-8 (k = 5;
    n = 2000, 4000, 8000).
  * Choice of d for the dynamics step (pre-registered rule, written to geometry.json):
    the smallest tested d whose mean kNN R^2 over (theta1, theta2, omega1, omega2) is within 0.02 of the best
    tested d of that method; Isomap k = the one with the higher mean kNN R^2 at d = 8 (ties within 0.01 -> 5).

Run:  python -I scripts/phase4_double_geometry.py --lag 4      (and --lag 8)
      python -I scripts/phase4_double_geometry.py --lag 4 --figures-only   (redraw + refresh the JSON notes)
Outputs: results/phase4/double_pendulum/lag{lag}/geometry.json (+ geometry_cache.npz, git-ignored),
         figures/phase4/double_pendulum/lag{lag}/*.png
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from scipy.spatial.distance import pdist  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from scripts import phase4_double_common as C  # noqa: E402
from src import data, evaluate, intrinsic_dim, linear, plotting  # noqa: E402
from src import diffusion_maps as dmap  # noqa: E402
from src.embedders import make_embedder  # noqa: E402
from src.embeddings import knn_graph_components, tsne  # noqa: E402
from src.preprocess import build_pairs, dedupe, load_processed_frames, sample_pair_index, states_mid  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

N_MAIN = 4000
SEED = 0
NS_DIM = (4000, 8000, 16000)
KS = (5, 10, 20, 40, 80)
PCA_DS = (2, 3, 4, 6, 8, 10, 15, 20)
ISO_KS = (5, 10)
ISO_DMAX = 10
ISO_DS = (2, 4, 6, 8, 10)
DM_NEVECS = 60
DM_DS = (4, 6, 8)
NS_DENSITY = (2000, 4000, 8000, 16000)
ISO_DENSITY_NS = (2000, 4000, 8000)
LEVEL_TOL = 0.02
N_SUMDIFF = 20


def log(msg: str, t0: float):
    print(f"[{time.time() - t0:7.1f} s] {msg}", flush=True)


# --- nearest neighbors with and without the same-recording exclusion ---------------------------------
def knn_both(X: np.ndarray, groups: np.ndarray, kmax: int, chunk: int = 1000) -> dict:
    """Sorted distances to the kmax nearest other points (and their indices), plus the same restricted
    to points from OTHER groups (recordings). Exact, chunked brute force in float64."""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    sq = (X ** 2).sum(1)
    d_all, i_all, d_oth = np.empty((n, kmax)), np.empty((n, kmax), dtype=np.int64), np.empty((n, kmax))

    def take(D2):
        part = np.argpartition(D2, kmax - 1, axis=1)[:, :kmax]
        dd = np.take_along_axis(D2, part, 1)
        o = np.argsort(dd, axis=1)
        return np.sqrt(np.take_along_axis(dd, o, 1)), np.take_along_axis(part, o, 1)

    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        D2 = sq[a:b, None] + sq[None, :] - 2.0 * (X[a:b] @ X.T)
        np.maximum(D2, 0, out=D2)
        D2[np.arange(b - a), np.arange(a, b)] = np.inf
        d_all[a:b], i_all[a:b] = take(D2)
        D2[groups[a:b, None] == groups[None, :]] = np.inf
        d_oth[a:b], _ = take(D2)
    return {"all": d_all, "idx": i_all, "other": d_oth}


def dim_estimates(dist: np.ndarray) -> dict:
    return {"twonn": intrinsic_dim.twonn(dist=dist[:, :2])["dimension"],
            "mle": {int(k): intrinsic_dim.levina_bickel(dist=dist, k=k)["dimension"] for k in KS}}


def nn_diagnostics(idx: np.ndarray, index: np.ndarray) -> dict:
    """How often the nearest neighbor is the same recording, and how many frames apart."""
    rec = C.recording_of_clip(index[:, 0])
    t = (index[:, 0] % C.CLIPS_PER_REC) * C.INFO.n_frames + index[:, 1]
    j = idx[:, 0]
    same = rec == rec[j]
    dt = np.abs(t - t[j])
    return {"frac_nn1_same_recording": float(same.mean()),
            "frac_nn1_same_recording_within_3_frames": float((same & (dt <= 3)).mean()),
            "median_frame_gap_when_same_recording": float(np.median(dt[same])) if same.any() else None}


# --- embedding metrics ------------------------------------------------------------------------------------
def metrics(Y, X, T, labels, groups, trust=True) -> dict:
    r = C.summarize_r2(evaluate.r2_scores(Y, T, labels, n_neighbors=10, seed=SEED))
    r["knn_by_recording"] = C.grouped_knn_r2(Y, T, labels, groups)
    r["knn_by_recording_mean4"] = float(np.mean([r["knn_by_recording"][v] for v in ("theta1", "theta2", "omega1", "omega2")]))
    if trust:
        r["trustworthiness_k10"] = evaluate.trustworthiness(X, Y, n_neighbors=10)
    return r


def level_off(scores: dict) -> int:
    """Smallest d whose score is within LEVEL_TOL of the best."""
    best = max(scores.values())
    return int(min(d for d, s in scores.items() if s >= best - LEVEL_TOL))


# --- figures ---------------------------------------------------------------------------------------------
def color_specs(S: np.ndarray, E_exc: np.ndarray):
    return [("θ1 (reference, wrapped)", data.wrap_angle(S[:, 0]), "twilight"),
            ("θ2 (reference, wrapped)", data.wrap_angle(S[:, 1]), "twilight"),
            ("ω1 (rad/s)", S[:, 2], "coolwarm"),
            ("ω2 (rad/s)", S[:, 3], "coolwarm"),
            ("excess energy (J)", E_exc, "viridis")]


def scatter_panel(ax, Y, c, cmap, title, xlabel, ylabel):
    m = np.isfinite(c)
    kw = {}
    if cmap == "twilight":
        kw = {"vmin": -np.pi, "vmax": np.pi}
    elif cmap == "coolwarm":
        v = np.nanpercentile(np.abs(c), 99)
        kw = {"vmin": -v, "vmax": v}
    else:
        kw = {"vmin": 0, "vmax": np.nanpercentile(c, 99)}
    sc = ax.scatter(Y[m, 0], Y[m, 1], c=c[m], cmap=cmap, s=2.5, linewidths=0, rasterized=True, **kw)
    # points WITHOUT a reference value: hollow black circles on top (a light gray dot would read as ~0 in coolwarm)
    ax.scatter(Y[~m, 0], Y[~m, 1], s=5, facecolors="none", edgecolors="k", linewidths=0.35, rasterized=True)
    cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.tick_params(labelsize=7)


def save_quantized(fig, path, dpi=150, colors=256):
    """Save a PNG reduced to a 256-color palette (scatter grids with thousands of colored points are
    otherwise 2-2.5 MB); visually indistinguishable at this size."""
    from PIL import Image
    fig.savefig(path, dpi=dpi)
    with Image.open(path) as im:
        q = im.convert("RGB").quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    q.save(path, optimize=True)


def fig_embedding_grid(rows, S, E_exc, lag, path, title):
    specs = color_specs(S, E_exc)
    fig, axes = plt.subplots(len(rows), len(specs), figsize=(3.3 * len(specs), 2.9 * len(rows) + 0.4))
    for i, (name, Y, xl, yl) in enumerate(rows):
        for j, (lab, c, cmap) in enumerate(specs):
            scatter_panel(axes[i, j], Y, c, cmap, f"{name}\ncolored by {lab}", xl, yl)
    n_miss = {lab: int((~np.isfinite(c)).sum()) for lab, c, _ in specs}
    fig.legend([Line2D([], [], ls="", marker="o", mfc="none", mec="k", mew=0.8, ms=5)],
               [f"no reference value (hollow black circles; {n_miss[specs[0][0]]} of {len(S)} points for the angles, "
                f"{n_miss[specs[2][0]]} for the velocities and energy)"],
               loc="lower center", fontsize=10, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title + f" (τ = {lag})", y=1.0, fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 0.99))
    save_quantized(fig, path)
    plt.close(fig)


def main(lag: int):
    t0 = time.time()
    threadpool_limits(limits=C.THREADS)
    out_res, out_fig = C.out_dirs(lag)
    plotting.set_style()
    frames = load_processed_frames(C.NAME, C.RES, C.COLOR)
    ref = data.load_reference_states()
    E_all = ref["total energy"]
    summary = {"settings": {"dataset": C.NAME, "lag": lag, "color": C.COLOR, "res": C.RES, "n_main": N_MAIN,
                            "seed": SEED, "split": "by recording, settings.SPLIT_SEED", "labels": "reference values at k + lag/2",
                            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                                         "scipy": scipy.__version__, "sklearn": sklearn.__version__},
                            "blas_threads": C.THREADS}}
    seconds = {}

    def pairs(n):
        index = sample_pair_index(C.NAME, n, seed=SEED)
        X = build_pairs(frames, index, lag).astype(np.float64)
        S = states_mid(C.NAME, index, lag)
        return index, X, S

    # ===================== STEP 1: spectrum, sum/difference, dimension =====================
    t = time.time()
    idx4, X4, S4 = pairs(N_MAIN)
    p4 = linear.pca(X4)
    evr4 = p4["explained_variance_ratio"]
    half = X4.shape[1] // 2
    sd_rows = []
    for i in range(N_SUMDIFF):
        v = p4["components"][i]
        a, b = v[:half], v[half:]
        sd_rows.append({"pc": i + 1, "explained_variance_ratio": float(evr4[i]),
                        "corr_halves": float(np.corrcoef(a, b)[0, 1]),
                        "sum_fraction": float(((a + b) ** 2).sum() / (2 * (v ** 2).sum()))})
        r = sd_rows[-1]["corr_halves"]
        sd_rows[-1]["type"] = "sum" if r > 0.9 else ("difference" if r < -0.9 else "mixed")
    Xc = X4 - X4.mean(0)
    Cov = Xc.T @ Xc / len(Xc)
    perm = np.r_[np.arange(half, 2 * half), np.arange(half)]
    asym = float(np.linalg.norm(Cov - Cov[np.ix_(perm, perm)]) / np.linalg.norm(Cov))
    Xa, Xb = Xc[:, :half], Xc[:, half:]
    var_sum = float(((Xa + Xb) ** 2).sum() / 2)
    var_diff = float(((Xa - Xb) ** 2).sum() / 2)
    del Xc, Cov, Xa, Xb
    summary["pca_spectrum"] = {
        "n4000": {"n_pcs": linear.n_components_for(evr4), "cumulative_at": {str(d): float(evr4[:d].sum()) for d in (1, 2, 3, 4, 6, 8, 10, 20, 50)}},
    }
    summary["sum_difference"] = {
        "rows": sd_rows, "rule": "corr of the two frame halves of the loading: > 0.9 sum, < -0.9 difference, else mixed",
        "n_sum": sum(r["type"] == "sum" for r in sd_rows), "n_difference": sum(r["type"] == "difference" for r in sd_rows),
        "n_mixed": sum(r["type"] == "mixed" for r in sd_rows),
        "covariance_swap_asymmetry": asym,
        "variance_fraction_in_sum_subspace": var_sum / (var_sum + var_diff),
    }
    log(f"PCA n=4000: {summary['pca_spectrum']['n4000']['n_pcs']}; sum/diff/mixed "
        f"{summary['sum_difference']['n_sum']}/{summary['sum_difference']['n_difference']}/{summary['sum_difference']['n_mixed']}; "
        f"swap asymmetry {asym:.4f}", t0)

    dim = {"frame_pairs_all_neighbors": {}, "frame_pairs_other_recordings": {}, "frame_pairs_labeled_rows": {},
           "reference_states_all_neighbors": {}, "reference_states_other_recordings": {}, "nn_diagnostics": {},
           "n_after_dedupe": {}, "n_removed_duplicates": {}, "n_labeled_rows": {}}
    evr16 = None
    for n in NS_DIM:
        tn = time.time()
        idx, X, S = (idx4, X4, S4) if n == N_MAIN else pairs(n)
        if n == max(NS_DIM):
            evr16 = linear.pca(X)["explained_variance_ratio"]
            summary["pca_spectrum"]["n16000"] = {"n_pcs": linear.n_components_for(evr16),
                                                 "cumulative_at": {str(d): float(evr16[:d].sum()) for d in (1, 2, 3, 4, 6, 8, 10, 20, 50)}}
        Xu, keep, nrem = dedupe(X)
        g = C.recording_of_clip(idx[keep, 0])
        nb = knn_both(Xu, g, max(KS))
        if n == N_MAIN:      # sanity check of the chunked search against src.intrinsic_dim
            ref_d = intrinsic_dim.knn_distances(Xu, max(KS))
            dim["check_vs_intrinsic_dim_knn_distances_max_rel_diff"] = float(np.max(np.abs(ref_d - nb["all"]) / ref_d))
        dim["frame_pairs_all_neighbors"][n] = dim_estimates(nb["all"])
        dim["frame_pairs_other_recordings"][n] = dim_estimates(nb["other"])
        dim["nn_diagnostics"][n] = nn_diagnostics(nb["idx"], idx[keep])
        dim["n_after_dedupe"][n], dim["n_removed_duplicates"][n] = int(len(Xu)), int(nrem)
        # labeled rows: reference states and the frame pairs of exactly those rows
        lab = np.isfinite(S).all(1)
        F = np.column_stack([np.cos(S[lab, 0]), np.sin(S[lab, 0]), np.cos(S[lab, 1]), np.sin(S[lab, 1]),
                             S[lab, 2] / S[lab, 2].std(), S[lab, 3] / S[lab, 3].std()])
        Fu, kf, _ = dedupe(F)
        gl = C.recording_of_clip(idx[lab][kf, 0])
        nbs = knn_both(Fu, gl, max(KS))
        dim["reference_states_all_neighbors"][n] = dim_estimates(nbs["all"])
        dim["reference_states_other_recordings"][n] = dim_estimates(nbs["other"])
        XL, kl, _ = dedupe(X[lab])
        nbl = knn_both(XL, C.recording_of_clip(idx[lab][kl, 0]), max(KS))
        dim["frame_pairs_labeled_rows"][n] = dim_estimates(nbl["all"])
        dim["n_labeled_rows"][n] = int(lab.sum())
        del nb, nbs, nbl, XL
        if n != N_MAIN:
            del X
        fa, fo, st = dim["frame_pairs_all_neighbors"][n], dim["frame_pairs_other_recordings"][n], dim["reference_states_all_neighbors"][n]
        log(f"dim n={n}: pairs TwoNN {fa['twonn']:.2f} MLE {[round(v, 2) for v in fa['mle'].values()]} | other-rec TwoNN "
            f"{fo['twonn']:.2f} MLE {[round(v, 2) for v in fo['mle'].values()]} | states TwoNN {st['twonn']:.2f} "
            f"MLE {[round(v, 2) for v in st['mle'].values()]} | nn same rec {dim['nn_diagnostics'][n]['frac_nn1_same_recording']:.2f} "
            f"({time.time() - tn:.0f} s)", t0)
    summary["intrinsic_dimension"] = dim
    seconds["step1"] = time.time() - t

    # ===================== STEP 2: embeddings at n = 4000 =====================
    t = time.time()
    T8, labels8 = C.targets(S4)
    g4 = C.recording_of_clip(idx4[:, 0])
    E4 = E_all[idx4[:, 0], idx4[:, 1] + lag // 2] - C.E_REST
    emb = {}
    cache = {}
    # PCA
    pca = make_embedder("pca", max(PCA_DS)).fit(X4)
    cache["Y_pca20"] = pca.Y_train
    for d in PCA_DS:
        emb[f"PCA-{d}"] = {"method": "PCA", "d": d, **metrics(pca.Y_train[:, :d], X4, T8, labels8, g4)}
    log("PCA metrics: " + ", ".join(f"d{d} {emb[f'PCA-{d}']['knn_mean4']:.3f}" for d in PCA_DS), t0)
    # Isomap
    iso_rv, iso_comp = {}, {}
    for k in ISO_KS:
        tk = time.time()
        iso_comp[k] = knn_graph_components(X4, k)
        np.random.seed(SEED)
        iso = make_embedder("isomap", ISO_DMAX, n_neighbors=k).fit(X4)
        Y = iso.Y_train
        cache[f"Y_isomap_k{k}"] = Y
        geo = iso.model.dist_matrix_[np.triu_indices(len(Y), k=1)]
        iso_rv[k] = {}
        for d in range(1, ISO_DMAX + 1):
            iso_rv[k][d] = float(1 - np.corrcoef(geo, pdist(Y[:, :d]))[0, 1] ** 2)
        del geo
        for d in ISO_DS:
            emb[f"Isomap-k{k}-{d}"] = {"method": "Isomap", "k": k, "d": d, **metrics(Y[:, :d], X4, T8, labels8, g4)}
        log(f"Isomap k={k} ({iso_comp[k]} graph components): residual variance "
            f"{[round(v, 3) for v in iso_rv[k].values()]}; kNN mean4 "
            + ", ".join(f"d{d} {emb[f'Isomap-k{k}-{d}']['knn_mean4']:.3f}" for d in ISO_DS) + f" ({time.time() - tk:.0f} s)", t0)
    # t-SNE
    tk = time.time()
    ts = tsne(X4, 2, perplexity=30.0, seed=SEED)
    cache["Y_tsne"] = ts["embedding"]
    emb["t-SNE-2"] = {"method": "t-SNE", "d": 2, "perplexity": 30, "kl_divergence": ts["kl_divergence"],
                      **metrics(ts["embedding"], X4, T8, labels8, g4)}
    log(f"t-SNE: kNN mean4 {emb['t-SNE-2']['knn_mean4']:.3f}, trust {emb['t-SNE-2']['trustworthiness_k10']:.3f} "
        f"({time.time() - tk:.0f} s)", t0)
    # Diffusion map
    tk = time.time()
    dm = make_embedder("dm", max(DM_DS), n_evecs=DM_NEVECS, n_check=DM_NEVECS).fit(X4)
    r, lam, psi = dm.r, dm.dm["lam"], dm.dm["psi"][:, 1:]
    cache["dm_psi"], cache["dm_r"], cache["dm_lam"] = psi, r, lam
    dm_sel = {}
    for d in DM_DS:
        sel = dmap.select_coordinates(r, d)
        dm_sel[d] = (sel + 1).tolist()
        emb[f"DM-{d}"] = {"method": "Diffusion map", "d": d, "selected_psi": dm_sel[d],
                          "r_selected": r[sel].tolist(), **metrics(psi[:, sel], X4, T8, labels8, g4)}
    # what each of the first eigenvectors tracks: largest |Pearson corr| with a target
    ev_info = []
    for j in range(min(30, psi.shape[1])):
        cors = {}
        for c, labc in enumerate(labels8):
            m = np.isfinite(T8[:, c])
            cors[labc] = float(np.corrcoef(psi[m, j], T8[m, c])[0, 1])
        best = max(cors, key=lambda kk: abs(cors[kk]))
        ev_info.append({"psi": j + 1, "lambda": float(lam[j + 1]), "r": float(r[j]) if j < len(r) else None,
                        "best_target": best, "corr": cors[best]})
    summary["diffusion_map"] = {"eps": dm.dm["eps"], "n_evecs": DM_NEVECS, "n_check": DM_NEVECS,
                                "r_k": r.tolist(), "lambda": lam[1:].tolist(), "selected": dm_sel,
                                "eigenvector_correlations": ev_info, "seconds": time.time() - tk}
    log(f"DM: eps {dm.dm['eps']:.3g}; selected {dm_sel}; kNN mean4 "
        + ", ".join(f"d{d} {emb[f'DM-{d}']['knn_mean4']:.3f}" for d in DM_DS) + f" ({time.time() - tk:.0f} s)", t0)
    summary["embeddings"] = emb
    summary["isomap"] = {"residual_variance": iso_rv, "graph_components": iso_comp,
                         "residual_variance_definition": "1 - corr(geodesic distances, embedding distances)^2 over all pairs"}
    seconds["step2_embeddings"] = time.time() - t

    # ---- sampling density ----
    t = time.time()
    dens = {"PCA-20": {}, "Isomap-k5-8": {}}
    for n in NS_DENSITY:
        tn = time.time()
        idx, X, S = (idx4, X4, S4) if n == N_MAIN else pairs(n)
        T, labels = C.targets(S)
        g = C.recording_of_clip(idx[:, 0])
        Yp = make_embedder("pca", 20).fit(X).Y_train
        dens["PCA-20"][n] = metrics(Yp, X, T, labels, g, trust=False)
        if n in ISO_DENSITY_NS:
            if n == N_MAIN:
                Yi = cache["Y_isomap_k5"][:, :8]
            else:
                np.random.seed(SEED)
                Yi = make_embedder("isomap", 8, n_neighbors=5).fit(X).Y_train
            dens["Isomap-k5-8"][n] = metrics(Yi, X, T, labels, g, trust=False)
            dens["Isomap-k5-8"][n]["graph_components"] = knn_graph_components(X, 5)
        if n != N_MAIN:
            del X
        log(f"density n={n}: PCA-20 kNN {dict((k, round(v, 3)) for k, v in dens['PCA-20'][n]['knn'].items())} "
            f"by-rec {dict((k, round(v, 3)) for k, v in dens['PCA-20'][n]['knn_by_recording'].items())}"
            + (f" | Isomap-8 kNN {dict((k, round(v, 3)) for k, v in dens['Isomap-k5-8'][n]['knn'].items())}" if n in ISO_DENSITY_NS else "")
            + f" ({time.time() - tn:.0f} s)", t0)
    summary["sampling_density"] = dens
    seconds["sampling_density"] = time.time() - t

    # ---- choice of d for the dynamics step ----
    pca_d = level_off({d: emb[f"PCA-{d}"]["knn_mean4"] for d in PCA_DS})
    k_iso = 10 if emb["Isomap-k10-8"]["knn_mean4"] > emb["Isomap-k5-8"]["knn_mean4"] + 0.01 else 5
    iso_d = level_off({d: emb[f"Isomap-k{k_iso}-{d}"]["knn_mean4"] for d in ISO_DS})
    dm_d = level_off({d: emb[f"DM-{d}"]["knn_mean4"] for d in DM_DS})
    summary["dynamics_choice"] = {
        "rule": f"smallest tested d with mean kNN R^2 (theta1, theta2, omega1, omega2; shuffled CV) within {LEVEL_TOL} "
                "of the best tested d of the method; Isomap k = 10 only if its d = 8 score beats k = 5 by > 0.01",
        "PCA": {"d": pca_d}, "Isomap": {"d": iso_d, "k": k_iso}, "DM": {"d": dm_d, "selected_psi": dm_sel[dm_d]},
    }
    log(f"dynamics choice: PCA-{pca_d}, Isomap k{k_iso} d{iso_d}, DM-{dm_d} {dm_sel[dm_d]}", t0)
    summary["seconds"] = seconds
    summary["runtime_s"] = time.time() - t0
    with open(out_res / "geometry.json", "w") as f:
        json.dump(C.jsonable(summary), f, indent=1)
    np.savez_compressed(out_res / "geometry_cache.npz", index=idx4, states_mid=S4, evr4=evr4, evr16=evr16, **cache)

    annotate_json(lag)
    make_figures(lag)
    log(f"done; runtime {time.time() - t0:.0f} s", t0)


KEY_RENAMES = {"frame_pairs_all_neighbours": "frame_pairs_all_neighbors",
               "reference_states_all_neighbours": "reference_states_all_neighbors",
               "frame_pairs_labelled_rows": "frame_pairs_labeled_rows", "n_labelled_rows": "n_labeled_rows"}


def annotate_json(lag: int):
    """Add a "notes" block to geometry.json, computed from the numbers already in it (no recomputation):
    the shuffled-vs-grouped CV gap, the dimension ranges with estimator names, and a check that src's guarded
    diffusion-map picker (select_coordinates_guarded) selects the same eigenvectors. Also renames the
    pre-review British-spelled keys (one-time migration; new runs write the American keys directly)."""
    out_res, _ = C.out_dirs(lag)
    path = out_res / "geometry.json"
    g = json.loads(path.read_text())
    dim = g["intrinsic_dimension"]
    for old, new in KEY_RENAMES.items():
        if old in dim:
            dim[new] = dim.pop(old)
    gaps = sorted(((v["knn"][var] - v["knn_by_recording"][var], e, var) for e, v in g["embeddings"].items() for var in v["knn"]),
                  reverse=True)
    dens_gap = {key: {n: max(v["knn"][k] - v["knn_by_recording"][k] for k in v["knn"]) for n, v in dd.items()}
                for key, dd in g["sampling_density"].items()}

    def rng(key, est):
        vals = [v["twonn"] for v in dim[key].values()] if est == "twonn" else (
            [v["mle"]["10"] for v in dim[key].values()] if est == "mle10" else [m for v in dim[key].values() for m in v["mle"].values()])
        return [round(min(vals), 2), round(max(vals), 2)]

    def trend(key):
        t = [dim[key][n]["twonn"] for n in sorted(dim[key], key=int)]
        m = [dim[key][n]["mle"]["10"] for n in sorted(dim[key], key=int)]
        return {"twonn_by_n": t, "mle_k10_by_n": m,
                "falls_with_n": bool(all(np.diff(t) < 0) and all(np.diff(m) < 0))}

    z = np.load(out_res / "geometry_cache.npz", allow_pickle=False)
    guard = {}
    for d in DM_DS:
        sel, _ = dmap.select_coordinates_guarded(z["dm_r"], z["dm_psi"], d)
        guard[str(d)] = {"guarded": (sel + 1).tolist(), "stored": g["diffusion_map"]["selected"][str(d)],
                         "same": (sel + 1).tolist() == g["diffusion_map"]["selected"][str(d)]}
    g["notes"] = {
        "grouped_cv_gap": {
            "definition": "kNN R^2 (shuffled 5-fold CV) minus kNN R^2 (5-fold CV grouped by recording)",
            "max_n4000": round(gaps[0][0], 4), "argmax_n4000": [gaps[0][1], gaps[0][2]],
            "max_by_n_sampling_density": dens_gap,
            "text": (f"tau = {lag}: grouped CV is lower by at most {gaps[0][0]:.3f} ({gaps[0][1]}, {gaps[0][2]}) at n = 4000; "
                     "in the sampling-density runs the largest per-variable gap is "
                     + ", ".join(f"{key} " + "/".join(f"{v:.3f}" for v in dd.values()) + f" (n = {'/'.join(dd)})"
                                 for key, dd in dens_gap.items()))},
        "dimension": {
            "estimators": "TwoNN (Facco et al.); Levina-Bickel MLE (MacKay-Ghahramani average) at k = 5, 10, 20, 40, 80",
            "frame_pairs_all_neighbors": {"TwoNN": rng("frame_pairs_all_neighbors", "twonn"),
                                          "MLE_k10": rng("frame_pairs_all_neighbors", "mle10"),
                                          "MLE_any_k": rng("frame_pairs_all_neighbors", "all"), **trend("frame_pairs_all_neighbors")},
            "frame_pairs_other_recordings": {"TwoNN": rng("frame_pairs_other_recordings", "twonn"),
                                             "MLE_k10": rng("frame_pairs_other_recordings", "mle10"),
                                             "MLE_any_k": rng("frame_pairs_other_recordings", "all"), **trend("frame_pairs_other_recordings")},
            "reference_states_all_neighbors": {"TwoNN": rng("reference_states_all_neighbors", "twonn"),
                                               "MLE_any_k": rng("reference_states_all_neighbors", "all"), **trend("reference_states_all_neighbors")},
            "reference_states_other_recordings": {"TwoNN": rng("reference_states_other_recordings", "twonn"),
                                                  "MLE_any_k": rng("reference_states_other_recordings", "all"),
                                                  **trend("reference_states_other_recordings")},
            "text": "frame-pair estimates fall with n but stay above 4 at n <= 16000 (and rise with k: curvature); the "
                    "reference states sit at 3.7-4.1 and do not fall with n"},
        "dm_guarded_selection_check": guard,
    }
    with open(path, "w") as f:
        json.dump(g, f, indent=1)
    return g


def make_figures(lag: int):
    """All figures of this script, rebuilt from geometry.json and geometry_cache.npz (so they can be
    redrawn with --figures-only without recomputing anything except the PCA spectra if not cached)."""
    out_res, out_fig = C.out_dirs(lag)
    plotting.set_style()
    g = json.loads((out_res / "geometry.json").read_text())
    z = np.load(out_res / "geometry_cache.npz", allow_pickle=False)
    if "evr4" in z.files:
        evr4, evr16 = z["evr4"], z["evr16"]
    else:   # older cache: recompute the two spectra (deterministic, ~15 s)
        frames = load_processed_frames(C.NAME, C.RES, C.COLOR)
        evr4, evr16 = [linear.pca(build_pairs(frames, sample_pair_index(C.NAME, n, seed=SEED), lag).astype(np.float64))
                       ["explained_variance_ratio"] for n in (N_MAIN, max(NS_DIM))]
    n_pcs = {float(k): v for k, v in g["pca_spectrum"]["n4000"]["n_pcs"].items()}
    sd_rows = g["sum_difference"]["rows"]
    asym = g["sum_difference"]["covariance_swap_asymmetry"]
    dim = {key: {int(n): {"twonn": v["twonn"], "mle": {int(k): m for k, m in v["mle"].items()}} for n, v in val.items()}
           for key, val in g["intrinsic_dimension"].items()
           if key.startswith(("frame_pairs", "reference_states"))}
    iso_rv = {int(k): {int(d): v for d, v in val.items()} for k, val in g["isomap"]["residual_variance"].items()}
    iso_comp = {int(k): v for k, v in g["isomap"]["graph_components"].items()}
    r, lam, psi = z["dm_r"], z["dm_lam"], z["dm_psi"]
    dm_sel = {int(d): v for d, v in g["diffusion_map"]["selected"].items()}
    emb = g["embeddings"]
    dens = {key: {int(n): v for n, v in val.items()} for key, val in g["sampling_density"].items()}
    k_iso = g["dynamics_choice"]["Isomap"]["k"]
    idx4, S4 = z["index"], z["states_mid"]
    E4 = data.load_reference_states()["total energy"][idx4[:, 0], idx4[:, 1] + lag // 2] - C.E_REST
    Ypca, Yts, Yi = z["Y_pca20"], z["Y_tsne"], z[f"Y_isomap_k{k_iso}"]

    # 1. cumulative variance
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for evr, lab_, c in ((evr4, "n = 4000 pairs", "#1c7ed6"), (evr16, "n = 16000 pairs", "#e8590c")):
        ax.semilogx(np.arange(1, len(evr) + 1), np.cumsum(evr), color=c, lw=2, label=lab_)
    for thr in (0.9, 0.95, 0.99):
        nn = n_pcs[thr]
        ax.axhline(thr, color="0.5", lw=0.8, ls=":")
        ax.annotate(f"{int(thr * 100)}%: {nn} PCs", (nn, thr), textcoords="offset points", xytext=(6, -12), fontsize=9)
        ax.plot([nn], [thr], "o", color="#1c7ed6", ms=4)
    ax.set_xlabel("number of principal components (log scale)")
    ax.set_ylabel("cumulative fraction of variance")
    ax.set_title(f"Double pendulum, frame pairs τ = {lag}: PCA needs many components\n"
                 "(a curved 4-D state space spreads over many linear directions)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_fig / "pca_cumulative_variance.png", dpi=150)
    plt.close(fig)

    # 2. sum/difference
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    pcs = [r["pc"] for r in sd_rows]
    cors = [r["corr_halves"] for r in sd_rows]
    cols = ["#1c7ed6" if r["type"] == "sum" else ("#e8590c" if r["type"] == "difference" else "#868e96") for r in sd_rows]
    ax.bar(pcs, cors, color=cols)
    ax.axhline(0.9, color="#1c7ed6", ls=":", lw=1)
    ax.axhline(-0.9, color="#e8590c", ls=":", lw=1)
    ax.set_xticks(pcs)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("principal component")
    ax.set_ylabel("corr(first-frame half, second-frame half)")
    ax.set_title(f"Sum (+1, blue) or difference (−1, orange) components? τ = {lag}\n"
                 f"covariance swap asymmetry ||C − PCP|| / ||C|| = {asym:.3f} (0 = time-reversal symmetric)\n"
                 "the mixing is sampling noise: it shrinks as n^(−1/2), see ../sum_difference_check.png", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out_fig / "pca_sum_difference.png", dpi=150)
    plt.close(fig)

    # 3. dimension vs k
    ncol = {4000: "#74c0fc", 8000: "#1c7ed6", 16000: "#0b3d91"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    panels = [("frame_pairs_all_neighbors", "(a) Frame pairs, all neighbors"),
              ("frame_pairs_other_recordings", "(b) Frame pairs, neighbors from OTHER recordings only"),
              ("reference_states_all_neighbors", "(c) Reference states (θ1, θ2, ω1, ω2)")]
    for ax, (key, title) in zip(axes, panels):
        for n in NS_DIM:
            est = dim[key][n]
            ax.plot(KS, [est["mle"][k] for k in KS], "o-", color=ncol[n], label=f"MLE, n = {n}")
            ax.plot([2], [est["twonn"]], "D", color=ncol[n], ms=7, mec="k", mew=0.5)
            if key == "reference_states_all_neighbors":
                eo = dim["reference_states_other_recordings"][n]
                ax.plot(KS, [eo["mle"][k] for k in KS], "s--", color=ncol[n], alpha=0.7, lw=1)
        ax.axhline(4, color="#e8590c", ls="--", lw=1.2)
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticks([2] + list(KS))
        ax.set_xticklabels(["TwoNN"] + [str(k) for k in KS])
        ax.set_xlabel("neighborhood size k (Levina–Bickel MLE)")
        ax.set_title(title, fontsize=11)
    axes[0].set_ylabel("intrinsic dimension estimate")
    axes[0].text(80, 4.08, "expected: 4", color="#e8590c", ha="right", va="bottom", fontsize=9)
    handles = [Line2D([], [], color=ncol[n], marker="o", label=f"Levina–Bickel MLE, n = {n}") for n in NS_DIM]
    handles += [Line2D([], [], color="k", marker="D", ls="", label="TwoNN (at left)"),
                Line2D([], [], color="0.4", marker="s", ls="--", label="(c) MLE, other recordings only")]
    axes[2].legend(handles=handles, loc="upper right", fontsize=8)
    fig.suptitle(f"Intrinsic dimension of the double pendulum, τ = {lag} (TwoNN and Levina–Bickel MLE, k = 5–80): "
                 "frame-pair estimates fall with n but stay above 4; the reference states sit at 3.7–4.1 at every n",
                 y=1.02, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_fig / "intrinsic_dimension.png", dpi=150)
    plt.close(fig)

    # 4. Isomap residual variance
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for k, c in zip(ISO_KS, ("#1c7ed6", "#e8590c")):
        ax.plot(range(1, ISO_DMAX + 1), [iso_rv[k][d] for d in range(1, ISO_DMAX + 1)], "o-", color=c,
                label=f"k = {k} ({iso_comp[k]} graph component{'s' if iso_comp[k] > 1 else ''})")
    ax.set_xlabel("Isomap dimension d")
    ax.set_ylabel("residual variance\n1 − corr(geodesic, embedding distance)²")
    ax.set_xticks(range(1, ISO_DMAX + 1))
    ax.set_ylim(0, max(max(v.values()) for v in iso_rv.values()) * 1.08)
    ax.set_title(f"Isomap residual variance, τ = {lag}\n(a flat 4-D sheet would drop to ~0 by d = 4)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_fig / "isomap_residual_variance.png", dpi=150)
    plt.close(fig)

    # 5. diffusion-map r_k
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ks = np.arange(1, len(r) + 1)
    sel8 = set(dm_sel[max(DM_DS)])
    colors = ["#e8590c" if k in sel8 else "#868e96" for k in ks]
    ax.bar(ks, r, color=colors)
    floor = float(np.median(r[20:])) if len(r) > 20 else float("nan")
    ax.axhline(floor, color="k", ls=":", lw=1)
    ax.text(len(r) + 0.5, floor, f" median r_k for k > 20:\n {floor:.2f} (noise floor)", fontsize=8, va="bottom", ha="right")
    for k in ks:
        if k in sel8:
            ax.annotate(f"ψ{k}", (k, r[k - 1]), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    ax.set_xlabel("eigenvector index k (ψ_k)")
    ax.set_ylabel("Dsilva residual r_k\n(≈0: harmonic, ≈1: new direction)")
    ax.set_title(f"Diffusion map (τ = {lag}): which eigenvectors add a new direction? "
                 f"Orange = the 8 with the largest r_k (d = 4: {dm_sel[4]}, d = 6: {dm_sel[6]})", fontsize=10.5)
    ax2 = ax.twinx()
    ax2.plot(ks, lam[1:len(r) + 1], color="#1c7ed6", lw=1.2)
    ax2.set_ylabel("eigenvalue λ_k", color="#1c7ed6")
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    fig.tight_layout()
    fig.savefig(out_fig / "diffusion_map_rk.png", dpi=150)
    plt.close(fig)

    # 6. R^2 summary heatmaps
    rows = [f"PCA-{d}" for d in (2, 4, 8, 20)] + [f"Isomap-k5-{d}" for d in (2, 4, 6, 8, 10)] + \
           ["Isomap-k10-8", "t-SNE-2"] + [f"DM-{d}" for d in DM_DS]
    fig, axes = plt.subplots(1, 3, figsize=(16, 0.42 * len(rows) + 2.0), sharey=True)
    for ax, (kind, title) in zip(axes, (("knn", "kNN R² (shuffled 5-fold CV, as in Phases 1–2)"),
                                        ("knn_by_recording", "kNN R², CV grouped by recording\n(neighbors from other recordings)"),
                                        ("linear", "linear R²"))):
        M = np.array([[emb[rw][kind][v] for v in C.VARS] for rw in rows])
        im = ax.imshow(np.clip(M, -0.2, 1), cmap="viridis", vmin=-0.2, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] < 0.55 else "black")
        ax.set_xticks(range(len(C.VARS)))
        ax.set_xticklabels([C.VAR_LABELS[v] for v in C.VARS])
        ax.set_title(title, fontsize=10.5)
        ax.grid(False)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"{rw}  (T={emb[rw]['trustworthiness_k10']:.2f})" for rw in rows], fontsize=9)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="R² (clipped at −0.2)")
    gap = max(emb[rw]["knn"][v] - emb[rw]["knn_by_recording"][v] for rw in emb for v in C.VARS)
    fig.suptitle(f"How well each reference variable can be read from each embedding (τ = {lag}, n = {N_MAIN}; "
                 f"T = trustworthiness, k = 10)\nshuffled minus grouped-by-recording kNN R²: at most {gap:.3f} at this lag", y=1.02)
    fig.savefig(out_fig / "r2_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 7. sampling density
    fig, axes = plt.subplots(1, len(C.VARS), figsize=(16, 3.8), sharey=True)
    for ax, v in zip(axes, C.VARS):
        for key, col, mk in (("PCA-20", "#1c7ed6", "o"), ("Isomap-k5-8", "#e8590c", "s")):
            ns = sorted(dens[key])
            ax.plot(ns, [dens[key][n]["knn"][v] for n in ns], mk + "-", color=col, label=f"{key}, shuffled CV")
            ax.plot(ns, [dens[key][n]["knn_by_recording"][v] for n in ns], mk + "--", color=col, mfc="white",
                    label=f"{key}, CV by recording")
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticks(NS_DENSITY)
        ax.set_xticklabels([str(n) for n in NS_DENSITY], rotation=30)
        ax.set_xlabel("number of training pairs n")
        ax.set_title(C.VAR_LABELS[v])
    axes[0].set_ylabel("kNN R²")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, [x.replace("Isomap-k5-8", "Isomap-8 (k = 5)") for x in l_], loc="lower center", ncol=4, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Does recovery improve with more data? (τ = {lag}; dashed = neighbors must come from other recordings)", y=1.03)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out_fig / "sampling_density.png", dpi=150)
    plt.close(fig)

    # 8. embedding grids
    sel_dm = np.array(dm_sel[max(DM_DS)]) - 1
    rows12 = [("PCA", Ypca[:, :2], "PC 1", "PC 2"),
              (f"Isomap (k = {k_iso})", Yi[:, :2], "Isomap 1", "Isomap 2"),
              ("Diffusion map", psi[:, sel_dm[:2]], f"ψ{sel_dm[0] + 1}", f"ψ{sel_dm[1] + 1}"),
              ("t-SNE (perplexity 30)", Yts, "t-SNE 1", "t-SNE 2")]
    fig_embedding_grid(rows12, S4, E4, lag, out_fig / "embeddings_grid.png",
                       "Double pendulum embeddings (first two coordinates) colored by the reference values")
    rows34 = [("PCA", Ypca[:, 2:4], "PC 3", "PC 4"),
              (f"Isomap (k = {k_iso})", Yi[:, 2:4], "Isomap 3", "Isomap 4"),
              ("Diffusion map", psi[:, sel_dm[2:4]], f"ψ{sel_dm[2] + 1}", f"ψ{sel_dm[3] + 1}")]
    fig_embedding_grid(rows34, S4, E4, lag, out_fig / "embeddings_grid_coords34.png",
                       "Double pendulum embeddings (coordinates 3 and 4) colored by the reference values")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lag", type=int, required=True, choices=(4, 8))
    ap.add_argument("--figures-only", action="store_true", help="redraw the figures from saved results")
    a = ap.parse_args()
    if a.figures_only:
        threadpool_limits(limits=C.THREADS)
        annotate_json(a.lag)
        make_figures(a.lag)
    else:
        main(a.lag)
