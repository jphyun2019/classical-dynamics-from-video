"""Phase 2: Isomap and t-SNE sweep on the random-phase spring and the single pendulum (lag 8 only).

For each system, on the 4000 training frame pairs of make_point_set (lag 8, 32 x 32, seed 0),
evaluated against the state at the pair's midpoint (states_mid):

Isomap, n_neighbors k in (5, 10, 20, 40), fitted once with 5 components (the coordinates are
nested, checked below), recording per k: kNN-graph components, CV R^2 (linear / kNN) and
trustworthiness at d = 2 and 3, Tenenbaum's residual variance 1 - corr^2(D_geodesic, D_embedding)
for d = 1..5 on ALL n(n-1)/2 pairs (no subsampling), and the Spearman correlation of geodesic and
embedding distances with true-state distances.
Supplementary k = 3, 4 (graph disconnected for at least one system; sklearn then silently
"completes" the graph) and k = 80, 160, 320 (short-circuit regime), metrics only, so the two
failure modes are measured rather than asserted. A connectivity scan covers k = 1..10.

t-SNE, 2-D, perplexity in (10, 30, 100), seed 0, PCA init (the shared wrapper): R^2,
trustworthiness, final KL. At perplexity 30, seeds 1 and 2 as well. With PCA init the seed only
enters the (randomised) PCA used for the initialisation, so the seeds are expected to agree; to
measure the run-to-run variability t-SNE is known for, the same three seeds are also run with
random init (identical settings otherwise). Procrustes disparities between seeds, the spread of
R^2 / trustworthiness / KL across seeds, and Spearman correlations of embedding distances with
true-state distances on 20,000 random pairs.

Out-of-sample: Isomap (best k) maps 1000 held-out TEST-clip pairs with model.transform; t-SNE has
no transform, so the only option is to refit on train + test, and we measure how much that moves
the training points.

Best k rule (fixed before the full run): among the main-grid k whose kNN graph is connected, the
k with the highest trustworthiness (k = 10) at the system's faithful dimension (spring 2: a disk;
pendulum 3: a cylinder); values within 0.001 of the best count as ties and the smallest such k
wins. R^2 is deliberately NOT used to choose k. NOTE: on these data the trustworthiness spread over
k = 5..20 is < 0.0003, below the tie tolerance, so the rule reduces to "smallest connected k" (5);
a strict argmax would pick k = 10 for both systems.

Note on disconnected graphs: sklearn >= 1.2 does not leave infinite geodesics; Isomap warns and
joins the components with their shortest inter-component edges, so a disconnected k still returns
an embedding. Its quality is what the supplementary k = 3, 4 measure.

Outputs: results/phase2/isomap_tsne/summary.json, results/phase2/isomap_tsne/embeddings_<system>.npz
         figures/phase2/isomap_tsne/{isomap,tsne}_{spring,pendulum}.png,
         figures/phase2/isomap_tsne/isomap_residual_variance.png, isomap_k_sensitivity.png
Usage:   python -I scripts/phase2_isomap_tsne.py                  (full run, ~11 min on 10 cores)
         python -I scripts/phase2_isomap_tsne.py --figures-only   (redraw from saved results)
"""
from __future__ import annotations

import json
import platform
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from scipy.linalg import orthogonal_procrustes  # noqa: E402
from scipy.spatial import procrustes  # noqa: E402
from scipy.spatial.distance import pdist, squareform  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor, kneighbors_graph  # noqa: E402

from src import embeddings as emb, evaluate as ev, plotting, settings as S  # noqa: E402
from src.data import get_info  # noqa: E402
from src.paths import FIGURES, RESULTS  # noqa: E402
from src.preprocess import (build_pairs, load_processed_frames, make_point_set,  # noqa: E402
                            sample_pair_index, states_mid)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OUT = RESULTS / "phase2" / "isomap_tsne"
FIG = FIGURES / "phase2" / "isomap_tsne"

ISOMAP_K = (5, 10, 20, 40)
ISOMAP_K_SUPP = (3, 4, 80, 160, 320)
CONNECTIVITY_SCAN = tuple(range(1, 11))
ISOMAP_NCOMP = 5
EVAL_DIMS = (2, 3)
RV_DIMS = (1, 2, 3, 4, 5)
TSNE_PERP = (10, 30, 100)
SEED_PERP = 30
TSNE_SEEDS = (0, 1, 2)
TRUST_K = 10
N_DIST_PAIRS = 20_000
N_TEST = 1000
D_FAITHFUL = {S.SPRING: 2, S.PENDULUM: 3}
BEST_K_TIE = 1e-3
ELBOW_TOL = 0.02          # elbow = smallest d with RV(d) - RV(d+1) < ELBOW_TOL
SHORTCUT_DIST = 0.5       # a kNN edge spanning > 0.5 in the physical coordinates counts as long
SHORT = {S.SPRING: "spring", S.PENDULUM: "pendulum"}
PRETTY = {S.SPRING: "spring-mass (random phase)", S.PENDULUM: "single pendulum"}
MOTION_COLORS = {"librating": "#1c7ed6", "rotating": "#e8590c"}


# --- physical quantities --------------------------------------------------------------------
def physical_coords(name: str, st: np.ndarray) -> np.ndarray:
    """Coordinates in which Euclidean distance is the 'true' state distance."""
    if name == S.SPRING:
        return np.column_stack([st[:, 0], st[:, 1] / get_info(name).params["omega"]])
    w0 = get_info(name).params["omega0_small_angle"]
    return np.column_stack([np.cos(st[:, 0]), np.sin(st[:, 0]), st[:, 1] / w0])


def rotating(name: str, st: np.ndarray) -> np.ndarray:
    """Pendulum: energy 0.5 omega^2 - w0^2 cos(theta) above the separatrix value w0^2 = 3g/2L."""
    w0sq = get_info(name).params["omega0_small_angle"] ** 2
    return 0.5 * st[:, 1] ** 2 - w0sq * np.cos(st[:, 0]) > w0sq


def color_specs(name: str, st: np.ndarray) -> list:
    specs = plotting.state_color_specs(name, st)
    if name == S.SPRING:
        amp = np.hypot(st[:, 0], st[:, 1] / get_info(name).params["omega"])
        specs.append(("amplitude sqrt(x² + (v/ω)²)", amp, "plasma"))
    else:
        specs.append(("motion type", rotating(name, st), "motion"))
    return specs


# --- metrics ---------------------------------------------------------------------------------
def residual_variance(D_geo: np.ndarray, Y: np.ndarray, dims=RV_DIMS) -> dict:
    """Tenenbaum et al. (2000): 1 - R^2 of geodesic vs embedding distances, over all pairs."""
    g = squareform(np.asarray(D_geo, dtype=np.float64), checks=False)
    return {d: float(1.0 - np.corrcoef(g, pdist(Y[:, :d]))[0, 1] ** 2) for d in dims}


def elbow(rv: dict) -> int:
    ds = sorted(rv)
    for d in ds[:-1]:
        if rv[d] - rv[d + 1] < ELBOW_TOL:
            return d
    return ds[-1]


def random_pairs(n: int, m: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, n, 3 * m), rng.integers(0, n, 3 * m)
    keep = i != j
    return i[keep][:m], j[keep][:m]


def dist_spearman(d_emb: np.ndarray, d_true: np.ndarray) -> dict:
    """Spearman of embedding vs true-state distances: all pairs and the closest quartile."""
    near = d_true <= np.quantile(d_true, 0.25)
    return {"all": float(spearmanr(d_emb, d_true)[0]),
            "closest_quartile": float(spearmanr(d_emb[near], d_true[near])[0])}


def pair_dists(Y: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(Y[i], np.float64) - np.asarray(Y[j], np.float64), axis=1)


def edge_lengths(X: np.ndarray, Z: np.ndarray, k: int) -> dict:
    """True-state length of the kNN graph's edges (a direct look for short-circuit edges)."""
    G = kneighbors_graph(X, n_neighbors=k, mode="connectivity").tocoo()
    L = np.linalg.norm(Z[G.row] - Z[G.col], axis=1)
    return {"median": float(np.median(L)), "q99": float(np.quantile(L, 0.99)), "max": float(L.max()),
            f"frac_gt_{SHORTCUT_DIST}": float((L > SHORTCUT_DIST).mean()),
            f"n_gt_{SHORTCUT_DIST}": int((L > SHORTCUT_DIST).sum()), "n_edges": int(len(L))}


def _r2(y, p):
    return 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def holdout_r2(Ytr, Ttr, Yte, Tte, labels) -> dict:
    """Fit on the training embedding, score on held-out points (same models as evaluate.r2_scores)."""
    mu, sd = Ytr.mean(0), Ytr.std(0) + 1e-12
    lin = _r2(Tte, LinearRegression().fit(Ytr, Ttr).predict(Yte))
    knn = _r2(Tte, KNeighborsRegressor(n_neighbors=10).fit((Ytr - mu) / sd, Ttr).predict((Yte - mu) / sd))
    return {"linear": {l: float(v) for l, v in zip(labels, lin)}, "linear_mean": float(lin.mean()),
            "knn": {l: float(v) for l, v in zip(labels, knn)}, "knn_mean": float(knn.mean())}


def tsne_random_init(X: np.ndarray, perplexity: float, seed: int) -> dict:
    """Same settings as embeddings.tsne except init='random' (used only for the seed study)."""
    model = TSNE(n_components=2, perplexity=perplexity, init="random", learning_rate="auto",
                 random_state=seed)
    Y = model.fit_transform(X)
    return {"embedding": Y, "kl_divergence": float(model.kl_divergence_), "n_iter": int(model.n_iter_)}


def align(B: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Rotate/reflect B onto A (orthogonal Procrustes, no rescaling), for display only."""
    R, _ = orthogonal_procrustes(B - B.mean(0), A - A.mean(0))
    return (B - B.mean(0)) @ R + A.mean(0)


def seed_variability(runs: dict, labels: list) -> dict:
    """runs: seed -> metrics dict with 'embedding', 'r2', 'trustworthiness', 'kl_divergence'."""
    seeds = sorted(runs)
    out = {"seeds": seeds, "procrustes_disparity": {}}
    for a in range(len(seeds)):
        for b in range(a + 1, len(seeds)):
            sa, sb = seeds[a], seeds[b]
            out["procrustes_disparity"][f"{sa}-{sb}"] = float(
                procrustes(runs[sa]["embedding"], runs[sb]["embedding"])[2])
    disp = list(out["procrustes_disparity"].values())
    out["procrustes_disparity_max"] = float(max(disp))
    out["max_abs_coord_diff_seed0_vs_others"] = {
        str(s): float(np.abs(runs[s]["embedding"] - runs[seeds[0]]["embedding"]).max()) for s in seeds[1:]}

    def spread(vals):
        v = np.array(vals, float)
        return {"min": float(v.min()), "max": float(v.max()), "range": float(v.max() - v.min()),
                "std": float(v.std(ddof=1))}
    for kind in ("linear", "knn"):
        out[f"r2_{kind}"] = {l: spread([runs[s]["r2"][kind][l] for s in seeds]) for l in labels}
        out[f"r2_{kind}_mean"] = spread([runs[s]["r2"][f"{kind}_mean"] for s in seeds])
    out["trustworthiness"] = spread([runs[s]["trustworthiness"] for s in seeds])
    out["kl_divergence"] = spread([runs[s]["kl_divergence"] for s in seeds])
    out["distance_spearman_all"] = spread([runs[s]["distance_spearman"]["all"] for s in seeds])
    return out


# --- one system -----------------------------------------------------------------------------
def run_system(name: str, timer: dict) -> tuple[dict, dict]:
    t0 = time.time()
    ps = make_point_set(name, S.MAIN_LAG, S.RES, S.N_POINTS, S.SEED)
    X, index, st = ps["X"], ps["index"], ps["states_mid"]
    T, labels = ev.state_targets(name, st)
    Z = physical_coords(name, st)
    pi, pj = random_pairs(len(X), N_DIST_PAIRS, S.SEED)
    dz = pair_dists(Z, pi, pj)
    _, uniq = np.unique(X, axis=0, return_index=True)
    res = {"n_points": int(len(X)), "n_features": int(X.shape[1]), "targets": labels,
           "n_duplicate_rows": int(len(X) - len(uniq)),
           "physical_coords_for_distances": ("(x, v/omega), omega = sqrt(80)" if name == S.SPRING else
                                             "(cos theta, sin theta, omega/omega0), omega0 = sqrt(3g/2L)")}
    if name == S.PENDULUM:
        res["fraction_points_rotating"] = float(rotating(name, st).mean())
    store = {"index": index, "states_mid": st}

    # pixel-space baseline for the distance correlation
    res["distance_spearman_pixel_space"] = dist_spearman(pair_dists(X, pi, pj), dz)

    # connectivity scan
    res["connectivity_scan"] = {str(k): emb.knn_graph_components(X, k) for k in CONNECTIVITY_SCAN}

    # --- Isomap ---
    def isomap_one(k):
        t = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = emb.isomap(X, ISOMAP_NCOMP, k)
        Y, D = r["embedding"], r["model"].dist_matrix_
        rv = residual_variance(D, Y)
        rec = {
            "n_graph_components": r["n_graph_components"],
            "sklearn_warnings": sorted({str(w.message) for w in caught
                                        if "connected components" in str(w.message)}),
            "reconstruction_error": r["reconstruction_error"],
            "r2": {str(d): ev.r2_scores(Y[:, :d], T, labels) for d in EVAL_DIMS},
            "trustworthiness": {str(d): ev.trustworthiness(X, Y[:, :d], TRUST_K) for d in EVAL_DIMS},
            "residual_variance": {str(d): v for d, v in rv.items()},
            "residual_variance_elbow_d": elbow(rv),
            "distance_spearman": {"geodesic": dist_spearman(np.asarray(D[pi, pj], np.float64), dz),
                                  **{f"embedding_d{d}": dist_spearman(pair_dists(Y[:, :d], pi, pj), dz)
                                     for d in EVAL_DIMS}},
            "knn_edge_state_length": edge_lengths(X, Z, k),
        }
        rec["seconds"] = time.time() - t
        return rec, r

    res["isomap"], models = {}, {}
    for k in ISOMAP_K:
        rec, r = isomap_one(k)
        res["isomap"][str(k)] = rec
        store[f"isomap_k{k}"] = r["embedding"]
        models[k] = r["model"]
        print(f"  isomap k={k}: comps={rec['n_graph_components']} "
              f"kNN R2 d2/d3={rec['r2']['2']['knn_mean']:.3f}/{rec['r2']['3']['knn_mean']:.3f} "
              f"T d2/d3={rec['trustworthiness']['2']:.4f}/{rec['trustworthiness']['3']:.4f} "
              f"elbow={rec['residual_variance_elbow_d']}", flush=True)
    res["isomap_supplementary"] = {}
    for k in ISOMAP_K_SUPP:
        rec, r = isomap_one(k)
        res["isomap_supplementary"][str(k)] = rec
        store[f"isomap_supp_k{k}"] = r["embedding"]
        print(f"  isomap (supp) k={k}: comps={rec['n_graph_components']} "
              f"kNN R2 d3={rec['r2']['3']['knn_mean']:.3f} T d3={rec['trustworthiness']['3']:.4f}", flush=True)
        del r
    timer[f"{name}_isomap"] = time.time() - t0

    # best k
    d_star = D_FAITHFUL[name]
    connected = [k for k in ISOMAP_K if res["isomap"][str(k)]["n_graph_components"] == 1]
    tw = {k: res["isomap"][str(k)]["trustworthiness"][str(d_star)] for k in connected}
    best_k = min(k for k in connected if tw[k] >= max(tw.values()) - BEST_K_TIE)
    knn_r2 = {k: res["isomap"][str(k)]["r2"][str(d_star)]["knn_mean"] for k in ISOMAP_K}
    lin_r2 = {k: res["isomap"][str(k)]["r2"][str(d_star)]["linear_mean"] for k in ISOMAP_K}
    res["isomap_best"] = {
        "k": best_k, "d_faithful": d_star,
        "rule": (f"among k in {ISOMAP_K} with a connected kNN graph, maximise trustworthiness (k={TRUST_K}) "
                 f"at d = {d_star}; values within {BEST_K_TIE} of the best are ties, smallest k wins; "
                 "R^2 is not used"),
        "connected_k": connected,
        "trustworthiness_at_d_faithful": {str(k): v for k, v in tw.items()},
        "sensitivity_over_main_k": {
            "knn_r2_mean_range": float(max(knn_r2.values()) - min(knn_r2.values())),
            "linear_r2_mean_range": float(max(lin_r2.values()) - min(lin_r2.values())),
            "trustworthiness_range": float(max(tw.values()) - min(tw.values())),
        },
    }
    best = models[best_k]
    Yb = store[f"isomap_k{best_k}"]

    # nesting check: separate 2- and 3-component fits vs the first columns of the 5-component fit
    nest = {}
    for d in EVAL_DIMS:
        Yd = emb.isomap(X, d, best_k)["embedding"]
        diff = [min(np.abs(Yd[:, c] - Yb[:, c]).max(), np.abs(Yd[:, c] + Yb[:, c]).max()) / Yb[:, c].std()
                for c in range(d)]
        nest[str(d)] = float(max(diff))
    res["isomap_nesting_check_max_rel_diff"] = nest

    # --- t-SNE ---
    t1 = time.time()

    def tsne_metrics(r):
        Y = r["embedding"]
        return {"r2": ev.r2_scores(Y, T, labels), "trustworthiness": ev.trustworthiness(X, Y, TRUST_K),
                "kl_divergence": r["kl_divergence"], "n_iter": r["n_iter"],
                "distance_spearman": dist_spearman(pair_dists(Y, pi, pj), dz)}

    res["tsne"] = {}
    pca_runs, rnd_runs = {}, {}
    for perp in TSNE_PERP:
        seeds = TSNE_SEEDS if perp == SEED_PERP else (0,)
        for seed in seeds:
            t = time.time()
            r = emb.tsne(X, 2, perp, seed)
            m = tsne_metrics(r)
            m["seconds"] = time.time() - t
            res["tsne"][f"perp{perp}_seed{seed}"] = m
            store[f"tsne_perp{perp}_seed{seed}"] = r["embedding"]
            if perp == SEED_PERP:
                pca_runs[seed] = {**m, "embedding": r["embedding"]}
            print(f"  tsne perp={perp} seed={seed}: kNN R2={m['r2']['knn_mean']:.3f} "
                  f"lin R2={m['r2']['linear_mean']:.3f} T={m['trustworthiness']:.4f} "
                  f"KL={m['kl_divergence']:.3f}", flush=True)
    res["tsne_random_init"] = {}
    for seed in TSNE_SEEDS:
        t = time.time()
        r = tsne_random_init(X, SEED_PERP, seed)
        m = tsne_metrics(r)
        m["seconds"] = time.time() - t
        res["tsne_random_init"][f"perp{SEED_PERP}_seed{seed}"] = m
        store[f"tsne_random_init_perp{SEED_PERP}_seed{seed}"] = r["embedding"]
        rnd_runs[seed] = {**m, "embedding": r["embedding"]}
        print(f"  tsne random init seed={seed}: kNN R2={m['r2']['knn_mean']:.3f} "
              f"T={m['trustworthiness']:.4f} KL={m['kl_divergence']:.3f}", flush=True)
    ref = {f"perp{p}_vs_perp{SEED_PERP}": float(procrustes(store[f"tsne_perp{SEED_PERP}_seed0"],
                                                          store[f"tsne_perp{p}_seed0"])[2])
           for p in TSNE_PERP if p != SEED_PERP}
    ref["pca_init_vs_random_init_seed0"] = float(procrustes(store[f"tsne_perp{SEED_PERP}_seed0"],
                                                            rnd_runs[0]["embedding"])[2])
    ref["tsne_vs_isomap_best_d2"] = float(procrustes(store[f"tsne_perp{SEED_PERP}_seed0"], Yb[:, :2])[2])
    res["tsne_seed_variability"] = {
        "perplexity": SEED_PERP,
        "pca_init (shared wrapper)": seed_variability(pca_runs, labels),
        "random_init (supplementary)": seed_variability(rnd_runs, labels),
        "reference_disparities": ref,
        "note": "scipy.spatial.procrustes disparity: 0 = identical up to translation/rotation/"
                "reflection/scale; ~1 = unrelated",
    }
    timer[f"{name}_tsne"] = time.time() - t1

    # --- distance-correlation comparison (also inside each record above) ---
    cmp = {"pixel_space": res["distance_spearman_pixel_space"]}
    bi = res["isomap"][str(best_k)]["distance_spearman"]
    cmp[f"isomap_k{best_k}_geodesic"] = bi["geodesic"]
    for d in EVAL_DIMS:
        cmp[f"isomap_k{best_k}_d{d}"] = bi[f"embedding_d{d}"]
    for key, m in res["tsne"].items():
        cmp[f"tsne_{key}"] = m["distance_spearman"]
    for key, m in res["tsne_random_init"].items():
        cmp[f"tsne_random_init_{key}"] = m["distance_spearman"]
    res["distance_spearman_comparison"] = {"n_pairs": int(len(pi)), "pair_seed": S.SEED, "values": cmp}

    # --- out-of-sample: held-out TEST clips ---
    t2 = time.time()
    frames = load_processed_frames(name, S.RES)
    idx_te = sample_pair_index(name, N_TEST, subset="test", split_seed=S.SPLIT_SEED, seed=S.SEED)
    X_te = build_pairs(frames, idx_te, S.MAIN_LAG)
    st_te = states_mid(name, idx_te, S.MAIN_LAG)
    T_te, _ = ev.state_targets(name, st_te)
    Y_te = best.transform(X_te)
    oos = {"n_test": int(len(X_te)), "isomap_k": best_k,
           "isomap_transform_test_r2": {str(d): holdout_r2(Yb[:, :d], T, Y_te[:, :d], T_te, labels)
                                        for d in EVAL_DIMS},
           "isomap_train_cv_r2_for_comparison": {str(d): res["isomap"][str(best_k)]["r2"][str(d)]
                                                 for d in EVAL_DIMS},
           "tsne_has_transform": bool(hasattr(TSNE(), "transform"))}
    rj = emb.tsne(np.vstack([X, X_te]), 2, SEED_PERP, 0)
    Yj = rj["embedding"]
    n = len(X)
    oos["tsne_refit_train_plus_test"] = {
        "perplexity": SEED_PERP, "seed": 0,
        "procrustes_disparity_train_rows_vs_train_only_fit": float(
            procrustes(store[f"tsne_perp{SEED_PERP}_seed0"], Yj[:n])[2]),
        "test_r2_fit_on_train_rows": holdout_r2(Yj[:n], T, Yj[n:], T_te, labels),
        "note": "transductive: the test frames shaped the embedding they are scored in",
    }
    store.update({"test_index": idx_te, "test_states_mid": st_te, f"isomap_k{best_k}_test_transform": Y_te,
                  f"tsne_perp{SEED_PERP}_seed0_joint_train_plus_test": Yj})
    res["out_of_sample"] = oos
    timer[f"{name}_out_of_sample"] = time.time() - t2
    print(f"  out-of-sample: isomap test kNN R2 d{d_star}="
          f"{oos['isomap_transform_test_r2'][str(d_star)]['knn_mean']:.3f}; t-SNE refit disparity="
          f"{oos['tsne_refit_train_plus_test']['procrustes_disparity_train_rows_vs_train_only_fit']:.4f}",
          flush=True)
    return res, store


# --- figures --------------------------------------------------------------------------------
def _panel(ax, Y, spec, title, xlabel, ylabel, s=3):
    label, c, cmap = spec
    if cmap == "motion":
        for flag, key in ((False, "librating"), (True, "rotating")):
            m = c == flag
            ax.scatter(Y[m, 0], Y[m, 1], s=s, c=MOTION_COLORS[key], linewidths=0, label=key)
        ax.legend(markerscale=4, loc="best", frameon=True)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    else:
        plotting.scatter(ax, Y, c, cmap=cmap, title=title, s=s, xlabel=xlabel, ylabel=ylabel)


def _panel3d(ax, Y, spec, title):
    label, c, cmap = spec
    if cmap == "motion":
        for flag, key in ((False, "librating"), (True, "rotating")):
            m = c == flag
            ax.scatter(Y[m, 0], Y[m, 1], Y[m, 2], s=2, c=MOTION_COLORS[key], linewidths=0, label=key)
        ax.legend(markerscale=4, loc="upper left")
    else:
        kw = {}
        if cmap == "coolwarm":
            mx = np.abs(c).max()
            kw = {"vmin": -mx, "vmax": mx}
        if cmap == "twilight":
            kw = {"vmin": -np.pi, "vmax": np.pi}
        sc = ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2], s=2, c=c, cmap=cmap, linewidths=0, **kw)
        plt.colorbar(sc, ax=ax, fraction=0.03, pad=0.16, shrink=0.6)
    ax.set_title(title)
    ax.set_xlabel("Isomap 1")
    ax.set_ylabel("Isomap 2")
    ax.set_zlabel("Isomap 3")
    ax.view_init(elev=22, azim=-60)


def fig_isomap(name: str, res: dict, store: dict):
    specs = color_specs(name, store["states_mid"])
    ncol, best_k = len(specs), res["isomap_best"]["k"]
    fig = plt.figure(figsize=(4.6 * ncol, 4.1 * (len(ISOMAP_K) + 1)))
    for row, k in enumerate(ISOMAP_K):
        rec = res["isomap"][str(k)]
        Y = store[f"isomap_k{k}"]
        for col, spec in enumerate(specs):
            ax = fig.add_subplot(len(ISOMAP_K) + 1, ncol, row * ncol + col + 1)
            head = f"k = {k}{' (best)' if k == best_k else ''}: colour = {spec[0]}"
            sub = (f"graph comps {rec['n_graph_components']}, T(2-D) {rec['trustworthiness']['2']:.4f}, "
                   f"kNN R² {rec['r2']['2']['knn_mean']:.3f}")
            _panel(ax, Y, spec, f"{head}\n{sub}", "Isomap 1", "Isomap 2")
    rec = res["isomap"][str(best_k)]
    Y = store[f"isomap_k{best_k}"]
    for col, spec in enumerate(specs):
        ax = fig.add_subplot(len(ISOMAP_K) + 1, ncol, len(ISOMAP_K) * ncol + col + 1, projection="3d")
        _panel3d(ax, Y, spec, f"3-D view, k = {best_k}: colour = {spec[0]}\n"
                              f"T(3-D) {rec['trustworthiness']['3']:.4f}, kNN R² {rec['r2']['3']['knn_mean']:.3f}")
    fig.suptitle(f"Isomap on {PRETTY[name]} frame pairs (lag {S.MAIN_LAG}, {res['n_points']} training pairs): "
                 f"2-D embeddings over n_neighbors k, and 3-D at the chosen k\n"
                 f"T = trustworthiness (10 NN); R² = 5-fold CV, mean over targets, midpoint-state labels",
                 y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / f"isomap_{SHORT[name]}.png", dpi=150)
    plt.close(fig)


def fig_tsne(name: str, res: dict, store: dict):
    specs = color_specs(name, store["states_mid"])
    ncol = max(len(specs), len(TSNE_SEEDS))
    nrow = len(TSNE_PERP) + 2
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 4.1 * nrow))
    for row, perp in enumerate(TSNE_PERP):
        m = res["tsne"][f"perp{perp}_seed0"]
        Y = store[f"tsne_perp{perp}_seed0"]
        for col in range(ncol):
            ax = axes[row, col]
            if col >= len(specs):
                ax.axis("off")
                continue
            spec = specs[col]
            sub = (f"T {m['trustworthiness']:.4f}, kNN R² {m['r2']['knn_mean']:.3f}, "
                   f"KL {m['kl_divergence']:.2f}")
            _panel(ax, Y, spec, f"perplexity {perp}, seed 0: colour = {spec[0]}\n{sub}", "t-SNE 1", "t-SNE 2")
    seed_spec = specs[0] if name == S.SPRING else specs[1]      # x for spring, omega for pendulum
    sv = res["tsne_seed_variability"]
    for row, (kind, prefix, title) in enumerate(
            (("pca_init (shared wrapper)", f"tsne_perp{SEED_PERP}_seed", "PCA init"),
             ("random_init (supplementary)", f"tsne_random_init_perp{SEED_PERP}_seed", "random init"))):
        A = store[f"{prefix}0"]
        for col, seed in enumerate(TSNE_SEEDS):
            ax = axes[len(TSNE_PERP) + row, col]
            Y = A if seed == 0 else align(store[f"{prefix}{seed}"], A)
            disp = "reference" if seed == 0 else \
                f"disparity vs seed 0: {sv[kind]['procrustes_disparity'][f'0-{seed}']:.2g}"
            _panel(ax, Y, seed_spec,
                   f"perplexity {SEED_PERP}, {title}, seed {seed}: colour = {seed_spec[0]}\n{disp}"
                   + ("" if seed == 0 else " (rotated onto seed 0)"), "t-SNE 1", "t-SNE 2")
        for col in range(len(TSNE_SEEDS), ncol):
            axes[len(TSNE_PERP) + row, col].axis("off")
    fig.suptitle(f"t-SNE (2-D) on {PRETTY[name]} frame pairs (lag {S.MAIN_LAG}, {res['n_points']} training "
                 f"pairs): perplexity sweep, then seed variability at perplexity {SEED_PERP}\n"
                 "T = trustworthiness (10 NN); R² = 5-fold CV kNN, mean over targets; "
                 "rows 4-5: Procrustes disparity (0 = same map)", y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / f"tsne_{SHORT[name]}.png", dpi=150)
    plt.close(fig)


K_COLORS = {5: "#1c7ed6", 10: "#2f9e44", 20: "#e8590c", 40: "#ae3ec9"}


def fig_residual_variance(results: dict):
    fig, axes = plt.subplots(1, len(results), figsize=(6.2 * len(results), 4.6))
    for ax, (name, res) in zip(np.atleast_1d(axes), results.items()):
        for k in ISOMAP_K_SUPP:
            rv = res["isomap_supplementary"][str(k)]["residual_variance"]
            comps = res["isomap_supplementary"][str(k)]["n_graph_components"]
            ax.plot(RV_DIMS, [rv[str(d)] for d in RV_DIMS], "--", color="#adb5bd", lw=1, zorder=1)
            ax.annotate(f"k={k}" + (f" ({comps} comps)" if comps > 1 else ""),
                        (RV_DIMS[-1], rv[str(RV_DIMS[-1])]), fontsize=7, color="#868e96",
                        xytext=(3, 0), textcoords="offset points", va="center")
        for k in ISOMAP_K:
            rec = res["isomap"][str(k)]
            rv = rec["residual_variance"]
            ax.plot(RV_DIMS, [rv[str(d)] for d in RV_DIMS], "-o", color=K_COLORS[k], ms=5,
                    label=f"k = {k}", zorder=3)
            e = rec["residual_variance_elbow_d"]
            ax.plot([e], [rv[str(e)]], "o", ms=12, mfc="none", mec="black", mew=1.2, zorder=4)
        ax.set_xticks(RV_DIMS)
        ax.set_xlim(0.8, RV_DIMS[-1] + 0.9)
        ax.set_xlabel("embedding dimension d")
        ax.set_ylabel("residual variance (log scale)")
        ax.set_yscale("log")
        ax.set_title(f"{PRETTY[name]}, lag {S.MAIN_LAG} (chosen k = {res['isomap_best']['k']})")
        handles, labs = ax.get_legend_handles_labels()
    handles += [Line2D([], [], ls="--", color="#adb5bd"),
                Line2D([], [], ls="", marker="o", ms=10, mfc="none", mec="black")]
    labs += [f"supplementary k {tuple(ISOMAP_K_SUPP)}", f"elbow (next d gains < {ELBOW_TOL})"]
    fig.legend(handles, labs, loc="lower center", ncol=len(labs), bbox_to_anchor=(0.5, -0.07), frameon=False)
    fig.suptitle("Isomap residual variance 1 − corr²(geodesic distances, d-D embedding distances) "
                 "(Tenenbaum et al. 2000),\nall n(n−1)/2 pairs of the 4000 training points")
    fig.tight_layout()
    fig.savefig(FIG / "isomap_residual_variance.png", dpi=150)
    plt.close(fig)


def fig_k_sensitivity(results: dict):
    fig, axes = plt.subplots(len(results), 3, figsize=(16, 4.4 * len(results)))
    for row, (name, res) in enumerate(results.items()):
        recs = {**{int(k): v for k, v in res["isomap_supplementary"].items()},
                **{int(k): v for k, v in res["isomap"].items()}}
        ks = sorted(recs)
        d_star = res["isomap_best"]["d_faithful"]
        disc = [k for k in ks if recs[k]["n_graph_components"] > 1]
        ax = axes[row, 0]
        for d, ls in ((2, ":"), (3, "-")):
            ax.plot(ks, [recs[k]["r2"][str(d)]["knn_mean"] for k in ks], ls, marker="o", color="#2f9e44",
                    label=f"kNN R², d={d}")
            ax.plot(ks, [recs[k]["r2"][str(d)]["linear_mean"] for k in ks], ls, marker="s", color="#1c7ed6",
                    label=f"linear R², d={d}")
        ax.set_ylabel("R² (mean over targets)")
        ax = axes[row, 1]
        for d, ls in ((2, ":"), (3, "-")):
            ax.plot(ks, [recs[k]["trustworthiness"][str(d)] for k in ks], ls, marker="o", color="#e8590c",
                    label=f"trustworthiness, d={d}")
        ax.set_ylabel("trustworthiness (10 NN)")
        ax = axes[row, 2]
        ax.plot(ks, [recs[k]["distance_spearman"]["geodesic"]["all"] for k in ks], "-o", color="#ae3ec9",
                label="geodesic vs true distance")
        ax.plot(ks, [recs[k]["distance_spearman"][f"embedding_d{d_star}"]["all"] for k in ks], "--s",
                color="#ae3ec9", label=f"{d_star}-D embedding vs true distance")
        ax.axhline(res["distance_spearman_pixel_space"]["all"], color="#868e96", lw=1, ls=":",
                   label="pixel distance vs true distance")
        ax.set_ylabel("Spearman correlation (20,000 pairs)")
        for col in range(3):
            ax = axes[row, col]
            ax.set_xscale("log")
            ax.set_xticks(ks)
            ax.set_xticklabels([str(k) for k in ks])
            ax.minorticks_off()
            ax.set_xlabel("n_neighbors k")
            for k in disc:
                ax.axvspan(k / 1.12, k * 1.12, color="#fa5252", alpha=0.15, lw=0)
            ax.axvline(res["isomap_best"]["k"], color="black", lw=0.8, ls="--")
            ax.set_title(f"{PRETTY[name]}" + (" (red band: kNN graph disconnected)" if disc and col == 0 else ""))
            ax.legend(fontsize=8)
    fig.suptitle("Isomap sensitivity to n_neighbors (main grid 5-40 plus supplementary 3, 4, 80, 160, 320); "
                 "dashed vertical line = chosen k")
    fig.tight_layout()
    fig.savefig(FIG / "isomap_k_sensitivity.png", dpi=150)
    plt.close(fig)


# --- main -----------------------------------------------------------------------------------
def figures_only():
    """Redraw every figure from summary.json and the saved embeddings (no recomputation)."""
    plotting.set_style()
    results = json.loads((OUT / "summary.json").read_text())["systems"]
    for name, res in results.items():
        with np.load(OUT / f"embeddings_{SHORT[name]}.npz", allow_pickle=False) as z:
            store = {k: z[k] for k in z.files}
        fig_isomap(name, res, store)
        fig_tsne(name, res, store)
    fig_residual_variance(results)
    fig_k_sensitivity(results)
    print("figures redrawn")


def main():
    if "--figures-only" in sys.argv:
        return figures_only()
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    plotting.set_style()
    timer, results = {}, {}
    for name in (S.SPRING, S.PENDULUM):
        print(f"== {name}", flush=True)
        res, store = run_system(name, timer)
        results[name] = res
        np.savez_compressed(OUT / f"embeddings_{SHORT[name]}.npz", **store)
        t = time.time()
        fig_isomap(name, res, store)
        fig_tsne(name, res, store)
        timer[f"{name}_figures"] = time.time() - t
    fig_residual_variance(results)
    fig_k_sensitivity(results)

    summary = {
        "description": "Phase 2 Isomap / t-SNE sweep at lag 8 (scripts/phase2_isomap_tsne.py)",
        "settings": {
            "systems": [S.SPRING, S.PENDULUM], "lag": S.MAIN_LAG, "res": S.RES, "n_points": S.N_POINTS,
            "seed": S.SEED, "split_seed": S.SPLIT_SEED, "labels": "states_mid (state at k + lag/2)",
            "isomap_k": ISOMAP_K, "isomap_k_supplementary": ISOMAP_K_SUPP, "isomap_n_components_fit": ISOMAP_NCOMP,
            "eval_dims": EVAL_DIMS, "residual_variance_dims": RV_DIMS,
            "residual_variance_pairs": "all n(n-1)/2 pairs (no subsampling)",
            "tsne_perplexities": TSNE_PERP, "tsne_seed_study": {"perplexity": SEED_PERP, "seeds": TSNE_SEEDS},
            "tsne_settings": "sklearn TSNE, 2-D, learning_rate='auto', max_iter default (1000), barnes_hut; "
                             "init='pca' (shared wrapper) and, for the seed study only, init='random'",
            "trustworthiness_k": TRUST_K, "r2": "evaluate.r2_scores: 5-fold CV (shuffle, seed 0), "
                                                 "LinearRegression and kNN(10) on standardised coords",
            "distance_pairs": N_DIST_PAIRS, "distance_metric": "Spearman rank correlation",
            "n_test_pairs_out_of_sample": N_TEST,
            "best_k_rule": res_rule(),
            "elbow_rule": f"smallest d with RV(d) - RV(d+1) < {ELBOW_TOL}",
            "shortcut_edge_threshold": f"kNN edge whose endpoints differ by > {SHORTCUT_DIST} in the physical "
                                       "coordinates used for distances",
        },
        "software": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                     "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__,
                     "platform": platform.platform()},
        "systems": results,
        "runtime_seconds": {**timer, "total": time.time() - t_start},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=_json_default))
    print(f"done in {time.time() - t_start:.0f} s")


def res_rule() -> str:
    return (f"among k in {ISOMAP_K} with a connected kNN graph, maximise trustworthiness ({TRUST_K} NN) at the "
            f"system's faithful dimension (spring 2, pendulum 3); within {BEST_K_TIE} = tie -> smallest k")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


if __name__ == "__main__":
    main()
