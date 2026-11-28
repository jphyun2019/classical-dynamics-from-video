"""Phase 4, sweep D: Gaussian pixel noise on the single pendulum.

What is varied. i.i.d. Gaussian noise with sigma = level * ROD_CONTRAST (0.47 gray levels on a 0-1
scale) is added to every pixel of every PROCESSED frame, for level in settings.SWEEP_NOISE. The frames
are already 32 x 32 block averages (4 x 4 blocks of the 128 x 128 render), so sigma is the noise AFTER
downsampling (equivalent to 4 sigma per raw pixel if raw-pixel noise were independent). Values are not
clipped to [0, 1]. Each frame gets its own noise once (src.robustness.add_pixel_noise), so a frame
used by two pairs carries the same noise in both, as in a real video.

Everything else is fixed: n = 4000 random training pairs (sampling seed 0), lag 8, Table II settings
(PCA d = 3; Isomap d = 3, k = 5; diffusion map d = 3, rule-B bandwidth recomputed on the noisy data,
top-r_k coordinates). Per level:
  * full_pendulum_metrics(noisy single_pendulum frames, dims=True): CV R^2 of theta / omega (linear
    and kNN), trustworthiness (k = 10, measured against the NOISY frame pairs, i.e. "does the
    embedding keep the neighborhoods of the data it was given"), TwoNN and MLE dimension of the noisy
    frame pairs.
  * small_angle_frequency(noisy single_pendulum_small frames): Hankel DMD (q = 20, Gavish-Donoho rank)
    dominant frequency vs the A^2-weighted exact value 5.3969 rad/s. The noisy frames are used both to
    fit the embedding and to build the clip trajectories.
  * neighbor diagnostics on the 4000 full-pendulum pairs: how much noise adds to squared distances
    (predicted 2 * 2048 * sigma^2), how strongly that term fluctuates, the rule-B epsilon of the noisy
    data, and the fraction of each point's clean 5 / 10 nearest neighbors that are still among its
    noisy 5 / 10 nearest neighbors.
Noise seeds: 1000 + i (full) and 2000 + i (small) for level index i. If the main sweep finishes in
under REPEAT_BUDGET_S, levels >= 0.05 are repeated with seeds 3000 + i and 4000 + i.

Diffusion-map coordinate guard (added to shared code after the first run, user-approved). The plain
top-r_k picker (src/diffusion_maps.select_coordinates) broke on the noisy small-angle set: at level 0.1
it chose a LOCALIZED eigenvector (psi_38, a spike concentrated on a handful of points), and at 0.2 it chose
pure-noise eigenvectors with r_k > 1 over psi_1 (r_1 = 1 by definition). The default picker is now
select_coordinates_guarded (skips eigenvectors with localization n sum p^4 / (sum p^2)^2 > 30, caps r_k at
1). Every run stores the guarded diffusion map under "dm" and the old picker (guard=False) under
"dm_before_guard", so the before/after can be shown.

Diagnostic (after the sweep): the 2-D small-angle embeddings that the DMD used are refitted (same frames,
pairs and settings, so identical) and scored by CV R^2 of theta and omega, so the DMD frequency's
robustness can be compared with the embedding's on the SAME data. PCA and Isomap: main noise seed. Diffusion
map: both seeds and both pickers, with r_k / lambda_k of psi_1..psi_10, the localization of the selected
eigenvectors and how many points hold 90 % of each one's squared mass.

Level 0 must reproduce Phases 2-3 (checked against results/phase2/comparison.json, results/phase3/
pendulum_small/summary.json and the Phase 1 dimension values); the script stops if it does not.

Outputs: results/phase4/sweep_noise/{summary.json, example_frames.npz}
         figures/phase4/sweep_noise/*.png

Usage:  python -I scripts/phase4_sweep_noise.py                     (full run, ~35 min)
        python -I scripts/phase4_sweep_noise.py --plot-only         (figures from summary.json)
        python -I scripts/phase4_sweep_noise.py --rerun-dm-guarded  (update a pre-guard summary.json:
            rerun only the diffusion map with the guard; the old results move to "dm_before_guard")
"""
from __future__ import annotations

import gc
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
from threadpoolctl import threadpool_limits  # noqa: E402

from src import data, evaluate, plotting, robustness, settings  # noqa: E402
from src import diffusion_maps as dmap  # noqa: E402
from src.linear import squared_distances  # noqa: E402
from src.paths import FIGURES, RESULTS  # noqa: E402
from src.intrinsic_dim import knn_distances, levina_bickel, twonn  # noqa: E402
from src.preprocess import dedupe, load_processed_frames, sample_pair_index, states_mid  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

FULL, SMALL, LAG = settings.PENDULUM, settings.PENDULUM_SMALL, settings.MAIN_LAG
LEVELS = tuple(float(v) for v in settings.SWEEP_NOISE)
CONTRAST = robustness.ROD_CONTRAST
N, SEED, RES = settings.N_POINTS, settings.SEED, settings.RES
DIM = 2 * RES * RES                       # 2048 numbers per frame pair
SEED_FULL, SEED_SMALL = 1000, 2000        # + level index; main sweep
SEED_FULL_2, SEED_SMALL_2 = 3000, 4000    # + level index; repeat of levels >= REPEAT_MIN_LEVEL
REPEAT_MIN_LEVEL = 0.05
REPEAT_BUDGET_S = 25 * 60
K_NEIGHBORS = (5, 10)                     # Isomap's k and the rule-B / trustworthiness k
METHODS = robustness.METHODS
NAMES = {"pca": "PCA", "isomap": "Isomap (k = 5)", "dm": "Diffusion map"}
COL = {"pca": "#495057", "isomap": "#1c7ed6", "dm": "#e8590c"}      # as in make_report_figures.py
MARK = {"pca": "o", "isomap": "s", "dm": "^"}
UNGUARDED = {"dm": {"guard": False}}       # emb_kw for the old (pre-guard) diffusion-map picker
R2_LOST = 0.5                             # "omega lost": kNN R^2 below this
R2_DROP = 0.05                            # "omega degraded": more than this below the clean value

# Level-0 references (Phases 1-3). Tolerances: R^2 and trustworthiness to 1e-3, frequency error to
# 1e-3 percentage points, dimensions to 0.01 (the Phase 1 values were quoted to 2 decimals).
PH2 = RESULTS / "phase2" / "comparison.json"
PH3 = RESULTS / "phase3" / "pendulum_small" / "summary.json"
DIM_REF = {"twonn": 2.13, "mle": {"5": 2.27, "10": 2.41, "20": 2.60}}   # Phase 1 / main-agent check
PH3_ORACLE_Q20 = ("hankel_dmd", "oracle", "20", "fundamental", "err_pct", "corrected")

OUT_RES = RESULTS / "phase4" / "sweep_noise"
OUT_FIG = FIGURES / "phase4" / "sweep_noise"


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


# --- neighbor diagnostics -----------------------------------------------------------------------------
def knn_sets(D2: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k nearest OTHER points of every row: (n, k), unordered."""
    D = D2.copy()
    np.fill_diagonal(D, np.inf)
    return np.argpartition(D, k, axis=1)[:, :k]


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Mean over rows of |a_i intersect b_i| / k."""
    k = a.shape[1]
    return float(np.mean([len(np.intersect1d(x, y, assume_unique=True)) for x, y in zip(a, b)]) / k)


def neighbor_diagnostics(X_noisy: np.ndarray, D2_clean: np.ndarray, nn_clean: dict, sigma: float, eps0: float) -> dict:
    D2 = squared_distances(X_noisy)
    off = ~np.eye(len(D2), dtype=bool)
    diff = D2 - D2_clean
    near = np.zeros_like(off)
    rows = np.repeat(np.arange(len(D2)), nn_clean[10].shape[1])
    near[rows, nn_clean[10].ravel()] = True                     # clean 10-NN pairs
    eps = dmap.knn_bandwidth(D2, k=settings.DM_KNN_BANDWIDTH)
    pred = 2 * DIM * sigma**2
    out = {"noise_sq_dist_predicted": pred,
           "noise_sq_dist_measured_mean": float(diff[off].mean()),
           "noise_sq_dist_measured_std_all_pairs": float(diff[off].std()),
           "noise_sq_dist_measured_std_clean_10nn_pairs": float(diff[near].std()),
           "rule_b_eps": eps, "rule_b_eps_over_eps0": eps / eps0,
           "rule_b_eps_predicted": eps0 + pred,
           "ratio_mean_offset_to_eps0": pred / eps0,
           "ratio_offset_std_10nn_to_eps0": float(diff[near].std()) / eps0}
    for k in K_NEIGHBORS:
        out[f"knn{k}_overlap_with_clean"] = overlap(nn_clean[k], knn_sets(D2, k))
    out["knn_overlap_chance"] = {str(k): k / (len(D2) - 1) for k in K_NEIGHBORS}
    del D2, diff
    return out


# --- one noise level --------------------------------------------------------------------------------
def run_level(i: int, level: float, rep: int, frames_full, frames_small, clean: dict, example_idx) -> dict:
    sigma = level * CONTRAST
    s_full = (SEED_FULL if rep == 1 else SEED_FULL_2) + i
    s_small = (SEED_SMALL if rep == 1 else SEED_SMALL_2) + i
    out = {"level": level, "sigma": sigma, "replicate": rep, "noise_seed_full": s_full, "noise_seed_small": s_small}
    t0 = time.time()

    noisy = robustness.add_pixel_noise(frames_full, level, seed=s_full)
    c, k = example_idx
    example = np.stack([noisy[c, k], noisy[c, k + LAG]])
    if clean is not None:
        X_noisy, _ = robustness.pair_set(FULL, noisy, N, SEED)
        out["neighbors"] = neighbor_diagnostics(X_noisy, clean["D2"], clean["nn"], sigma, clean["eps0"])
        del X_noisy
        gc.collect()
        nb = out["neighbors"]
        log(f"  level {level:g} rep {rep}: noise term {nb['noise_sq_dist_predicted']:.3f} (measured "
            f"{nb['noise_sq_dist_measured_mean']:.3f}), eps {nb['rule_b_eps']:.3f}, ratio "
            f"{nb['ratio_mean_offset_to_eps0']:.3g}, 10-NN overlap {nb['knn10_overlap_with_clean']:.3f}")
    t = time.time()
    out["full"] = robustness.full_pendulum_metrics(noisy, n=N, seed=SEED, dims=True)
    out["full"]["dm_before_guard"] = robustness.full_pendulum_metrics(noisy, n=N, seed=SEED, methods=("dm",),
                                                                      emb_kw=UNGUARDED)["dm"]
    del noisy
    gc.collect()
    f = out["full"]
    log(f"  full pendulum done in {time.time() - t:.0f} s; TwoNN {f['dimension']['twonn']:.2f}, "
        f"MLE10 {f['dimension']['mle'][10]:.2f}")
    for m in METHODS:
        r = f[m]
        log(f"    {m:6s} omega R2 lin {r['omega_linear']:.3f} kNN {r['omega_knn']:.3f} | theta kNN "
            f"{r['theta_knn']:.3f} | trust {r['trustworthiness']:.4f}"
            + (f" | eps {r['info']['eps']:.3f} psi {r['info']['selected_eigenvectors']}" if m == "dm" else "")
            + (f" | graph comps {r['knn_graph_components']}" if m == "isomap" else ""))

    t = time.time()
    noisy = robustness.add_pixel_noise(frames_small, level, seed=s_small)
    out["small"] = robustness.small_angle_frequency(noisy, n=N, seed=SEED)
    out["small"]["dm_before_guard"] = robustness.small_angle_frequency(noisy, n=N, seed=SEED, methods=("dm",),
                                                                       emb_kw=UNGUARDED)["dm"]
    del noisy
    gc.collect()
    s = out["small"]
    log(f"  small-angle done in {time.time() - t:.0f} s: " + ", ".join(
        f"{m} {s[m]['err_pct']:+.3f} % (rank {s[m]['rank']})" if s[m]["err_pct"] is not None
        else f"{m} no oscillatory mode" for m in METHODS))
    out["time_s"] = time.time() - t0
    return out, example


# --- level-0 check -----------------------------------------------------------------------------------
def reference_check(run0: dict) -> dict:
    ph2 = json.load(open(PH2))["pendulum"]["methods"]
    ph3 = json.load(open(PH3))
    key2 = {"pca": "PCA", "isomap": "Isomap", "dm": "Diffusion map"}
    key3 = {"pca": "pca2", "isomap": "isomap2", "dm": "dm2"}
    rows = []
    for m in METHODS:
        r2 = ph2[key2[m]]["r2_d3"]
        exp = {"omega_linear": r2["linear"]["omega"], "omega_knn": r2["knn"]["omega"],
               "theta_knn": 0.5 * (r2["knn"]["sin theta"] + r2["knn"]["cos theta"]),
               "trustworthiness": ph2[key2[m]]["trustworthiness_d3"]}
        for q, v in exp.items():
            rows.append((f"{m}.{q}", v, run0["full"][m][q], 1e-3))
        e3 = ph3["hankel_dmd"][key3[m]]["20"]["fundamental"]["err_pct"]["corrected"]
        rows.append((f"{m}.freq_err_pct", e3, run0["small"][m]["err_pct"], 1e-3))
    rows.append(("dm.selected_eigenvectors", [1, 2, 5], run0["full"]["dm"]["info"]["selected_eigenvectors"], 0))
    d = run0["full"]["dimension"]
    rows.append(("twonn", DIM_REF["twonn"], d["twonn"], 0.01))
    for k in (5, 10, 20):
        rows.append((f"mle{k}", DIM_REF["mle"][str(k)], d["mle"].get(k, d["mle"].get(str(k))), 0.01))
    out, ok = [], True
    for name, exp, got, tol in rows:
        good = (exp == got) if isinstance(exp, list) else (got is not None and abs(got - exp) <= tol)
        ok &= bool(good)
        out.append({"quantity": name, "expected": exp, "got": got, "tol": tol, "pass": bool(good)})
        log(f"  check {name:28s} expected {exp} got {got} {'ok' if good else 'MISMATCH'}")
    return {"pass": ok, "rows": out}


# --- tables for plotting -------------------------------------------------------------------------------
def table(runs: list, rep: int) -> dict:
    rs = sorted([r for r in runs if r["replicate"] == rep and "full" in r], key=lambda r: r["level"])
    t = {"level": [r["level"] for r in rs], "sigma": [r["sigma"] for r in rs]}
    for m in METHODS:
        for q in ("omega_linear", "omega_knn", "theta_knn", "theta_linear", "trustworthiness"):
            t[f"{m}.{q}"] = [r["full"][m][q] for r in rs]
        t[f"{m}.freq_err_pct"] = [r["small"][m]["err_pct"] for r in rs]
        t[f"{m}.freq_omega"] = [r["small"][m]["omega"] for r in rs]
        t[f"{m}.dmd_rank"] = [r["small"][m]["rank"] for r in rs]
    t["dm.eps_full"] = [r["full"]["dm"]["info"]["eps"] for r in rs]
    t["dm.eps_small"] = [r["small"]["dm"]["info"]["eps"] for r in rs]
    t["dm.r_selected_small"] = [r["small"]["dm"]["info"]["r_selected"] for r in rs]
    t["dm.lambda_selected_small"] = [r["small"]["dm"]["info"]["lambda_selected"] for r in rs]
    t["dm.lambda_selected_full"] = [r["full"]["dm"]["info"]["lambda_selected"] for r in rs]
    t["dm.selected_eigenvectors_full"] = [r["full"]["dm"]["info"]["selected_eigenvectors"] for r in rs]
    t["dm.selected_eigenvectors_small"] = [r["small"]["dm"]["info"]["selected_eigenvectors"] for r in rs]
    if rs and all("dm_before_guard" in r["full"] and "dm_before_guard" in r["small"] for r in rs):
        b = "dm_before_guard"
        for q in ("omega_linear", "omega_knn", "theta_knn", "theta_linear", "trustworthiness"):
            t[f"{b}.{q}"] = [r["full"][b][q] for r in rs]
        t[f"{b}.freq_err_pct"] = [r["small"][b]["err_pct"] for r in rs]
        t[f"{b}.freq_omega"] = [r["small"][b]["omega"] for r in rs]
        t[f"{b}.dmd_rank"] = [r["small"][b]["rank"] for r in rs]
        t[f"{b}.selected_eigenvectors_full"] = [r["full"][b]["info"]["selected_eigenvectors"] for r in rs]
        t[f"{b}.selected_eigenvectors_small"] = [r["small"][b]["info"]["selected_eigenvectors"] for r in rs]
    t["isomap.knn_graph_components"] = [r["full"]["isomap"]["knn_graph_components"] for r in rs]
    t["twonn"] = [r["full"]["dimension"]["twonn"] for r in rs]
    for k in (5, 10, 20):
        t[f"mle{k}"] = [r["full"]["dimension"]["mle"][k] if k in r["full"]["dimension"]["mle"]
                        else r["full"]["dimension"]["mle"][str(k)] for r in rs]
    if all("neighbors" in r for r in rs):
        for q in ("noise_sq_dist_predicted", "noise_sq_dist_measured_mean",
                  "noise_sq_dist_measured_std_clean_10nn_pairs", "rule_b_eps", "rule_b_eps_predicted",
                  "rule_b_eps_over_eps0", "ratio_mean_offset_to_eps0", "ratio_offset_std_10nn_to_eps0",
                  "knn5_overlap_with_clean", "knn10_overlap_with_clean"):
            t[q] = [r["neighbors"][q] for r in rs]
    return t


def mass_points(v: np.ndarray, frac: float = 0.9) -> int:
    """How many points hold `frac` of the squared mass of a centered vector (spike: few; wave: many)."""
    p2 = np.sort((v - v.mean()) ** 2)[::-1]
    return int(np.searchsorted(np.cumsum(p2) / p2.sum(), frac) + 1)


def r2_pick(r: dict) -> dict:
    return {"theta_linear": r["linear"]["theta"], "theta_knn": r["knn"]["theta"],
            "omega_linear": r["linear"]["omega"], "omega_knn": r["knn"]["omega"]}


def dm_quality(X: np.ndarray, T: np.ndarray, guard: bool) -> dict:
    """2-D small-angle diffusion map (guarded or old picker): R^2 plus what was picked and why."""
    e = robustness.fit_embedder("dm", robustness.D_SMALL, X, guard=guard)
    out = r2_pick(evaluate.r2_scores(e.Y_train, T, ["theta", "omega"], n_neighbors=10, seed=SEED))
    psi = e.dm["psi"][:, 1:1 + len(e.r)]
    loc = dmap.localization(psi)
    out.update({"guard": guard, "selected_eigenvectors": (e.selected + 1).tolist(), "eps": e.dm["eps"],
                "r_selected": e.r[e.selected].tolist(), "lambda_selected": e.dm["lam"][1:][e.selected].tolist(),
                "localization_selected": loc[e.selected].tolist(),
                "points_for_90pct_mass_selected": [mass_points(psi[:, j]) for j in e.selected],
                "points_for_50pct_mass_selected": [mass_points(psi[:, j], 0.5) for j in e.selected],
                "top1_mass_share_selected": [float(np.max((psi[:, j] - psi[:, j].mean()) ** 2)
                                                   / ((psi[:, j] - psi[:, j].mean()) ** 2).sum()) for j in e.selected],
                "r_psi1_to_psi10": e.r[:10].tolist(), "lambda_psi1_to_psi10": e.dm["lam"][1:11].tolist(),
                "localization_psi1_to_psi10": loc[:10].tolist(), "n_r_above_1": int((e.r > 1).sum()),
                "guard_info": e.guard_info})
    return out


def small_embedding_quality(frames_small, runs, methods=METHODS) -> list:
    """Diagnostic: how well the 2-D small-angle embeddings themselves track (theta, omega) under noise.

    Same noisy frames (each run's small-angle noise seed), same 4000 pairs and same fits as
    small_angle_frequency, so these are the embeddings the DMD frequencies came from. Targets: theta
    itself (|theta| <= 20 deg) and omega at the pair midpoint; 5-fold CV R^2, linear and kNN (k = 10).
    PCA and Isomap: main noise seed only. Diffusion map: every run, with the guarded picker ("dm") and
    the old one ("dm_before_guard"); see dm_quality for what is recorded.
    """
    index = sample_pair_index(SMALL, N, seed=SEED)
    T = states_mid(SMALL, index, LAG)[:, :2]
    rows = []
    for run in runs:
        t = time.time()
        level, rep = run["level"], run["replicate"]
        noisy = robustness.add_pixel_noise(frames_small, level, seed=run["noise_seed_small"])
        X, idx = robustness.pair_set(SMALL, noisy, N, SEED)
        del noisy
        gc.collect()
        assert np.array_equal(idx, index)
        row = {"level": level, "replicate": rep, "noise_seed_small": run["noise_seed_small"]}
        for m in methods:
            if m == "dm":
                row["dm"] = dm_quality(X, T, guard=True)
                row["dm_before_guard"] = dm_quality(X, T, guard=False)
            elif rep == 1:
                e = robustness.fit_embedder(m, robustness.D_SMALL, X)
                row[m] = r2_pick(evaluate.r2_scores(e.Y_train, T, ["theta", "omega"], n_neighbors=10, seed=SEED))
        rows.append(row)
        msg = "; ".join(f"{m} th {row[m]['theta_knn']:.3f} om {row[m]['omega_knn']:.3f}"
                        for m in ("pca", "isomap", "dm", "dm_before_guard") if m in row)
        for m in ("dm", "dm_before_guard"):
            if m in row:
                msg += (f" | {m} psi {row[m]['selected_eigenvectors']} loc "
                        f"{np.round(row[m]['localization_selected'], 1).tolist()} m90 {row[m]['points_for_90pct_mass_selected']}"
                        f" r {np.round(row[m]['r_selected'], 3).tolist()}")
        log(f"  small-angle embedding R2, level {level:g} seed {rep} ({time.time() - t:.0f} s): {msg}")
    return rows


def small_quality_table(rows: list) -> dict:
    """Tables for plotting: main seed (all methods, both pickers) and seed 2 (diffusion map)."""
    main = sorted([r for r in rows if r["replicate"] == 1], key=lambda r: r["level"])
    rep2 = sorted([r for r in rows if r["replicate"] == 2], key=lambda r: r["level"])
    qs = ("theta_linear", "theta_knn", "omega_linear", "omega_knn")
    tab = {"level": [r["level"] for r in main]}
    for m in METHODS + ("dm_before_guard",):
        if all(m in r for r in main):
            for q in qs:
                tab[f"{m}.{q}"] = [r[m][q] for r in main]
    for m in ("dm", "dm_before_guard"):
        tab[f"{m}.selected_eigenvectors"] = [r[m]["selected_eigenvectors"] for r in main]
        tab[f"{m}.localization_selected"] = [r[m]["localization_selected"] for r in main]
        tab[f"{m}.points_for_90pct_mass_selected"] = [r[m]["points_for_90pct_mass_selected"] for r in main]
    tab["seed2_level"] = [r["level"] for r in rep2]
    for m in ("dm", "dm_before_guard"):
        for q in qs:
            tab[f"seed2_{m}.{q}"] = [r[m][q] for r in rep2]
        tab[f"seed2_{m}.selected_eigenvectors"] = [r[m]["selected_eigenvectors"] for r in rep2]
    eps0_s = main[0]["dm"]["eps"]
    tab["eps0_small"] = eps0_s
    tab["ratio_mean_offset_to_eps0_small"] = [2 * DIM * (l * CONTRAST) ** 2 / eps0_s for l in tab["level"]]
    tab["dm.eps_over_eps0_small"] = [r["dm"]["eps"] / eps0_s for r in main]
    return tab


def breakdown(main: dict) -> dict:
    """First tested level at which each method's omega is degraded / lost (see R2_LOST, R2_DROP)."""
    out = {"definitions": {
        "omega_knn_lost": f"first level with kNN R^2(omega) < {R2_LOST}",
        "omega_knn_degraded": f"first level with kNN R^2(omega) more than {R2_DROP} below its level-0 value",
        "omega_linear_degraded": f"first level with linear R^2(omega) more than {R2_DROP} below its level-0 value",
        "note": "levels are discrete, so the true threshold lies between the previous tested level and this one"}}
    lv = main["level"]
    for m in METHODS:
        res = {}
        for q, rule in (("omega_knn_lost", lambda v, v0: v < R2_LOST),
                        ("omega_knn_degraded", lambda v, v0: v < v0 - R2_DROP),
                        ("omega_linear_degraded", lambda v, v0: v < v0 - R2_DROP)):
            vals = main[f"{m}.{'omega_linear' if 'linear' in q else 'omega_knn'}"]
            hit = [l for l, v in zip(lv, vals) if rule(v, vals[0])]
            res[q] = hit[0] if hit else None
        out[m] = res
    return out


# --- figures -------------------------------------------------------------------------------------------
def xaxis(ax, levels, ratio=None, bottom=True):
    x = np.arange(len(levels))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l:g}" for l in levels])
    ax.set_xlim(-0.4, len(levels) - 0.6)
    if bottom:
        ax.set_xlabel("noise level σ / rod contrast\n(levels roughly log-spaced, not to scale)")
    if ratio is not None:
        top = ax.secondary_xaxis("top")
        top.set_xticks(x)
        top.set_xticklabels(["0" if r == 0 else f"{r:.2g}" for r in ratio], fontsize=7.5, color="0.35")
        top.set_xlabel("noise term 2·2048·σ² ÷ clean ε₀", fontsize=8, color="0.35")
        top.tick_params(axis="x", colors="0.35", length=2)
    return x


def plot_reps(ax, main, rep2, key, m, label=True):
    x = np.arange(len(main["level"]))
    y = np.array([np.nan if v is None else v for v in main[key]], dtype=float)
    ax.plot(x, y, "-", marker=MARK[m], color=COL[m], ms=5, lw=1.6, label=NAMES[m] if label else None)
    if rep2 and rep2["level"]:
        x2 = np.array([main["level"].index(l) for l in rep2["level"]]) + 0.12
        y2 = np.array([np.nan if v is None else v for v in rep2[key]], dtype=float)
        ax.plot(x2, y2, linestyle="none", marker=MARK[m], mfc="white", mec=COL[m], ms=5, mew=1.3)


def rep_legend_handle():
    return plt.Line2D([], [], linestyle="none", marker="o", mfc="white", mec="0.3", ms=5, mew=1.3,
                      label="2nd noise seed (levels ≥ 0.05)")


BEFORE_COL = "#f4a582"
BEFORE_LABEL = "Diffusion map, old picker (before the guard)"


def _arr(v):
    return np.array([np.nan if u is None else u for u in v], dtype=float)


def before_differs(tabs, key: str) -> bool:
    """Does the old diffusion-map picker give a different value anywhere (either seed)?"""
    for tab in tabs:
        if not tab or f"dm_before_guard.{key}" not in tab:
            continue
        for u, v in zip(tab[f"dm.{key}"], tab[f"dm_before_guard.{key}"]):
            if (u is None) != (v is None) or (u is not None and abs(u - v) > 1e-12):
                return True
    return False


def plot_before(ax, main, rep2, key, absval=False):
    f = (lambda a: np.abs(a)) if absval else (lambda a: a)       # noqa: E731
    x = np.arange(len(main["level"]))
    ax.plot(x, f(_arr(main[f"dm_before_guard.{key}"])), ":", marker=MARK["dm"], mfc="white", mec=BEFORE_COL,
            color=BEFORE_COL, ms=5, lw=1.6, mew=1.3, label=BEFORE_LABEL)
    if rep2 and rep2["level"] and f"dm_before_guard.{key}" in rep2:
        x2 = np.array([main["level"].index(l) for l in rep2["level"]]) + 0.12
        ax.plot(x2, f(_arr(rep2[f"dm_before_guard.{key}"])), linestyle="none", marker=MARK["dm"], mfc="white",
                mec=BEFORE_COL, ms=5, mew=1.3)


def before_handle():
    return plt.Line2D([], [], linestyle=":", marker=MARK["dm"], mfc="white", mec=BEFORE_COL, color=BEFORE_COL,
                      ms=5, lw=1.6, mew=1.3)


def guard_note(fig, changed: bool, where: str):
    txt = ("Light dotted line: the diffusion map with the old coordinate picker, before the Phase 4 guard."
           if changed else
           f"Diffusion map: the Phase 4 coordinate guard picks the same eigenvectors as the old picker at every "
           f"level and seed {where}, so its numbers are unchanged.")
    fig.text(0.5, 0.003, txt, ha="center", va="bottom", fontsize=8, color="0.3")


def fig_examples(ex: np.ndarray, levels, summary):
    n = len(levels)
    fig, axes = plt.subplots(2, n, figsize=(1.9 * n, 4.4))
    for j, l in enumerate(levels):
        for r in range(2):
            ax = axes[r, j]
            ax.imshow(np.clip(ex[j, r], 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_color("0.55")
                s.set_linewidth(0.8)
        axes[0, j].set_title(f"level {l:g}\nσ = {l * CONTRAST:.3f}", fontsize=10)
    axes[0, 0].set_ylabel("frame k", fontsize=10)
    axes[1, 0].set_ylabel(f"frame k + {LAG}", fontsize=10)
    e = summary["example_pair"]
    fig.suptitle("What the noise levels look like: one data point (a pair of 32×32 frames, 8 steps apart)",
                 fontsize=12, y=0.995)
    fig.text(0.5, 0.005,
             f"Full pendulum, clip {e['clip']}, k = {e['k']} (θ = {e['theta_mid']:+.2f} rad, ω = {e['omega_mid']:+.2f} rad/s at the midpoint). "
             f"σ = level × rod contrast ({CONTRAST}) on a 0–1 gray scale, added independently to every pixel\n"
             "AFTER the 4×4 block average (128×128 → 32×32). Display clipped to [0, 1]; the data are not clipped.",
             ha="center", va="bottom", fontsize=8, color="0.3")
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(OUT_FIG / "example_frames.png")
    plt.close(fig)


def fig_r2(main, rep2):
    lv = main["level"]
    ratio = main.get("ratio_mean_offset_to_eps0")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    panels = (("omega_linear", "ω: linear R²\n(is ω a straight-line function of the 3 coordinates?)"),
              ("omega_knn", "ω: kNN R²\n(is ω readable at all, even through a curve?)"),
              ("theta_knn", "θ: kNN R² (mean of sin θ, cos θ)\n(is the angle readable?)"))
    for ax, (q, title) in zip(axes, panels):
        xaxis(ax, lv, ratio)
        ax.axhline(1, color="k", lw=0.9, ls="--")
        ax.axhline(0, color="0.5", lw=0.7)
        for m in METHODS:
            plot_reps(ax, main, rep2, f"{m}.{q}", m)
        if before_differs((main, rep2), q):
            plot_before(ax, main, rep2, q)
        ax.set_title(title, fontsize=10.5)
        ax.text(0.98, 1.0, "perfect = 1", transform=ax.get_yaxis_transform(), fontsize=7.5, color="0.2",
                va="bottom", ha="right")
        ax.text(0.98, -0.01, "no information = 0", transform=ax.get_yaxis_transform(), fontsize=7.5,
                color="0.4", va="top", ha="right")
    axes[0].set_ylabel("5-fold cross-validated R²")
    axes[0].set_ylim(-0.1, 1.08)
    changed = any(before_differs((main, rep2), q) for q, _ in panels)
    h = [l for l in axes[1].get_lines() if l.get_label() in [NAMES[m] for m in METHODS]]
    lab = [l.get_label() for l in h]
    h, lab = h + [rep_legend_handle()], lab + ["2nd noise seed (levels ≥ 0.05)"]
    if changed:
        h, lab = h + [before_handle()], lab + [BEFORE_LABEL]
    axes[1].legend(h, lab, loc="lower left", fontsize=8.5)
    fig.suptitle("Full pendulum, 3-D embeddings of 4000 noisy frame pairs: how much of the true state survives the noise",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    guard_note(fig, changed, "on the full pendulum")
    fig.savefig(OUT_FIG / "r2_vs_noise.png")
    plt.close(fig)


def fig_trust(main, rep2):
    lv = main["level"]
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    xaxis(ax, lv, main.get("ratio_mean_offset_to_eps0"))
    ax.axhline(1, color="k", lw=0.9, ls="--")
    ax.text(0.98, 1.0005, "perfect = 1 (every embedding neighbor is a true input neighbor)",
            transform=ax.get_yaxis_transform(), fontsize=7.5, va="bottom", ha="right")
    for m in METHODS:
        plot_reps(ax, main, rep2, f"{m}.trustworthiness", m)
    changed = before_differs((main, rep2), "trustworthiness")
    if changed:
        plot_before(ax, main, rep2, "trustworthiness")
    lo = min(v for m in METHODS for v in main[f"{m}.trustworthiness"] + (rep2[f"{m}.trustworthiness"] if rep2 else []))
    ax.set_ylabel("trustworthiness (k = 10)  [zoomed: not from 0]")
    ax.set_ylim(min(lo - 0.01, 0.95), 1.007)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h + [rep_legend_handle()], lab + ["2nd noise seed (levels ≥ 0.05)"], loc="lower left", fontsize=8.5)
    ax.set_title("Trustworthiness of each 3-D embedding vs pixel noise\n"
                 "(measured against the NOISY frame pairs the method was given)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    if not changed:
        fig.text(0.5, 0.003, "Diffusion map: the Phase 4 coordinate guard changes no pick on the full pendulum,\n"
                 "so its numbers are unchanged.", ha="center", va="bottom", fontsize=8, color="0.3")
    fig.savefig(OUT_FIG / "trustworthiness_vs_noise.png")
    plt.close(fig)


def fig_dims(main, rep2, model=None):
    lv = main["level"]
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    x = xaxis(ax, lv, main.get("ratio_mean_offset_to_eps0"))
    ax.axhline(2, color="k", lw=0.9, ls="--")
    ax.text(0.98, 2, "true dimension 2 (θ, ω)", transform=ax.get_yaxis_transform(), fontsize=8, va="bottom",
            ha="right")
    spec = (("twonn", "TwoNN", "#2f9e44", "D", "-"), ("mle10", "MLE (k = 10)", "#ae3ec9", "o", "-"),
            ("mle5", "MLE (k = 5)", "#ae3ec9", "", ":"), ("mle20", "MLE (k = 20)", "#ae3ec9", "", "--"))
    for key, lab, col, mk, ls in spec:
        ax.plot(x, main[key], ls, marker=mk or None, color=col, ms=5, lw=1.6 if mk else 1.0,
                alpha=1 if mk else 0.6, label=lab)
        if rep2 and rep2["level"] and mk:
            x2 = np.array([lv.index(l) for l in rep2["level"]]) + 0.12
            ax.plot(x2, rep2[key], linestyle="none", marker=mk, mfc="white", mec=col, ms=5, mew=1.3)
    if model is not None:
        for key, col in (("twonn", "#2f9e44"), ("mle10", "#ae3ec9")):
            ax.plot(x, model[key], linestyle="none", marker="_", color=col, ms=16, mew=2.2)
    ax.set_yscale("log")
    ax.set_ylabel("estimated intrinsic dimension (log scale)")
    h, lab = ax.get_legend_handles_labels()
    extra_h, extra_l = [rep_legend_handle()], ["2nd noise seed (levels ≥ 0.05)"]
    if model is not None:
        extra_h.append(plt.Line2D([], [], linestyle="none", marker="_", color="0.3", ms=16, mew=2.2))
        extra_l.append("model: clean distances + constant 2·2048·σ² (TwoNN, MLE k = 10);\n"
                       "matches to ~1 % up to 0.05, an upper bound beyond\n(there the noise also reorders neighbors)")
    ax.legend(h + extra_h, lab + extra_l, loc="upper left", fontsize=8)
    ax.set_title("Intrinsic dimension of the 4000 noisy frame pairs\n(good = stays at the dashed line)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "dimension_vs_noise.png")
    plt.close(fig)


def fig_freq(main, rep2, oracle_err):
    lv = main["level"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    xaxis(ax, lv)
    ax.axhline(0, color="k", lw=0.9, ls="--")
    ax.axhline(oracle_err, color="0.45", lw=0.9, ls=":")
    ax.text(0.3, -0.005, "exact (A²-weighted mean, 5.3969 rad/s)", transform=ax.get_yaxis_transform(),
            fontsize=7.5, va="top")
    ax.text(0.01, oracle_err, f"Phase 3 oracle (true θ, ω as coordinates): {oracle_err:+.2f} %",
            transform=ax.get_yaxis_transform(), fontsize=7.5, va="top", color="0.35")
    for m in METHODS:
        plot_reps(ax, main, rep2, f"{m}.freq_err_pct", m)
    changed = before_differs((main, rep2), "freq_err_pct")
    keys = [f"{m}.freq_err_pct" for m in METHODS] + (["dm_before_guard.freq_err_pct"] if changed else [])
    if changed:
        plot_before(ax, main, rep2, "freq_err_pct")
    allv = [v for k in keys for v in main[k] + (rep2[k] if rep2 else []) if v is not None]
    if allv and max(abs(v) for v in allv) > 2:
        ax.set_yscale("symlog", linthresh=0.5)
        ax.set_ylabel("frequency error (%)  [symlog: linear within ±0.5 %]")
    else:
        ax.set_ylabel("frequency error (%)")
        top = max(abs(v) for v in allv + [abs(oracle_err)])
        ax.set_ylim(-1.35 * top, 1.35 * top)
    y0 = ax.get_ylim()[0]
    n_none = 0
    for key, col in [(f"{m}.freq_err_pct", COL[m]) for m in METHODS] + \
            ([("dm_before_guard.freq_err_pct", BEFORE_COL)] if changed else []):
        for tab, dx in ((main, 0.0), (rep2, 0.12)):     # mark levels where DMD found no oscillatory mode
            if not tab or not tab["level"]:
                continue
            for l, v in zip(tab["level"], tab[key]):
                if v is None:
                    ax.plot(lv.index(l) + dx, y0 * 0.9, "x", color=col, ms=8, mew=2)
                    n_none += 1
    h, lab = ax.get_legend_handles_labels()
    h, lab = h + [rep_legend_handle()], lab + ["2nd noise seed (levels ≥ 0.05)"]
    if n_none:
        h.append(plt.Line2D([], [], linestyle="none", marker="x", color="0.3", ms=8, mew=2))
        lab.append("no oscillatory DMD mode found (colored by method)")
    ax.legend(h, lab, loc="upper left", fontsize=8)
    ax.set_title("Small-angle pendulum: dominant Hankel-DMD frequency (q = 20)\n"
                 "of each 2-D embedding vs pixel noise (good = on the dashed line)", fontsize=10.5)
    ax = axes[1]
    xaxis(ax, lv)
    for m in METHODS:
        plot_reps(ax, main, rep2, f"{m}.dmd_rank", m)
    if before_differs((main, rep2), "dmd_rank"):
        plot_before(ax, main, rep2, "dmd_rank")
    ax.set_ylabel("DMD rank kept (Gavish–Donoho, incl. constant)")
    ax.set_title("How many DMD modes the noise-aware\nrank rule keeps (of q·d + 1 = 41)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "frequency_error_vs_noise.png")
    plt.close(fig)


def fig_explain(main, rep2, eps0, small=None):
    lv = main["level"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    x = xaxis(ax, lv)
    xs = x[1:]
    ax.axhline(eps0, color="k", lw=0.9, ls="--")
    ax.text(0.99, eps0, f"full set: clean ε₀ = {eps0:.2f}\n(median sq. distance to 10th neighbor)",
            transform=ax.get_yaxis_transform(), fontsize=7.5, va="top", ha="right")
    ax.plot(xs, main["noise_sq_dist_predicted"][1:], "-", color="#c92a2a", lw=1.6,
            label="noise term 2·2048·σ² (predicted mean)")
    ax.plot(xs, main["noise_sq_dist_measured_mean"][1:], "o", color="#c92a2a", mfc="white", ms=6,
            label="noise term, measured (mean over all pairs)")
    ax.plot(xs, main["noise_sq_dist_measured_std_clean_10nn_pairs"][1:], "-", marker="v", color="#f08c00",
            lw=1.4, label="its spread (std) between true 10-NN pairs")
    ax.plot(x, main["rule_b_eps"], "-", marker="s", color=COL["dm"], lw=1.4,
            label="rule-B ε of the noisy data (≈ ε₀ + noise term)")
    if small is not None:
        e0s = small["eps0_small"]
        ax.axhline(e0s, color="0.45", lw=0.9, ls="-.")
        ax.text(0.99, e0s, f"small-angle set: clean ε₀ = {e0s:.3f}", transform=ax.get_yaxis_transform(),
                fontsize=7.5, va="top", ha="right", color="0.35")
        ax.plot(x, main["dm.eps_small"], ":", marker="s", mfc="white", color=COL["dm"], lw=1.2,
                label="rule-B ε, small-angle set")
    ax.set_yscale("log")
    ax.set_ylabel("squared distance (log scale)")
    ax.legend(loc="upper left", fontsize=7.5)
    ax.set_title("Squared-distance scales vs noise. A constant offset does not reorder\n"
                 "neighbors (its spread does), but it inflates the rule-B ε", fontsize=10.5)
    ax = axes[1]
    xaxis(ax, lv, main["ratio_mean_offset_to_eps0"])
    for k, col, mk in ((5, COL["isomap"], "s"), (10, "#2f9e44", "o")):
        ax.plot(x, main[f"knn{k}_overlap_with_clean"], "-", marker=mk, color=col, ms=5, lw=1.6,
                label=f"{k} nearest neighbors" + (" (Isomap's graph)" if k == 5 else " (rule B, trustworthiness)"))
    ax.axhline(1, color="k", lw=0.9, ls="--")
    ax.axhline(10 / (N - 1), color="0.5", lw=0.7, ls=":")
    ax.text(0.01, 10 / (N - 1), "chance ≈ 0.003", transform=ax.get_yaxis_transform(), fontsize=7.5,
            va="bottom", color="0.4")
    ax.set_ylim(-0.03, 1.05)
    ax.set_ylabel("fraction of clean neighbors still neighbors")
    ax.legend(loc="center left", fontsize=8.5)
    ax.set_title("Full pendulum: are the noisy nearest neighbors still the true ones?\n"
                 "(1 = same neighbors as without noise)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "breakdown_explained.png")
    plt.close(fig)


def fig_small(small, main, rep2):
    """Small-angle set: embedding quality (R^2 of the 2-D embeddings) next to the DMD frequency error."""
    tab = small["table"]
    lv = tab["level"]
    has_before = "dm_before_guard.theta_knn" in tab
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9))
    for ax, q, title in ((axes[0], "theta_knn", "θ: kNN R² of the 2-D embedding"),
                         (axes[1], "omega_knn", "ω: kNN R² of the 2-D embedding")):
        x = xaxis(ax, lv, tab["ratio_mean_offset_to_eps0_small"])
        ax.axhline(1, color="k", lw=0.9, ls="--")
        ax.axhline(0, color="0.5", lw=0.7)
        for m in METHODS:
            ax.plot(x, tab[f"{m}.{q}"], "-", marker=MARK[m], color=COL[m], ms=5, lw=1.6, label=NAMES[m])
        x2 = np.array([lv.index(l) for l in tab.get("seed2_level", [])]) + 0.12
        if len(x2):
            ax.plot(x2, tab[f"seed2_dm.{q}"], linestyle="none", marker=MARK["dm"], mfc="white", mec=COL["dm"],
                    ms=5, mew=1.3)
        if has_before:
            ax.plot(x, tab[f"dm_before_guard.{q}"], ":", marker=MARK["dm"], mfc="white", mec=BEFORE_COL,
                    color=BEFORE_COL, ms=5, lw=1.6, mew=1.3, label=BEFORE_LABEL)
            if len(x2):
                ax.plot(x2, tab[f"seed2_dm_before_guard.{q}"], linestyle="none", marker=MARK["dm"], mfc="white",
                        mec=BEFORE_COL, ms=5, mew=1.3)
        ax.set_ylim(-0.2, 1.08)
        ax.set_ylabel("5-fold cross-validated R²")
        ax.set_title(title + "\n(perfect = 1; top axis: noise term ÷ small-set ε₀)", fontsize=10.5)
        ax.text(0.98, 1.0, "perfect = 1", transform=ax.get_yaxis_transform(), fontsize=7.5, va="bottom", ha="right")
    h, lab = axes[0].get_legend_handles_labels()
    axes[0].legend(h + [rep_legend_handle()], lab + ["2nd noise seed (diffusion map only here)"], loc="lower left",
                   fontsize=7.5)
    axes[1].annotate("PCA-2 never holds ω here (PC1 ≈ θ, PC2 ≈ θ²,\nPhase 3), yet its DMD frequency is fine:\n"
                     "the 20 delays supply the velocity",
                     (1.6, tab["pca.omega_knn"][2]), xytext=(0, 10), textcoords="offset points", ha="center",
                     fontsize=7.5, color=COL["pca"])
    ax = axes[2]
    x = xaxis(ax, lv)
    ax.axhline(0, color="k", lw=0.9, ls="--")
    series = [(f"{m}.freq_err_pct", COL[m], "-", NAMES[m], MARK[m]) for m in METHODS]
    if has_before and "dm_before_guard.freq_err_pct" in main:
        series.append(("dm_before_guard.freq_err_pct", BEFORE_COL, ":", BEFORE_LABEL, MARK["dm"]))
    n_none = 0
    for key, col, ls, lab_, mk in series:
        hollow = key.startswith("dm_before")
        ax.plot(x, np.abs(_arr(main[key])), ls, marker=mk, color=col, ms=5, lw=1.6,
                mfc="white" if hollow else col, mec=col, mew=1.3, label=lab_)
        if rep2 and rep2["level"]:
            xr = np.array([lv.index(l) for l in rep2["level"]]) + 0.12
            ax.plot(xr, np.abs(_arr(rep2[key])), linestyle="none", marker=mk, mfc="white", mec=col, ms=5, mew=1.3)
        for tb, dx in ((main, 0.0), (rep2, 0.12)):
            if not tb or not tb["level"]:
                continue
            for l, v in zip(tb["level"], tb[key]):
                if v is None:
                    ax.plot(lv.index(l) + dx, 0.012, "x", color=col, ms=8, mew=2)
                    n_none += 1
    if n_none:
        ax.plot([], [], linestyle="none", marker="x", color="0.3", ms=8, mew=2, label="no oscillatory DMD mode")
    ax.set_ylabel("|frequency error| (%)")
    ax.set_ylim(0, None)
    ax.legend(loc="upper left", fontsize=7.5)
    ax.set_title("Same embeddings → Hankel DMD (q = 20):\n|dominant frequency error| (good = 0)", fontsize=10.5)
    fig.suptitle("Small-angle pendulum: does the DMD frequency survive longer than the embedding it is computed from?",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    if has_before:
        fig.text(0.5, 0.003, "Light dotted line: the diffusion map with the old coordinate picker (before the Phase 4 "
                 "guard). Hollow markers: 2nd noise seed.", ha="center", va="bottom", fontsize=8, color="0.3")
    fig.savefig(OUT_FIG / "small_angle_embedding_vs_noise.png")
    plt.close(fig)


def make_figures(summary: dict):
    plotting.set_style()
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    main, rep2 = summary["table_main"], summary.get("table_seed2") or None
    ex = np.load(OUT_RES / "example_frames.npz", allow_pickle=False)["frames"]
    fig_examples(ex, main["level"], summary)
    fig_r2(main, rep2)
    fig_trust(main, rep2)
    fig_dims(main, rep2, summary.get("dimension_offset_model"))
    fig_freq(main, rep2, summary["oracle_freq_err_pct_phase3"])
    small = summary.get("small_angle_embedding_quality")
    fig_explain(main, rep2, summary["eps0_full"], small["table"] if small else None)
    if small:
        fig_small(small, main, rep2)
    log(f"figures written to {OUT_FIG}")


def offset_model(frames_full, levels) -> dict:
    """Do the dimension estimates react to the noise OFFSET alone?

    Take the clean full-pendulum pairs' 20 nearest-neighbor distances r_j, replace r_j^2 by
    r_j^2 + 2 * 2048 * sigma^2 (a constant added to every squared distance keeps the neighbor order,
    so the sorted lists stay valid) and recompute TwoNN and MLE. Result: it matches the measured values
    to about 1 % up to level 0.05, so there the inflation comes from distance ratios being compressed
    towards 1. Beyond that it is an UPPER bound (TwoNN 43.7 vs 39.8 measured at 0.1, 164 vs 94 at 0.2):
    the noise also starts to reorder neighbors, which the constant offset cannot do.
    Also stores the median clean squared distances to the 1st, 2nd and 10th neighbor (TwoNN uses the
    1st and 2nd, so it feels the offset first).
    """
    X, _ = robustness.pair_set(FULL, frames_full, N, SEED)
    Xu, _, _ = dedupe(X)
    dist = knn_distances(Xu, 20)
    out = {"description": offset_model.__doc__,
           "clean_median_sq_dist": {f"nn{j}": float(np.median(dist[:, j - 1] ** 2)) for j in (1, 2, 10)},
           "level": list(levels), "twonn": [], "mle5": [], "mle10": [], "mle20": []}
    for level in levels:
        d = np.sqrt(dist**2 + 2 * DIM * (level * CONTRAST) ** 2)
        out["twonn"].append(twonn(dist=d)["dimension"])
        for k in (5, 10, 20):
            out[f"mle{k}"].append(levina_bickel(dist=d, k=k)["dimension"])
    log("offset-only model: TwoNN " + ", ".join(f"{v:.2f}" for v in out["twonn"]) + "; MLE10 "
        + ", ".join(f"{v:.2f}" for v in out["mle10"]) + f"; clean median r^2 {out['clean_median_sq_dist']}")
    return out


def run_small_diagnostic(summary: dict):
    frames_small = load_processed_frames(SMALL, RES)
    t = time.time()
    rows = small_embedding_quality(frames_small, summary["runs"])
    summary["small_angle_embedding_quality"] = {"description": small_embedding_quality.__doc__, "rows": rows,
                                                "table": small_quality_table(rows), "time_s": time.time() - t}
    with open(OUT_RES / "summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=jsonable)


GUARD_NOTE = ("Diffusion-map coordinate guard (Phase 4, user-approved; src/diffusion_maps.select_coordinates_guarded): "
              "skips eigenvectors with localization n*sum(p^4)/(sum p^2)^2 > 30 and caps r_k at 1. 'dm' = guarded "
              "picker (the default now); 'dm_before_guard' = the old top-r_k picker (guard=False), kept for the "
              "before/after comparison. PCA and Isomap are unaffected.")
OFFSET_NOTE = ("Offset-only dimension model (dimension_offset_model): matches the measured TwoNN / MLE to about 1 % "
               "up to level 0.05; beyond that it is an upper bound (TwoNN 43.7 vs 39.8 measured at 0.1, 164 vs 94 at "
               "0.2), because the noise also starts to reorder neighbors, which a constant offset cannot do.")


def old_picker_note(rows: list) -> str:
    """What the old picker chose on the noisy small-angle set, from the measured localization."""
    parts = []
    for r in sorted(rows, key=lambda r: (r["level"], r["replicate"])):
        b = r.get("dm_before_guard")
        if b is None or r["level"] < 0.1:
            continue
        desc = ", ".join(f"psi_{j} (localization {k:.0f}, i.e. n/localization = {N / k:.0f} effective points; "
                         f"{t1:.0%} of its squared mass on one point, 50 % on {m5}, 90 % on {m9}; r = {rr:.3f}, "
                         f"lambda = {lam:.4f})"
                         for j, k, t1, m5, m9, rr, lam in zip(
                             b["selected_eigenvectors"], b["localization_selected"], b["top1_mass_share_selected"],
                             b["points_for_50pct_mass_selected"], b["points_for_90pct_mass_selected"],
                             b["r_selected"], b["lambda_selected"]))
        parts.append(f"level {r['level']:g} seed {r['replicate']}: {desc}")
    return ("Old picker on the noisy small-angle set (localization: smooth wave ~1.5, Gaussian noise ~3, spike on m "
            "of n points ~n/m): " + "; ".join(parts) + ". So at 0.1 it picked localized spikes (half the mass on a "
            "handful of points, plus a diffuse tail), not pure noise; at 0.2 its picks are noise-like vectors "
            "(localization ~3, mass spread over ~1750 points, r_k > 1).")


def write_summary(summary: dict):
    summary["table_main"] = table(summary["runs"], 1)
    summary["table_seed2"] = table(summary["runs"], 2)
    summary["breakdown_levels"] = breakdown(summary["table_main"])
    with open(OUT_RES / "summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=jsonable)


def rerun_dm_guarded(summary: dict):
    """Update a pre-guard summary.json: rerun only the diffusion map (guarded) for every run.

    The stored results move to "dm_before_guard" (they came from the old picker, which guard=False
    reproduces; checked below on the small-angle embeddings). Level 0 must come out bit-identical.
    """
    t0 = time.time()
    frames_full = load_processed_frames(FULL, RES)
    frames_small = load_processed_frames(SMALL, RES)
    for run in summary["runs"]:
        t = time.time()
        level = run["level"]
        for part in ("full", "small"):
            if "dm_before_guard" not in run[part]:
                run[part]["dm_before_guard"] = run[part]["dm"]
        if run["full"]["dm"]["info"].get("guard") is True and run["small"]["dm"]["info"].get("guard") is True:
            log(f"level {level:g} seed {run['replicate']}: already guarded, skipped")   # resumable
            continue
        noisy = robustness.add_pixel_noise(frames_full, level, seed=run["noise_seed_full"])
        run["full"]["dm"] = robustness.full_pendulum_metrics(noisy, n=N, seed=SEED, methods=("dm",))["dm"]
        del noisy
        gc.collect()
        noisy = robustness.add_pixel_noise(frames_small, level, seed=run["noise_seed_small"])
        run["small"]["dm"] = robustness.small_angle_frequency(noisy, n=N, seed=SEED, methods=("dm",))["dm"]
        del noisy
        gc.collect()
        f, b, sm, sb = run["full"]["dm"], run["full"]["dm_before_guard"], run["small"]["dm"], run["small"]["dm_before_guard"]
        fmt = lambda v: "none" if v is None else f"{v:+.3f} %"   # noqa: E731
        log(f"level {level:g} seed {run['replicate']} ({time.time() - t:.0f} s): FULL psi "
            f"{b['info']['selected_eigenvectors']} -> {f['info']['selected_eigenvectors']}, omega kNN "
            f"{b['omega_knn']:.3f} -> {f['omega_knn']:.3f}, lin {b['omega_linear']:.3f} -> {f['omega_linear']:.3f}, "
            f"theta kNN {b['theta_knn']:.3f} -> {f['theta_knn']:.3f} | SMALL psi {sb['info']['selected_eigenvectors']} "
            f"-> {sm['info']['selected_eigenvectors']}, freq {fmt(sb['err_pct'])} -> {fmt(sm['err_pct'])}, "
            f"rank {sb['rank']} -> {sm['rank']}")
        write_summary(summary)

    # level 0 must not change at all
    run0 = next(r for r in summary["runs"] if r["level"] == 0.0)
    rows = []
    for part, keys in (("full", ("omega_linear", "omega_knn", "theta_knn", "theta_linear", "trustworthiness")),
                       ("small", ("omega", "err_pct", "rank"))):
        a, b = run0[part]["dm"], run0[part]["dm_before_guard"]
        for q in keys:
            rows.append({"quantity": f"{part}.{q}", "before": b[q], "after": a[q], "identical": a[q] == b[q]})
        rows.append({"quantity": f"{part}.selected", "before": b["info"]["selected_eigenvectors"],
                     "after": a["info"]["selected_eigenvectors"],
                     "identical": a["info"]["selected_eigenvectors"] == b["info"]["selected_eigenvectors"]})
    check = {"level0_bit_identical": all(r["identical"] for r in rows), "level0_rows": rows}
    log(f"level 0 bit-identical with the guard: {check['level0_bit_identical']}")
    summary["reference_check"] = reference_check(run0)

    # small-angle embedding diagnostic: diffusion map with both pickers, both seeds
    t = time.time()
    old = summary.get("small_angle_embedding_quality", {})
    old_rows = {r["level"]: r for r in old.get("rows", []) if r.get("replicate", 1) == 1}
    new_rows = small_embedding_quality(frames_small, summary["runs"], methods=("dm",))
    same = []
    for r in new_rows:
        o = old_rows.get(r["level"]) if r["replicate"] == 1 else None
        if o is None:
            continue
        for m in ("pca", "isomap"):
            r[m] = o[m]
        prev = o.get("dm_before_guard_original", o["dm"] if "guard" not in o["dm"] else None)
        if prev is not None:                    # the stored pre-guard fit vs guard=False now
            r["dm_before_guard_original"] = prev
            same.append(all(abs(prev[q] - r["dm_before_guard"][q]) < 1e-12 for q in
                            ("theta_linear", "theta_knn", "omega_linear", "omega_knn"))
                        and prev["selected_eigenvectors"] == r["dm_before_guard"]["selected_eigenvectors"])
        if "psi1_psi2_diagnostic" in o.get("dm", {}):
            r["dm_psi1_psi2_diagnostic"] = o["dm"]["psi1_psi2_diagnostic"]
        elif "dm_psi1_psi2_diagnostic" in o:
            r["dm_psi1_psi2_diagnostic"] = o["dm_psi1_psi2_diagnostic"]
    check["guard_false_reproduces_stored_pre_guard_embeddings"] = bool(same) and all(same)
    log(f"guard=False reproduces the stored pre-guard small-angle embeddings: {check['guard_false_reproduces_stored_pre_guard_embeddings']}")
    summary["small_angle_embedding_quality"] = {"description": small_embedding_quality.__doc__, "rows": new_rows,
                                                "table": small_quality_table(new_rows),
                                                "time_s_pca_isomap_original": old.get("time_s"),
                                                "time_s_dm_rerun": time.time() - t}
    summary["guard_check"] = check
    if "dimension_offset_model" in summary:
        summary["dimension_offset_model"]["description"] = offset_model.__doc__
    keep = [n for n in summary["notes"] if not n.startswith(("Diffusion-map coordinate guard", "Old picker",
                                                             "Offset-only dimension model"))]
    summary["notes"] = keep + [GUARD_NOTE, old_picker_note(new_rows), OFFSET_NOTE]
    summary["settings"]["methods"] = summary["settings"]["methods"].replace("top-r_k;", "top-r_k with the guard "
                                                                            "(select_coordinates_guarded);")
    summary["guard_rerun_s"] = time.time() - t0
    write_summary(summary)
    log(f"guarded rerun done in {time.time() - t0:.0f} s")


# --- main ----------------------------------------------------------------------------------------------
def main():
    threadpool_limits(limits=3)
    t_start = time.time()
    OUT_RES.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    if "--plot-only" in sys.argv:
        make_figures(json.load(open(OUT_RES / "summary.json")))
        return
    if "--offset-model" in sys.argv:              # add the offset-only dimension model to summary.json
        summary = json.load(open(OUT_RES / "summary.json"))
        summary["dimension_offset_model"] = offset_model(load_processed_frames(FULL, RES), LEVELS)
        with open(OUT_RES / "summary.json", "w") as f:
            json.dump(summary, f, indent=1, default=jsonable)
        make_figures(summary)
        return
    if "--rerun-dm-guarded" in sys.argv:          # update a pre-guard summary.json (diffusion map only)
        summary = json.load(open(OUT_RES / "summary.json"))
        rerun_dm_guarded(summary)
        make_figures(summary)
        return
    if "--small-diagnostic" in sys.argv:          # add the diagnostic to an existing summary.json
        summary = json.load(open(OUT_RES / "summary.json"))
        run_small_diagnostic(summary)
        make_figures(summary)
        log(f"small-angle diagnostic done in {time.time() - t_start:.0f} s")
        return

    frames_full = load_processed_frames(FULL, RES)
    frames_small = load_processed_frames(SMALL, RES)
    log(f"frames: {FULL} {frames_full.shape}, {SMALL} {frames_small.shape}")

    # clean neighbor structure (for the noise diagnostics)
    X_clean, index = robustness.pair_set(FULL, frames_full, N, SEED)
    D2_clean = squared_distances(X_clean)
    eps0 = dmap.knn_bandwidth(D2_clean, k=settings.DM_KNN_BANDWIDTH)
    clean = {"D2": D2_clean, "nn": {k: knn_sets(D2_clean, k) for k in K_NEIGHBORS}, "eps0": eps0}
    del X_clean
    # example data point: the pair whose |omega| is closest to the 75th percentile (visible motion)
    S = states_mid(FULL, index, LAG)
    aw = np.abs(S[:, 1])
    j = int(np.argmin(np.abs(aw - np.quantile(aw, 0.75))))
    example_idx = (int(index[j, 0]), int(index[j, 1]))
    log(f"clean rule-B eps0 = {eps0:.4f}; example pair clip {example_idx[0]} k {example_idx[1]}")

    ph3 = json.load(open(PH3))
    oracle = ph3
    for key in PH3_ORACLE_Q20:
        oracle = oracle[key]
    summary = {
        "description": "Phase 4 sweep D: i.i.d. Gaussian pixel noise on the processed 32x32 frames (single pendulum)",
        "settings": {"levels": LEVELS, "rod_contrast": CONTRAST, "sigma": [l * CONTRAST for l in LEVELS],
                     "n": N, "sampling_seed": SEED, "lag": LAG, "res": RES, "pair_dim": DIM,
                     "noise_seeds_main": {"full": f"{SEED_FULL} + level index", "small": f"{SEED_SMALL} + level index"},
                     "noise_seeds_repeat": {"full": f"{SEED_FULL_2} + level index", "small": f"{SEED_SMALL_2} + level index",
                                            "levels": f">= {REPEAT_MIN_LEVEL}, only if the main sweep took < {REPEAT_BUDGET_S} s"},
                     "methods": "Table II: PCA d=3; Isomap d=3 k=5; diffusion map d=3 rule-B eps (recomputed on noisy data), top-r_k with the guard (select_coordinates_guarded); small-angle d=2, Hankel q=20, Gavish-Donoho rank",
                     "blas_threads": 3},
        "notes": [
            "Noise is added to the 32x32 block-averaged frames, i.e. sigma is the noise AFTER downsampling "
            "(4x4 blocks; independent raw-pixel noise of 4 sigma would average down to sigma). Values are not clipped.",
            "Trustworthiness is measured against the NOISY frame pairs (the input each method was given), not against "
            "the clean frames or the true state.",
            "Dimension estimates (TwoNN, Levina-Bickel MLE) are computed on the noisy 2048-D frame pairs themselves.",
            "The rule-B bandwidth is recomputed on the noisy data at every level, so it adapts to the noise; "
            "its value is table_*['dm.eps_full'] (full pendulum) and ['dm.eps_small'] (small-angle set).",
            "ratio_mean_offset_to_eps0 = 2 * 2048 * sigma^2 / eps0, eps0 = clean rule-B eps of the full-pendulum pairs.",
            GUARD_NOTE, OFFSET_NOTE,
            "A constant offset added to every squared distance does not reorder neighbors by itself; what reorders them is "
            "its spread (noise_sq_dist_measured_std_clean_10nn_pairs). The offset does compress distance RATIOS "
            "(dimension estimators) and inflates the adaptive diffusion-map bandwidth.",
        ],
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__},
        "eps0_full": eps0,
        "example_pair": {"clip": example_idx[0], "k": example_idx[1], "theta_mid": float(S[j, 0]),
                         "omega_mid": float(S[j, 1]),
                         "frames_file": "example_frames.npz (frames[level index, 0 = frame k / 1 = frame k+8]; "
                                        "regenerate with add_pixel_noise(frames, level, seed=1000 + level index))"},
        "oracle_freq_err_pct_phase3": oracle,
        "runs": [],
    }

    def save():
        summary["table_main"] = table(summary["runs"], 1)
        summary["table_seed2"] = table(summary["runs"], 2)
        if summary["table_main"]["level"] and summary["table_main"]["level"][0] == 0.0:
            summary["breakdown_levels"] = breakdown(summary["table_main"])
        summary["runtime_s"] = time.time() - t_start
        with open(OUT_RES / "summary.json", "w") as f:
            json.dump(summary, f, indent=1, default=jsonable)

    examples = []
    for i, level in enumerate(LEVELS):
        log(f"level {level:g} (sigma {level * CONTRAST:.4f}), main noise seed")
        run, ex = run_level(i, level, 1, frames_full, frames_small, clean, example_idx)
        summary["runs"].append(run)
        examples.append(ex)
        np.savez(OUT_RES / "example_frames.npz", frames=np.stack(examples), levels=np.array(LEVELS[:i + 1]))
        if i == 0:
            summary["reference_check"] = reference_check(run)
            save()
            if not summary["reference_check"]["pass"]:
                raise SystemExit("level 0 does not reproduce Phases 1-3; stopping (see summary.json)")
        save()
        log(f"level {level:g} finished in {run['time_s']:.0f} s (total {time.time() - t_start:.0f} s)")

    t_main = time.time() - t_start
    summary["main_sweep_s"] = t_main
    if t_main < REPEAT_BUDGET_S:
        for i, level in enumerate(LEVELS):
            if level < REPEAT_MIN_LEVEL:
                continue
            log(f"level {level:g}, second noise seed")
            run, _ = run_level(i, level, 2, frames_full, frames_small, clean, example_idx)
            summary["runs"].append(run)
            save()
            log(f"level {level:g} (seed 2) finished in {run['time_s']:.0f} s (total {time.time() - t_start:.0f} s)")
    else:
        log(f"main sweep took {t_main:.0f} s >= {REPEAT_BUDGET_S} s: skipping the second noise seed")
    summary["repeat_done"] = bool(summary["table_seed2"]["level"])
    save()
    log("small-angle embedding diagnostic (R^2 of the 2-D embeddings the DMD used)")
    run_small_diagnostic(summary)
    summary["notes"].append(old_picker_note(summary["small_angle_embedding_quality"]["rows"]))
    summary["dimension_offset_model"] = offset_model(frames_full, LEVELS)
    summary["runtime_s"] = time.time() - t_start
    with open(OUT_RES / "summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=jsonable)
    make_figures(summary)
    log(f"done in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
