"""Phase 2: diffusion-map sweep for the random-phase spring (spring_mass_randphase), lags 1, 4, 8.

For each lag, on the 4000 training frame pairs (settings.N_POINTS, seed settings.SEED):
  1. diffusion map, rule-B bandwidth (eps = median squared distance to the 10th neighbour), alpha = 1,
     40 non-trivial eigenvectors; eigenvalues lam_k and Laplacian estimates mu_k = -4 ln(lam_k) / eps
  2. Dsilva et al. (2018) local-linear residuals r_k for all 40 eigenvectors, |corr| of each psi_k
     with x and v, and the first 2 / 3 non-harmonic coordinates (r_k > 0.1)
  3. 5-fold CV R^2 (linear and kNN) of (x, v) from: naive first 2 / 3 / 10 / 40 eigenvectors and the
     Dsilva-selected 2 / 3
  4. trustworthiness (k = 10) of the selected 2-D / 3-D coordinates against the frame pairs X
  5. the kernel-sum curve log S(eps) (textbook bandwidth diagnostic, NOT used to choose eps)
At MAIN_LAG only:
  6. bandwidth sensitivity: eps = c * rule-B eps, c in C_GRID
  7. Nystrom out-of-sample check: reproduction of psi on the training points; R^2 on 2000 pairs from
     held-out TEST clips (regressors fitted on the training embedding); 3 whole test clips embedded.

All labels are the state at the pair's midpoint k + lag/2 (preprocess.states_mid). Coordinates are
the eigenvectors psi_k themselves (column k of dm['psi'], k >= 1; psi_0 is the constant), not
lam_k^t psi_k; for R^2 this makes no difference (linear fits are scale-invariant and kNN uses
standardised coordinates). For trustworthiness the difference is small: the selected lam_k are
within 1-2% of 1 except the lag-1 fallback psi_39 (lam = 0.943).

Outputs: results/phase2/dm_spring/summary.json, results/phase2/dm_spring/dm_lag{1,4,8}.npz,
         figures/phase2/dm_spring/*.png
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
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402

from src import data, evaluate, plotting, settings  # noqa: E402
from src import diffusion_maps as dmap  # noqa: E402
from src.linear import squared_distances  # noqa: E402
from src.paths import FIGURES, RESULTS  # noqa: E402
from src.preprocess import (build_pairs, clip_pairs, load_processed_frames, make_point_set,  # noqa: E402
                            sample_pair_index, states_mid)

import matplotlib.pyplot as plt  # noqa: E402

NAME = settings.SPRING
LAGS = settings.LAGS
MAIN_LAG = settings.MAIN_LAG
RES = settings.RES
N_POINTS = settings.N_POINTS
SEED = settings.SEED

N_EVECS = 40                     # non-trivial eigenvectors computed and tested
THRESHOLD = 0.1                  # Dsilva r_k threshold for "new direction"
NAIVE_DIMS = (2, 3, 10, 40)
SELECT_DIMS = (2, 3)
TW_K = 10
KNN_K = 10
C_GRID = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
N_TEST = 2000
TEST_CLIP_AMPLITUDES = (0.3, 0.6, 0.9)   # pick the test clips whose amplitude is nearest to these

OMEGA = data.get_info(NAME).params["omega"]
FPS = data.get_info(NAME).fps
OUT = RESULTS / "phase2" / "dm_spring"
FIG = FIGURES / "phase2" / "dm_spring"


# --- helpers ------------------------------------------------------------------
def to_json(obj):
    """numpy -> plain Python, recursively."""
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_json(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def median_offdiag(D2: np.ndarray) -> float:
    return float(np.median(D2[np.triu_indices_from(D2, k=1)]))


def select(r: np.ndarray, d: int) -> tuple[np.ndarray, bool]:
    """Dsilva selection (0-based columns of psi[:, 1:]); if too few pass, fill with the highest r_k."""
    try:
        return dmap.select_coordinates(r, d, threshold=THRESHOLD), False
    except RuntimeError:
        passing = list(np.flatnonzero(r > THRESHOLD))
        rest = [int(i) for i in np.argsort(-r, kind="stable") if i not in passing]
        return np.sort(np.array(passing + rest[: d - len(passing)])), True


def abs_corr(C: np.ndarray, y: np.ndarray) -> np.ndarray:
    """|Pearson correlation| of every column of C with y."""
    Cc = C - C.mean(0)
    yc = y - y.mean()
    return np.abs(Cc.T @ yc) / (np.linalg.norm(Cc, axis=0) * np.linalg.norm(yc))


def psi_names(cols) -> list[str]:
    """0-based columns of psi[:, 1:] -> 'psi_k' names (psi_0 is the constant)."""
    return [f"psi_{int(c) + 1}" for c in cols]


def fit_predict(Y_train, T_train, Y_test, T_test, labels) -> dict:
    """Fit linear and kNN (standardised, k = KNN_K) on the training embedding; R^2 on the test set."""
    mu, sd = Y_train.mean(0), Y_train.std(0) + 1e-12
    lin = LinearRegression().fit(Y_train, T_train)
    knn = KNeighborsRegressor(n_neighbors=KNN_K).fit((Y_train - mu) / sd, T_train)
    p_lin = lin.predict(Y_test)
    p_knn = knn.predict((Y_test - mu) / sd)
    r2 = lambda p: 1 - ((T_test - p) ** 2).sum(0) / ((T_test - T_test.mean(0)) ** 2).sum(0)  # noqa: E731
    return {"linear": dict(zip(labels, r2(p_lin).tolist())), "knn": dict(zip(labels, r2(p_knn).tolist())),
            "_pred_linear": p_lin, "_pred_knn": p_knn}


# --- per-lag sweep ---------------------------------------------------------------
def run_lag(lag: int) -> tuple[dict, dict]:
    t0 = time.time()
    ps = make_point_set(NAME, lag, RES, N_POINTS, SEED)
    X, index, S = ps["X"], ps["index"], ps["states_mid"]
    T, labels = evaluate.state_targets(NAME, S)
    ix, iv = labels.index("x"), labels.index("v")

    D2 = squared_distances(X)
    med = median_offdiag(D2)
    dm = dmap.diffusion_map(D2=D2, n_evecs=N_EVECS, eps="knn", alpha=settings.DM_ALPHA)
    eps = dm["eps"]
    psi = dm["psi"]
    C = psi[:, 1:]                                         # coordinates psi_1 .. psi_40
    mu = dmap.laplacian_eigenvalues(dm)
    t_dm = time.time() - t0

    t1 = time.time()
    r = dmap.local_linear_residuals(psi, n_check=N_EVECS)
    t_rk = time.time() - t1

    corr_x, corr_v = abs_corr(C, T[:, ix]), abs_corr(C, T[:, iv])
    sel, fallback = {}, {}
    for d in SELECT_DIMS:
        sel[d], fallback[d] = select(r, d)

    r2 = {}
    for d in NAIVE_DIMS:
        r2[f"naive_{d}"] = evaluate.r2_scores(C[:, :d], T, labels, n_neighbors=KNN_K, seed=SEED)
    for d in SELECT_DIMS:
        r2[f"selected_{d}"] = evaluate.r2_scores(C[:, sel[d]], T, labels, n_neighbors=KNN_K, seed=SEED)

    tw = {}
    for d in SELECT_DIMS:
        tw[f"selected_{d}"] = evaluate.trustworthiness(X, C[:, sel[d]], TW_K)
        tw[f"naive_{d}"] = evaluate.trustworthiness(X, C[:, :d], TW_K)

    # which eigenvector carries v: largest |corr| with v; plus kNN R^2(v) from (psi_1, that one)
    k_v = int(np.argmax(corr_v))
    pair = [0, k_v] if k_v != 0 else [0, int(np.argsort(-corr_v)[1])]
    r2_pair = evaluate.r2_scores(C[:, pair], T, labels, n_neighbors=KNN_K, seed=SEED)
    sel3_v = int(sel[3][np.argmax(corr_v[sel[3]])])

    ks = dmap.kernel_sum_curve(D2)
    i_max = int(np.argmax(ks["slope"]))
    slope_at_B = float(np.interp(np.log(eps), np.log(ks["eps"]), ks["slope"]))

    out = {
        "lag": lag,
        "n_points": len(X),
        "median_D2": med,
        "eps": eps,
        "eps_over_median_D2": eps / med,
        "trivial_check_max_dev_psi0": dm["trivial_check"],
        "lam": dm["lam"],                                   # lam_0 = 1, lam_1 .. lam_40
        "mu": mu,                                           # Laplacian estimates, mu_0 ~ 0
        "mu_ratio_to_mu1": mu[1:] / mu[1],                  # k = 1 .. 40
        "dsilva_r": r,                                      # k = 1 .. 40 (r_1 = 1 by definition)
        "abs_corr_x": corr_x,                               # k = 1 .. 40
        "abs_corr_v": corr_v,
        "selected": {str(d): {"psi": psi_names(sel[d]), "fallback_to_top_r": fallback[d],
                              "r": r[sel[d]]} for d in SELECT_DIMS},
        "n_pass_threshold": int((r > THRESHOLD).sum()),
        "passing_psi": psi_names(np.flatnonzero(r > THRESHOLD)),
        "r2": r2,
        "trustworthiness_k10": tw,
        "v_carrier": {
            "max_abs_corr_v": {"psi": f"psi_{k_v + 1}", "abs_corr_v": float(corr_v[k_v]),
                               "dsilva_r": float(r[k_v])},
            "top5_abs_corr_v": [{"psi": f"psi_{k + 1}", "abs_corr_v": float(corr_v[k]), "dsilva_r": float(r[k])}
                                for k in np.argsort(-corr_v)[:5]],
            "within_selected_3": {"psi": f"psi_{sel3_v + 1}", "abs_corr_v": float(corr_v[sel3_v])},
            "r2_from_pair": {"psi": psi_names(pair), "knn_v": r2_pair["knn"]["v"],
                             "linear_v": r2_pair["linear"]["v"], "knn_x": r2_pair["knn"]["x"]},
        },
        "kernel_sum": {
            "eps": ks["eps"], "eps_over_median_D2": ks["eps"] / med, "log_S": ks["log_S"], "slope": ks["slope"],
            "max_slope_eps": float(ks["eps"][i_max]), "max_slope_eps_over_median_D2": float(ks["eps"][i_max] / med),
            "max_slope": float(ks["slope"][i_max]), "two_x_max_slope": float(2 * ks["slope"][i_max]),
            "slope_at_rule_B_eps": slope_at_B,
        },
        "timing_s": {"dm": t_dm, "dsilva": t_rk, "total": time.time() - t0},
    }

    np.savez_compressed(
        OUT / f"dm_lag{lag}.npz",
        psi=psi, lam=dm["lam"], eps=np.float64(eps), alpha=np.float64(dm["alpha"]), q=dm["q"], d=dm["d"],
        mu=mu, dsilva_r=r, selected_2=sel[2], selected_3=sel[3],   # selected: 0-based columns of psi[:, 1:]
        index=index, states_mid=S, lag=np.int64(lag), res=np.int64(RES), seed=np.int64(SEED),
    )
    print(f"lag {lag}: eps/med {eps / med:.4f}  sel3 {psi_names(sel[3])} (fallback {fallback[3]})  "
          f"R2 sel3 knn x {r2['selected_3']['knn']['x']:.3f} v {r2['selected_3']['knn']['v']:.3f}  "
          f"lin x {r2['selected_3']['linear']['x']:.3f} v {r2['selected_3']['linear']['v']:.3f}  "
          f"tw3 {tw['selected_3']:.4f}  [{time.time() - t0:.0f}s]")

    keep = {"X": X, "D2": D2 if lag == MAIN_LAG else None, "dm": dm, "C": C, "S": S, "T": T,
            "labels": labels, "sel": sel, "r": r, "corr_v": corr_v, "corr_x": corr_x, "index": index}
    return out, keep


# --- bandwidth sensitivity (MAIN_LAG) -------------------------------------------
def bandwidth_sweep(D2: np.ndarray, eps_B: float, T: np.ndarray, labels: list[str]) -> list[dict]:
    rows = []
    iv = labels.index("v")
    for c in C_GRID:
        t0 = time.time()
        dm = dmap.diffusion_map(D2=D2, n_evecs=N_EVECS, eps=c * eps_B, alpha=settings.DM_ALPHA)
        C = dm["psi"][:, 1:]
        r = dmap.local_linear_residuals(dm["psi"], n_check=N_EVECS)
        sel, fb = select(r, 3)
        r2_sel = evaluate.r2_scores(C[:, sel], T, labels, n_neighbors=KNN_K, seed=SEED)
        r2_naive = evaluate.r2_scores(C[:, :3], T, labels, n_neighbors=KNN_K, seed=SEED)
        corr_v = abs_corr(C, T[:, iv])
        rows.append({
            "c": c, "eps": c * eps_B, "lam_1": float(dm["lam"][1]),
            "selected_3": psi_names(sel), "fallback_to_top_r": fb, "selected_r": r[sel],
            "n_pass_threshold": int((r > THRESHOLD).sum()),
            "r2_selected_3": {"knn": r2_sel["knn"], "linear": r2_sel["linear"]},
            "r2_naive_3": {"knn": r2_naive["knn"], "linear": r2_naive["linear"]},
            "max_abs_corr_v": {"psi": f"psi_{int(np.argmax(corr_v)) + 1}", "value": float(corr_v.max())},
        })
        print(f"  c={c:<4}  lam1 {dm['lam'][1]:.4f}  sel3 {psi_names(sel)}  "
              f"knn x {r2_sel['knn']['x']:.3f} v {r2_sel['knn']['v']:.3f}  "
              f"lin x {r2_sel['linear']['x']:.3f} v {r2_sel['linear']['v']:.3f}  [{time.time() - t0:.0f}s]")
    return rows


# --- Nystrom out-of-sample (MAIN_LAG) -------------------------------------------
def nystrom_check(keep: dict) -> tuple[dict, dict]:
    X, dm, C, T, labels, sel = keep["X"], keep["dm"], keep["C"], keep["T"], keep["labels"], keep["sel"]
    psi = dm["psi"]
    lag = MAIN_LAG

    # 1. reproduction on the training points
    rep = dmap.nystrom(dm, X, X)
    diff = np.abs(rep - psi)
    cols3 = sel[3] + 1
    train_repro = {
        "max_abs_diff_all_columns": float(diff.max()),
        "max_abs_diff_selected_3": float(diff[:, cols3].max()),
        "max_abs_psi_selected_3": float(np.abs(psi[:, cols3]).max()),
        "max_abs_diff_per_column": diff.max(0),
        "smallest_lam": float(dm["lam"].min()),
    }

    # 2. 2000 random pairs from held-out TEST clips
    frames = load_processed_frames(NAME, RES)
    idx_test = sample_pair_index(NAME, N_TEST, subset="test", seed=SEED)
    X_test = build_pairs(frames, idx_test, lag)
    S_test = states_mid(NAME, idx_test, lag)
    T_test, labels_t = evaluate.state_targets(NAME, S_test)
    assert labels_t == labels
    psi_test = dmap.nystrom(dm, X, X_test)
    C_test = psi_test[:, 1:]
    sets = {"selected_2": sel[2], "selected_3": sel[3], "naive_3": np.arange(3), "naive_10": np.arange(10)}
    test_r2, preds = {}, {}
    for key, cols in sets.items():
        res = fit_predict(C[:, cols], T, C_test[:, cols], T_test, labels)
        preds[key] = (res.pop("_pred_linear"), res.pop("_pred_knn"))
        test_r2[key] = res
    # how far are test pairs from the training set, compared with training points among themselves?
    nn_test = np.sqrt(np.partition(dmap.cross_squared_distances(X_test, X), 0, axis=1)[:, 0])
    D2tr = keep["D2"].copy()
    np.fill_diagonal(D2tr, np.inf)
    nn_train = np.sqrt(D2tr.min(1))
    del D2tr

    # 3. three whole test clips, chosen by amplitude
    states = data.load_states(NAME)
    test_clips = np.array(sorted(data.load_split(NAME, settings.SPLIT_SEED)["test"]))
    amp = np.sqrt(states[test_clips, 0, 0] ** 2 + (states[test_clips, 0, 1] / OMEGA) ** 2)
    chosen = []
    for a in TEST_CLIP_AMPLITUDES:
        order = np.argsort(np.abs(amp - a))
        chosen.append(next(int(test_clips[i]) for i in order if int(test_clips[i]) not in chosen))
    period_frames = FPS * 2 * np.pi / OMEGA
    P = int(round(period_frames))
    clips = []
    for clip in chosen:
        Xc = clip_pairs(frames, clip, lag)
        ic = np.column_stack([np.full(len(Xc), clip), np.arange(len(Xc))])
        Sc = states_mid(NAME, ic, lag)
        Pc = dmap.nystrom(dm, X, Xc)[:, 1:][:, sel[3]]
        diam = float(np.sqrt(squared_distances(Pc).max()))
        gap = np.linalg.norm(Pc[P:] - Pc[:-P], axis=1)     # psi(t + one period) vs psi(t)
        steps = np.linalg.norm(np.diff(Pc, axis=0), axis=1)
        clips.append({
            "clip": clip, "amplitude": float(np.sqrt(Sc[0, 0] ** 2 + (Sc[0, 1] / OMEGA) ** 2)),
            "n_pairs": len(Xc), "trajectory_diameter": diam,
            "period_frames": period_frames, "closure_lag_frames": P,
            "closure_gap_mean_over_diameter": float(gap.mean() / diam),
            "closure_gap_max_over_diameter": float(gap.max() / diam),
            "step_max_over_median": float(steps.max() / np.median(steps)),
            "_traj": Pc, "_states": Sc,
        })
    out = {
        "lag": lag,
        "train_reproduction": train_repro,
        "test_pairs": {
            "n": N_TEST, "seed": SEED, "n_test_clips_in_split": len(test_clips),
            "coordinates": {k: psi_names(v) for k, v in sets.items()},
            "r2": test_r2,
            "r2_training_cv_for_comparison": {k: {"linear": keep["r2"][k]["linear"], "knn": keep["r2"][k]["knn"]}
                                              for k in ("selected_2", "selected_3", "naive_3", "naive_10")},
            "nn_distance_test_to_train_median": float(np.median(nn_test)),
            "nn_distance_train_to_train_median": float(np.median(nn_train)),
            "nn_distance_test_to_train_p99": float(np.quantile(nn_test, 0.99)),
            "nn_distance_train_to_train_p99": float(np.quantile(nn_train, 0.99)),
        },
        "test_clips": [{k: v for k, v in c.items() if not k.startswith("_")} for c in clips],
    }
    figdata = {"C_test": C_test, "T_test": T_test, "preds": preds, "clips": clips, "idx_test": idx_test,
               "S_test": S_test, "psi_test": psi_test}
    print(f"nystrom: train repro max |diff| {train_repro['max_abs_diff_all_columns']:.2e}; test sel3 "
          f"knn x {test_r2['selected_3']['knn']['x']:.3f} v {test_r2['selected_3']['knn']['v']:.3f}  "
          f"lin x {test_r2['selected_3']['linear']['x']:.3f} v {test_r2['selected_3']['linear']['v']:.3f}")
    return out, figdata


# --- figures ----------------------------------------------------------------------
def fig_scatter(lag: int, keep: dict, res: dict):
    C, S, sel = keep["C"], keep["S"], keep["sel"][3]
    names = psi_names(sel)
    specs = plotting.state_color_specs(NAME, S)
    fig = plt.figure(figsize=(11, 9.5))
    for j, (label, vals, cmap) in enumerate(specs):
        ax = fig.add_subplot(2, 2, j + 1)
        plotting.scatter(ax, C[:, sel[:2]], vals, cmap=cmap, s=3, title=f"2-D: coloured by {label}",
                         xlabel=f"ψ{sel[0] + 1}", ylabel=f"ψ{sel[1] + 1}")
        ax = fig.add_subplot(2, 2, j + 3, projection="3d")
        kw = {"vmin": -np.abs(vals).max(), "vmax": np.abs(vals).max()} if cmap == "coolwarm" else {}
        sc = ax.scatter(*C[:, sel].T, c=vals, cmap=cmap, s=2, linewidths=0, **kw)
        ax.set_xlabel(f"ψ{sel[0] + 1}")
        ax.set_ylabel(f"ψ{sel[1] + 1}")
        ax.set_zlabel(f"ψ{sel[2] + 1}", labelpad=2)
        ax.set_title(f"3-D: coloured by {label}")
        ax.view_init(elev=22, azim=-55)
        plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.17)
    fb = " (fallback: fewer than 3 passed r > 0.1)" if res["selected"]["3"]["fallback_to_top_r"] else ""
    r3 = res["r2"]["selected_3"]
    fig.suptitle(f"Diffusion map, random-phase spring, lag {lag}: Dsilva-selected {', '.join(names)}{fb}\n"
                 f"rule-B ε = {res['eps']:.3g} ({res['eps_over_median_D2']:.3f} × median d²);  "
                 f"3-D R² kNN x {r3['knn']['x']:.2f}, v {r3['knn']['v']:.2f};  "
                 f"linear x {r3['linear']['x']:.2f}, v {r3['linear']['v']:.2f}  (midpoint labels)")
    fig.tight_layout()
    fig.savefig(FIG / f"dm_scatter_lag{lag}.png", dpi=150)
    plt.close(fig)


def fig_harmonics(lag: int, keep: dict, res: dict):
    r, cv, cx, sel = keep["r"], keep["corr_v"], keep["corr_x"], keep["sel"]
    k = np.arange(1, len(r) + 1)
    hi = np.zeros(len(r), bool)
    hi[sel[3]] = True
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.8), sharex=True)
    ax = axes[0]
    ax.bar(k, r, color=np.where(hi, "#e8590c", "#adb5bd"))
    ax.axhline(THRESHOLD, color="k", ls="--", lw=0.8, label=f"threshold {THRESHOLD}")
    ax.set_ylabel("Dsilva residual $r_k$")
    ax.set_ylim(0, 1.08)
    ax.set_title(f"Lag {lag}: harmonics test (r ≈ 0: function of earlier ψ; r ≈ 1: new direction). "
                 f"Orange = selected {', '.join(psi_names(sel[3]))}"
                 + (" [fallback]" if res["selected"]["3"]["fallback_to_top_r"] else ""))
    for i in sel[3]:
        ax.annotate(f"{r[i]:.2f}", (i + 1, r[i]), ha="center", va="bottom", fontsize=8)
    ax.legend(loc="upper right")
    ax = axes[1]
    ax.bar(k, cv, color=np.where(hi, "#e8590c", "#adb5bd"))
    ax.bar([], [], color="#adb5bd", label="|corr(ψ_k, v)|  (orange bar = selected ψ_k)")
    ax.plot(k, cx, "o", mfc="white", mec="#1c7ed6", ms=5, label="|corr(ψ_k, x)|")
    ax.set_ylabel("|Pearson corr|")
    ax.set_xlabel("eigenvector index k")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(k[::2] if len(k) > 20 else k)
    ax.set_title("Correlation of each eigenvector with the midpoint velocity v (bars) and position x (circles)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / f"dm_harmonics_lag{lag}.png", dpi=150)
    plt.close(fig)


def fig_bandwidth(rows: list[dict], eps_B: float):
    c = np.array([row["c"] for row in rows])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [2.3, 1]})
    ax = axes[0]
    for var, col in (("x", "#1c7ed6"), ("v", "#e8590c")):
        ax.plot(c, [row["r2_selected_3"]["knn"][var] for row in rows], "-o", color=col, label=f"{var}: kNN")
        ax.plot(c, [row["r2_selected_3"]["linear"][var] for row in rows], "--s", color=col, mfc="white",
                label=f"{var}: linear")
    ax.axvline(1.0, color="k", lw=0.8, ls=":")
    ax.text(1.0, 0.02, " rule B", transform=ax.get_xaxis_transform(), fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks(c)
    ax.set_xticklabels([f"{v:g}" for v in c])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    lo = min(min(row["r2_selected_3"]["linear"].values()) for row in rows)
    ax.set_ylim(min(0.0, lo - 0.05), 1.03)
    for cc, row in zip(c, rows):
        ax.text(cc, 1.01, ",".join(s.replace("psi_", "ψ") for s in row["selected_3"])
                + ("*" if row["fallback_to_top_r"] else ""), ha="center",
                va="bottom", fontsize=7, rotation=0, transform=ax.get_xaxis_transform())
    if any(row["fallback_to_top_r"] for row in rows):
        ax.text(0.99, 0.30, "* fewer than 3 eigenvectors had r > 0.1;\n  third = highest remaining r_k",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
    ax.set_xlabel("bandwidth multiplier c  (ε = c × rule-B ε)")
    ax.set_ylabel("5-fold CV R² (Dsilva-selected 3 coordinates)")
    ax.set_title(f"Lag {MAIN_LAG}: R² of midpoint (x, v) vs bandwidth; selected ψ listed above", pad=22)
    ax.legend(loc="lower left", ncol=2)
    ax = axes[1]
    ax.plot(c, [row["lam_1"] for row in rows], "-o", color="#495057")
    ax.axvline(1.0, color="k", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xticks(c)
    ax.set_xticklabels([f"{v:g}" for v in c])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("c")
    ax.set_ylabel("λ₁")
    ax.set_title(f"First non-trivial eigenvalue (rule-B ε = {eps_B:.3g})")
    fig.tight_layout()
    fig.savefig(FIG / "dm_bandwidth_sensitivity.png", dpi=150)
    plt.close(fig)


def fig_nystrom(keep: dict, fd: dict, ny: dict):
    C, sel = keep["C"], keep["sel"][3]
    clip_cols = ["#2f9e44", "#7048e8", "#c2255c"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.3))
    for ax, (a, b) in zip(axes[:2], ((0, 1), (0, 2))):
        ax.scatter(C[:, sel[a]], C[:, sel[b]], s=2, c="#ced4da", linewidths=0, label="training pairs")
        for col, cl in zip(clip_cols, fd["clips"]):
            P = cl["_traj"]
            ax.plot(P[:, a], P[:, b], "-", color=col, lw=1.3,
                    label=f"test clip {cl['clip']} (A = {cl['amplitude']:.2f})")
            ax.plot(P[0, a], P[0, b], "o", color=col, ms=6)
            ax.plot(P[-1, a], P[-1, b], "s", color=col, ms=5, mfc="white")
        ax.set_xlabel(f"ψ{sel[a] + 1}")
        ax.set_ylabel(f"ψ{sel[b] + 1}")
        ax.set_title(f"Nyström-embedded test clips (52 pairs each)\no = start, □ = end; ψ{sel[a] + 1} vs ψ{sel[b] + 1}")
    axes[0].legend(fontsize=8, loc="best", markerscale=1)
    ax = axes[2]
    iv = keep["labels"].index("v")
    t = fd["T_test"][:, iv]
    p_lin, p_knn = fd["preds"]["selected_3"]
    r2 = ny["test_pairs"]["r2"]["selected_3"]
    ax.scatter(t, p_lin[:, iv], s=4, c="#74c0fc", linewidths=0, label=f"linear  R² = {r2['linear']['v']:.3f}")
    ax.scatter(t, p_knn[:, iv], s=4, c="#e8590c", linewidths=0, label=f"kNN (k=10)  R² = {r2['knn']['v']:.3f}")
    m = np.abs(t).max() * 1.05
    ax.plot([-m, m], [-m, m], "k-", lw=0.7)
    ax.set_xlim(-m, m)
    ax.set_ylim(-m * 1.25, m * 1.25)
    ax.set_xlabel("true midpoint v (test pairs)")
    ax.set_ylabel("predicted v")
    ax.set_title(f"{N_TEST} held-out test pairs: v from {', '.join(s.replace('psi_', 'ψ') for s in psi_names(sel))}\n"
                 "(regressors fitted on the training embedding)")
    ax.legend(loc="upper left", markerscale=3)
    fig.suptitle(f"Out-of-sample (Nyström) check, random-phase spring, lag {MAIN_LAG}")
    fig.tight_layout()
    fig.savefig(FIG / "dm_nystrom_test.png", dpi=150)
    plt.close(fig)


def fig_kernel_sum(per_lag: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for lag, res in per_lag.items():
        ks = res["kernel_sum"]
        col = plotting.LAG_COLORS[lag]
        x = np.asarray(ks["eps_over_median_D2"])
        axes[0].plot(x, ks["log_S"], color=col, label=f"lag {lag}")
        axes[1].plot(x, 2 * np.asarray(ks["slope"]), color=col, label=f"lag {lag}")
        for ax in axes:
            ax.axvline(res["eps_over_median_D2"], color=col, ls=":", lw=1)
        axes[1].plot(ks["max_slope_eps_over_median_D2"], ks["two_x_max_slope"], "v", color=col, ms=7)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("ε / median pairwise d²")
    axes[0].set_ylabel("log S(ε),  S = Σ_ij exp(-d²_ij / ε)")
    axes[1].set_ylabel("2 × d log S / d log ε  (dimension estimate)")
    axes[0].set_title("Kernel-sum curve (diagnostic only)")
    axes[1].set_title("2 × slope; dotted = rule-B ε, ▼ = textbook max-slope ε")
    axes[1].axhline(2, color="k", lw=0.6, ls="--")
    axes[0].legend()
    fig.suptitle("Random-phase spring: the textbook bandwidth rule vs rule B")
    fig.tight_layout()
    fig.savefig(FIG / "dm_kernel_sum.png", dpi=150)
    plt.close(fig)


# --- main ---------------------------------------------------------------------------
def main():
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    plotting.set_style()

    per_lag, keeps = {}, {}
    for lag in LAGS:
        per_lag[lag], keeps[lag] = run_lag(lag)
        fig_scatter(lag, keeps[lag], per_lag[lag])
        fig_harmonics(lag, keeps[lag], per_lag[lag])
        keeps[lag]["r2"] = per_lag[lag]["r2"]
        if lag != MAIN_LAG:
            keeps[lag] = {k: keeps[lag][k] for k in ("sel",)}       # free memory
    fig_kernel_sum(per_lag)

    km = keeps[MAIN_LAG]
    print(f"bandwidth sweep at lag {MAIN_LAG}:")
    t0 = time.time()
    sweep = bandwidth_sweep(km["D2"], per_lag[MAIN_LAG]["eps"], km["T"], km["labels"])
    t_sweep = time.time() - t0
    fig_bandwidth(sweep, per_lag[MAIN_LAG]["eps"])

    t0 = time.time()
    ny, fd = nystrom_check(km)
    t_ny = time.time() - t0
    fig_nystrom(km, fd, ny)
    # held-out embeddings for Phase 3 (same columns as dm_lag8.npz psi)
    np.savez_compressed(
        OUT / f"dm_lag{MAIN_LAG}_nystrom_test.npz",
        index_test=fd["idx_test"], psi_test=fd["psi_test"], states_mid_test=fd["S_test"],
        clips=np.array([c["clip"] for c in fd["clips"]]),
        clip_traj_selected_3=np.stack([c["_traj"] for c in fd["clips"]]),
        clip_states_mid=np.stack([c["_states"] for c in fd["clips"]]),
    )

    summary = {
        "description": "Phase 2 diffusion-map sweep, random-phase spring (spring_mass_randphase)",
        "settings": {
            "dataset": NAME, "lags": LAGS, "main_lag": MAIN_LAG, "res": RES, "n_points": N_POINTS,
            "seed": SEED, "split_seed": settings.SPLIT_SEED, "labels": "midpoint (state at k + lag/2)",
            "n_evecs": N_EVECS, "alpha": settings.DM_ALPHA,
            "bandwidth": "rule B: eps = median squared distance to the 10th-nearest neighbour",
            "dsilva_threshold": THRESHOLD, "dsilva_scale_factor": 3.0, "dsilva_n_check": N_EVECS,
            "coordinates": "psi_k (pi-normalised right eigenvectors), not lam^t psi",
            "r2": "5-fold CV (KFold shuffle, random_state=seed); kNN k=10 on standardised coordinates",
            "trustworthiness_k": TW_K, "bandwidth_multipliers": C_GRID,
            "n_test_pairs": N_TEST, "test_clip_target_amplitudes": TEST_CLIP_AMPLITUDES,
            "omega": OMEGA, "fps": FPS,
            "index_convention": "psi_k with k = 1..40; psi_0 is the constant; per-k lists start at k = 1",
        },
        "per_lag": {str(lag): per_lag[lag] for lag in LAGS},
        "bandwidth_sensitivity": {"lag": MAIN_LAG, "rule_B_eps": per_lag[MAIN_LAG]["eps"], "rows": sweep},
        "nystrom": ny,
        "runtime_seconds": {"total": time.time() - t_start, "bandwidth_sweep": t_sweep, "nystrom": t_ny},
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__},
    }
    (OUT / "summary.json").write_text(json.dumps(to_json(summary), indent=1))
    print(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
