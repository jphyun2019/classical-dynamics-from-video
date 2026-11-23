#!/usr/bin/env python
"""Phase 2 -- single_pendulum: diffusion-map sweep (lags 1, 4, 8), harmonics test, bandwidth
sensitivity and out-of-sample (Nystrom) check.

True state (theta, omega) on the cylinder S^1 x R: intrinsic dimension 2, but a faithful
embedding needs 3 coordinates. Every number is evaluated against the state at the pair's
MIDPOINT, k + lag/2 (preprocess.states_mid).

For each lag, on the 4000 training pairs (settings.N_POINTS, seed settings.SEED):
  1. diffusion map with rule-B bandwidth, alpha = 1, 40 non-trivial eigenvectors; eigenvalues
     lam_k and Laplacian eigenvalues mu_k
  2. Dsilva et al. (2018) local-linear residuals r_k for all 40 eigenvectors; |corr| of every
     eigenvector with functions of the state; the non-harmonic coordinates for d = 2, 3 (and 4)
     at threshold 0.1; a "conditional" score kNN R^2(target | the 2 selected circle coordinates +
     psi_k) that says which single eigenvector adds omega / |omega| / E to the angle circle
  3. R^2 (5-fold CV, linear and kNN) of sin theta, cos theta, omega from: naive first 2 / 3,
     Dsilva-selected 2 / 3 / 4, first 10, first 40; balanced accuracy of 10-NN classification of
     rotating vs librating
  4. trustworthiness (k = 10) of the selected 2-D and 3-D coordinates against the pixel data
  5. the kernel-sum diagnostic curve
At MAIN_LAG only:
  6. bandwidth sensitivity: eps = c x rule-B eps
  7. Nystrom: self-check on the training points; 2000 random pairs from TEST clips embedded and
     regressed with models fitted on the training embedding; 4 whole test clips as trajectories

Run from anywhere (seeds are fixed, so the run is reproducible):
    python -I scripts/phase2_dm_pendulum.py

Outputs
    results/phase2/dm_pendulum/summary.json
    results/phase2/dm_pendulum/dm_lag{L}.npz          psi, lam, mu, eps, q, d, r, index, states_mid,
                                                      selected indices, kernel-sum curve
    results/phase2/dm_pendulum/nystrom_test_lag8.npz  test-pair and test-clip embeddings
    figures/phase2/dm_pendulum/*.png                  150 dpi (eigenfunction grids 75 dpi)
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data, evaluate, linear, plotting, preprocess, settings  # noqa: E402
from src import diffusion_maps as dmm  # noqa: E402
from src.paths import FIGURES, RESULTS  # noqa: E402

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402  (src.plotting has already selected the Agg backend)
import matplotlib.ticker  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.model_selection import KFold, cross_val_predict  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor  # noqa: E402

NAME = settings.PENDULUM
LAGS = settings.LAGS
MAIN_LAG = settings.MAIN_LAG
RES = settings.RES
N = settings.N_POINTS
SEED = settings.SEED
SPLIT_SEED = settings.SPLIT_SEED

N_EVECS = 40                      # non-trivial eigenvectors computed and tested
THRESHOLD = 0.1                   # Dsilva r_k threshold for "new direction"
SELECT_DS = (2, 3, 4)             # d = 2, 3 requested; d = 4 added to explain the d = 3 result
KNN_K = 10
TRUST_K = 10
CARRY_R2 = 0.5                    # an eigenvector "carries" a target if adding it to the circle
                                  # coordinates explains >= this share of the variance the circle
                                  # leaves unexplained (kNN R^2; see relative_gain; judgement call)
# requested multipliers (0.25 .. 3) plus 1.1 and 1.75 to resolve the 1 -> 2 range
BW_MULTS = (0.25, 0.5, 0.75, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 3.0)
BW_MULTS_REQUESTED = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
N_TEST = 2000
N_CLIPS_PER_TYPE = 2
MOTION_COLORS = {"librating": "#2f9e44", "rotating": "#ae3ec9"}
CLIP_COLORS = ("#1c7ed6", "#0ca678", "#e8590c", "#c2255c")

INFO = data.get_info(NAME)
C_GRAV = 3 * INFO.params["g"] / (2 * INFO.params["l"])     # 3g / 2l  [1/s^2]
OMEGA0 = float(np.sqrt(C_GRAV))
E_SEP = C_GRAV                                               # separatrix energy
DT = INFO.dt

OUT_RES = RESULTS / "phase2" / "dm_pendulum"
OUT_FIG = FIGURES / "phase2" / "dm_pendulum"


# --- helpers ------------------------------------------------------------------------
def energy(states: np.ndarray) -> np.ndarray:
    """E = omega^2 / 2 - (3g / 2l) cos(theta)  (per unit moment of inertia)."""
    return 0.5 * states[:, 1] ** 2 - C_GRAV * np.cos(states[:, 0])


def state_features(states: np.ndarray) -> dict:
    """Functions of the state each eigenvector is correlated with.

    The first seven were requested; the omega x angular-harmonic products were added after a
    probe showed the eigenvectors that carry omega are modulated by cos / sin of (2) theta.
    """
    th, om = states[:, 0], states[:, 1]
    return {
        "sin theta": np.sin(th), "cos theta": np.cos(th),
        "sin 2theta": np.sin(2 * th), "cos 2theta": np.cos(2 * th),
        "omega": om, "|omega|": np.abs(om), "E": energy(states),
        "omega cos theta": om * np.cos(th), "omega sin theta": om * np.sin(th),
        "omega cos 2theta": om * np.cos(2 * th), "omega sin 2theta": om * np.sin(2 * th),
    }


def abs_corr(A: np.ndarray, F: np.ndarray) -> np.ndarray:
    """|Pearson correlation| between every column of A (n, m) and of F (n, f): (m, f)."""
    A = (A - A.mean(0)) / A.std(0)
    F = (F - F.mean(0)) / F.std(0)
    return np.abs(A.T @ F / len(A))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    ss_res = ((y_true - y_pred) ** 2).sum(axis=0)
    ss_tot = ((y_true - y_true.mean(axis=0)) ** 2).sum(axis=0)
    return 1 - ss_res / ss_tot


def motion_type_accuracy(Y: np.ndarray, rotating: np.ndarray, seed: int = SEED) -> float:
    """5-fold CV balanced accuracy of a 10-NN classifier: librating vs rotating from Y
    (identical to the Phase 1 definition)."""
    Ys = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    cv = KFold(5, shuffle=True, random_state=seed)
    pred = cross_val_predict(KNeighborsClassifier(n_neighbors=KNN_K), Ys, rotating, cv=cv)
    return float(0.5 * ((pred[rotating] == 1).mean() + (pred[~rotating] == 0).mean()))


def balanced_accuracy(true: np.ndarray, pred: np.ndarray) -> float:
    return float(0.5 * ((pred[true] == 1).mean() + (pred[~true] == 0).mean()))


def select(r: np.ndarray, d: int) -> tuple[np.ndarray, bool]:
    """Dsilva selection; if fewer than d eigenvectors pass the threshold, take the d largest r_k."""
    try:
        return dmm.select_coordinates(r, d, THRESHOLD), False
    except RuntimeError:
        return np.sort(np.argsort(-r, kind="stable")[:d]), True


def names(idx0) -> list[str]:
    """0-based indices into psi[:, 1:] -> eigenvector names psi_k."""
    return [f"psi_{int(i) + 1}" for i in idx0]


def conditional_r2(psi: np.ndarray, base_cols: np.ndarray, states: np.ndarray) -> dict:
    """For every k = 1..N_EVECS: CV R^2 of omega, |omega|, E from psi[:, base_cols + [k]].

    With base_cols = the two circle coordinates this asks: which single extra eigenvector
    adds the target to the angle? (A global |corr| misses eigenvectors like omega * sin 2theta.)
    """
    T = np.column_stack([states[:, 1], np.abs(states[:, 1]), energy(states)])
    labels = ["omega", "|omega|", "E"]
    out = {kind: {l: [] for l in labels} for kind in ("knn", "linear")}
    base = [int(c) for c in base_cols]
    for k in range(1, psi.shape[1]):
        cols = base if k in base else base + [k]
        s = evaluate.r2_scores(psi[:, cols], T, labels, n_neighbors=KNN_K, seed=SEED)
        for kind in ("knn", "linear"):
            for l in labels:
                out[kind][l].append(s[kind][l])
    out["base"] = names(np.asarray(base) - 1)
    return out


def relative_gain(cond: dict, label: str) -> tuple[np.ndarray, float]:
    """(R^2(circle + psi_k) - R^2(circle)) / (1 - R^2(circle)) for every k, and R^2(circle).

    The share of the variance the circle leaves unexplained that psi_k explains. Needed because
    |omega| and E are already largely predictable from (psi_1, psi_2) at lag 8 (kNN R^2 0.92 and
    0.97). That is NOT because they follow from the angle (from the true angle alone: -0.01 and
    0.23) but because the (psi_1, psi_2) "circle" also encodes |omega| in its radius (Phase 2
    review). An absolute R^2 threshold would therefore flag almost every eigenvector.
    """
    arr = np.array(cond["knn"][label])
    base = float(arr[[int(b.split("_")[1]) - 1 for b in cond["base"]]].mean())
    return (arr - base) / (1 - base), base


def describe_carriers(corr: dict, cond: dict, sel: dict) -> dict:
    """Plain statement of which eigenvector carries omega (signed), |omega| and energy."""
    out = {"carry_threshold_relative_gain": CARRY_R2}
    for label in ("omega", "|omega|", "E"):
        gain, base = relative_gain(cond, label)
        arr = np.array(cond["knn"][label])
        hits = [i for i in range(len(gain)) if gain[i] >= CARRY_R2 and f"psi_{i + 1}" not in cond["base"]]
        out[f"knn_r2_{label}_from_circle_alone"] = base
        out[f"first_eigvec_adding_{label}"] = (
            {"eigvec": f"psi_{hits[0] + 1}", "conditional_knn_r2": float(arr[hits[0]]),
             "relative_gain": float(gain[hits[0]])} if hits else None)
        out[f"best_eigvec_adding_{label}"] = {"eigvec": f"psi_{int(np.argmax(arr)) + 1}",
                                              "conditional_knn_r2": float(arr.max()),
                                              "relative_gain": float(gain.max())}
        c = np.array(corr[label])
        out[f"max_abs_corr_{label}"] = {"eigvec": f"psi_{int(np.argmax(c)) + 1}", "abs_corr": float(c.max())}
    gain_w, _ = relative_gain(cond, "omega")
    sel3 = [int(n.split("_")[1]) - 1 for n in sel["3"]["eigvecs"]]
    extra = [i for i in sel3 if f"psi_{i + 1}" not in cond["base"]]
    out["dsilva3_omega_carrier"] = (
        {"eigvec": f"psi_{extra[0] + 1}", "conditional_knn_r2_omega": float(cond["knn"]["omega"][extra[0]]),
         "relative_gain_omega": float(gain_w[extra[0]]),
         "abs_corr_omega": float(corr["omega"][extra[0]]),
         "carries_omega": bool(gain_w[extra[0]] >= CARRY_R2)} if extra else None)
    return out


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


# --- one lag ------------------------------------------------------------------------
def run_lag(lag: int) -> tuple[dict, dict]:
    t0 = time.time()
    ps = preprocess.make_point_set(NAME, lag, RES, N, SEED)
    X, index, st = ps["X"], ps["index"], ps["states_mid"]
    D2 = linear.squared_distances(X)
    med = float(np.median(D2[np.triu_indices(len(D2), k=1)]))
    dm = dmm.diffusion_map(D2=D2, n_evecs=N_EVECS, eps="knn")
    psi, lam = dm["psi"], dm["lam"]
    mu = dmm.laplacian_eigenvalues(dm)
    t_dm = time.time() - t0

    r = dmm.local_linear_residuals(psi, N_EVECS)
    sel, sel_out = {}, {}
    for d in SELECT_DS:
        idx, fb = select(r, d)
        sel[d] = idx
        sel_out[str(d)] = {"eigvecs": names(idx), "fallback_to_top_rk": fb,
                           "r_k": [float(r[i]) for i in idx]}
    n_pass = int((r > THRESHOLD).sum())
    t_harm = time.time() - t0 - t_dm

    feats = state_features(st)
    C = abs_corr(psi[:, 1:], np.column_stack(list(feats.values())))
    corr = {f: C[:, j].tolist() for j, f in enumerate(feats)}
    circle_cols = sel[2] + 1
    cond = conditional_r2(psi, circle_cols, st)
    carriers = describe_carriers(corr, cond, sel_out)
    # ceiling for "circle alone": the same regressions from the TRUE angle (cos, sin)
    carriers["reference_r2_from_true_angle"] = evaluate.r2_scores(
        np.column_stack([np.cos(st[:, 0]), np.sin(st[:, 0])]),
        np.column_stack([st[:, 1], np.abs(st[:, 1]), energy(st)]), ["omega", "|omega|", "E"],
        n_neighbors=KNN_K, seed=SEED)

    T, labels = evaluate.state_targets(NAME, st)
    rot = energy(st) > E_SEP
    sets = {"naive2": [1, 2], "naive3": [1, 2, 3],
            "dsilva2": list(sel[2] + 1), "dsilva3": list(sel[3] + 1), "dsilva4": list(sel[4] + 1),
            "first10": list(range(1, 11)), "first40": list(range(1, N_EVECS + 1))}
    r2s = {k: evaluate.r2_scores(psi[:, cols], T, labels, n_neighbors=KNN_K, seed=SEED)
           for k, cols in sets.items()}
    motion = {k: motion_type_accuracy(psi[:, sets[k]], rot) for k in ("naive3", "dsilva2", "dsilva3", "dsilva4")}
    trust = {k: evaluate.trustworthiness(X, psi[:, sets[k]], TRUST_K) for k in ("naive3", "dsilva2", "dsilva3")}

    ks = dmm.kernel_sum_curve(D2)
    i_max = int(np.argmax(ks["slope"]))
    slope_at_B = float(np.interp(np.log(dm["eps"]), np.log(ks["eps"]), ks["slope"]))

    res = {
        "lag": lag,
        "n_points": int(len(X)), "n_distinct_clips": int(len(np.unique(index[:, 0]))),
        "eps_rule_B": dm["eps"], "median_sq_dist": med, "eps_over_median_sq_dist": dm["eps"] / med,
        "trivial_eigvec_check": dm["trivial_check"],
        "eigenvalues": lam.tolist(), "laplacian_eigenvalues_mu": mu.tolist(),
        "mu_over_mu1": (mu[1:] / mu[1]).tolist(),
        "dsilva_r": r.tolist(), "n_pass_threshold": n_pass,
        "selected": sel_out,
        "abs_corr": corr,
        "conditional_r2_given_circle": cond,
        "carriers": carriers,
        "feature_sets": {k: names(np.asarray(v) - 1) for k, v in sets.items()},
        "r2": r2s,
        "motion_type_balanced_acc_knn10": motion,
        "motion_type_counts": {"rotating": int(rot.sum()), "librating": int((~rot).sum())},
        "trustworthiness_k10": trust,
        "kernel_sum": {"eps_over_median": (ks["eps"] / med).tolist(), "log_S": ks["log_S"].tolist(),
                       "slope": ks["slope"].tolist(),
                       "max_slope": float(ks["slope"][i_max]),
                       "eps_at_max_slope_over_median": float(ks["eps"][i_max] / med),
                       "eps_at_max_slope_over_rule_B": float(ks["eps"][i_max] / dm["eps"]),
                       "slope_at_rule_B": slope_at_B},
        "seconds": {"dm": t_dm, "harmonics": t_harm, "total": time.time() - t0},
    }
    np.savez_compressed(
        OUT_RES / f"dm_lag{lag}.npz",
        psi=psi, lam=lam, mu=mu, eps=dm["eps"], alpha=dm["alpha"], q=dm["q"], d=dm["d"], r=r,
        index=index, states_mid=st, sel2=sel[2], sel3=sel[3], sel4=sel[4],
        kernel_sum_eps=ks["eps"], kernel_sum_log_S=ks["log_S"], kernel_sum_slope=ks["slope"])
    keep = {"X": X, "D2": D2 if lag == MAIN_LAG else None, "dm": dm, "psi": psi, "r": r, "sel": sel,
            "states": st, "rot": rot, "corr": corr, "cond": cond, "index": index}
    print(f"lag {lag}: eps/med {res['eps_over_median_sq_dist']:.4f}  sel3 {sel_out['3']['eigvecs']}  "
          f"kNN R2(omega) naive3 {r2s['naive3']['knn']['omega']:.3f} sel3 {r2s['dsilva3']['knn']['omega']:.3f}  "
          f"({res['seconds']['total']:.0f}s)", flush=True)
    return res, keep


# --- bandwidth sensitivity at MAIN_LAG -----------------------------------------------
def bandwidth_sweep(D2: np.ndarray, states: np.ndarray, eps_B: float) -> list[dict]:
    T, labels = evaluate.state_targets(NAME, states)
    rot = energy(states) > E_SEP
    feats = state_features(states)
    out = []
    for c in BW_MULTS:
        t0 = time.time()
        dm = dmm.diffusion_map(D2=D2, n_evecs=N_EVECS, eps=c * eps_B)
        psi = dm["psi"]
        r = dmm.local_linear_residuals(psi, N_EVECS)
        s3, fb3 = select(r, 3)
        s2, fb2 = select(r, 2)
        cols3 = list(s3 + 1)
        cond = conditional_r2(psi, s2 + 1, states)
        knn_w = np.array(cond["knn"]["omega"])
        gain_w, _ = relative_gain(cond, "omega")
        C = abs_corr(psi[:, cols3], np.column_stack([feats["sin theta"], feats["cos theta"], feats["omega"]]))
        entry = {
            "c": c, "requested": c in BW_MULTS_REQUESTED, "eps": c * eps_B,
            "lambda_1": float(dm["lam"][1]), "lambda_2": float(dm["lam"][2]),
            "dsilva_r_first12": r[:12].tolist(),
            "selected3": names(s3), "selected3_fallback": fb3, "selected3_r": r[s3].tolist(),
            "selected2": names(s2),
            "selected3_abs_corr_sin_cos_omega": C.tolist(),
            "r2_selected3": evaluate.r2_scores(psi[:, cols3], T, labels, n_neighbors=KNN_K, seed=SEED),
            "r2_naive3": evaluate.r2_scores(psi[:, [1, 2, 3]], T, labels, n_neighbors=KNN_K, seed=SEED),
            "r2_first10": evaluate.r2_scores(psi[:, 1:11], T, labels, n_neighbors=KNN_K, seed=SEED),
            "motion_type_balanced_acc_selected3": motion_type_accuracy(psi[:, cols3], rot),
            "best_single_omega_eigvec_given_circle": {"eigvec": f"psi_{int(np.argmax(knn_w)) + 1}",
                                                       "conditional_knn_r2": float(knn_w.max())},
            "first_omega_eigvec_given_circle": next(
                (f"psi_{i + 1}" for i in range(len(knn_w))
                 if gain_w[i] >= CARRY_R2 and f"psi_{i + 1}" not in cond["base"]), None),
            "conditional_knn_r2_omega": knn_w.tolist(),
            "seconds": time.time() - t0,
        }
        out.append(entry)
        print(f"  c={c:<5} sel3 {entry['selected3']}  kNN R2(omega) {entry['r2_selected3']['knn']['omega']:.3f}  "
              f"lam1 {entry['lambda_1']:.4f}  best+circle {entry['best_single_omega_eigvec_given_circle']}", flush=True)
    return out


# --- Nystrom out-of-sample check at MAIN_LAG -------------------------------------------
def choose_test_clips(test_clips: np.ndarray) -> list[dict]:
    """2 librating (25th / 75th energy percentile) and 2 rotating (median energy, one per sign)."""
    S = data.load_states(NAME)
    E = np.array([energy(S[c]) for c in test_clips])             # (n_clips, n_frames)
    E0 = E[:, 0]
    w_mean = S[test_clips, :, 1].mean(axis=1)
    picks = []
    lib = np.flatnonzero(E0 <= E_SEP)
    lib = lib[np.argsort(E0[lib])]
    for q in (0.25, 0.75):
        picks.append((lib[int(round(q * (len(lib) - 1)))], "librating"))
    for sign in (1, -1):
        rot = np.flatnonzero((E0 > E_SEP) & (np.sign(w_mean) == sign))
        rot = rot[np.argsort(E0[rot])]
        picks.append((rot[len(rot) // 2], "rotating"))
    return [{"clip": int(test_clips[i]), "type": t, "E0": float(E0[i]),
             "E0_minus_separatrix": float(E0[i] - E_SEP),
             "energy_range_in_clip": float(E[i].max() - E[i].min()),
             "theta0_wrapped": float(data.wrap_angle(S[test_clips[i], 0, 0])),
             "omega0": float(S[test_clips[i], 0, 1])} for i, t in picks]


def nystrom_check(keep: dict, lag: int) -> tuple[dict, dict]:
    dm, X, psi, sel = keep["dm"], keep["X"], keep["psi"], keep["sel"]
    cols3 = sel[3] + 1
    out = {}
    # (a) on the training points Nystrom must reproduce psi (P psi = lam psi)
    psi_self = dmm.nystrom(dm, X, X)
    diff = np.abs(psi_self[:, 1:] - psi[:, 1:])
    out["self_check"] = {"max_abs_diff": float(diff.max()),
                         "max_abs_diff_relative_to_max_abs_psi": float(diff.max() / np.abs(psi[:, 1:]).max()),
                         "max_abs_diff_selected3": float(diff[:, cols3 - 1].max())}

    # (b) random pairs from held-out TEST clips
    split = data.load_split(NAME, SPLIT_SEED)
    assert not set(split["test"]) & set(split["train"]), "train/test clips overlap"
    idx_t = preprocess.sample_pair_index(NAME, N_TEST, subset="test", split_seed=SPLIT_SEED, seed=SEED)
    assert set(np.unique(idx_t[:, 0])) <= set(split["test"])
    frames = preprocess.load_processed_frames(NAME, RES)
    Xt = preprocess.build_pairs(frames, idx_t, lag)
    st_t = preprocess.states_mid(NAME, idx_t, lag)
    psi_t = dmm.nystrom(dm, X, Xt)

    # distance of test points to the training cloud, in units of eps (kernel = exp(-D2 / eps))
    nn_test = dmm.cross_squared_distances(Xt, X).min(axis=1) / dm["eps"]
    D2tr = keep["D2"].copy()
    np.fill_diagonal(D2tr, np.inf)
    nn_train = D2tr.min(axis=1) / dm["eps"]
    del D2tr
    out["test_pairs"] = {
        "n": int(len(idx_t)), "n_clips": int(len(np.unique(idx_t[:, 0]))),
        "nn_sq_dist_over_eps": {"test_median": float(np.median(nn_test)), "test_max": float(nn_test.max()),
                                "train_median": float(np.median(nn_train)), "train_max": float(nn_train.max())},
    }

    T_tr, labels = evaluate.state_targets(NAME, keep["states"])
    T_te, _ = evaluate.state_targets(NAME, st_t)
    rot_tr, rot_te = keep["rot"], energy(st_t) > E_SEP
    preds = {}
    for setname, cols in (("dsilva3", cols3), ("first10", np.arange(1, 11))):
        Ytr, Yte = psi[:, cols], psi_t[:, cols]
        lin = LinearRegression().fit(Ytr, T_tr).predict(Yte)
        m, s = Ytr.mean(0), Ytr.std(0) + 1e-12
        knn = KNeighborsRegressor(KNN_K).fit((Ytr - m) / s, T_tr).predict((Yte - m) / s)
        cls = KNeighborsClassifier(KNN_K).fit((Ytr - m) / s, rot_tr).predict((Yte - m) / s)
        out["test_pairs"][f"r2_{setname}"] = {
            "linear": dict(zip(labels, r2(T_te, lin).tolist())),
            "knn": dict(zip(labels, r2(T_te, knn).tolist())),
            "motion_type_balanced_acc_knn10": balanced_accuracy(rot_te, cls)}
        preds[setname] = {"linear": lin, "knn": knn}
        # train-side reference: the same regressors scored by 5-fold CV on the training embedding
        out["test_pairs"][f"train_cv_r2_{setname}"] = evaluate.r2_scores(Ytr, T_tr, labels, n_neighbors=KNN_K, seed=SEED)

    # (c) whole test clips, every pair in time order
    clips = choose_test_clips(np.array(sorted(split["test"])))
    n_pairs = INFO.n_frames - lag
    m, s = psi[:, cols3].mean(0), psi[:, cols3].std(0) + 1e-12
    knn_model = KNeighborsRegressor(KNN_K).fit((psi[:, cols3] - m) / s, T_tr)
    traj = []
    for c in clips:
        idx_c = np.column_stack([np.full(n_pairs, c["clip"]), np.arange(n_pairs)])
        Xc = preprocess.build_pairs(frames, idx_c, lag)
        assert np.array_equal(Xc, preprocess.clip_pairs(frames, c["clip"], lag))
        psi_c = dmm.nystrom(dm, X, Xc)
        st_c = preprocess.states_mid(NAME, idx_c, lag)
        pred_c = knn_model.predict((psi_c[:, cols3] - m) / s)
        c["n_pairs"] = int(n_pairs)
        c["knn_r2_omega_along_clip"] = float(r2(st_c[:, 1:2], pred_c[:, 2:3])[0])
        c["rmse_omega_along_clip"] = float(np.sqrt(((st_c[:, 1] - pred_c[:, 2]) ** 2).mean()))
        traj.append({"meta": c, "psi": psi_c, "states": st_c, "pred": pred_c})
    out["test_clips"] = [t["meta"] for t in traj]

    figdata = {"psi_t": psi_t, "st_t": st_t, "T_te": T_te, "labels": labels, "preds": preds,
               "traj": traj, "cols3": cols3, "sel2": sel[2] + 1}
    np.savez_compressed(
        OUT_RES / f"nystrom_test_lag{lag}.npz",
        index_test=idx_t, psi_test=psi_t, states_mid_test=st_t,
        clip_ids=np.array([t["meta"]["clip"] for t in traj]),
        clip_psi=np.stack([t["psi"] for t in traj]), clip_states_mid=np.stack([t["states"] for t in traj]))
    return out, figdata


# --- figures ----------------------------------------------------------------------------
def _scatter3d(ax, Y, c, cmap, title, labels3, s=2):
    kw = {}
    if cmap == "coolwarm":
        mx = np.nanmax(np.abs(c))
        kw = {"vmin": -mx, "vmax": mx}
    elif cmap == "twilight":
        kw = {"vmin": -np.pi, "vmax": np.pi}
    sc = ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2], c=c, cmap=cmap, s=s, linewidths=0, **kw) if cmap else \
        ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2], c=c, s=s, linewidths=0)
    ax.set_title(title)
    ax.set_xlabel(labels3[0], labelpad=-2)
    ax.set_ylabel(labels3[1], labelpad=-2)
    ax.set_zlabel(labels3[2], labelpad=4)
    ax.tick_params(labelsize=7, pad=0)
    ax.view_init(elev=22, azim=-60)
    return sc


def _motion_colors(rot):
    return np.where(rot, MOTION_COLORS["rotating"], MOTION_COLORS["librating"])


def _motion_legend(ax, rot):
    for lab, col in MOTION_COLORS.items():
        n = int((rot if lab == "rotating" else ~rot).sum())
        ax.scatter([], [], c=col, s=20, label=f"{lab} (n={n})")
    ax.legend(loc="upper right", fontsize=8, markerscale=1)


def fig_scatter(lag: int, keep: dict, res: dict):
    psi, sel, st, rot = keep["psi"], keep["sel"], keep["states"], keep["rot"]
    theta_spec, omega_spec = plotting.state_color_specs(NAME, st)
    c2, c3 = sel[2] + 1, sel[3] + 1
    n2, n3 = [f"ψ{k}" for k in c2], [f"ψ{k}" for k in c3]
    Y2, Y3 = psi[:, c2], psi[:, c3]
    fig = plt.figure(figsize=(21, 9.6))
    r2s = res["r2"]
    fig.suptitle(
        f"Single pendulum, lag {lag}: diffusion map (rule-B ε, α = 1), Dsilva-selected coordinates   "
        f"[kNN R²(ω): selected-2 {r2s['dsilva2']['knn']['omega']:.2f}, selected-3 {r2s['dsilva3']['knn']['omega']:.2f}; "
        f"naive first-3 {r2s['naive3']['knn']['omega']:.2f}]", fontsize=13)
    # row 1: 2-D
    for j, (lab, vals, cmap) in enumerate([(f"θ (wrapped)", theta_spec[1], "twilight"),
                                           ("ω [rad/s]", omega_spec[1], "coolwarm")]):
        ax = fig.add_subplot(2, 4, 1 + j)
        plotting.scatter(ax, Y2, vals, cmap, title=f"2-D ({', '.join(n2)}): colour = {lab}",
                         xlabel=n2[0], ylabel=n2[1], s=3)
        ax.set_aspect("equal", adjustable="datalim")
    ax = fig.add_subplot(2, 4, 3)
    ax.scatter(Y2[:, 0], Y2[:, 1], c=_motion_colors(rot), s=3, linewidths=0)
    ax.set_title(f"2-D ({', '.join(n2)}): colour = motion type")
    ax.set_xlabel(n2[0]); ax.set_ylabel(n2[1])
    ax.set_aspect("equal", adjustable="datalim")
    _motion_legend(ax, rot)
    # unrolled: circle angle vs the third selected coordinate
    ang = np.arctan2(Y2[:, 1], Y2[:, 0])
    third = [k for k in c3 if k not in c2]
    ax = fig.add_subplot(2, 4, 4)
    if third:
        plotting.scatter(ax, np.column_stack([ang, psi[:, third[0]]]), omega_spec[1], "coolwarm",
                         title=f"unrolled: angle of ({', '.join(n2)}) vs ψ{third[0]}\ncolour = ω [rad/s]",
                         xlabel=f"atan2({n2[1]}, {n2[0]}) [rad]", ylabel=f"ψ{third[0]}", s=3)
    # row 2: 3-D
    for j, (lab, vals, cmap) in enumerate([(f"θ (wrapped)", theta_spec[1], "twilight"),
                                           ("ω [rad/s]", omega_spec[1], "coolwarm")]):
        ax = fig.add_subplot(2, 4, 5 + j, projection="3d")
        sc = _scatter3d(ax, Y3, vals, cmap, f"3-D ({', '.join(n3)}): colour = {lab}", n3)
        plt.colorbar(sc, ax=ax, fraction=0.03, pad=0.14)
    ax = fig.add_subplot(2, 4, 7, projection="3d")
    _scatter3d(ax, Y3, _motion_colors(rot), None, f"3-D ({', '.join(n3)}): colour = motion type", n3)
    _motion_legend(ax, rot)
    # third coordinate against true omega, coloured by theta
    ax = fig.add_subplot(2, 4, 8)
    if third:
        plotting.scatter(ax, np.column_stack([st[:, 1], psi[:, third[0]]]), theta_spec[1], "twilight",
                         title=f"ψ{third[0]} vs true ω\ncolour = θ (wrapped)", xlabel="ω [rad/s] (midpoint)",
                         ylabel=f"ψ{third[0]}", s=3)
    fig.tight_layout()
    fig.savefig(OUT_FIG / f"dm_scatter_lag{lag}.png", dpi=150)
    plt.close(fig)


def fig_harmonics(lag: int, keep: dict, res: dict):
    r, sel, corr, cond = keep["r"], keep["sel"], keep["corr"], keep["cond"]
    k = np.arange(1, N_EVECS + 1)
    sel3 = set((sel[3] + 1).tolist())
    base = cond["base"]
    hi = "#e8590c"
    lo = "#adb5bd"
    colors = [hi if kk in sel3 else lo for kk in k]
    fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True)
    ax = axes[0]
    ax.bar(k, r, color=colors)
    ax.axhline(THRESHOLD, color="k", ls="--", lw=1, label=f"threshold {THRESHOLD}")
    for kk in sel3:
        ax.text(kk, r[kk - 1] + 0.02, f"ψ{kk}", ha="center", fontsize=9, color=hi, fontweight="bold")
    ax.set_ylabel("Dsilva residual r_k")
    ax.set_ylim(0, 1.12)
    ax.set_title(f"lag {lag}: local-linear residual r_k (≈1 new direction, ≈0 harmonic); "
                 f"orange = selected 3 ({', '.join(s.replace('psi_', 'ψ') for s in res['selected']['3']['eigvecs'])}); "
                 f"{res['n_pass_threshold']} of {N_EVECS} pass r > {THRESHOLD}")
    ax.legend(loc="upper right")
    ax = axes[1]
    ax.bar(k, corr["omega"], color=colors, label="|corr(ψ_k, ω)|")
    ax.plot(k, corr["|omega|"], "o", color="#1c7ed6", ms=4, label="|corr(ψ_k, |ω|)|")
    ax.plot(k, corr["E"], "s", color="#2f9e44", ms=4, mfc="white", label="|corr(ψ_k, E)|")
    ax.plot(k, np.maximum(corr["omega cos theta"], corr["omega sin theta"]), "^", color="#ae3ec9", ms=4,
            label="max |corr| with ω cos θ, ω sin θ")
    ax.plot(k, np.maximum(corr["omega cos 2theta"], corr["omega sin 2theta"]), "v", color="#c2255c", ms=4,
            label="max |corr| with ω cos 2θ, ω sin 2θ")
    ax.set_ylabel("|Pearson corr|")
    ax.set_ylim(0, 1.05)
    ax.set_title("global |correlation| of each eigenvector with the velocity, its magnitude, energy and "
                 "angle-modulated velocity (bars = signed ω)")
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax = axes[2]
    ax.bar(k, cond["knn"]["omega"], color=colors, label="ω (signed)")
    ax.plot(k, cond["knn"]["|omega|"], "o", color="#1c7ed6", ms=4, label="|ω|")
    ax.plot(k, cond["knn"]["E"], "s", color="#2f9e44", ms=4, mfc="white", label="E")
    for lab, col in (("|omega|", "#1c7ed6"), ("E", "#2f9e44")):
        ax.axhline(relative_gain(cond, lab)[1], color=col, ls="--", lw=0.9)
    ax.axhline(CARRY_R2, color="k", ls=":", lw=1)
    ax.set_ylabel("kNN R² (5-fold CV)")
    ax.set_ylim(min(0, min(cond["knn"]["omega"]) - 0.05), 1.05)
    ax.set_xlabel("eigenvector index k")
    ax.set_title(f"kNN R² of ω, |ω|, E from ({', '.join(b.replace('psi_', 'ψ') for b in base)}) + ψ_k: which "
                 f"single eigenvector adds velocity to the angle circle?\n(dashed: |ω| and E from the circle alone; "
                 f"dotted: {CARRY_R2})")
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax.set_xticks(k)
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT_FIG / f"dm_harmonics_lag{lag}.png", dpi=150)
    plt.close(fig)


def fig_eigenfunctions(lag: int, keep: dict):
    """Every eigenvector as a colour on the true phase plane (theta, omega)."""
    psi, r, st, sel = keep["psi"], keep["r"], keep["states"], keep["sel"]
    th = data.wrap_angle(st[:, 0])
    om = st[:, 1]
    sel3 = set((sel[3] + 1).tolist())
    fig, axes = plt.subplots(5, 8, figsize=(22, 13.5), sharex=True, sharey=True)
    for i, ax in enumerate(axes.ravel()):
        kk = i + 1
        v = psi[:, kk]
        mx = np.abs(v).max()
        ax.scatter(th, om, c=v, cmap="coolwarm", vmin=-mx, vmax=mx, s=1.2, linewidths=0, rasterized=True)
        ax.set_title(f"ψ{kk}  r={r[i]:.2f}" + ("  [selected]" if kk in sel3 else ""), fontsize=9,
                     color="#e8590c" if kk in sel3 else ("k" if r[i] > THRESHOLD else "#868e96"),
                     fontweight="bold" if kk in sel3 else "normal")
        ax.grid(False)
        ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("θ (wrapped) [rad]", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("ω [rad/s]", fontsize=8)
    fig.suptitle(f"Single pendulum, lag {lag}: diffusion-map eigenvectors ψ1..ψ{N_EVECS} drawn on the true "
                 f"phase plane (red/blue = sign); grey titles are harmonics (r_k ≤ {THRESHOLD})", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_FIG / f"dm_eigenfunctions_lag{lag}.png", dpi=75)   # large grid; 150 dpi was ~5 MB
    plt.close(fig)


def _log_c_axis(ax, c, selected=None):
    """Log x-axis with one tick per multiplier (no minor labels); optional 2nd row = selected eigvecs."""
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks(c)
    if selected is None:
        ax.set_xticklabels([f"{x:g}" for x in c], fontsize=8)
    else:
        # the added multipliers (1.1, 1.75) sit too close to their neighbours for a 2nd label row;
        # label them only if their selection differs from both neighbours
        labels = []
        for i, (x, sel) in enumerate(zip(c, selected)):
            same = (i > 0 and selected[i - 1] == sel) or (i + 1 < len(c) and selected[i + 1] == sel)
            show = x in BW_MULTS_REQUESTED or not same
            labels.append(f"{x:g}\n" + (",".join(s.split("_")[1] for s in sel) if show else ""))
        ax.set_xticklabels(labels, fontsize=7.5)


def fig_bandwidth(sweep: list[dict], eps_B: float):
    c = np.array([e["c"] for e in sweep])
    tcols = {"sin theta": "#1c7ed6", "cos theta": "#0ca678", "omega": "#e8590c"}
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6))
    for ax, kind in zip(axes[:2], ("knn", "linear")):
        for t, col in tcols.items():
            ax.plot(c, [e["r2_selected3"][kind][t] for e in sweep], "-o", color=col, label=f"{t}: Dsilva-selected 3")
        ax.plot(c, [e["r2_naive3"][kind]["omega"] for e in sweep], "--s", color="#e8590c", mfc="white",
                label="omega: naive first 3")
        if kind == "knn":
            ax.plot(c, [e["r2_first10"]["knn"]["omega"] for e in sweep], ":^", color="#862e9c",
                    label="omega: first 10")
            ax.plot(c, [e["best_single_omega_eigvec_given_circle"]["conditional_knn_r2"] for e in sweep], ":D",
                    color="#495057", ms=4, label="omega: circle + best single ψ_k (any k ≤ 40)")
        ax.axvline(1.0, color="k", lw=1, ls="--")
        ax.text(1.0, 0.02, " rule B", fontsize=9, transform=ax.get_xaxis_transform())
        _log_c_axis(ax, c, [e["selected3"] for e in sweep])
        ax.set_xlabel("bandwidth multiplier c   (ε = c × rule-B ε)")
        ax.set_ylabel(f"{'kNN' if kind == 'knn' else 'linear'} R² (5-fold CV)")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"{'kNN' if kind == 'knn' else 'linear'} R² vs bandwidth, lag {MAIN_LAG}")
        ax.legend(fontsize=8, loc="lower left" if kind == "knn" else "center left")
    ax = axes[2]
    ax.plot(c, [e["lambda_1"] for e in sweep], "-o", color="#343a40", label="λ1")
    ax.plot(c, [e["lambda_2"] for e in sweep], "--o", color="#868e96", mfc="white", label="λ2")
    ax.axvline(1.0, color="k", lw=1, ls="--")
    _log_c_axis(ax, c)
    ax.set_xlabel("bandwidth multiplier c")
    ax.set_ylabel("eigenvalue")
    ax.set_title(f"leading eigenvalues (rule-B ε = {eps_B:.3g})")
    ax.legend()
    fig.suptitle("Single pendulum: sensitivity of the diffusion map to the kernel bandwidth\n"
                 "2nd tick row 'a,b,c' = Dsilva-selected ψa, ψb, ψc at each c (added c = 1.1, 1.75 select the "
                 "same as a neighbour unless labelled)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "dm_bandwidth_sensitivity.png", dpi=150)
    plt.close(fig)


def _break_wraps(x, y, jump=np.pi):
    """Insert NaN where the unrolled angle jumps by more than `jump` so lines are not drawn across."""
    xs, ys = [x[0]], [y[0]]
    for i in range(1, len(x)):
        if abs(x[i] - x[i - 1]) > jump:
            xs.append(np.nan); ys.append(np.nan)
        xs.append(x[i]); ys.append(y[i])
    return np.array(xs), np.array(ys)


def fig_nystrom(keep: dict, fd: dict, nys: dict, lag: int):
    psi = keep["psi"]
    cols3, sel2 = fd["cols3"], fd["sel2"]
    third = [k for k in cols3 if k not in sel2][0]
    n3 = [f"ψ{k}" for k in cols3]
    fig = plt.figure(figsize=(17, 13))
    fig.suptitle(f"Single pendulum, lag {lag}: out-of-sample (Nyström) embedding of held-out test clips "
                 f"into the training diffusion map ({', '.join(n3)})", fontsize=13)
    # (a) 3-D trajectories
    ax = fig.add_subplot(2, 2, 1, projection="3d")
    Y = psi[:, cols3]
    ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2], c="#ced4da", s=1, alpha=0.35, linewidths=0)
    for t, col in zip(fd["traj"], CLIP_COLORS):
        P = t["psi"][:, cols3]
        m = t["meta"]
        ax.plot(P[:, 0], P[:, 1], P[:, 2], "-", color=col, lw=1.6,
                label=f"clip {m['clip']} ({m['type']}, E−E_sep = {m['E0_minus_separatrix']:+.1f})")
        ax.scatter(*P[0], color=col, s=40, marker="o", edgecolors="k")
    ax.set_xlabel(n3[0]); ax.set_ylabel(n3[1]); ax.set_zlabel(n3[2])
    ax.tick_params(labelsize=7)
    ax.view_init(elev=22, azim=-60)
    ax.set_title("4 test clips (all 52 pairs, time order; dot = start) over the training cloud (grey)")
    ax.legend(fontsize=8, loc="upper left")
    # (b) unrolled view
    ax = fig.add_subplot(2, 2, 2)
    ang = np.arctan2(psi[:, sel2[1]], psi[:, sel2[0]])
    ax.scatter(ang, psi[:, third], c="#ced4da", s=2, linewidths=0)
    for t, col in zip(fd["traj"], CLIP_COLORS):
        a = np.arctan2(t["psi"][:, sel2[1]], t["psi"][:, sel2[0]])
        xs, ys = _break_wraps(a, t["psi"][:, third])
        ax.plot(xs, ys, "-", color=col, lw=1.6)
        ax.scatter(a[0], t["psi"][0, third], color=col, s=40, edgecolors="k", zorder=3)
    ax.set_xlabel(f"atan2(ψ{sel2[1]}, ψ{sel2[0]}) [rad]")
    ax.set_ylabel(f"ψ{third}")
    ax.set_title("same trajectories, unrolled (angle of the circle coordinates vs the third coordinate)")
    # (c) predicted vs true omega on 2000 random test pairs
    ax = fig.add_subplot(2, 2, 3)
    w = fd["st_t"][:, 1]
    jw = fd["labels"].index("omega")
    tp = nys["test_pairs"]["r2_dsilva3"]
    ax.scatter(w, fd["preds"]["dsilva3"]["linear"][:, jw], s=4, color="#adb5bd", linewidths=0,
               label=f"linear: R² = {tp['linear']['omega']:.2f}")
    ax.scatter(w, fd["preds"]["dsilva3"]["knn"][:, jw], s=4, color="#e8590c", linewidths=0,
               label=f"kNN (k = {KNN_K}): R² = {tp['knn']['omega']:.2f}")
    lim = np.abs(w).max() * 1.05
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=1)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("true ω at pair midpoint [rad/s]")
    ax.set_ylabel("predicted ω [rad/s]")
    ax.set_title(f"{nys['test_pairs']['n']} random test pairs ({nys['test_pairs']['n_clips']} test clips): "
                 f"regressors fitted on the training embedding")
    ax.legend(loc="upper left", markerscale=3)
    # (d) omega(t) along each clip
    ax = fig.add_subplot(2, 2, 4)
    for t, col in zip(fd["traj"], CLIP_COLORS):
        tt = (np.arange(len(t["states"])) + lag / 2) * DT
        ax.plot(tt, t["states"][:, 1], "-", color=col, lw=1.6)
        ax.plot(tt, t["pred"][:, 2], "o", color=col, ms=3.5, mfc="white",
                label=f"clip {t['meta']['clip']}: R² = {t['meta']['knn_r2_omega_along_clip']:.2f}, "
                      f"RMSE = {t['meta']['rmse_omega_along_clip']:.2f}")
    ax.set_xlabel("time of pair midpoint [s]")
    ax.set_ylabel("ω [rad/s]")
    ax.set_title("ω along each test clip: true (line) vs kNN prediction from the Nyström coordinates (circles)")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "dm_nystrom_test.png", dpi=150)
    plt.close(fig)


# --- main ----------------------------------------------------------------------------------
def main():
    t0 = time.time()
    OUT_RES.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    plotting.set_style()

    summary = {
        "settings": {
            "dataset": NAME, "lags": LAGS, "main_lag": MAIN_LAG, "res": RES, "n_points": N, "seed": SEED,
            "split_seed": SPLIT_SEED, "labels": "state at pair midpoint k + lag/2 (preprocess.states_mid)",
            "bandwidth": "rule B: eps = median squared distance to the 10th-nearest neighbour",
            "alpha": 1.0, "n_evecs": N_EVECS, "dsilva_threshold": THRESHOLD,
            "dsilva_regression": "local_linear_residuals defaults (scale_factor 3, leave-one-out)",
            "knn_k": KNN_K, "trustworthiness_k": TRUST_K, "cv": "5-fold KFold, shuffle, random_state = seed",
            "carry_threshold_conditional_knn_r2": CARRY_R2,
            "bandwidth_multipliers": BW_MULTS, "bandwidth_multipliers_requested": BW_MULTS_REQUESTED,
            "n_test_pairs": N_TEST, "test_pair_seed": SEED,
        },
        "physics": {"three_g_over_two_l": C_GRAV, "omega0": OMEGA0, "separatrix_energy": E_SEP, "dt": DT,
                    "energy_definition": "E = omega^2/2 - (3g/2l) cos(theta); rotating iff E > 3g/2l"},
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__,
                     "platform": platform.platform()},
        "per_lag": {},
    }

    keeps = {}
    for lag in LAGS:
        res, keep = run_lag(lag)
        summary["per_lag"][str(lag)] = res
        keeps[lag] = keep
        fig_scatter(lag, keep, res)
        fig_harmonics(lag, keep, res)
        fig_eigenfunctions(lag, keep)
        if lag != MAIN_LAG:
            keep["X"] = None                      # free memory; only MAIN_LAG needs the pixels later

    main_keep = keeps[MAIN_LAG]
    eps_B = summary["per_lag"][str(MAIN_LAG)]["eps_rule_B"]

    ts = time.time()
    print("bandwidth sweep", flush=True)
    sweep = bandwidth_sweep(main_keep["D2"], main_keep["states"], eps_B)
    summary["bandwidth_sensitivity"] = {"lag": MAIN_LAG, "eps_rule_B": eps_B, "runs": sweep,
                                        "seconds": time.time() - ts}
    fig_bandwidth(sweep, eps_B)

    ts = time.time()
    print("nystrom", flush=True)
    nys, fd = nystrom_check(main_keep, MAIN_LAG)
    nys["seconds"] = time.time() - ts
    summary["nystrom"] = {"lag": MAIN_LAG, **nys}
    fig_nystrom(main_keep, fd, nys, MAIN_LAG)

    summary["runtime_s"] = time.time() - t0
    with open(OUT_RES / "summary.json", "w") as f:
        json.dump(to_jsonable(summary), f, indent=2)
    print(f"done in {summary['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
