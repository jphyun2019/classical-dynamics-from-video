"""Phase 4A, step 3: DMD on embedded double-pendulum RECORDINGS (real footage), one lag.

Embeddings: PCA, Isomap and the diffusion map, refitted exactly as in phase4_double_geometry.py
(n = 4000 training pairs, seed 0) with d (and Isomap k) taken from that script's pre-registered rule
(results/phase4/double_pendulum/lag{lag}/geometry.json, "dynamics_choice"). Every recording (80 train,
10 val, 10 test; split by recording) is embedded out of sample pair by pair: 660 - lag pairs
(t, t + lag) along the 11-s recording, crossing the 1-s clip boundaries (preprocess.recording_pairs),
one pair per frame (dt = 1/60 s). Labels: reference values at the pair midpoint (recording_states_mid).

Isomap labels carry the neighbor count: "Isomap-k5-8" (tau = 4) and "Isomap-k10-8" (tau = 8).

DMD (src/dmd.py, affine; snapshot pairs pooled within recordings, never across):
  plain DMD at full rank (q = 1) and Hankel DMD q in {2, 4, 8, 15, 30, 45, 60, 90} with the Gavish-Donoho
  rank (gd_reliable = q*d >= 20; see src/dmd.py), fitted on the 80 training recordings.
  (History: the first run tested q <= 30 and picked q = 30, the largest value; scripts/
  phase4_double_hankel_long.py then showed longer windows still help a little, so the grid was extended
  to q = 90 = 1.5 s of history; user decision after the Phase 4 review. q = 30 is kept as a secondary entry.)
Model choice: per embedding, the candidate (q = 1 or a Hankel q) with the lowest mean embedding NRMSE
  over h = 1..15 (a "short horizon", 0.25 s) on the 10 VALIDATION recordings, starts every 20 pairs.
  All q are reported on test side by side. If the pick is q = 90 it sits at the EDGE of the grid.
Forecasts on the 10 TEST recordings from start pairs t0 = 89, 99, ..., 589 (every 10 pairs; t0 >= 89 so
  q = 90 has its delay window; t0 + 60 <= last pair), horizon h = 0..60 (1 s). EVERY model and baseline
  (all q, persistence, analog, read-out floor) is scored on these identical start points.
  (a) embedding NRMSE = sqrt(mean ||y_hat - y||^2) / sqrt(mean ||Y_train - mean||^2);
  (b) reference values through a kNN (k = 10, standardized coordinates) read-out embedding ->
      (sin/cos theta1, sin/cos theta2, omega1, omega2), fitted on all training-recording pairs whose four
      values are finite; angle errors are wrapped, in degrees; errors only where the truth is finite.
  Baselines: persistence (y_hat = y_t0), analog (the nearest training-recording pair to y_t0 in the
  embedding, among those with 60 future pairs, and that recording's actual future), and the read-out of
  the TRUE embedding (floor set by the read-out alone).
  Horizon (Phase 3 convention): the FIRST h at which the error EXCEEDS 25 % / 50 % of the variable's
  spread (embedding: RMS spread of the training embedding; angles: RMS wrapped deviation from the circular
  mean of the training labels; omegas: their std). frames = null and measurable = true: never within 60.
  NOT MEASURABLE (frames = null, measurable = false, with a reason): the read-out of the TRUE embedding,
  on the same starts, already exceeds the threshold somewhere in the window, so an exceedance could come
  from the read-out rather than the forecast (in practice: test read-out R^2 below ~0.75 for the 0.5 threshold).
  Caveat: pair t0 already contains frame t0 + lag, so for h <= lag the first frame of the target pair
  t0 + h was seen; those horizons are not pure forecasts.
Frequencies: linearized normal modes of the lab's rod model (common.normal_modes) vs DMD fitted on
  LOW-ENERGY data only: the 10 % of 2-s windows (120 pairs, 5 per training recording, non-overlapping)
  with the lowest median reference excess energy; plain and Hankel (q = 15) DMD per embedding, plus
  Hankel DMD (q = 15) of the reference angles (theta1, theta2) themselves in the same windows (windows with
  a missing angle are dropped). Also the dominant modes of the pooled (all-energy) models.
  Interpretation (scripts/phase4_double_lowenergy_modes.py): the ~2.15-2.18 Hz embedding line is 2x the
  ~1.08 Hz fundamental (a harmonic), not mode 2; mode 2 IS present in the reference angles as the largest
  anti-phase mode at 1.63-1.81 Hz, softened ~20-27 % below the model's 2.23 Hz by the large arm-2 amplitude.
Chaos and energy: start points binned by the reference excess energy around t0 (median over pairs
  t0 - 15 .. t0 + 15; quartiles of the test starts); aggregate horizons per bin, and per-start horizons
  (first h with ||y_hat - y|| / spread > 0.5).

Run:  python -I scripts/phase4_double_dynamics.py --lag 4 [--reuse-embeddings]
Outputs: results/phase4/double_pendulum/lag{lag}/dynamics.json (+ trajectories.npz, git-ignored),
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
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from scripts import phase4_double_common as C  # noqa: E402
from src import data, dmd, plotting, settings  # noqa: E402
from src.embedders import make_embedder  # noqa: E402
from src.preprocess import (build_pairs, load_processed_frames, recording_pairs, recording_states_mid,  # noqa: E402
                            sample_pair_index)

import matplotlib.pyplot as plt  # noqa: E402

N_MAIN, SEED = 4000, 0
QS = (2, 4, 8, 15, 30, 45, 60, 90)
Q_CAND = (1,) + QS
Q_SECONDARY = 30                                  # the first run's pick, kept as a secondary entry
GD_MIN_ROWS = 20
H = 60
T0_MIN = max(QS) - 1
VAL_STEP, TEST_STEP = 20, 10
VAL_HMAX = 15
KNN_K = 10
LOW_WIN, LOW_FRAC, LOW_Q = 120, 0.10, 15
E_WIN = 15
N_TOP_MODES = 8
STATE_METRICS = ("theta1", "theta2", "omega1", "omega2")
METRICS = ("emb",) + STATE_METRICS
DM_NEVECS = 60
COLORS = {"plain": "#1c7ed6", "pick": "#e8590c", "persistence": "#868e96", "analog": "#2f9e44", "floor": "#000000"}


def log(msg, t0):
    print(f"[{time.time() - t0:7.1f} s] {msg}", flush=True)


def mkey(q):
    return "plain" if q == 1 else f"hankel_q{q}"


# --- DMD helpers ---------------------------------------------------------------------------------------
def fit_dmd(trajs, q, rank, dt=C.DT):
    Hs = trajs if q == 1 else [dmd.hankel(t, q) for t in trajs]
    X, Xp = dmd.snapshot_pairs(Hs)
    res = dmd.exact_dmd(X, Xp, rank=rank)
    d = trajs[0].shape[1]
    out = {"q": q, "d": d, "A": res["A"], "lam": res["lam"], "rank": res["rank"], "n_rows": X.shape[0],
           "n_rows_qd": q * d, "n_snapshots": X.shape[1], "relative_residual": res["relative_residual"],
           "gd_rank": res["gd"]["rank"], "gd_reliable": bool(q * d >= GD_MIN_ROWS) if rank == "gd" else None,
           "rank_rule": "full" if rank is None else rank}
    out.update(mode_table(res, X[:, ::10], dt))
    return out


def mode_table(res, Xs, dt):
    """Oscillatory modes sorted by amplitude ||phi|| * RMS_k |c_k| (c = Phi^+ X on every 10th snapshot)."""
    lam, Phi = res["lam"], res["modes"]
    norms = np.linalg.norm(Phi, axis=0)
    i_const = int(np.argmax(np.abs(Phi[-1]) / norms))
    coef = np.linalg.pinv(Phi) @ Xs.astype(complex)
    amp = norms * np.sqrt((np.abs(coef) ** 2).mean(axis=1))
    cs = dmd.continuous_spectrum(lam, dt)
    modes = []
    for j in range(len(lam)):
        if j == i_const or lam[j].imag <= 1e-12:
            continue
        modes.append({"f_hz": float(cs["f"][j]), "omega": float(cs["omega"][j]), "sigma": float(cs["sigma"][j]),
                      "abs_lambda": float(abs(lam[j])), "amplitude": float(amp[j])})
    modes.sort(key=lambda m: -m["amplitude"])
    amax = max([m["amplitude"] for m in modes], default=1.0)
    for m in modes:
        m["amplitude_rel"] = m["amplitude"] / amax
    return {"modes": modes, "n_unstable": int((np.abs(lam) > 1 + 1e-9).sum()), "max_abs_lambda": float(np.abs(lam).max()),
            "lam_const": [float(lam[i_const].real), float(lam[i_const].imag)]}


def model_json(m):
    keys = ("q", "d", "rank", "rank_rule", "n_rows", "n_rows_qd", "n_snapshots", "relative_residual", "gd_rank",
            "gd_reliable", "n_unstable", "max_abs_lambda", "lam_const")
    return {**{k: m[k] for k in keys}, "top_modes": m["modes"][:N_TOP_MODES], "n_oscillatory_pairs": len(m["modes"])}


def forecast_batch(model, trajs, starts, H):
    """(n, H + 1, d) forecasts from the history up to pair t0 for every (recording, t0) in starts.
    Vectorised version of dmd.forecast / dmd.hankel_forecast (checked against them in main)."""
    q, d, A = model["q"], model["d"], model["A"]
    Z = np.stack([trajs[r][t - q + 1:t + 1].ravel() for r, t in starts])
    Z = np.hstack([Z, np.ones((len(Z), 1))])
    out = np.empty((len(starts), H + 1, d))
    out[:, 0] = Z[:, q * d - d:q * d]
    with np.errstate(over="ignore", invalid="ignore"):
        for h in range(1, H + 1):
            Z = Z @ A.T
            Z[:, -1] = 1.0
            out[:, h] = Z[:, q * d - d:q * d]
    return out


class Readout:
    """kNN (k = 10) read-out embedding -> (sin/cos theta1, sin/cos theta2, omega1, omega2)."""

    def __init__(self, Y, S):
        m = np.isfinite(S).all(1)
        self.mu, self.sd = Y[m].mean(0), Y[m].std(0)
        T = np.column_stack([np.sin(S[m, 0]), np.cos(S[m, 0]), np.sin(S[m, 1]), np.cos(S[m, 1]), S[m, 2], S[m, 3]])
        self.n_fit = int(m.sum())
        self.knn = KNeighborsRegressor(n_neighbors=KNN_K, algorithm="brute").fit((Y[m] - self.mu) / self.sd, T)   # exact; brute = BLAS, fast

    def predict(self, Y):
        Z = np.nan_to_num((Y - self.mu) / self.sd, nan=1e6, posinf=1e6, neginf=-1e6)
        T = self.knn.predict(Z)
        return np.column_stack([np.arctan2(T[:, 0], T[:, 1]), np.arctan2(T[:, 2], T[:, 3]), T[:, 4], T[:, 5]])


def errors(pred, true_emb, true_state, ro):
    """Per-start errors (n, H + 1): squared embedding error and signed state errors (NaN where no truth)."""
    n, H1, d = pred.shape
    out = {"emb": ((pred - true_emb) ** 2).sum(-1) if true_emb is not None else None}
    st = ro.predict(pred.reshape(-1, d)).reshape(n, H1, 4)
    out["theta1"] = data.wrap_angle(st[..., 0] - true_state[..., 0])
    out["theta2"] = data.wrap_angle(st[..., 1] - true_state[..., 1])
    out["omega1"] = st[..., 2] - true_state[..., 2]
    out["omega2"] = st[..., 3] - true_state[..., 3]
    out["n_nonfinite"] = int((~np.isfinite(pred)).any(axis=(1, 2)).sum())
    return out


def curves(err, mask, spread):
    """RMS curves over the starts in mask, raw and normalized by the spread."""
    c = {}
    with np.errstate(over="ignore", invalid="ignore"):
        if err["emb"] is not None:
            c["emb_nrmse"] = np.sqrt(err["emb"][mask].mean(0)) / spread["emb"]
        for v in STATE_METRICS:
            e = err[v][mask]
            rms = np.sqrt(np.nanmean(e ** 2, axis=0))
            c[f"{v}_rms" + ("_deg" if v.startswith("theta") else "")] = np.degrees(rms) if v.startswith("theta") else rms
            c[f"{v}_norm"] = rms / spread[v]
    return c


HZ_KEYS = ("emb_nrmse", "theta1_norm", "theta2_norm", "omega1_norm", "omega2_norm")


def horizons(c, floor):
    """Horizons per metric and threshold; read-out metrics are checked against the read-out floor curve
    (same starts): not measurable if the floor itself exceeds the threshold in the window."""
    out = {}
    for k in HZ_KEYS:
        if k not in c:
            continue
        fl = None if k == "emb_nrmse" else floor[k]
        out[k] = {str(t): C.horizon_vs_floor(c[k], fl, t) for t in C.THRESHOLDS}
    return out


def per_start_horizon(err_emb, spread, tau=0.5):
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.sqrt(err_emb) / spread
    bad = ~(e <= tau)
    first = np.where(bad.any(1), bad.argmax(1), H + 1)
    return first.astype(float)


def main(lag, reuse):
    t0 = time.time()
    threadpool_limits(limits=C.THREADS)
    out_res, out_fig = C.out_dirs(lag)
    plotting.set_style()
    geo = json.loads((out_res / "geometry.json").read_text())
    ch = geo["dynamics_choice"]
    EMB = {f"PCA-{ch['PCA']['d']}": ("pca", ch["PCA"]["d"], {}),
           f"Isomap-k{ch['Isomap']['k']}-{ch['Isomap']['d']}": ("isomap", ch["Isomap"]["d"], {"n_neighbors": ch["Isomap"]["k"]}),
           f"DM-{ch['DM']['d']}": ("dm", ch["DM"]["d"], {"n_evecs": DM_NEVECS, "n_check": DM_NEVECS})}
    labs = list(EMB)
    split = data.get_split(C.NAME, settings.SPLIT_SEED)
    recs = {s: np.array(split[f"{s}_recordings"]) for s in ("train", "val", "test")}
    rec_clips = data.recording_clips(C.NAME)
    n_pairs = C.N_FRAMES_REC - lag
    ref = data.load_reference_states()
    summary = {"settings": {
        "dataset": C.NAME, "lag": lag, "color": C.COLOR, "res": C.RES, "embeddings": {k: {"method": v[0], "d": v[1], **v[2]} for k, v in EMB.items()},
        "dynamics_choice_from_geometry": ch, "pairs_per_recording": n_pairs, "dt": C.DT,
        "n_recordings": {s: int(len(v)) for s, v in recs.items()},
        "dmd": "src/dmd.exact_dmd, affine; plain rank None (full), Hankel q in " + str(QS) + " with Gavish-Donoho rank",
        "gd_reliability": f"gd_reliable = (q*d >= {GD_MIN_ROWS})",
        "validation": f"mean embedding NRMSE over h = 1..{VAL_HMAX} on validation recordings, starts every {VAL_STEP} pairs from {T0_MIN}",
        "test_starts": f"every {TEST_STEP} pairs from {T0_MIN} to {n_pairs - 1 - H}; horizon 0..{H}",
        "readout": f"kNN k = {KNN_K}, standardized coordinates, fitted on training-recording pairs with all four reference values finite",
        "spreads": "embedding: sqrt(mean ||Y_train - mean||^2) of the 4000 pairs; angles: RMS wrapped deviation from the "
                   "circular mean of the training-recording labels; omegas: std of the training-recording labels",
        "horizon_definition": "FIRST h (frames) at which the error EXCEEDS 0.25 / 0.5 of the spread; frames = null with "
                              "measurable = true: never within 60; measurable = false: the read-out of the TRUE embedding "
                              "already exceeds the threshold in the window (reason given), so no forecast horizon can be read",
        "common_start_points": "every model (all q, plain) and every baseline (persistence, analog, read-out floor) is "
                               "scored on the identical test start points",
        "short_horizon_caveat": f"pair t0 contains frame t0 + {lag}: for h <= {lag} the first frame of the target pair was already "
                                "seen, so those horizons are not pure forecasts",
        "analog": "nearest training-recording pair to y_t0 (raw embedding coordinates, Euclidean) among pairs with 60 future "
                  "pairs in their recording; forecast = that recording's actual next 60 pairs",
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "sklearn": sklearn.__version__}, "blas_threads": C.THREADS}}

    # ---- 1. embed every recording ----
    cache = out_res / "trajectories.npz"
    frames = load_processed_frames(C.NAME, C.RES, C.COLOR)
    index = sample_pair_index(C.NAME, N_MAIN, seed=SEED)
    X4 = build_pairs(frames, index, lag).astype(np.float64)
    S_rec = np.stack([recording_states_mid(C.NAME, rec_clips[r], lag) for r in range(100)])       # (100, n_pairs, 4)
    E_rec = np.stack([np.concatenate([ref["total energy"][c] for c in rec_clips[r]])[lag // 2: lag // 2 + n_pairs]
                      for r in range(100)]) - C.E_REST
    if reuse and cache.exists():
        z = np.load(cache, allow_pickle=False)
        old = {lab: (f"Isomap-{EMB[lab][1]}" if EMB[lab][0] == "isomap" else lab) for lab in labs}   # pre-review keys
        key = {lab: (lab if f"traj_{lab}" in z.files else old[lab]) for lab in labs}
        traj = {lab: z[f"traj_{key[lab]}"] for lab in labs}
        Ytr = {lab: z[f"Y_train_{key[lab]}"] for lab in labs}
        info_old = json.loads(str(z["info_json"]))
        emb_info = {lab: info_old[key[lab]] for lab in labs}
        if any(key[lab] != lab for lab in labs):     # rewrite the cache once with the labels that show k
            np.savez_compressed(cache, info_json=json.dumps(C.jsonable(emb_info)),
                                **{f"traj_{lab}": traj[lab] for lab in labs}, **{f"Y_train_{lab}": Ytr[lab] for lab in labs})
        log("re-used cached trajectories", t0)
    else:
        embs, emb_info, Ytr = {}, {}, {}
        for lab, (m, d, kw) in EMB.items():
            tk = time.time()
            if m == "isomap":
                np.random.seed(SEED)
            embs[lab] = make_embedder(m, d, **kw).fit(X4)
            Ytr[lab] = embs[lab].Y_train
            info = embs[lab].info()
            info["self_check_max_abs_diff"] = float(np.abs(embs[lab].transform(X4[:500]) - Ytr[lab][:500]).max())
            if m == "dm":
                info["matches_geometry_selection"] = info["selected_eigenvectors"] == ch["DM"]["selected_psi"]
            emb_info[lab] = info
            log(f"fitted {lab}: self-check {info['self_check_max_abs_diff']:.2e} {info.get('selected_eigenvectors', '')} "
                f"({time.time() - tk:.0f} s)", t0)
        traj = {lab: np.empty((100, n_pairs, EMB[lab][1])) for lab in labs}
        tk = time.time()
        batch = 6
        for b in range(0, 100, batch):
            rr = range(b, min(100, b + batch))
            Xb = np.concatenate([recording_pairs(frames, rec_clips[r], lag) for r in rr]).astype(np.float64)
            for lab in labs:
                traj[lab][b:b + len(rr)] = embs[lab].transform(Xb).reshape(len(rr), n_pairs, -1)
            log(f"  embedded recordings {b + len(rr)}/100 ({time.time() - tk:.0f} s)", t0)
        np.savez_compressed(cache, info_json=json.dumps(C.jsonable(emb_info)),
                            **{f"traj_{lab}": traj[lab] for lab in labs}, **{f"Y_train_{lab}": Ytr[lab] for lab in labs})
    summary["embedders"] = emb_info
    del X4

    tr, va, te = recs["train"], recs["val"], recs["test"]
    S_tr = S_rec[tr].reshape(-1, 4)
    spread = {lab: {"emb": float(np.sqrt(((Ytr[lab] - Ytr[lab].mean(0)) ** 2).sum(1).mean())),
                    "theta1": C.circular_spread(S_tr[:, 0]), "theta2": C.circular_spread(S_tr[:, 1]),
                    "omega1": float(np.nanstd(S_tr[:, 2])), "omega2": float(np.nanstd(S_tr[:, 3]))} for lab in labs}
    summary["spreads"] = {lab: {**s, "theta1_deg": np.degrees(s["theta1"]), "theta2_deg": np.degrees(s["theta2"])}
                          for lab, s in spread.items()}

    # ---- read-out (fit on training recordings) and its quality on test recordings ----
    ro, ro_q = {}, {}
    for lab in labs:
        ro[lab] = Readout(traj[lab][tr].reshape(-1, EMB[lab][1]), S_tr)
        Yte, Ste = traj[lab][te].reshape(-1, EMB[lab][1]), S_rec[te].reshape(-1, 4)
        P = ro[lab].predict(Yte)
        q = {"n_fit": ro[lab].n_fit}
        for j, v in enumerate(STATE_METRICS):
            m = np.isfinite(Ste[:, j])
            if v.startswith("theta"):
                # R^2 of sin and cos, averaged (same convention as the embedding tables)
                r2 = []
                for f in (np.sin, np.cos):
                    y, p = f(Ste[m, j]), f(P[m, j])
                    r2.append(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
                q[v] = {"r2": float(np.mean(r2)), "rms_deg": float(np.degrees(np.sqrt((data.wrap_angle(P[m, j] - Ste[m, j]) ** 2).mean()))),
                        "median_abs_deg": float(np.degrees(np.median(np.abs(data.wrap_angle(P[m, j] - Ste[m, j]))))), "n": int(m.sum())}
            else:
                y, p = Ste[m, j], P[m, j]
                q[v] = {"r2": float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                        "rms": float(np.sqrt(((y - p) ** 2).mean())), "n": int(m.sum())}
        ro_q[lab] = q
        log(f"read-out {lab} on TEST recordings: " + ", ".join(f"{v} R2 {q[v]['r2']:.3f}" for v in STATE_METRICS), t0)
    summary["readout_on_test_recordings"] = ro_q

    # ---- 2. pooled DMD on training recordings ----
    pooled = {}
    for lab in labs:
        trajs = [traj[lab][r] for r in tr]
        pooled[lab] = {mkey(q): fit_dmd(trajs, q, None if q == 1 else "gd") for q in Q_CAND}
        log(f"pooled {lab}: " + "; ".join(f"{k} r={m['rank']} unstable={m['n_unstable']} "
                                          f"f1={m['modes'][0]['f_hz'] if m['modes'] else float('nan'):.2f}Hz"
                                          for k, m in pooled[lab].items()), t0)
    # check the vectorised forecast against src.dmd
    chk = {}
    for lab in labs:
        for q in (1, 15):
            m = pooled[lab][mkey(q)]
            r_, t_ = int(te[0]), 100
            fb = forecast_batch(m, traj[lab], [(r_, t_)], 20)[0]
            fr = (dmd.forecast(m["A"], traj[lab][r_][t_], 20) if q == 1 else
                  dmd.hankel_forecast(m["A"], traj[lab][r_][t_ - q + 1:t_ + 1].ravel(), 20, m["d"]))
            chk[f"{lab} {mkey(q)}"] = float(np.abs(fb - fr).max())
    summary["check_vectorised_forecast_vs_src_dmd_max_abs_diff"] = chk
    summary["pooled_dmd"] = {lab: {k: model_json(m) for k, m in d_.items()} for lab, d_ in pooled.items()}

    # ---- 3. validation choice of q ----
    def starts_for(rs, step):
        return [(int(r), t) for r in rs for t in range(T0_MIN, n_pairs - H, step)]

    st_val = starts_for(va, VAL_STEP)
    val_scores, pick, best_h = {}, {}, {}
    for lab in labs:
        true = np.stack([traj[lab][r][t:t + H + 1] for r, t in st_val])
        val_scores[lab] = {}
        for q in Q_CAND:
            p = forecast_batch(pooled[lab][mkey(q)], traj[lab], st_val, H)
            with np.errstate(over="ignore", invalid="ignore"):
                e = np.sqrt(((p - true) ** 2).sum(-1).mean(0)) / spread[lab]["emb"]
            val_scores[lab][mkey(q)] = float(np.mean(e[1:VAL_HMAX + 1])) if np.all(np.isfinite(e[1:VAL_HMAX + 1])) else float("inf")
        pick[lab] = min(val_scores[lab], key=val_scores[lab].get)
        best_h[lab] = min([mkey(q) for q in QS], key=val_scores[lab].get)
        log(f"validation {lab}: " + ", ".join(f"{k} {v:.3f}" for k, v in val_scores[lab].items()) + f" -> pick {pick[lab]}", t0)
    edge = {lab: pick[lab] == mkey(max(QS)) for lab in labs}
    summary["validation"] = {"scores_mean_emb_nrmse_h1_15": val_scores, "pick": pick, "best_hankel": best_h,
                             "n_starts": len(st_val), "grid": [mkey(q) for q in Q_CAND],
                             "pick_is_largest_q": edge,
                             "note": (f"pick over the extended grid (q up to {max(QS)}); " + (
                                 f"it is the LARGEST q tried for {', '.join(l for l in labs if edge[l])}: the optimum may lie "
                                 "beyond the grid" if any(edge.values()) else "the pick is inside the grid"))}

    # ---- 4. test forecasts ----
    st_te = starts_for(te, TEST_STEP)
    n_st = len(st_te)
    true_state = np.stack([S_rec[r][t:t + H + 1] for r, t in st_te])          # (n, H+1, 4)
    E_start = np.array([np.nanmedian(E_rec[r][max(0, t - E_WIN):t + E_WIN + 1]) if np.isfinite(E_rec[r][max(0, t - E_WIN):t + E_WIN + 1]).any()
                        else np.nan for r, t in st_te])
    fin = np.isfinite(E_start)
    edges = np.nanpercentile(E_start, [0, 25, 50, 75, 100])
    ebin = np.full(n_st, -1)
    ebin[fin] = np.clip(np.digitize(E_start[fin], edges[1:-1]), 0, 3)
    subsets = {"all": np.ones(n_st, bool), **{f"E_bin{b}": ebin == b for b in range(4)}}
    pool_idx = [(int(r), j) for r in tr for j in range(0, n_pairs - H)]
    fc_curves, fc_h, fc_mid, ps_h, store = {}, {}, {}, {}, {}
    for lab in labs:
        Y = traj[lab]
        true_emb = np.stack([Y[r][t:t + H + 1] for r, t in st_te])
        preds = {mkey(q): forecast_batch(pooled[lab][mkey(q)], Y, st_te, H) for q in Q_CAND}
        preds["persistence"] = np.repeat(true_emb[:, :1], H + 1, axis=1)
        pool = np.stack([Y[r][j] for r, j in pool_idx])
        nn = NearestNeighbors(n_neighbors=1, algorithm="brute").fit(pool)
        _, ii = nn.kneighbors(true_emb[:, 0])
        preds["analog"] = np.stack([Y[pool_idx[i][0]][pool_idx[i][1]:pool_idx[i][1] + H + 1] for i in ii[:, 0]])
        errs = {k: errors(p, true_emb, true_state, ro[lab]) for k, p in preds.items()}
        errs["readout_floor"] = errors(true_emb, None, true_state, ro[lab])
        fc_curves[lab] = {k: {s: curves(e, msk, spread[lab]) for s, msk in subsets.items()} for k, e in errs.items()}
        fl = fc_curves[lab]["readout_floor"]
        fc_h[lab] = {k: {s: horizons(c, fl[s]) for s, c in v.items()} for k, v in fc_curves[lab].items()}
        for k, e in errs.items():
            fc_h[lab][k]["n_nonfinite_forecasts"] = e["n_nonfinite"]
        fc_mid[lab] = {k: {f"h{h}": {m_: float(c["all"][m_][h]) for m_ in c["all"]} for h in (1, 5, 10, 15, 30, 60)}
                       for k, c in fc_curves[lab].items()}
        ps_keys = list(dict.fromkeys((pick[lab], mkey(Q_SECONDARY), "plain", "persistence", "analog")))
        ps_h[lab] = {k: per_start_horizon(errs[k]["emb"], spread[lab]["emb"]) for k in ps_keys}
        store[lab] = {"pick": preds[pick[lab]], "analog": preds["analog"], "true": true_emb}
        log(f"test {lab}: first h with emb NRMSE > 0.5: " + "; ".join(
            f"{k} {C.h_value(fc_h[lab][k]['all']['emb_nrmse']['0.5']):.0f}" for k in [mkey(q) for q in Q_CAND] + ["persistence", "analog"])
            + " | theta1 > 0.5 spread: " + "; ".join(f"{k} {C.h_value(fc_h[lab][k]['all']['theta1_norm']['0.5']):.0f}"
                                                      for k in (pick[lab], mkey(Q_SECONDARY), "persistence", "analog")), t0)
    # per-bin medians of per-start horizons
    ps_bins = {lab: {k: {f"E_bin{b}": {"median": float(np.median(v[ebin == b])), "mean": float(np.mean(v[ebin == b])),
                                       "q25": float(np.percentile(v[ebin == b], 25)), "q75": float(np.percentile(v[ebin == b], 75))}
                         for b in range(4)} for k, v in d_.items()} for lab, d_ in ps_h.items()}
    corr_E = {lab: {k: float(np.corrcoef(E_start[fin], v[fin])[0, 1]) for k, v in d_.items()} for lab, d_ in ps_h.items()}
    # JSON size: full per-energy-bin curves only for the headline models; other q keep the pooled ("all") curve
    head_keys = {lab: list(dict.fromkeys((pick[lab], mkey(Q_SECONDARY), "plain", "persistence", "analog", "readout_floor")))
                 for lab in labs}
    curves_json = {lab: {k: (v if k in head_keys[lab] else {"all": v["all"]}) for k, v in fc_curves[lab].items()} for lab in labs}
    mid_json = {lab: {k: v for k, v in fc_mid[lab].items() if k in head_keys[lab]} for lab in labs}
    qh = {lab: {k: [C.h_value(fc_h[lab][k][f"E_bin{b}"]["emb_nrmse"]["0.5"]) for b in range(4)]
                for k in (pick[lab], "analog", "persistence")} for lab in labs}
    dm_q = {lab: qh[lab][pick[lab]] for lab in labs}
    an_q = {lab: qh[lab]["analog"] for lab in labs}
    n_q1_shorter = sum(v[0] < v[1] for v in dm_q.values())
    n_q1_longer = sum(v[0] > v[1] for v in dm_q.values())
    n_upper_shorter = sum(max(v[2], v[3]) < min(v[0], v[1]) for d_ in (dm_q, an_q) for v in d_.values())
    energy_text = (f"Pooled-RMS embedding horizon per start-energy quartile [Q1..Q4] (frames; 61 = never): DMD pick "
                   + "; ".join(f"{lab} {v}" for lab, v in dm_q.items()) + "; analog "
                   + "; ".join(f"{lab} {v}" for lab, v in an_q.items())
                   + f". Upper half (Q3, Q4) shorter than both lower quartiles in {n_upper_shorter} of {2 * len(labs)} "
                   f"DMD/analog cases. DMD: lowest quartile shorter than the second in {n_q1_shorter} of {len(labs)} "
                   f"embeddings, longer in {n_q1_longer}, so the lowest energies are not consistently the most predictable.")
    summary["test"] = {
        "n_starts": n_st, "n_recordings": int(len(te)), "start_points": f"t0 = {T0_MIN}, {T0_MIN + TEST_STEP}, ..., identical for every model",
        "energy_bins": {"edges_excess_J": edges, "counts": {f"E_bin{b}": int((ebin == b).sum()) for b in range(4)},
                        "n_without_energy": int((~fin).sum()),
                        "definition": f"median reference excess energy over pairs t0 - {E_WIN} .. t0 + {E_WIN}; quartiles of the test starts"},
        "curves": curves_json, "curves_note": "per-energy-bin curves stored for the headline models only "
                                               "(validation pick, q = 30, plain, persistence, analog, read-out floor)",
        "horizons": fc_h, "errors_at_h": mid_json,
        "per_start_horizon_emb_0.5": {"by_energy_bin": ps_bins, "corr_with_start_energy": corr_E,
                                      "definition": "first h with ||y_hat - y|| / spread > 0.5 for that start; 61 = never",
                                      "per_start": {"recording": [r for r, _ in st_te], "t0": [t for _, t in st_te],
                                                    "start_excess_energy_J": E_start,
                                                    "horizon": {lab: {k: v.astype(int) for k, v in d_.items()} for lab, d_ in ps_h.items()}}},
        "energy_note": {"pooled_emb_horizon_by_quartile": qh, "text": energy_text},
    }
    hd = {}
    for lab in labs:
        hd[lab] = {"pick_key": pick[lab], "pick_is_largest_q_tried": edge[lab], "threshold": 0.5}
        for name, k in (("dmd_pick", pick[lab]), (f"dmd_q{Q_SECONDARY}_secondary", mkey(Q_SECONDARY)), ("plain", "plain"),
                        ("persistence", "persistence"), ("analog", "analog"), ("readout_floor", "readout_floor")):
            hd[lab][name] = {m_: fc_h[lab][k]["all"][m_]["0.5"] for m_ in HZ_KEYS if m_ in fc_h[lab][k]["all"]}
    summary["test"]["headline"] = hd

    # ---- 5. frequencies: low-energy windows ----
    nm = C.normal_modes()
    win_starts = list(range(0, n_pairs - LOW_WIN + 1, LOW_WIN))
    wins = [(int(r), s) for r in tr for s in win_starts]
    wE = np.array([np.nanmedian(E_rec[r][s:s + LOW_WIN]) if np.isfinite(E_rec[r][s:s + LOW_WIN]).mean() >= 0.5 else np.nan
                   for r, s in wins])
    cut = np.nanpercentile(wE, 100 * LOW_FRAC)
    low = [w for w, e in zip(wins, wE) if np.isfinite(e) and e <= cut]
    th_low = np.concatenate([S_rec[r][s:s + LOW_WIN, :2] for r, s in low])
    low_info = {"n_windows_total": len(wins), "n_low": len(low), "window_pairs": LOW_WIN, "energy_cut_excess_J": float(cut),
                "energy_range_excess_J": [float(np.nanmin(wE)), float(cut)],
                "theta1_abs_p95_deg": float(np.degrees(np.nanpercentile(np.abs(data.wrap_angle(th_low[:, 0])), 95))),
                "theta2_abs_p95_deg": float(np.degrees(np.nanpercentile(np.abs(data.wrap_angle(th_low[:, 1])), 95))),
                "windows": low}
    lowfit = {}
    for lab in labs:
        trajs = [traj[lab][r][s:s + LOW_WIN] for r, s in low]
        lowfit[lab] = {"plain": fit_dmd(trajs, 1, None), f"hankel_q{LOW_Q}": fit_dmd(trajs, LOW_Q, "gd")}
    ref_trajs = []
    for r, s in low:
        a = S_rec[r][s:s + LOW_WIN, :2]
        if np.isfinite(a).all():
            ref_trajs.append(data.wrap_angle(a))
    lowfit["reference angles"] = {f"hankel_q{LOW_Q}": fit_dmd(ref_trajs, LOW_Q, "gd")} if len(ref_trajs) >= 3 else {}
    low_info["n_windows_reference_angles_all_finite"] = len(ref_trajs)

    def near(modes, f):
        if not modes:
            return None
        j = int(np.argmin([abs(m["f_hz"] - f) for m in modes]))
        return {**modes[j], "amplitude_rank": j + 1}

    low_json = {}
    for lab, fits in lowfit.items():
        low_json[lab] = {}
        for k, m in fits.items():
            low_json[lab][k] = {**model_json(m), "closest_to_mode1": near(m["modes"], nm["f_hz"][0]),
                                "closest_to_mode2": near(m["modes"], nm["f_hz"][1])}
    summary["frequencies"] = {"normal_modes_rod_model": nm, "low_energy": {"windows": low_info, "fits": low_json},
                              "interpretation": (
                                  "Mode 1: ~1.07-1.09 Hz in every fit, in phase in the reference angles (model 1.02 Hz). "
                                  "The ~2.15-2.19 Hz line in the embedding fits is 2x the fundamental (a harmonic; frames are a "
                                  "nonlinear function of the angles), NOT mode 2. Mode 2 IS present: in the reference-angle DMD the "
                                  "largest mode is anti-phase at ~1.6-1.8 Hz with a shape matching the model's mode 2, softened "
                                  "~20-27 % below 2.23 Hz by the large arm-2 amplitude (these windows still reach |theta2| ~ 60-85 deg). "
                                  "Note the +-3 % harmonic band around 2x1.075 Hz (2.09-2.22 Hz) nearly reaches the model's 2.23 Hz. "
                                  "Details: results/phase4/double_pendulum/low_energy_modes.json"),
                              "pooled_top_modes": {lab: {k: pooled[lab][k]["modes"][:N_TOP_MODES] for k in ("plain", pick[lab])}
                                                   for lab in labs}}
    for lab, fits in low_json.items():
        for k, m in fits.items():
            top = ", ".join(f"{x['f_hz']:.2f}" for x in m["top_modes"][:4])
            log(f"low-energy {lab} {k}: top f (Hz) {top}; closest to {nm['f_hz'][0]:.2f}: "
                f"{m['closest_to_mode1']['f_hz'] if m['closest_to_mode1'] else float('nan'):.2f} (rank "
                f"{m['closest_to_mode1']['amplitude_rank'] if m['closest_to_mode1'] else '-'}), to {nm['f_hz'][1]:.2f}: "
                f"{m['closest_to_mode2']['f_hz'] if m['closest_to_mode2'] else float('nan'):.2f}", t0)

    summary["runtime_s"] = time.time() - t0
    with open(out_res / "dynamics.json", "w") as f:
        json.dump(C.jsonable(summary, sig=4), f, indent=1)      # floats rounded to 4 significant digits

    # ===================== figures =====================
    tt = np.arange(H + 1)
    pick_txt = {lab: f"{pick[lab]}" + (", largest q tried" if edge[lab] else "") for lab in labs}
    # 1. forecast error vs horizon
    panels = [("emb_nrmse", "embedding NRMSE", "emb"), ("theta1_rms_deg", "θ1 RMS error (deg)", "theta1"),
              ("theta2_rms_deg", "θ2 RMS error (deg)", "theta2"), ("omega1_norm", "ω1 NRMSE", "omega1"),
              ("omega2_norm", "ω2 NRMSE", "omega2")]
    fig, axes = plt.subplots(len(labs), len(panels), figsize=(18, 3.5 * len(labs) + 0.8), squeeze=False)
    handles = {}
    for i, lab in enumerate(labs):
        cv = fc_curves[lab]
        series = [("plain", "plain DMD", COLORS["plain"], "-"),
                  (pick[lab], "Hankel DMD, validation pick (q in each row's first title)", COLORS["pick"], "-"),
                  ("persistence", "persistence", COLORS["persistence"], "--"),
                  ("analog", "analog (nearest training state)", COLORS["analog"], "-"),
                  ("readout_floor", "read-out of the TRUE embedding (floor; state panels)", COLORS["floor"], ":")]
        for j, (key, title, var) in enumerate(panels):
            ax = axes[i, j]
            ax.axvspan(0, lag, color="#fff3bf", alpha=0.7, lw=0)
            top = 1.6 if not var.startswith("theta") else max(1.15 * np.degrees(spread[lab][var]), 10)
            ymax = 0.0
            for k, name, col, ls in series:
                if (k == "readout_floor" and var == "emb") or (k == pick[lab] and pick[lab] == "plain" and name.startswith("Hankel")):
                    continue
                y = np.asarray(cv[k]["all"][key], float)
                ln, = ax.plot(tt, y, ls, color=col, lw=1.6)
                handles.setdefault(name, ln)
                ymax = max(ymax, np.inf if not np.all(np.isfinite(y)) else float(y.max()))
            for thr in C.THRESHOLDS:
                ax.axhline(np.degrees(thr * spread[lab][var]) if var.startswith("theta") else thr, color="0.5", lw=0.7, ls=":")
            ax.set_ylim(0, top)
            if ymax > top:
                ax.text(0.98, 0.97, "▲ y-axis clipped:\nsome curves go higher", transform=ax.transAxes, ha="right", va="top",
                        fontsize=7, color="0.3", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.7", lw=0.5))
            ax.set_title(f"{lab}: {title}" + (f"\nDMD pick: {pick_txt[lab]}" if j == 0 else ""), fontsize=10)
            ax.set_xlabel("horizon h (frames, 1/60 s)")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    extra = [Line2D([], [], color="0.5", lw=0.7, ls=":"), Patch(color="#fff3bf")]
    fig.legend(list(handles.values()) + extra,
               list(handles.keys()) + ["25 % and 50 % of the spread", f"h ≤ τ = {lag}: target's first frame already seen"],
               loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Forecasts on 10 test recordings ({n_st} identical start points for every model), τ = {lag}", y=1.0)
    fig.tight_layout(rect=(0, 0.07, 1, 0.98))
    fig.savefig(out_fig / "forecast_error_vs_horizon.png", dpi=150)
    plt.close(fig)

    # 2. horizon vs energy
    fig, axes = plt.subplots(2, len(labs), figsize=(5.4 * len(labs), 8.8), squeeze=False, sharey="row")
    rng = np.random.default_rng(0)
    centers = [float(np.median(E_start[ebin == b])) for b in range(4)]
    models = lambda lab: ((pick[lab], COLORS["pick"]), ("analog", COLORS["analog"]), ("persistence", COLORS["persistence"]))
    for i, lab in enumerate(labs):
        ax = axes[0, i]
        for k, col in models(lab):
            v = ps_h[lab][k]
            ax.scatter(E_start[fin], v[fin] + rng.uniform(-0.4, 0.4, fin.sum()), s=5, color=col, alpha=0.25, linewidths=0)
            ax.plot(centers, [ps_bins[lab][k][f"E_bin{b}"]["median"] for b in range(4)], "o-", color=col, lw=2)
        ax.axvline(C.E_FLIP_ARM2, color="#e8590c", ls="--", lw=1)
        ax.text(C.E_FLIP_ARM2, 33, " arm 2 can\n point up", color="#e8590c", fontsize=8, va="center")
        ax.axhline(H + 1, color="0.6", lw=0.6)
        ax.set_ylim(-1, H + 3)
        ax.set_xlim(left=0)
        ax.set_xlabel("reference excess energy at the start (J)")
        if i == 0:
            ax.set_ylabel(f"per-start horizon (frames):\nfirst h with error > 0.5 spread ({H + 1} = never)")
        ax.set_title(f"{lab} (DMD pick {pick_txt[lab]})", fontsize=10.5)
        ax = axes[1, i]
        w = 0.25
        for j, (k, col) in enumerate(models(lab)):
            vals = [C.h_value(fc_h[lab][k][f"E_bin{b}"]["emb_nrmse"]["0.5"]) for b in range(4)]
            C.bars_with_never(ax, np.arange(4) + (j - 1) * w, vals, w, col)
        ax.set_xticks(range(4))
        ax.set_xticklabels([f"Q{b + 1}\n{edges[b]:.2f}–{edges[b + 1]:.2f} J" for b in range(4)], fontsize=8.5)
        ax.set_ylim(0, H + 14)
        if i == 0:
            ax.set_ylabel("horizon (frames), embedding NRMSE > 0.5\n(pooled RMS over the energy quartile)")
        ax.set_title(f"{lab}: horizon by energy quartile", fontsize=10.5)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hl = [Patch(color=COLORS["pick"]), Patch(color=COLORS["analog"]), Patch(color=COLORS["persistence"]),
          Line2D([], [], color="k", marker="o", lw=2), Patch(facecolor="white", edgecolor="k", hatch="////")]
    fig.legend(hl, ["Hankel DMD (validation pick)", "analog", "persistence", "median per energy quartile (top row)",
                    "never within 1 s"], loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Forecast horizon vs reference energy at the start, τ = {lag} "
                 "(top: one dot per forecast, jittered; bottom: pooled RMS per quartile)", y=1.0)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    fig.savefig(out_fig / "horizon_vs_energy.png", dpi=150)
    plt.close(fig)

    # 3. low-energy frequencies
    cols_ = list(lowfit)
    fig, axes = plt.subplots(1, len(cols_), figsize=(4.6 * len(cols_), 4.0), squeeze=False)
    for ax, lab in zip(axes[0], cols_):
        for k, m in lowfit[lab].items():
            mm = [x for x in m["modes"] if x["f_hz"] < 8]
            col = COLORS["pick"] if k.startswith("hankel") else COLORS["plain"]
            ml, sl, bl = ax.stem([x["f_hz"] for x in mm], [x["amplitude_rel"] for x in mm], linefmt="-", markerfmt="o", basefmt=" ",
                                 label=k)
            plt.setp(sl, color=col, lw=1.2)
            plt.setp(ml, color=col, ms=4)
        for f, name in zip(nm["f_hz"], ("mode 1", "mode 2")):
            ax.axvline(f, color="k", ls="--", lw=1)
            ax.text(f, 1.04, f" {name}\n {f:.2f} Hz", fontsize=8, va="bottom")
        ax.set_xlim(0, 8)
        ax.set_ylim(0, 1.25)
        ax.set_xlabel("DMD frequency (Hz)")
        ax.set_ylabel("relative mode amplitude")
        if lab == "reference angles":
            ax.set_title(f"reference angles (labels):\n{len(ref_trajs)} of the {len(low)} windows (no missing angle)", fontsize=10)
        else:
            ax.set_title(f"{lab}:\nall {len(low)} windows", fontsize=10)
        ax.legend(fontsize=8, loc="center right")
    fig.suptitle(f"Lowest-{LOW_FRAC:.0%}-energy 2-s windows of the training recordings (excess energy ≤ {cut:.3f} J; "
                 f"|θ1| ≲ {low_info['theta1_abs_p95_deg']:.0f}°, |θ2| ≲ {low_info['theta2_abs_p95_deg']:.0f}°): "
                 f"DMD frequencies vs the rod model's normal modes (dashed), τ = {lag}\n"
                 "Which lines are harmonics of the ~1.08 Hz fundamental and which are mode 2: see low_energy_modes.png",
                 y=1.06, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out_fig / "dmd_low_energy_frequencies.png", dpi=150)
    plt.close(fig)

    # 4. pooled spectra
    fig, axes = plt.subplots(1, len(labs), figsize=(5.2 * len(labs), 3.8), squeeze=False)
    for ax, lab in zip(axes[0], labs):
        for k, col in (("plain", COLORS["plain"]), (pick[lab], COLORS["pick"])):
            mm = [x for x in pooled[lab][k]["modes"] if x["f_hz"] < 15][:30]
            ml, sl, _ = ax.stem([x["f_hz"] for x in mm], [x["amplitude_rel"] for x in mm], linefmt="-", markerfmt="o", basefmt=" ", label=k)
            plt.setp(sl, color=col, lw=1.1)
            plt.setp(ml, color=col, ms=3.5)
            if pick[lab] == "plain":
                break
        for f in nm["f_hz"]:
            ax.axvline(f, color="k", ls="--", lw=1)
        ax.set_xlabel("DMD frequency (Hz)")
        ax.set_ylabel("relative mode amplitude")
        ax.set_title(f"{lab}: pooled model (all energies)", fontsize=10.5)
        ax.legend(fontsize=8)
    fig.suptitle(f"DMD spectra fitted on all 80 training recordings, τ = {lag} (dashed: rod-model normal modes; "
                 "30 largest oscillatory modes below 15 Hz)", y=1.03)
    fig.tight_layout()
    fig.savefig(out_fig / "dmd_pooled_spectrum.png", dpi=150)
    plt.close(fig)

    # 5. example forecasts (one test recording, three start points)
    r_ex = int(te[np.argsort([np.nanmedian(E_rec[r]) for r in te])[len(te) // 2]])
    ex_idx = [i for i, (r, t) in enumerate(st_te) if r == r_ex][::18][:3]
    fig, axes = plt.subplots(2, len(labs), figsize=(5.6 * len(labs), 6.4), squeeze=False)
    tsec = np.arange(n_pairs) / C.FPS
    for j, lab in enumerate(labs):
        ax = axes[0, j]
        ax.plot(tsec, traj[lab][r_ex][:, 0], color="0.3", lw=1, label="true (embedded video)")
        ax2 = axes[1, j]
        ax2.plot(*C.break_wraps(tsec, np.degrees(data.wrap_angle(S_rec[r_ex][:, 0]))), color="0.3", lw=1, label="reference θ1")
        for n_, i in enumerate(ex_idx):
            r_, t_ = st_te[i]
            th = tsec[t_:t_ + H + 1]
            for key, col in (("pick", COLORS["pick"]), ("analog", COLORS["analog"])):
                y = store[lab][key][i]
                ax.plot(th, y[:, 0], color=col, lw=1.8, label=(f"DMD {pick[lab]}" if key == "pick" else "analog") if n_ == 0 else None)
                ax2.plot(*C.break_wraps(th, np.degrees(ro[lab].predict(y)[:, 0])), color=col, lw=1.8)
            ax.axvline(tsec[t_], color="0.6", lw=0.6, ls=":")
            ax2.axvline(tsec[t_], color="0.6", lw=0.6, ls=":")
        ax.set_title(f"{lab}, test recording {r_ex}: coordinate 1", fontsize=10)
        ax.set_xlabel("time (s)")
        ax.legend(fontsize=8)
        ax2.set_title(f"{lab}: θ1 read out from the forecast", fontsize=10)
        ax2.set_xlabel("time (s)")
        ax2.set_ylabel("θ1 (deg, wrapped to ±180)")
        ax2.set_xlim(ax.get_xlim())
    fig.suptitle(f"Example 1-s forecasts from three start points (τ = {lag}; dotted: start times)", y=1.0)
    fig.tight_layout()
    fig.savefig(out_fig / "example_forecasts.png", dpi=150)
    plt.close(fig)

    # 6. validation scores
    fig, ax = plt.subplots(figsize=(9, 3.9))
    w = 0.8 / len(labs)
    keys = [mkey(q) for q in Q_CAND]
    for i, lab in enumerate(labs):
        vals = [min(val_scores[lab][k], 3) for k in keys]
        ax.bar(np.arange(len(keys)) + (i - 1) * w, vals, w, label=f"{lab} (pick {pick[lab]})")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, rotation=20)
    ax.set_ylabel(f"mean embedding NRMSE, h = 1..{VAL_HMAX}")
    ax.set_title(f"Model choice on the 10 validation recordings, τ = {lag} (lower is better; capped at 3)\n"
                 f"q = {max(QS)} is the largest q tried" + (": the pick sits at the edge of the grid" if any(edge.values()) else ""))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_fig / "validation_selection.png", dpi=150)
    plt.close(fig)
    log(f"done; runtime {time.time() - t0:.0f} s", t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lag", type=int, required=True, choices=(4, 8))
    ap.add_argument("--reuse-embeddings", action="store_true")
    a = ap.parse_args()
    main(a.lag, a.reuse_embeddings)
