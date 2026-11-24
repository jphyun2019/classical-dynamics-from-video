"""Phase 3: DMD on the FULL single pendulum (large librations and full rotations).

Data: the lab's single_pendulum set (rigid rod, theta'' = -c sin theta, c = 3g/2L = 29.43 s^-2,
omega0 = sqrt(c) = 5.42 rad/s; theta0 ~ U(0, 2pi), omega0 ~ U(-10, 10); 31% of clips rotate).
A data point is a frame pair [frame j, frame j + 8] at 32 x 32 (Phase 1/2 decisions); a whole clip
is 52 pairs, one frame (dt = 1/60 s) apart.

Steps
 1. Fit Isomap-3 (k = 5), DM-4 (top-r_k eigenvectors), PCA-3, PCA-10 on the 4000 training pairs;
    embed every pair of every clip (train 960, val 120, test 120) with the out-of-sample maps.
 2. Pooled DMD on the 960 training trajectories: plain (affine, rank = None) and Hankel
    (q = 2, 4, 6, 10, 15, 20; Gavish-Donoho rank on the centred data, see src/dmd.py). Every GD
    result records n_rows = q*d (+1 constant row) and gd_reliable = (q*d >= 20); src/dmd.py warns
    that the GD rank is unreliable for Hankel matrices with fewer than ~20 rows.
 3. Frequency vs energy: exact angular frequency of each clip from its energy by quadrature;
    Hankel DMD (q = 10, GD) fitted separately in 7 energy bins; dominant fundamental vs exact.
    Dominant mode, two rules (both reported): PRIMARY = the largest-amplitude oscillatory pair
    (pre-registered); SECONDARY = the largest time-weighted amplitude (Kou & Zhang 2017; added post
    hoc after the first run showed damped or harmonic modes winning). The mode closest to the exact
    frequency is kept as a diagnostic only.
 4. Forecasts on TEST clips from a common origin pair t0 = 19 (so every q <= 20 has its delay
    window), horizons h = 0..32 (pair t0 + h <= 51): embedding NRMSE and kNN-read-out state errors,
    for librating and rotating clips; baselines persistence and read-out of the true trajectory.
    The model is chosen per embedding on the 120 VALIDATION clips among plain DMD (q = 1) and Hankel
    q in {2, 4, 6, 10, 15, 20} (lowest mean embedding NRMSE over h = 1..32). This is a pick among the
    tested values, not an optimum; the summary flags when the pick is the largest q tested. Fixed
    q = 10 and q = 20 are reported side by side with the pick.
    Also: per-energy-bin q = 10 models (bin chosen from the read-out of the first 20 embedded points,
    i.e. the pairs up to the origin).
    Horizon convention (same as the other Phase 3 scripts): the FIRST h at which the normalised error
    EXCEEDS the threshold (0.25 / 0.5); null ("never") = not exceeded within the window of 32 frames,
    which is stored with each horizon.
    A pair spans 8 frames, so the history up to pair t0 already contains frames up to t0 + 8: for
    h <= 8 the first frame of the target pair t0 + h was already seen, and very short horizons are
    not pure forecasts.
 5. Nearest-neighbour frame lookup of forecast points (h = 0, 8, ..., 40; frame t0 + 40 = 59 is the
    last frame): aggregate angle errors over ALL 120 test clips for plain DMD and the best Hankel q
    (Isomap-3, DM-4), with the lookup of the true embedding as a floor; frames shown for one
    librating and one rotating clip.

Exact frequencies (E = omega^2 / 2 - c cos theta, separatrix E = c):
  libration (E < c): amplitude A = arccos(-E / c), k = sin(A / 2),
      T = 4 int_0^A dtheta / sqrt(2 (E + c cos theta)) = (4 / omega0) int_0^{pi/2} dphi / sqrt(1 - k^2 sin^2 phi)
      (substitution sin(theta / 2) = k sin phi), evaluated with scipy quad; checked against 4 K(k^2) / omega0.
  rotation (E > c): one revolution T = int_0^{2 pi} dtheta / sqrt(2 (E + c cos theta)) (smooth integrand,
      scipy quad); checked against 2 k K(k^2) / omega0 with k^2 = 2c / (E + c).
  Omega = 2 pi / T. The frame sequence repeats once per libration period / once per revolution, so
  Omega is the fundamental of the embedded trajectory.

DMD uses src/dmd.py as fixed during Phase 3: affine models are truncated on the CENTRED data and
keep the constant eigenvalue at exactly 1 at any coordinate scale. Embedding coordinates are used raw
(an early rescaling workaround for the old truncation was dropped; it changes nothing now).

Run:  python -I scripts/phase3_pendulum.py [--reuse-embeddings]
Outputs: results/phase3/pendulum/{summary.json, trajectories.npz, forecasts.npz},
         figures/phase3/pendulum/*.png
"""
from __future__ import annotations

import argparse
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
from scipy import integrate, special  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors  # noqa: E402

from src import data, dmd, evaluate, plotting, settings  # noqa: E402
from src.embedders import make_embedder  # noqa: E402
from src.paths import FIGURES, RESULTS  # noqa: E402
from src.preprocess import clip_pairs, load_processed_frames, make_point_set, states_mid  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

NAME = settings.PENDULUM
LAG = settings.MAIN_LAG
INFO = data.get_info(NAME)
DT = INFO.dt
N_PAIRS = INFO.n_frames - LAG                    # 52 pairs per clip
G, L_ROD = INFO.params["g"], INFO.params["l"]
C = 3 * G / (2 * L_ROD)                          # 29.43 s^-2
OMEGA0 = float(np.sqrt(C))
OUT_RES = RESULTS / "phase3" / "pendulum"
OUT_FIG = FIGURES / "phase3" / "pendulum"

EMBEDDINGS = {                                   # label -> (method, d, kwargs)
    "Isomap-3": ("isomap", 3, {"n_neighbors": 5}),
    "DM-4": ("dm", 4, {}),
    "PCA-3": ("pca", 3, {}),
    "PCA-10": ("pca", 10, {}),
}
COLORS = {"Isomap-3": "#2a78d6", "DM-4": "#eb6834", "PCA-3": "#1baf7a", "PCA-10": "#eda100"}
QS = (2, 4, 6, 10, 15, 20)
Q_CANDIDATES = (1,) + QS                         # validation candidates; q = 1 is plain DMD
Q_FIXED = (10, 20)                               # always reported next to the validation pick
Q_BIN = 10
GD_MIN_ROWS = 20                                 # GD rank reliable only if q * d >= 20 (src/dmd.py)
T0 = 19                                          # forecast origin (pair index): q = 20 uses pairs 0..19
H_MAX = N_PAIRS - 1 - T0                         # 32 steps: last pair with a true embedding
LOOKUP_H = (0, 8, 16, 24, 32, 40)                # frame lookup horizons (frame T0 + 40 = 59, the last)
THRESHOLDS = (0.25, 0.5)
KNN_K = 10
ANGLE_RANDOM_RMS = np.pi / np.sqrt(3)            # RMS wrapped error of a uniformly random angle

# Energy bins in units of E / c (libration amplitude A = arccos(-E/c) in brackets)
BIN_EDGES = np.array([-1.0, -0.5, np.cos(np.radians(80)), np.cos(np.radians(40)), 1.0, 1.25, 1.8, np.inf])
BIN_NAMES = ["L1 lib A<60", "L2 lib A 60-100", "L3 lib A 100-140", "L4 near-sep lib A>140",
             "R1 rot E/c 1-1.25", "R2 rot E/c 1.25-1.8", "R3 rot E/c>1.8"]


# --- physics -------------------------------------------------------------------------------------
def energy(theta, omega):
    return 0.5 * np.asarray(omega) ** 2 - C * np.cos(theta)


def exact_period(E: float) -> tuple[float, float]:
    """(T by quadrature, T from the complete elliptic integral) for energy E."""
    if E < C:
        A = np.arccos(np.clip(-E / C, -1, 1))
        k2 = np.sin(A / 2) ** 2
        quad = integrate.quad(lambda p: 1 / np.sqrt(1 - k2 * np.sin(p) ** 2), 0, np.pi / 2, limit=400,
                              epsabs=1e-12, epsrel=1e-12)[0]
        return 4 / OMEGA0 * quad, 4 * special.ellipk(k2) / OMEGA0
    quad = integrate.quad(lambda th: 1 / np.sqrt(2 * (E + C * np.cos(th))), 0, 2 * np.pi, limit=400,
                          epsabs=1e-12, epsrel=1e-12)[0]
    k2 = 2 * C / (E + C)
    return quad, 2 * np.sqrt(k2) * special.ellipk(k2) / OMEGA0


def ode_period_check(S: np.ndarray, clip_ids: np.ndarray, T: np.ndarray) -> dict:
    """Integrate theta'' = -c sin theta for one exact period from the clip's first state; the state
    must return (theta mod 2 pi, omega). Independent check of the period formulas."""
    errs = []
    for c in clip_ids:
        sol = integrate.solve_ivp(lambda t, y: [y[1], -C * np.sin(y[0])], (0, T[c]), S[c, 0], rtol=1e-11, atol=1e-11)
        errs.append([abs(float(data.wrap_angle(sol.y[0, -1] - S[c, 0, 0]))), abs(float(sol.y[1, -1] - S[c, 0, 1]))])
    errs = np.array(errs)
    return {"n_clips": len(clip_ids), "max_theta_return_error_rad": float(errs[:, 0].max()),
            "max_omega_return_error": float(errs[:, 1].max())}


def clip_physics(S: np.ndarray) -> dict:
    E_all = energy(S[..., 0], S[..., 1])
    E = E_all.mean(1)
    T = np.array([exact_period(e) for e in E])
    return {"E": E, "E_over_c": E / C, "E_drift": E_all.max(1) - E_all.min(1), "T": T[:, 0],
            "T_elliptic": T[:, 1], "Omega": 2 * np.pi / T[:, 0], "rotating": E > C,
            "amplitude_deg": np.where(E < C, np.degrees(np.arccos(np.clip(-E / C, -1, 1))), np.nan),
            "bin": np.digitize(E / C, BIN_EDGES[1:-1])}


# --- embedding -------------------------------------------------------------------------------------
def fit_and_embed(frames, clips_all) -> dict:
    P = make_point_set(NAME, LAG, res=settings.RES, n=settings.N_POINTS, seed=settings.SEED)
    X = np.asarray(P["X"], dtype=np.float64)
    out = {"index": P["index"], "states_mid": P["states_mid"], "Y_train": {}, "traj": {}, "info": {},
           "seconds": {}}
    embs = {}
    for lab, (m, d, kw) in EMBEDDINGS.items():
        t = time.time()
        embs[lab] = make_embedder(m, d, **kw).fit(X)
        out["Y_train"][lab] = embs[lab].Y_train
        info = embs[lab].info()
        if m == "dm":
            info["r_all"] = embs[lab].r.tolist()
        if m == "pca":
            info["explained_variance_ratio"] = embs[lab].explained_variance_ratio.tolist()
        # self-check: the out-of-sample map reproduces the training embedding
        info["self_check_max_abs_diff"] = float(np.abs(embs[lab].transform(X[:500]) - embs[lab].Y_train[:500]).max())
        out["info"][lab] = info
        out["seconds"][f"fit {lab}"] = time.time() - t
        print(f"fitted {lab}: {info.get('selected_eigenvectors', '')} self-check "
              f"{info['self_check_max_abs_diff']:.2e} ({time.time() - t:.0f} s)", flush=True)
    for lab, emb in embs.items():
        out["traj"][lab] = np.empty((len(clips_all), N_PAIRS, emb.d))
    t = time.time()
    batch = 77                                    # 77 x 52 = 4004 pairs per transform call
    for b in range(0, len(clips_all), batch):
        cl = clips_all[b:b + batch]
        Xb = np.concatenate([clip_pairs(frames, c, LAG) for c in cl]).astype(np.float64)
        for lab, emb in embs.items():
            out["traj"][lab][b:b + len(cl)] = emb.transform(Xb).reshape(len(cl), N_PAIRS, emb.d)
        print(f"  embedded clips {b + len(cl)}/{len(clips_all)} ({time.time() - t:.0f} s)", flush=True)
    out["seconds"]["transform all clips"] = time.time() - t
    return out


# --- DMD helpers --------------------------------------------------------------------------------
def fit_dmd(trajs: list[np.ndarray], q: int, rank) -> dict:
    H = trajs if q == 1 else [dmd.hankel(t, q) for t in trajs]
    X, Xp = dmd.snapshot_pairs(H)
    res = dmd.exact_dmd(X, Xp, rank=rank)
    spec = spectrum(res, X, K=len(H[0]) - 1)
    gd = res["gd"]
    qd = q * trajs[0].shape[1]
    return {"q": q, "d": trajs[0].shape[1], "A": res["A"], "lam": res["lam"], "rank": res["rank"],
            "n_rows": X.shape[0], "n_rows_qd": qd, "n_snapshots": X.shape[1],
            "gd_reliable": bool(qd >= GD_MIN_ROWS) if rank == "gd" else None,
            "relative_residual": res["relative_residual"],
            "gd_rank": gd["rank"], "gd_rank_with_constant": gd["rank_with_constant"], "gd_tau": gd["tau"],
            "gd_beta": gd["beta"], "sv_centred": gd["singular_values_centred"], **spec}


def spectrum(res: dict, X: np.ndarray, K: int) -> dict:
    """Constant mode, per-mode amplitudes and the oscillatory pairs sorted by amplitude.

    Constant (affine) mode: the mode with the largest |constant-row entry| / ||mode||; for the exact
    affine model only that eigenvector has a nonzero last entry.
    Two amplitude rules (X holds K snapshots per clip, clips back to back):
      amplitude     (pre-registered)  ||phi_j|| * RMS_k |c_jk|, c = Phi^+ X over all snapshots.
      amplitude_tw  (added after the first run; Kou & Zhang 2017, time-integrated contribution)
                    ||phi_j|| * RMS_clips |b_jc| * (1/K) sum_{k<K} |lambda_j|^k, b_c = Phi^+ x_{c,0}
                    (first snapshot of each clip). Damped modes are down-weighted by how fast they die.
    """
    lam, Phi = res["lam"], res["modes"]
    norms = np.linalg.norm(Phi, axis=0)
    i_const = int(np.argmax(np.abs(Phi[-1]) / norms))
    coef = np.linalg.lstsq(Phi, X.astype(complex), rcond=None)[0]
    amp = norms * np.sqrt((np.abs(coef) ** 2).mean(axis=1))
    b0 = coef[:, ::K]                                  # coefficients of each clip's first snapshot
    decay = np.array([np.mean(np.abs(l) ** np.arange(K)) for l in lam])
    amp_tw = norms * np.sqrt((np.abs(b0) ** 2).mean(axis=1)) * decay
    cs = dmd.continuous_spectrum(lam, DT)
    modes = []
    for j in range(len(lam)):
        if j == i_const or lam[j].imag < -1e-12:
            continue                                   # skip constant mode and the negative-imag twin
        kind = "oscillatory" if lam[j].imag > 1e-12 else ("real_positive" if lam[j].real > 0 else "real_negative")
        modes.append({"lam": [float(lam[j].real), float(lam[j].imag)], "abs": float(abs(lam[j])),
                      "omega": float(cs["omega"][j]), "f_hz": float(cs["f"][j]), "sigma": float(cs["sigma"][j]),
                      "amplitude": float(amp[j]), "amplitude_tw": float(amp_tw[j]), "kind": kind})
    osc = sorted([m for m in modes if m["kind"] == "oscillatory"], key=lambda m: -m["amplitude"])
    amax = max([m["amplitude"] for m in modes], default=1.0)
    amax_tw = max([m["amplitude_tw"] for m in modes], default=1.0)
    for m in modes:
        m["amplitude_rel"] = m["amplitude"] / amax
        m["amplitude_tw_rel"] = m["amplitude_tw"] / amax_tw
    eig_res = np.linalg.norm(res["A"] @ Phi - Phi * lam, axis=0) / norms
    return {"i_const": i_const, "lam_const": [float(lam[i_const].real), float(lam[i_const].imag)],
            "const_mode_eig_residual": float(eig_res[i_const]), "max_mode_eig_residual": float(eig_res.max()),
            "modes": sorted(modes, key=lambda m: -m["amplitude"]), "oscillatory": osc,
            "dominant": osc[0] if osc else None,
            "dominant_tw": max(osc, key=lambda m: m["amplitude_tw"]) if osc else None,
            "n_unstable": int((np.abs(lam) > 1 + 1e-9).sum()), "max_abs_lambda": float(np.abs(lam).max())}


def forecast_model(model: dict, trajs: np.ndarray, t0: int, H: int) -> np.ndarray:
    """(n_clips, H + 1, d) forecasts of pairs t0 .. t0 + H from the history up to pair t0."""
    q, d, A = model["q"], model["d"], model["A"]
    out = np.empty((len(trajs), H + 1, d))
    with np.errstate(over="ignore", invalid="ignore"):
        for i, t in enumerate(trajs):
            if q == 1:
                out[i] = dmd.forecast(A, t[t0], H)
            else:
                out[i] = dmd.hankel_forecast(A, t[t0 - q + 1:t0 + 1].ravel(), H, d)
    return out


class Readout:
    """kNN (k = 10) read-out embedding -> (sin theta, cos theta, omega), standardised coordinates."""

    def __init__(self, Y_train: np.ndarray, states_mid_train: np.ndarray):
        T, self.labels = evaluate.state_targets(NAME, states_mid_train)
        self.mu, self.sd = Y_train.mean(0), Y_train.std(0)
        self.knn = KNeighborsRegressor(n_neighbors=KNN_K).fit((Y_train - self.mu) / self.sd, T)

    def predict(self, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Z = np.nan_to_num((Y - self.mu) / self.sd, nan=1e6, posinf=1e6, neginf=-1e6)
        T = self.knn.predict(Z)
        return np.arctan2(T[:, 0], T[:, 1]), T[:, 2]


def clip_errors(pred, true_emb, th_true, om_true, ro: Readout) -> dict:
    """Per-clip squared errors (n_clips, H + 1): embedding, angle (rad^2), omega."""
    n, H1, d = pred.shape
    out = {"emb_se": None if true_emb is None else ((pred - true_emb) ** 2).sum(-1)}
    th, om = ro.predict(pred.reshape(-1, d))
    out["ang_se"] = data.wrap_angle(th.reshape(n, H1) - th_true) ** 2
    out["om_se"] = (om.reshape(n, H1) - om_true) ** 2
    out["n_nonfinite"] = int((~np.isfinite(pred)).any(axis=(1, 2)).sum())
    return out


def curves(err: dict, mask: np.ndarray, s_emb: float, s_om: float) -> dict:
    with np.errstate(over="ignore", invalid="ignore"):
        c = {"angle_rms_deg": np.degrees(np.sqrt(err["ang_se"][mask].mean(0))),
             "omega_nrmse": np.sqrt(err["om_se"][mask].mean(0)) / s_om}
        c["angle_norm"] = np.radians(c["angle_rms_deg"]) / ANGLE_RANDOM_RMS
        if err["emb_se"] is not None:
            c["emb_nrmse"] = np.sqrt(err["emb_se"][mask].mean(0)) / s_emb
    return c


def horizon(curve: np.ndarray, tau: float):
    """FIRST h (frames) at which the error EXCEEDS tau (non-finite counts as exceeding);
    frames = None ("never") if not exceeded within the window h = 0..window."""
    bad = np.flatnonzero(~(np.asarray(curve) <= tau))
    window = int(len(curve) - 1)
    if len(bad) == 0:
        return {"frames": None, "seconds": None, "exceeded": False, "window": window}
    return {"frames": int(bad[0]), "seconds": float(bad[0] * DT), "exceeded": True, "window": window}


def fmt_h(hz: dict) -> str:
    return "never" if hz["frames"] is None else str(hz["frames"])


def mkey(q: int) -> str:
    """Key of a pooled model: q = 1 is plain DMD."""
    return "plain" if q == 1 else f"q{q}"


def fkey(q: int) -> str:
    """Key of a forecast: q = 1 is plain DMD."""
    return "plain" if q == 1 else f"hankel_q{q}"


def horizons(c: dict) -> dict:
    return {k: {str(t): horizon(v, t) for t in THRESHOLDS} for k, v in c.items()
            if k in ("emb_nrmse", "angle_norm", "omega_nrmse")}


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        if np.iscomplexobj(o):
            return [[float(z.real), float(z.imag)] for z in o.ravel()]
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, complex):
        return [o.real, o.imag]
    return o


def model_summary(m: dict, n_modes: int | None = None) -> dict:
    keys = ("q", "d", "rank", "n_rows", "n_rows_qd", "gd_reliable", "n_snapshots", "relative_residual", "gd_rank",
            "gd_rank_with_constant",
            "gd_tau", "gd_beta", "lam_const", "const_mode_eig_residual", "max_mode_eig_residual", "n_unstable", "max_abs_lambda", "dominant", "dominant_tw")
    out = {k: m[k] for k in keys}
    out["oscillatory_modes"] = m["oscillatory"][:n_modes] if n_modes else m["oscillatory"]
    out["all_modes"] = m["modes"]
    return out


# --- main -------------------------------------------------------------------------------------------
def main(reuse: bool):
    t_start = time.time()
    OUT_RES.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    plotting.set_style()
    split = data.load_split(NAME, settings.SPLIT_SEED)
    clips = {k: np.array(sorted(split[k])) for k in ("train", "val", "test")}
    clips_all = np.arange(INFO.n_traj)
    S = data.load_states(NAME)
    phys = clip_physics(S)
    print(f"c = {C:.4f}, omega0 = {OMEGA0:.4f}; quad vs elliptic max rel diff "
          f"{np.abs(phys['T'] / phys['T_elliptic'] - 1).max():.2e}; energy drift max {phys['E_drift'].max():.2e}")

    # ---- 1. embeddings ----
    cache = OUT_RES / "trajectories.npz"
    reused = bool(reuse and cache.exists())
    if reused:
        z = np.load(cache, allow_pickle=False)
        emb = {"index": z["train_index"], "states_mid": z["train_states_mid"],
               "Y_train": {lab: z[f"Y_train_{lab}"] for lab in EMBEDDINGS},
               "traj": {lab: z[f"traj_{lab}"] for lab in EMBEDDINGS}}
        emb["info"] = json.loads(str(z["embedder_info_json"]))
        emb["seconds"] = json.loads(str(z["embed_seconds_json"]))
        print("re-used cached embeddings", flush=True)
    else:
        frames = load_processed_frames(NAME, settings.RES)
        emb = fit_and_embed(frames, clips_all)
    scale = {lab: float(np.sqrt(((emb["Y_train"][lab] - emb["Y_train"][lab].mean(0)) ** 2).sum(1).mean()))
             for lab in EMBEDDINGS}
    np.savez_compressed(
        cache, scale_factors=np.array([scale[lab] for lab in EMBEDDINGS]), scale_labels=np.array(list(EMBEDDINGS)),
        clips_train=clips["train"], clips_val=clips["val"], clips_test=clips["test"],
        train_index=emb["index"], train_states_mid=emb["states_mid"],
        energy=phys["E"], E_over_c=phys["E_over_c"], period=phys["T"], exact_omega=phys["Omega"],
        rotating=phys["rotating"], energy_bin=phys["bin"], amplitude_deg=phys["amplitude_deg"],
        embedder_info_json=json.dumps(jsonable(emb["info"])), embed_seconds_json=json.dumps(emb["seconds"]),
        **{f"Y_train_{lab}": emb["Y_train"][lab] for lab in EMBEDDINGS},
        **{f"traj_{lab}": emb["traj"][lab] for lab in EMBEDDINGS})

    # Raw embedding coordinates. (A first version divided each embedding by its RMS spread to work
    # around a constant-mode truncation problem in dmd.exact_dmd; the shared module now truncates the
    # CENTRED data and keeps the constant exactly, so the rescaling was dropped. scale = s_emb below.)
    traj = emb["traj"]
    Ytr = emb["Y_train"]
    tr, va, te = clips["train"], clips["val"], clips["test"]
    Om_tr = phys["Omega"][tr]
    summary = {
        "settings": {"dataset": NAME, "lag": LAG, "res": settings.RES, "n_points": settings.N_POINTS,
                     "seed": settings.SEED, "split_seed": settings.SPLIT_SEED, "dt": DT, "pairs_per_clip": N_PAIRS,
                     "embeddings": {k: {"method": v[0], "d": v[1], **v[2]} for k, v in EMBEDDINGS.items()},
                     "coordinates": "raw embedding coordinates (no rescaling)",
                     "rms_spread_train_embedding": scale,
                     "dmd": "src/dmd.exact_dmd, affine (constant row), snapshot pairs pooled within clips; "
                            "module version with centred truncation and exact constant mode (fixed in Phase 3)",
                     "plain_rank": "None (full)", "hankel_qs": QS, "hankel_rank": "Gavish-Donoho on centred data, +1 constant",
                     "gd_reliability": f"n_rows = q*d (+1 constant row); gd_reliable = (q*d >= {GD_MIN_ROWS}) "
                                       "(src/dmd.py: GD rank unreliable for fewer than ~20 Hankel rows)",
                     "dominant_mode_rule": "PRIMARY (pre-registered): oscillatory pair (0 < arg lambda < pi) with the "
                                           "largest amplitude ||phi_j|| * RMS_k |c_jk|, c = Phi^+ X over the fit snapshots; "
                                           "SECONDARY (post hoc): largest time-weighted amplitude (Kou & Zhang 2017)",
                     "forecast_origin_pair": T0, "forecast_window_h": H_MAX,
                     "forecast_candidates": "plain DMD (q = 1) and Hankel q in " + str(QS),
                     "forecast_selection": f"per embedding, lowest mean embedding NRMSE over h = 1..{H_MAX} on the 120 "
                                           "VALIDATION clips; a pick among the tested candidates, not an optimum",
                     "forecast_fixed_q_reported": Q_FIXED,
                     "short_horizon_caveat": "a pair spans 8 frames, so for h <= 8 the first frame of target pair t0 + h "
                                             "was already seen in the history up to pair t0: not a pure forecast",
                     "readout": f"kNN k = {KNN_K} on standardised coordinates, fitted on the 4000 training pairs -> "
                                "(sin theta, cos theta, omega) of the pair midpoint; theta = atan2",
                     "emb_nrmse": "sqrt(mean_clips ||y_hat - y||^2) / sqrt(mean ||Y_train - mean||^2)",
                     "angle_norm": "RMS wrapped angle error / (pi / sqrt 3) (1 = uniformly random angle); "
                                   "0.25 -> 26.0 deg, 0.5 -> 52.0 deg",
                     "omega_nrmse": "RMSE(omega) / std(omega of the 4000 training pairs)",
                     "horizon_definition": "FIRST h (frames, dt = 1/60 s) at which the error EXCEEDS the threshold "
                                           "(non-finite counts as exceeding); frames = null ('never') = not exceeded "
                                           f"within the window h = 0..{H_MAX} (stored as 'window')",
                     "bins_E_over_c_edges": BIN_EDGES, "bin_names": BIN_NAMES, "bin_q": Q_BIN},
        "physics": {"c_3g_over_2l": C, "omega0": OMEGA0, "separatrix_E": C,
                    "energy": "E = omega^2/2 - c cos theta, mean over the 60 frames of the clip",
                    "max_energy_drift_within_clip": float(phys["E_drift"].max()),
                    "libration_period": "T = (4/omega0) int_0^{pi/2} dphi / sqrt(1 - k^2 sin^2 phi), k = sin(A/2), "
                                        "A = arccos(-E/c) (scipy quad); check 4 K(k^2)/omega0",
                    "rotation_period": "T = int_0^{2pi} dtheta / sqrt(2(E + c cos theta)) (scipy quad); "
                                       "check 2 k K(k^2)/omega0, k^2 = 2c/(E + c)",
                    "quad_vs_elliptic_max_rel_diff": float(np.abs(phys["T"] / phys["T_elliptic"] - 1).max()),
                    "ode_return_check": ode_period_check(S, np.random.default_rng(settings.SEED).choice(tr, 40, replace=False), phys["T"]),
                    "exact_frequency": "Omega = 2 pi / T (rad/s)",
                    "train_clip_Omega_percentiles": {str(p): float(np.percentile(Om_tr, p)) for p in (0, 5, 25, 50, 75, 95, 100)},
                    "train_Omega_mean": float(Om_tr.mean()),
                    "train_Omega_mean_librating": float(Om_tr[~phys["rotating"][tr]].mean()),
                    "train_Omega_mean_rotating": float(Om_tr[phys["rotating"][tr]].mean()),
                    "n_train_rotating": int(phys["rotating"][tr].sum()), "n_test_rotating": int(phys["rotating"][te].sum()),
                    "n_val_rotating": int(phys["rotating"][va].sum())},
        "embedders": emb["info"],
    }
    print("DM selected eigenvectors:", emb["info"]["DM-4"]["selected_eigenvectors"], flush=True)

    # ---- 2. pooled DMD ----
    pooled = {lab: {} for lab in EMBEDDINGS}
    for lab in EMBEDDINGS:
        trajs = list(traj[lab][tr])
        pooled[lab]["plain"] = fit_dmd(trajs, 1, None)
        for q in QS:
            pooled[lab][f"q{q}"] = fit_dmd(trajs, q, "gd")
        msg = "  ".join(f"{k}: r={m['rank']} dom={m['dominant']['omega'] if m['dominant'] else float('nan'):.2f}"
                        for k, m in pooled[lab].items())
        print(f"pooled {lab}: {msg}", flush=True)

    def freq_position(m):
        out = []
        for o in m["oscillatory"]:
            out.append({"omega": o["omega"], "amplitude_rel": o["amplitude_rel"], "sigma": o["sigma"],
                        "percentile_in_train_Omega": float((Om_tr < o["omega"]).mean() * 100)})
        return out

    lo95, hi95 = np.percentile(Om_tr, [5, 95])

    def spread(m):
        osc = [o for o in m["oscillatory"]]
        if not osc:
            return {"n_pairs": 0}
        w = np.array([o["omega"] for o in osc])
        a = np.array([o["amplitude"] for o in osc])
        atw = np.array([o["amplitude_tw"] for o in osc])
        sig = np.array([o["sigma"] for o in osc])
        return {"n_pairs": len(osc), "omega_min": float(w.min()), "omega_max": float(w.max()),
                "amp_weighted_mean_omega": float((a * w).sum() / a.sum()),
                "tw_amp_weighted_mean_omega": float((atw * w).sum() / atw.sum()),
                "frac_amp_in_true_5_95_band": float(a[(w >= lo95) & (w <= hi95)].sum() / a.sum()),
                "n_pairs_in_true_5_95_band": int(((w >= lo95) & (w <= hi95)).sum()),
                "least_damped_sigma": float(sig.max()), "most_damped_sigma": float(sig.min())}

    summary["pooled_dmd"] = {lab: {k: {**model_summary(m), "frequency_positions": freq_position(m), "spread": spread(m)}
                                   for k, m in d.items()} for lab, d in pooled.items()}
    summary["pooled_dmd_true_Omega_5_95"] = [float(lo95), float(hi95)]

    # ---- 3. frequency vs energy (per-bin Hankel DMD) ----
    bins_tr = phys["bin"][tr]
    bin_models = {lab: {} for lab in EMBEDDINGS}
    bin_table = []
    for b, bname in enumerate(BIN_NAMES):
        sel = tr[bins_tr == b]
        Om = phys["Omega"][sel]
        row = {"bin": bname, "E_over_c_range": [float(BIN_EDGES[b]), float(BIN_EDGES[b + 1])], "n_clips": int(len(sel)),
               "E_over_c_mean": float(phys["E_over_c"][sel].mean()), "Omega_mean": float(Om.mean()),
               "Omega_std": float(Om.std()), "Omega_min": float(Om.min()), "Omega_max": float(Om.max()),
               "Omega_median": float(np.median(Om)), "methods": {}}
        for lab in EMBEDDINGS:
            trajs = list(traj[lab][sel])
            m = fit_dmd(trajs, Q_BIN, "gd")
            mp = fit_dmd(trajs, 1, None)
            bin_models[lab][b] = m
            dom, dtw = m["dominant"], m["dominant_tw"]
            closest = min(m["oscillatory"], key=lambda o: abs(o["omega"] - Om.mean())) if m["oscillatory"] else None
            rank_closest = m["oscillatory"].index(closest) + 1 if closest else None
            row["methods"][lab] = {
                "hankel_rank": m["rank"], "gd_rank": m["gd_rank"], "hankel_n_rows_qd": m["n_rows_qd"],
                "hankel_n_rows_with_constant": m["n_rows"], "gd_reliable": m["gd_reliable"],
                "dominant_omega": dom["omega"] if dom else None, "dominant_sigma": dom["sigma"] if dom else None,
                "dominant_abs_lambda": dom["abs"] if dom else None,
                "dominant_pct_error": 100 * (dom["omega"] / Om.mean() - 1) if dom else None,
                "dominant_tw_omega": dtw["omega"] if dtw else None, "dominant_tw_sigma": dtw["sigma"] if dtw else None,
                "dominant_tw_pct_error": 100 * (dtw["omega"] / Om.mean() - 1) if dtw else None,
                "dominant_ratio_to_exact": dom["omega"] / Om.mean() if dom else None,
                "closest_omega": closest["omega"] if closest else None,
                "closest_pct_error": 100 * (closest["omega"] / Om.mean() - 1) if closest else None,
                "closest_amplitude_rank": rank_closest, "closest_amplitude_rel": closest["amplitude_rel"] if closest else None,
                "oscillatory_modes": [{"omega": o["omega"], "sigma": o["sigma"], "amplitude_rel": o["amplitude_rel"],
                                       "amplitude_tw_rel": o["amplitude_tw_rel"]} for o in m["oscillatory"]],
                "plain_dominant_omega": mp["dominant"]["omega"] if mp["dominant"] else None,
                "plain_dominant_sigma": mp["dominant"]["sigma"] if mp["dominant"] else None,
                "plain_pct_error": 100 * (mp["dominant"]["omega"] / Om.mean() - 1) if mp["dominant"] else None,
            }
        bin_table.append(row)
        print(f"bin {bname:24s} n={len(sel):3d} Omega={Om.mean():6.2f}+-{Om.std():.2f}  " + "  ".join(
            f"{lab}: {row['methods'][lab]['dominant_omega'] or float('nan'):6.2f} "
            f"({row['methods'][lab]['dominant_pct_error'] or float('nan'):+5.1f}%) "
            f"tw {row['methods'][lab]['dominant_tw_omega'] or float('nan'):6.2f}" for lab in EMBEDDINGS), flush=True)
    summary["frequency_vs_energy"] = bin_table

    # ---- 4. forecasting ----
    ro = {lab: Readout(Ytr[lab], emb["states_mid"]) for lab in EMBEDDINGS}
    s_emb = scale
    s_om = float(emb["states_mid"][:, 1].std())

    def truth(cl, t0, H):
        idx = np.array([(c, j) for c in cl for j in range(t0, t0 + H + 1)])
        sm = states_mid(NAME, idx, LAG).reshape(len(cl), H + 1, 2)
        return sm[..., 0], sm[..., 1]

    # validation: choose the model per embedding among plain DMD (q = 1) and Hankel q in QS
    sel_q, best_hq, val_scores = {}, {}, {}
    for lab in EMBEDDINGS:
        val_scores[lab] = {}
        true_emb = traj[lab][va][:, T0:T0 + H_MAX + 1]
        for q in Q_CANDIDATES:
            pred = forecast_model(pooled[lab][mkey(q)], traj[lab][va], T0, H_MAX)
            with np.errstate(over="ignore", invalid="ignore"):
                e = np.sqrt(((pred - true_emb) ** 2).sum(-1).mean(0)) / s_emb[lab]
            val_scores[lab][q] = float(np.mean(e[1:])) if np.all(np.isfinite(e)) else float("inf")
        sel_q[lab] = min(val_scores[lab], key=val_scores[lab].get)
        best_hq[lab] = min(QS, key=val_scores[lab].get)
        flag = " (LARGEST q TESTED)" if best_hq[lab] == max(QS) else ""
        print(f"val {lab}: " + ", ".join(f"{mkey(q)} {v:.3f}" for q, v in val_scores[lab].items())
              + f" -> pick {fkey(sel_q[lab])}; best Hankel q{best_hq[lab]}{flag}", flush=True)

    th_te, om_te = truth(te, T0, H_MAX)
    rot_te = phys["rotating"][te]
    subsets = {"all": np.ones(len(te), bool), "librating": ~rot_te, "rotating": rot_te}
    fc_curves, fc_hor, fc_store = {}, {}, {}
    for lab in EMBEDDINGS:
        true_emb = traj[lab][te][:, T0:T0 + H_MAX + 1]
        preds = {fkey(q): forecast_model(pooled[lab][mkey(q)], traj[lab][te], T0, H_MAX) for q in Q_CANDIDATES}
        preds["persistence"] = np.repeat(traj[lab][te][:, T0:T0 + 1], H_MAX + 1, axis=1)
        errs = {k: clip_errors(p, true_emb, th_te, om_te, ro[lab]) for k, p in preds.items()}
        errs["true_readout"] = clip_errors(true_emb, None, th_te, om_te, ro[lab])
        fc_store[lab] = {k: p for k, p in preds.items()}
        fc_curves[lab] = {k: {s: curves(e, msk, s_emb[lab], s_om) for s, msk in subsets.items()} for k, e in errs.items()}
        fc_hor[lab] = {k: {s: horizons(c) for s, c in v.items()} for k, v in fc_curves[lab].items()}
        for k, e in errs.items():
            fc_hor[lab][k]["n_nonfinite_forecasts"] = e["n_nonfinite"]
        shown = dict.fromkeys(["plain", fkey(sel_q[lab]), fkey(best_hq[lab])] + [fkey(q) for q in Q_FIXED] + ["persistence"])
        print(f"forecast {lab} (first h with emb NRMSE > 0.5): " + "; ".join(
            f"{k}: lib {fmt_h(fc_hor[lab][k]['librating']['emb_nrmse']['0.5'])} "
            f"rot {fmt_h(fc_hor[lab][k]['rotating']['emb_nrmse']['0.5'])}" for k in shown), flush=True)

    # per-energy-bin models: bin chosen from the read-out of the first T0 + 1 embedded points
    bin_fc = {}
    for lab in EMBEDDINGS:
        th0, om0 = ro[lab].predict(traj[lab][te][:, :T0 + 1].reshape(-1, EMBEDDINGS[lab][1]))
        E_hat = np.median(energy(th0, om0).reshape(len(te), T0 + 1), axis=1)
        b_hat = np.digitize(E_hat / C, BIN_EDGES[1:-1])
        pred = np.empty((len(te), H_MAX + 1, EMBEDDINGS[lab][1]))
        for b in range(len(BIN_NAMES)):
            msk = b_hat == b
            if msk.any():
                pred[msk] = forecast_model(bin_models[lab][b], traj[lab][te][msk], T0, H_MAX)
        true_emb = traj[lab][te][:, T0:T0 + H_MAX + 1]
        e = clip_errors(pred, true_emb, th_te, om_te, ro[lab])
        c = {s: curves(e, msk, s_emb[lab], s_om) for s, msk in subsets.items()}
        fc_curves[lab]["per_bin_q10"] = c
        fc_hor[lab]["per_bin_q10"] = {s: horizons(v) for s, v in c.items()}
        fc_hor[lab]["per_bin_q10"]["n_nonfinite_forecasts"] = e["n_nonfinite"]
        fc_store[lab]["per_bin_q10"] = pred
        b_true = phys["bin"][te]
        bin_fc[lab] = {"bin_accuracy": float((b_hat == b_true).mean()),
                       "within_one_bin": float((np.abs(b_hat - b_true) <= 1).mean()),
                       "motion_type_accuracy": float(((b_hat >= 4) == rot_te).mean()),
                       "E_hat_over_c_vs_true_corr": float(np.corrcoef(E_hat / C, phys["E_over_c"][te])[0, 1]),
                       "assigned_bin_counts": np.bincount(b_hat, minlength=len(BIN_NAMES)).tolist(),
                       "true_bin_counts": np.bincount(b_true, minlength=len(BIN_NAMES)).tolist()}
        print(f"per-bin {lab}: bin acc {bin_fc[lab]['bin_accuracy']:.2f}, emb>0.5 at lib "
              f"{fmt_h(fc_hor[lab]['per_bin_q10']['librating']['emb_nrmse']['0.5'])} rot "
              f"{fmt_h(fc_hor[lab]['per_bin_q10']['rotating']['emb_nrmse']['0.5'])}", flush=True)

    # compact table: first-exceed horizons (frames; "never" = not exceeded within h <= H_MAX)
    headline = {}
    for lab in EMBEDDINGS:
        keys = {"plain": "plain", f"pick ({fkey(sel_q[lab])})": fkey(sel_q[lab]),
                f"best Hankel ({fkey(best_hq[lab])})": fkey(best_hq[lab]),
                **{f"fixed {fkey(q)}": fkey(q) for q in Q_FIXED},
                "per_bin_q10": "per_bin_q10", "persistence": "persistence", "true_readout": "true_readout"}
        headline[lab] = {name: {sub: {met: {thr: fmt_h(hz) for thr, hz in fc_hor[lab][k][sub][met].items()}
                                      for met in ("emb_nrmse", "angle_norm", "omega_nrmse") if met in fc_hor[lab][k][sub]}
                                for sub in subsets} for name, k in keys.items()}

    summary["forecast"] = {
        "origin_pair": T0, "window_h": H_MAX,
        "validation_candidates_q": list(Q_CANDIDATES), "q_1_means": "plain DMD",
        "validation_mean_emb_nrmse_h1_32": {lab: {mkey(q): v for q, v in d.items()} for lab, d in val_scores.items()},
        "validation_pick": {lab: fkey(q) for lab, q in sel_q.items()},
        "validation_pick_is_largest_q_tested": {lab: bool(q == max(QS)) for lab, q in sel_q.items()},
        "best_hankel_q_on_validation": best_hq,
        "best_hankel_q_is_largest_q_tested": {lab: bool(q == max(QS)) for lab, q in best_hq.items()},
        "best_hankel_gd_reliable": {lab: pooled[lab][mkey(q)]["gd_reliable"] for lab, q in best_hq.items()},
        "selection_note": f"a pick among the tested q only, not an optimum; q = {max(QS)} is the largest tested "
                          f"(the largest the origin pair {T0} allows)",
        "s_emb_train": s_emb, "s_omega_train": s_om, "n_test": {k: int(v.sum()) for k, v in subsets.items()},
        "headline_first_exceed_frames": headline,
        "horizons": fc_hor,
        "curves_at_h": {lab: {k: {s: {m: {str(h): float(v[h]) for h in (1, 4, 8, 16, 24, 32)}
                                      for m, v in c.items()} for s, c in d.items()}
                              for k, d in fc_curves[lab].items()} for lab in EMBEDDINGS},
        "mean_emb_nrmse_h1_32": {lab: {k: {s: float(np.mean(c["emb_nrmse"][1:])) for s, c in d.items()}
                                       for k, d in fc_curves[lab].items() if "emb_nrmse" in d["all"]} for lab in EMBEDDINGS},
        "per_bin_selection": bin_fc}

    # ---- 5. nearest-neighbour frame lookup ----
    hs = list(LOOKUP_H)
    nn_lab = {}
    for lab in ("Isomap-3", "DM-4"):
        Yall = traj[lab][tr].reshape(-1, EMBEDDINGS[lab][1])
        nn_lab[lab] = NearestNeighbors(n_neighbors=1).fit((Yall - ro[lab].mu) / ro[lab].sd)

    def look(lab, P):
        """Nearest training pair (train clip, pair index) of each embedded point; P (..., d)."""
        d = P.shape[-1]
        Z = np.nan_to_num((P.reshape(-1, d) - ro[lab].mu) / ro[lab].sd, nan=1e6, posinf=1e6, neginf=-1e6)
        ind = nn_lab[lab].kneighbors(Z, return_distance=False)[:, 0]
        return tr[ind // N_PAIRS].reshape(P.shape[:-1]), (ind % N_PAIRS).reshape(P.shape[:-1])

    def lookup_stats(err: np.ndarray, hlist: list) -> dict:
        """err (n_test, len(hlist)) signed angle errors in degrees."""
        a = np.abs(err)
        out = {"h": hlist}
        for sname, msk in subsets.items():
            out[sname] = {"mean_abs_deg": a[msk].mean(0).tolist(), "median_abs_deg": np.median(a[msk], 0).tolist(),
                          "p90_abs_deg": np.percentile(a[msk], 90, axis=0).tolist(),
                          "rms_deg": np.sqrt((err[msk] ** 2).mean(0)).tolist(),
                          "mean_abs_deg_all_h": float(a[msk].mean())}
        return out

    th_frame_te = S[te][:, [T0 + h for h in hs], 0]
    hf = [h for h in hs if T0 + h <= N_PAIRS - 1]
    lookup_agg = {}
    for lab in ("Isomap-3", "DM-4"):
        lookup_agg[lab] = {}
        for q in (1, best_hq[lab]):
            P = forecast_model(pooled[lab][mkey(q)], traj[lab][te], T0, max(hs))[:, hs]
            tc, tk = look(lab, P)
            lookup_agg[lab][fkey(q)] = lookup_stats(np.degrees(data.wrap_angle(S[tc, tk, 0] - th_frame_te)), hs)
        tc, tk = look(lab, traj[lab][te][:, [T0 + h for h in hf]])
        lookup_agg[lab]["floor_true_embedding"] = lookup_stats(
            np.degrees(data.wrap_angle(S[tc, tk, 0] - S[te][:, [T0 + h for h in hf], 0])), hf)
        print(f"lookup {lab} all test clips, mean |dtheta| (deg) at h={hs}: " + "; ".join(
            f"{k}: " + " ".join(f"{v:.0f}" for v in st["all"]["mean_abs_deg"]) for k, st in lookup_agg[lab].items()),
            flush=True)

    amp_te = phys["amplitude_deg"][te]
    lib_cands = np.flatnonzero(~rot_te)
    rot_cands = np.flatnonzero(rot_te)
    i_lib = lib_cands[np.argmin(np.abs(amp_te[lib_cands] - 100))]
    e_rot = phys["E_over_c"][te][rot_cands]
    i_rot = rot_cands[np.argmin(np.abs(e_rot - np.median(e_rot)))]
    lookup = {"aggregate_all_test_clips": lookup_agg,
              "aggregate_note": "angle of the nearest training pair's first frame minus the true frame T0 + h, wrapped; "
                                "floor = lookup of the TRUE embedded pair (only where pair T0 + h exists, h <= "
                                f"{H_MAX}); models: plain DMD and the best Hankel q on validation",
              "clips": {"librating": int(te[i_lib]), "rotating": int(te[i_rot])},
              "rule": "librating: test clip with amplitude closest to 100 deg; rotating: test clip with E/c closest "
                      "to the median of rotating test clips", "horizons": LOOKUP_H, "methods": {}}
    lookup["clip_info"] = {k: {"E_over_c": float(phys["E_over_c"][c]), "Omega": float(phys["Omega"][c]),
                               "amplitude_deg": float(phys["amplitude_deg"][c]) if not phys["rotating"][c] else None}
                           for k, c in lookup["clips"].items()}
    tr_points = {}
    for lab in ("Isomap-3", "DM-4"):
        lookup["methods"][lab] = {"model": fkey(best_hq[lab])}
        for kind, i in (("librating", i_lib), ("rotating", i_rot)):
            c = te[i]
            pred = forecast_model(pooled[lab][mkey(best_hq[lab])], traj[lab][c:c + 1], T0, max(hs))[0]
            tc, tk = look(lab, pred[hs])
            th_true = S[c, [T0 + h for h in hs], 0]
            err = np.degrees(data.wrap_angle(S[tc, tk, 0] - th_true))
            # floor: lookup of the TRUE embedded point (only where pair T0 + h exists)
            floor = []
            for h in hs:
                if T0 + h <= N_PAIRS - 1:
                    fc_, fk_ = look(lab, traj[lab][c, T0 + h][None])
                    floor.append(float(np.degrees(data.wrap_angle(S[fc_[0], fk_[0], 0] - S[c, T0 + h, 0]))))
                else:
                    floor.append(None)
            lookup["methods"][lab][kind] = {"train_clip": tc.tolist(), "train_frame": tk.tolist(),
                                            "angle_error_deg": err.tolist(), "true_point_lookup_error_deg": floor,
                                            "omega_true": S[c, [T0 + h for h in hs], 1].tolist(),
                                            "omega_found": S[tc, tk, 1].tolist()}
            tr_points[(lab, kind)] = (tc, tk)
            print(f"lookup {lab} {kind} (clip {c}): " + " ".join(f"{e:+.0f}" for e in err), flush=True)
    summary["image_lookup"] = lookup

    np.savez_compressed(
        OUT_RES / "forecasts.npz", clips_test=te, t0=T0, horizon=H_MAX,
        **{f"{lab}__{k}": v for lab in EMBEDDINGS for k, v in fc_store[lab].items()})

    # ---- 6. figures ----
    fig_eigenvalues(pooled, phys, tr)
    fig_frequency_vs_energy(bin_table, phys, tr)
    fig_gd(pooled)
    fig_forecast_error(fc_curves, best_hq, sel_q)
    fig_bin_vs_pooled(fc_curves)
    fig_trajectories(traj, pooled, best_hq, ro, S, lookup)
    fig_frames(lookup, tr_points, best_hq)

    summary["software"] = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                           "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__,
                           "platform": platform.platform()}
    summary["runtime_s"] = {"total": time.time() - t_start, "embedding": emb["seconds"],
                            "embeddings_reused_from_cache": reused}
    with open(OUT_RES / "summary.json", "w") as f:
        json.dump(jsonable(summary), f, indent=1)
    print(f"done in {time.time() - t_start:.0f} s")


# --- figures ---------------------------------------------------------------------------------------
def fig_eigenvalues(pooled, phys, tr):
    Om = phys["Omega"][tr]
    rot = phys["rotating"][tr]
    lo, hi = np.percentile(Om, [5, 95])
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.2), gridspec_kw={"height_ratios": [1.15, 1]})
    for col, lab in enumerate(EMBEDDINGS):
        ax = axes[0, col]
        th = np.linspace(0, 0.45, 200)
        ax.plot(np.cos(th), np.sin(th), color="0.3", lw=1)
        wedge = np.linspace(lo * DT, hi * DT, 50)
        ax.fill(np.r_[0, np.cos(wedge) * 1.05, 0], np.r_[0, np.sin(wedge) * 1.05, 0], color="0.85", zorder=0,
                label="5-95% of true clip $\\Omega$")
        for key, mk, ms, lw in (("plain", "X", 90, 0), (f"q{Q_BIN}", "o", 40, 0.8), ("q20", "^", 30, 0.8)):
            m = pooled[lab][key]
            lam = m["lam"]
            keep = np.arange(len(lam)) != m["i_const"]
            ax.scatter(lam[keep].real, lam[keep].imag, marker=mk, s=ms, facecolor="none" if key != "plain" else COLORS[lab],
                       edgecolor=COLORS[lab] if key != "plain" else "k", linewidth=lw if key != "plain" else 0.5,
                       label={"plain": "plain DMD", f"q{Q_BIN}": f"Hankel q={Q_BIN}", "q20": "Hankel q=20"}[key], zorder=3)
        ax.scatter([1], [0], marker="+", s=80, color="k", label="constant mode", zorder=4)
        n_out = sum(int(((pooled[lab][k]["lam"].real < 0.8) | (np.abs(pooled[lab][k]["lam"].imag) > 0.45)).sum())
                    for k in ("plain", f"q{Q_BIN}", "q20"))
        ax.set_xlim(0.8, 1.03)
        ax.set_ylim(-0.02, 0.45)
        ax.set_aspect("equal")
        ax.set_title(f"{lab}: eigenvalues near $\\lambda$ = 1" + (f"\n({n_out} outside this window)" if n_out else ""))
        ax.set_xlabel("Re $\\lambda$")
        ax.set_ylabel("Im $\\lambda$")
        if col == 0:
            top_handles, top_labels = ax.get_legend_handles_labels()
        ins = ax.inset_axes([1.06, 0.55, 0.45, 0.42])         # outside the axes: hides no eigenvalue
        t = np.linspace(0, 2 * np.pi, 300)
        ins.plot(np.cos(t), np.sin(t), color="0.5", lw=0.8)
        for key in ("plain", f"q{Q_BIN}", "q20"):
            lam = pooled[lab][key]["lam"]
            ins.scatter(lam.real, lam.imag, s=6, color=COLORS[lab] if key != "plain" else "k")
        ins.set_aspect("equal")
        ins.set_xticks([])
        ins.set_yticks([])
        ins.set_title("full circle", fontsize=8)

        ax = axes[1, col]
        bins = np.linspace(0, 14, 57)
        ax.hist([Om[~rot], Om[rot]], bins=bins, stacked=True, color=["#8fb3e0", "#c9c9c9"],
                label=["true $\\Omega$, librating", "true $\\Omega$, rotating"])
        ymax = ax.get_ylim()[1]
        for key, ls in (("plain", "--"), (f"q{Q_BIN}", "-")):
            for o in pooled[lab][key]["oscillatory"]:
                if o["omega"] > 14:
                    continue
                ax.vlines(o["omega"], 0, ymax * (0.25 + 0.75 * o["amplitude_rel"]), color=COLORS[lab] if key != "plain" else "k",
                          ls=ls, lw=1.6 if key != "plain" else 1.2)
        ax.plot([], [], color="k", ls="--", label="plain DMD $\\omega$")
        ax.plot([], [], color=COLORS[lab], ls="-", label=f"Hankel q={Q_BIN} $\\omega$ (height ~ amplitude)")
        ax.set_xlabel("angular frequency (rad/s)")
        ax.set_ylabel("training clips")
        ax.set_title(f"{lab}: pooled DMD frequencies vs true clip $\\Omega$")
        ax.set_ylim(0, ymax * 1.65)                            # headroom: the legend sits above all bars and lines
        ax.legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Pooled DMD on 960 training clips (affine). A single linear model has no single frequency: "
                 "the true clip frequencies range from ~1 to 13 rad/s", fontsize=12)
    fig.legend(top_handles, top_labels, loc="upper center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, 0.965))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT_FIG / "dmd_eigenvalues.png")
    plt.close(fig)


def fig_frequency_vs_energy(bin_table, phys, tr):
    fig, axes = plt.subplots(1, 3, figsize=(21, 7.6), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    vals = [r["methods"][lab][k] for r in bin_table for lab in EMBEDDINGS for k in ("dominant_omega", "dominant_tw_omega")]
    ytop = max(24.0, np.nanmax([v for v in vals if v is not None]) + 1.5)
    ax = axes[0]
    e = phys["E_over_c"][tr]
    ax.scatter(e, phys["Omega"][tr], s=5, color="0.7", label="training clips (exact $\\Omega$)", zorder=1)
    eg = np.r_[np.linspace(-0.999, 0.9999, 300), np.linspace(1.0001, 2.8, 200)]
    ax.plot(eg, [2 * np.pi / exact_period(x * C)[0] for x in eg], color="0.35", lw=1, zorder=1)
    for x in BIN_EDGES[1:-1]:
        ax.axvline(x, color="0.8", lw=0.8, ls=":")
    ax.axvline(1, color="0.4", lw=1, ls="--")
    ax.text(1.02, ytop - 1.5, "separatrix", rotation=90, fontsize=8, color="0.3", va="top")
    xs = np.array([r["E_over_c_mean"] for r in bin_table])
    ax.scatter(xs, [r["Omega_mean"] for r in bin_table], marker="_", s=700, color="k", lw=2.5,
               label="bin mean exact $\\Omega$", zorder=3)
    for b, r in enumerate(bin_table):
        ax.annotate(f"{r['bin'].split()[0]}\nn={r['n_clips']}", (xs[b] + 0.07 * (b == 4) - 0.03 * (b == 3), 0.3),
                    fontsize=7.5, ha="center", color="0.35")
    offs = {"Isomap-3": -0.05, "DM-4": 0.05}
    zo = {"Isomap-3": 1, "DM-4": 0}                    # Isomap-3 drawn on top; primary (filled) above secondary
    for lab in ("Isomap-3", "DM-4"):
        ys = [r["methods"][lab]["dominant_omega"] or np.nan for r in bin_table]
        ys_tw = [r["methods"][lab]["dominant_tw_omega"] or np.nan for r in bin_table]
        ax.scatter(xs + offs[lab], ys, s=60, color=COLORS[lab], edgecolor="white", linewidth=1,
                   label=f"{lab}: largest amplitude (pre-registered, primary)", zorder=8 + zo[lab])
        ax.scatter(xs + offs[lab], ys_tw, s=110, facecolor="none", edgecolor=COLORS[lab], linewidth=1.3,
                   label=f"{lab}: time-weighted amplitude (post hoc, secondary)", zorder=5 + zo[lab])
    ax.set_ylim(0, ytop)
    ax.set_xlabel("energy E / c  (c = 3g/2L; separatrix at 1)")
    ax.set_ylabel("angular frequency (rad/s)")
    ax.set_title(f"Exact frequency vs energy, and per-bin Hankel DMD (q={Q_BIN}, GD rank)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2)

    ex = np.array([r["Omega_mean"] for r in bin_table])
    lim = [0, 13]
    dx = {"Isomap-3": -0.21, "DM-4": -0.07, "PCA-3": 0.07, "PCA-10": 0.21}   # small offsets so no marker hides another
    zl = {"Isomap-3": 6, "DM-4": 5, "PCA-3": 4, "PCA-10": 3}
    ybar = [-0.6 - 0.5 * b for b in range(len(bin_table))]                  # one row per bin below y = 0
    for ax, key, ttl, filled in ((axes[1], "dominant_omega", "largest amplitude\n(pre-registered rule, PRIMARY)", True),
                                 (axes[2], "dominant_tw_omega", "time-weighted amplitude\n(Kou & Zhang; post hoc, SECONDARY)", False)):
        ax.plot(lim, lim, color="0.3", lw=1, label="measured = exact")
        ax.plot(lim, [0, 2 * lim[1]], color="0.6", lw=1, ls="--", label="2 x exact (2nd harmonic)")
        ax.axhline(0, color="0.3", lw=0.6)
        for b, r in enumerate(bin_table):
            ax.plot([r["Omega_min"], r["Omega_max"]], [ybar[b]] * 2, color="0.55", lw=2.5, solid_capstyle="butt")
            ax.plot([r["Omega_mean"]], [ybar[b]], marker="|", ms=7, mew=1.5, color="k")
            ax.text(r["Omega_min"] - 0.1, ybar[b], r["bin"].split()[0], fontsize=7, ha="right", va="center", color="0.3")
        for lab in EMBEDDINGS:
            ys = np.array([r["methods"][lab][key] or np.nan for r in bin_table])
            if filled:
                ax.scatter(ex + dx[lab], ys, s=55, color=COLORS[lab], edgecolor="white", linewidth=0.8, label=lab, zorder=zl[lab])
            else:
                ax.scatter(ex + dx[lab], ys, s=55, facecolor="none", edgecolor=COLORS[lab], linewidth=1.6, label=lab, zorder=zl[lab])
        ax.set_xlim(lim)
        ax.set_ylim(ybar[-1] - 0.5, ytop)
        ax.set_yticks(np.arange(0, ytop, 4))
        ax.set_xlabel("bin mean exact $\\Omega$ (rad/s)\n[grey bars below 0: min-max of exact $\\Omega$ within each bin, "
                      "tick = mean]", fontsize=9)
        ax.set_ylabel("DMD dominant frequency (rad/s)")
        ax.set_title(f"Dominant mode = {ttl}")
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "frequency_vs_energy.png")
    plt.close(fig)


def fig_gd(pooled):
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.8))
    cmap = plt.get_cmap("Blues")
    for ax, lab in zip(axes, EMBEDDINGS):
        for i, q in enumerate(QS):
            m = pooled[lab][f"q{q}"]
            s = m["sv_centred"]
            col = cmap(0.35 + 0.65 * i / (len(QS) - 1))
            flag = "" if m["gd_reliable"] else " (unreliable)"
            ax.semilogy(np.arange(1, len(s) + 1), s / s[0], "-", color=col, lw=1.3,
                        label=f"q={q}, qd={m['n_rows_qd']}: GD rank {m['gd_rank']}{flag}")
            ax.plot(m["gd_rank"], s[m["gd_rank"] - 1] / s[0], "o", color=col, ms=6, mec="k", mew=0.6)
            ax.hlines(m["gd_tau"] / s[0], 1, len(s), color=col, lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("index")
        ax.set_ylabel("singular value / largest (centred data)")
        ax.set_title(f"{lab} (plain DMD GD rank {pooled[lab]['plain']['gd_rank']} of {EMBEDDINGS[lab][1]})")
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, columnspacing=0.8,
                  handlelength=1.5)
    fig.suptitle("Hankel matrices of the pooled training trajectories: singular values, Gavish-Donoho "
                 f"threshold (dotted) and the kept rank (dot); GD unreliable when q*d < {GD_MIN_ROWS} rows", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "gd_singular_values.png")
    plt.close(fig)


def _curve(fc_curves, lab, key, sub, metric):
    return fc_curves[lab][key][sub].get(metric)


def fig_forecast_error(fc_curves, best_hq, sel_q):
    metrics = [("emb_nrmse", "embedding NRMSE"), ("angle_rms_deg", "RMS angle error (deg)"), ("omega_nrmse", "$\\omega$ NRMSE")]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), sharex=True)
    h = np.arange(H_MAX + 1)
    styles = {"best": ("-", 2.0), "plain": ("--", 1.3), "persistence": (":", 1.3), "true_readout": ((0, (6, 2, 1, 2)), 1.0)}
    for r, sub in enumerate(("librating", "rotating")):
        for c, (met, name) in enumerate(metrics):
            ax = axes[r, c]
            ax.axvspan(0, 8, color="0.93", zorder=0)
            for lab in EMBEDDINGS:
                keys = {"best": fkey(best_hq[lab]), "plain": "plain", "persistence": "persistence",
                        "true_readout": "true_readout"}
                for sty, key in keys.items():
                    y = _curve(fc_curves, lab, key, sub, met)
                    if y is None:
                        continue
                    ls, lw = styles[sty]
                    ax.plot(h, y, ls=ls, lw=lw, color=COLORS[lab], alpha=1 if sty == "best" else 0.75)
            ys = [v for ln in ax.get_lines() for v in np.asarray(ln.get_ydata(), float) if np.isfinite(v)]
            top = max(ys) * 1.04 if ys else 1.0
            if met == "angle_rms_deg":
                for t in THRESHOLDS:
                    ax.axhline(np.degrees(t * ANGLE_RANDOM_RMS), color="0.5", lw=0.8, ls=(0, (2, 3)))
                ax.set_ylim(0, min(185.0, max(115.0, top)))
            else:
                for t in THRESHOLDS:
                    ax.axhline(t, color="0.5", lw=0.8, ls=(0, (2, 3)))
                ax.set_ylim(0, min(5.0, max(2.0, top)))
                if top > 5.0:
                    ax.text(0.99, 0.98, "curves clipped at 5", transform=ax.transAxes, ha="right", va="top", fontsize=8)
            ax.set_xlim(0, H_MAX)
            ax.set_title(f"{sub} test clips: {name}")
            if r == 1:
                ax.set_xlabel(f"horizon h (frames, 1/60 s) from origin pair {T0}")
            ax.set_ylabel(name)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    def tag(lab):
        big = " = largest tested" if best_hq[lab] == max(QS) else ""
        pick = "plain" if sel_q[lab] == 1 else f"q={sel_q[lab]}"
        return f"{lab} (best Hankel on val: q={best_hq[lab]}{big}; val pick: {pick})"
    handles = [Line2D([], [], color=COLORS[lab], lw=2, label=tag(lab)) for lab in EMBEDDINGS]
    handles += [Line2D([], [], color="0.2", ls=styles[k][0], lw=styles[k][1], label=n) for k, n in
                (("best", "best Hankel DMD (validation)"), ("plain", "plain DMD"), ("persistence", "persistence"),
                 ("true_readout", "read-out of TRUE embedding (floor)"))]
    handles.append(Line2D([], [], color="0.5", ls=(0, (2, 3)), lw=0.8, label="thresholds 0.25 / 0.5 (angle: x 103.9 deg)"))
    handles.append(Patch(color="0.93", label="h <= 8: first frame of target pair already seen"))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Forecast error on held-out test clips (pooled models fitted on 960 training clips)", fontsize=12)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(OUT_FIG / "forecast_error.png")
    plt.close(fig)


def fig_bin_vs_pooled(fc_curves):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    h = np.arange(H_MAX + 1)
    for ax, sub in zip(axes, ("librating", "rotating")):
        for lab in ("Isomap-3", "DM-4", "PCA-10"):
            ax.plot(h, fc_curves[lab][f"hankel_q{Q_BIN}"][sub]["angle_rms_deg"], color=COLORS[lab], lw=1.3, ls="--",
                    label=f"{lab} pooled q={Q_BIN}")
            ax.plot(h, fc_curves[lab]["per_bin_q10"][sub]["angle_rms_deg"], color=COLORS[lab], lw=2,
                    label=f"{lab} per-energy-bin q={Q_BIN}")
            ax.plot(h, fc_curves[lab]["true_readout"][sub]["angle_rms_deg"], color=COLORS[lab], lw=0.8, ls=":")
        ax.set_title(f"{sub} test clips: pooled vs per-energy-bin model (dotted: read-out floor)")
        ax.set_xlabel(f"horizon h (frames) from origin pair {T0}")
        ax.set_ylabel("RMS angle error (deg)")
        ax.set_xlim(0, H_MAX)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "forecast_bin_vs_pooled.png")
    plt.close(fig)


def _legend_on_top(ax, ncol: int, frac: float = 0.3):
    """Extend the y-range by frac and put the legend in that empty band, so it hides no data."""
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0, y1 + frac * (y1 - y0))
    ax.legend(fontsize=7, loc="upper center", ncol=ncol)


def fig_trajectories(traj, pooled, best_hq, ro, S, lookup):
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.5))
    H = N_PAIRS - 1 - T0
    tt = np.arange(N_PAIRS) * DT
    for r, (kind, c) in enumerate(lookup["clips"].items()):
        info = lookup["clip_info"][kind]
        for col, lab in enumerate(("Isomap-3", "DM-4")):
            ax = axes[r, col]
            m = pooled[lab][f"q{best_hq[lab]}"]
            pred = forecast_model(m, traj[lab][c:c + 1], T0, H)[0]
            pl = forecast_model(pooled[lab]["plain"], traj[lab][c:c + 1], T0, H)[0]
            cols = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
            for j in range(traj[lab].shape[2]):
                ax.plot(tt, traj[lab][c, :, j], color=cols[j], lw=1.6, label=f"coord {j + 1} true")
                ax.plot(tt[T0:], pred[:, j], color=cols[j], lw=1.6, ls="--")
                ax.plot(tt[T0:], pl[:, j], color=cols[j], lw=0.9, ls=":")
            ax.axvline(T0 * DT, color="0.4", lw=0.8)
            ax.set_title(f"{kind} clip {c}: {lab} coordinates\n(solid true, dashed Hankel q={best_hq[lab]}, dotted plain)")
            ax.set_xlabel("time of pair (s)")
            if col == 0:
                _legend_on_top(ax, ncol=len(cols[:traj[lab].shape[2]]))
        th_true = S[c, LAG // 2:LAG // 2 + N_PAIRS, 0]
        om_true = S[c, LAG // 2:LAG // 2 + N_PAIRS, 1]
        ax_th, ax_om = axes[r, 2], axes[r, 3]
        ax_th.plot(tt, np.degrees(data.wrap_angle(th_true)), "k.", ms=4, label="true (pair midpoint)")
        ax_om.plot(tt, om_true, "k-", lw=1.5, label="true (pair midpoint)")
        for lab in ("Isomap-3", "DM-4"):
            pred = forecast_model(pooled[lab][f"q{best_hq[lab]}"], traj[lab][c:c + 1], T0, H)[0]
            th, om = ro[lab].predict(pred)
            th_r, om_r = ro[lab].predict(traj[lab][c])
            ax_th.plot(tt[T0:], np.degrees(th), "o", ms=3, color=COLORS[lab], label=f"{lab} Hankel q={best_hq[lab]} forecast")
            ax_om.plot(tt[T0:], om, "-", lw=1.6, color=COLORS[lab], label=f"{lab} Hankel q={best_hq[lab]} forecast")
            ax_om.plot(tt, om_r, ":", lw=1, color=COLORS[lab], label=f"{lab} read-out of true embedding")
        for ax in (ax_th, ax_om):
            ax.axvline(T0 * DT, color="0.4", lw=0.8)
            ax.set_xlabel("time of pair (s)")
        extra = f"A = {info['amplitude_deg']:.0f} deg" if info["amplitude_deg"] is not None else "rotating"
        ax_th.set_title(f"theta (wrapped), E/c = {info['E_over_c']:.2f}, {extra}")
        ax_th.set_ylabel("theta (deg)")
        ax_th.set_ylim(-185, 185)
        ax_th.set_yticks(np.arange(-180, 181, 90))
        ax_om.set_title(f"omega; exact $\\Omega$ = {info['Omega']:.2f} rad/s")
        ax_om.set_ylabel("omega (rad/s)")
        _legend_on_top(ax_th, ncol=1, frac=0.45)
        _legend_on_top(ax_om, ncol=1, frac=0.75)
    fig.suptitle(f"Test-clip forecasts from pair {T0} (vertical line) with the pooled models "
                 "(Hankel q = best on validation)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "forecast_trajectories.png")
    plt.close(fig)


def fig_frames(lookup, tr_points, best_hq):
    n = len(LOOKUP_H)
    fig, axes = plt.subplots(6, n, figsize=(2.1 * n, 2.35 * 6))
    for blk, kind in enumerate(("librating", "rotating")):
        c = lookup["clips"][kind]
        for j, h in enumerate(LOOKUP_H):
            ax = axes[3 * blk, j]
            ax.imshow(data.load_frame(NAME, c, T0 + h))
            ax.set_title(f"h={h}: true", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{kind}\nclip {c}\ntrue frame", fontsize=9)
            for k, lab in enumerate(("Isomap-3", "DM-4")):
                tc, tk = tr_points[(lab, kind)]
                ax = axes[3 * blk + 1 + k, j]
                ax.imshow(data.load_frame(NAME, int(tc[j]), int(tk[j])))
                err = lookup["methods"][lab][kind]["angle_error_deg"][j]
                ax.set_title(f"{lab}: {err:+.0f} deg", fontsize=9)
                if j == 0:
                    ax.set_ylabel(f"{lab} q={best_hq[lab]}\nnearest train\nframe", fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle(f"Forecast points (pooled Hankel DMD, best q on validation; origin pair {T0})\nmapped back to "
                 "images: nearest training frame vs true frame", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "forecast_frames.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-embeddings", action="store_true",
                    help="load results/phase3/pendulum/trajectories.npz instead of refitting (development only)")
    main(ap.parse_args().reuse_embeddings)
