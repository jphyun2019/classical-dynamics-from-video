"""Phase 3, spring-mass system: Dynamic Mode Decomposition (DMD) on manifold-learning coordinates.

Physics: x'' = -80 x (no damping), so omega_true = sqrt(80) = 8.9443 rad/s (period 42.1 frames at 60 fps).
Every coordinate of a good embedding is a function of the oscillator's phase theta = omega t and amplitude,
so the Koopman spectrum of the system is {i n omega_true, n = 0, 1, 2, ...} with ZERO damping. A
straight (linear) coordinate only shows n = 1; a curved coordinate also shows harmonics n = 2, 3, ...

Pipeline (seeded, deterministic):
  1. Fit four embedders on the 4000 training frame pairs (lag 8, 32 x 32, settings.py):
       PCA d = 2, PCA d = 10 (the classic DMD-on-POD baseline), Isomap d = 2 (k = 5),
       diffusion map d = 2 (rule-B bandwidth, the 2 eigenvectors with the largest Dsilva r_k).
     Embed every training clip (960), validation clip (120) and test clip (120) as a 52-step trajectory
     with .transform (the validation and test clips never enter any fit).
  2. Plain affine DMD (full rank, rank=None) on the pooled training trajectories.
  3. Hankel (time-delay) DMD for q in QS with the Gavish-Donoho (GD) rank; full-rank Hankel DMD is also
     fitted, only to show which modes the GD truncation removes. The main Hankel q is chosen on the
     VALIDATION clips (see 'selected q' below); fixed q = 10 and q = 20 are reported next to it.
  4. Forecasts on the TEST clips from each clip's start, iterated to the clip's end; errors against
     horizon in embedding space and in state space (kNN read-out), with persistence and read-out-floor
     baselines.
  5. Nearest-neighbour image lookup: predicted embedding points -> nearest training-trajectory point ->
     its frame.

Definitions used in the report:
  fundamental   among the oscillatory modes (one per conjugate pair), the one with the largest RMS
                amplitude over the training snapshots. This is data-driven; the mode closest to
                sqrt(80) is recorded next to it as a check (field 'fundamental_is_closest_to_true').
  harmonic n    an oscillatory mode whose frequency ratio to the fundamental is within HARM_TOL of an
                integer n >= 2 ('near-fundamental' if n = 1 but it is not the fundamental itself).
  unmatched     any other oscillatory mode (incl. negative real eigenvalues = Nyquist frequency).
  non-oscillatory  a real positive eigenvalue that is not the constant mode (|lambda - 1| >= 1e-3).
  The JSON field 'oscillation_frequencies' (dmd.oscillation_frequencies) excludes ALL purely real
  eigenvalues, including the negative-real (Nyquist) ones that the mode table lists as 'unmatched'.
  selected q    the q in QS whose GD-Hankel model has the lowest mean VALIDATION forecast error in
                embedding space (normalised RMSE, mean over h = 1..VAL_H), each validation clip forecast
                from its first q pairs. Neither the true omega nor the test clips enter the choice. If
                the largest q tested wins, the error was still falling there ('largest_q_selected' flag):
                that q is the best of the values tried, not an optimum.
  GD reliability  the GD rule needs many rows; a Hankel matrix has q*d rows (+1 for the constant).
                Every GD-Hankel result records n_rows and gd_reliable = (q*d >= GD_MIN_ROWS = 20).
  horizon       for a threshold t, the FIRST horizon h (frames) at which the normalised error EXCEEDS t;
                null ('never') means it was not exceeded within the forecast window h = 0..window_max_h,
                which is stored with every curve (51 for plain DMD, 52 - q for Hankel DMD).
                A frame pair k is (frame k, frame k + 8), so for h <= 8 the first frame of the target pair
                was already seen as the second frame of an earlier (input) pair: very short horizons are
                not pure forecasts.

Outputs: results/phase3/spring/summary.json, results/phase3/spring/{embeddings,forecasts}.npz,
         figures/phase3/spring/*.png

Usage: python -I scripts/phase3_spring.py [--reuse-embeddings]
  --reuse-embeddings loads the embedded trajectories saved by a previous run (only to iterate on
  figures; the reported run is always made without it).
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
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors  # noqa: E402

from src import data, dmd, evaluate, plotting, settings  # noqa: E402
from src.embedders import make_embedder  # noqa: E402
from src.paths import FIGURES, RESULTS  # noqa: E402
from src.preprocess import clip_pairs, load_processed_frames, make_point_set, states_mid  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

NAME = settings.SPRING
LAG = settings.MAIN_LAG
INFO = data.get_info(NAME)
DT = INFO.dt
OMEGA_TRUE = float(np.sqrt(INFO.params["k_over_m"]))
PERIOD_FRAMES = 2 * np.pi / OMEGA_TRUE / DT
T_PAIRS = INFO.n_frames - LAG                      # 52 frame pairs per clip

METHODS = {                                        # key: (make_embedder name, d, kwargs)
    "pca2": ("pca", 2, {}),
    "pca10": ("pca", 10, {}),
    "isomap2": ("isomap", 2, {"n_neighbors": 5}),
    "dm2": ("dm", 2, {}),
}
LABEL = {"pca2": "PCA (d=2)", "pca10": "PCA (d=10)", "isomap2": "Isomap (d=2, k=5)", "dm2": "Diffusion map (d=2)"}
QS = (2, 4, 6, 10, 15, 20)
FIXED_QS = (10, 20)     # reported next to the validation-selected q
VAL_H = 32              # q selection: mean validation error over h = 1..VAL_H (52 - max(QS) = 32 is the limit)
GD_MIN_ROWS = 20        # GD rank treated as reliable only if the Hankel matrix has q*d >= 20 rows (src/dmd.py)
assert VAL_H <= T_PAIRS - max(QS)
HARM_TOL = 0.1          # |omega / omega_fund - n| <= HARM_TOL -> harmonic n
NEUTRAL_SIGMA = 1.0     # 1/s; |sigma| > 1 changes a mode's amplitude by more than e over a 1 s clip
TOL_IM = 1e-9
KNN_K = 10
THRESHOLDS = (0.25, 0.5)
LOOKUP_H = (0, 8, 16, 24, 32, 40, 48)
LOOKUP_METHODS = ("isomap2", "dm2")
LOOKUP_MIN_AMPLITUDE = 0.6   # the two image-lookup clips are drawn (seeded) from test clips with A >= this

OUT_RES = RESULTS / "phase3" / "spring"
OUT_FIG = FIGURES / "phase3" / "spring"

KIND_STYLE = {
    "fundamental": dict(marker="o", color="#e03131", ms=8, label="fundamental"),
    "near-fundamental": dict(marker="o", color="#f783ac", ms=6, label="near-fundamental (n = 1)"),
    "harmonic": dict(marker="D", color="#f08c00", ms=6, label="harmonic (n ≥ 2)"),
    "unmatched": dict(marker="x", color="#7048e8", ms=7, label="unmatched"),
    "non-oscillatory": dict(marker="s", color="#868e96", ms=5, label="non-oscillatory (real)"),
    "constant": dict(marker="P", color="#212529", ms=8, label="constant (λ = 1)"),
}
C_PLAIN, C_HANKEL, C_PERS, C_FLOOR, C_TRUE = "#1c7ed6", "#e8590c", "#868e96", "#2b8a3e", "#212529"


# --- helpers --------------------------------------------------------------------------------------
def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def first_exceed(curve: np.ndarray, thr: float):
    """First horizon (frames) at which the curve EXCEEDS thr; None = not exceeded within the window."""
    idx = np.flatnonzero(np.asarray(curve) > thr)
    return int(idx[0]) if len(idx) else None


def fmt_h(h):
    return "never" if h is None else str(h)


def index_grid(clips) -> np.ndarray:
    return np.stack(np.meshgrid(np.asarray(clips), np.arange(T_PAIRS), indexing="ij"), -1).reshape(-1, 2)


def embed_trajectories(emb, frames, clips, batch: int = 64) -> np.ndarray:
    """(len(clips), 52, d): every frame pair of every clip, in time order, through emb.transform."""
    out = np.empty((len(clips), T_PAIRS, emb.d))
    for a in range(0, len(clips), batch):
        cs = clips[a:a + batch]
        X = np.concatenate([clip_pairs(frames, c, LAG) for c in cs], axis=0)
        out[a:a + len(cs)] = emb.transform(X).reshape(len(cs), T_PAIRS, emb.d)
    return out


def parity_even_fraction(Y: np.ndarray, S: np.ndarray, k: int = 10) -> dict:
    """How much of each coordinate is EVEN under (x, v) -> (-x, -v), i.e. under the phase shift theta -> theta + pi.

    y(-s) is estimated by kNN regression of y on the state (x, v / omega) (the state distribution is symmetric).
    A coordinate that is an odd function of the state is odd in theta + pi, so its Fourier series in the
    phase -- and hence its Koopman spectrum -- holds only ODD harmonics; an even part carries 0, 2w, 4w, ...
    """
    Z = np.column_stack([S[:, 0], S[:, 1] / OMEGA_TRUE])
    Ym = KNeighborsRegressor(n_neighbors=k).fit(Z, Y).predict(-Z)
    even, odd = (Y + Ym) / 2 - Y.mean(0), (Y - Ym) / 2
    e2, o2 = (even ** 2).mean(0), (odd ** 2).mean(0)
    return {"per_coordinate": e2 / (e2 + o2), "total": float(e2.sum() / (e2.sum() + o2.sum()))}


# --- DMD analysis -----------------------------------------------------------------------------------
def mode_amplitudes(Phi: np.ndarray, X: np.ndarray, max_cols: int = 8000) -> np.ndarray:
    """RMS contribution of each mode to the snapshots: ||phi_j|| * rms_k |b_jk|, with X ~ Phi B."""
    step = max(1, X.shape[1] // max_cols)
    B = np.linalg.lstsq(Phi, X[:, ::step].astype(complex), rcond=None)[0]
    return np.linalg.norm(Phi, axis=0) * np.sqrt(np.mean(np.abs(B) ** 2, axis=1))


def analyse_dmd(res: dict, X: np.ndarray) -> dict:
    lam = res["lam"]
    sp = dmd.continuous_spectrum(lam, DT)
    amp = mode_amplitudes(res["modes"], X)
    const = np.abs(lam - 1) < 1e-3
    real = np.abs(lam.imag) <= TOL_IM
    osc = ~const & ~(real & (lam.real > 0))            # complex modes and negative-real (Nyquist) modes
    rep = osc & ((lam.imag > TOL_IM) | real)           # one representative per conjugate pair
    cand = np.flatnonzero(rep)
    fund = int(cand[np.argmax(amp[cand])]) if len(cand) else None
    w_f = float(sp["omega"][fund]) if fund is not None else np.nan
    closest = int(cand[np.argmin(np.abs(sp["omega"][cand] - OMEGA_TRUE))]) if len(cand) else None

    kinds, ns = [], []
    for i in range(len(lam)):
        w = sp["omega"][i]
        if const[i]:
            kinds.append("constant"); ns.append(0)
        elif not osc[i]:
            kinds.append("non-oscillatory"); ns.append(0)
        else:
            n = int(round(w / w_f))
            dev = w / w_f - n
            if fund is not None and abs(w - w_f) < 1e-9 * max(1.0, w_f):
                kinds.append("fundamental")
            elif real[i]:                               # negative real eigenvalue: the Nyquist frequency
                kinds.append("unmatched")
            elif n >= 1 and abs(dev) <= HARM_TOL:
                kinds.append("harmonic" if n >= 2 else "near-fundamental")
            else:
                kinds.append("unmatched")
            ns.append(n)

    eigen = [{"re": float(l.real), "im": float(l.imag), "abs_lambda": float(abs(l)),
              "omega_signed": float(np.angle(l) / DT), "omega": float(sp["omega"][i]),
              "sigma": float(sp["sigma"][i]), "f_hz": float(sp["f"][i]), "amplitude": float(amp[i]),
              "kind": kinds[i]} for i, l in enumerate(lam)]
    modes = []                                          # one row per conjugate pair / real mode
    for i in range(len(lam)):
        if lam[i].imag < -TOL_IM:
            continue
        row = {**eigen[i], "conjugate_pair": bool(lam[i].imag > TOL_IM), "n": ns[i],
               "ratio_to_true": float(sp["omega"][i] / OMEGA_TRUE)}
        if osc[i]:
            row["ratio_to_fundamental"] = float(sp["omega"][i] / w_f)
        modes.append(row)

    freqs = dmd.oscillation_frequencies(lam, DT)
    out = {
        "rank_used": int(res["rank"]),
        "relative_residual": res["relative_residual"],
        "gd_rank": int(res["gd"]["rank"]), "gd_rank_with_constant": int(res["gd"]["rank_with_constant"]),
        "gd_tau": float(res["gd"]["tau"]), "gd_beta": float(res["gd"]["beta"]),
        "singular_values_centred": res["gd"]["singular_values_centred"],
        "eigenvalues": eigen, "modes": modes,
        "oscillation_frequencies": freqs, "oscillation_frequencies_ratio_to_true": freqs / OMEGA_TRUE,
        "max_abs_lambda": float(np.abs(lam).max()),
    }
    if fund is not None:
        out["fundamental"] = {
            "omega": w_f, "f_hz": w_f / (2 * np.pi), "sigma": float(sp["sigma"][fund]),
            "abs_lambda": float(abs(lam[fund])), "amplitude": float(amp[fund]),
            "err_pct": 100 * (w_f - OMEGA_TRUE) / OMEGA_TRUE,
            "fundamental_is_closest_to_true": fund == closest,
            "omega_closest_to_true": float(sp["omega"][closest]),
        }
    else:
        out["fundamental"] = None
    out["harmonics"] = sorted(
        [{"n": m["n"], "omega": m["omega"], "ratio_to_fundamental": m["ratio_to_fundamental"],
          "ratio_to_true": m["ratio_to_true"], "sigma": m["sigma"], "amplitude": m["amplitude"], "kind": m["kind"]}
         for m in modes if m["kind"] in ("harmonic", "near-fundamental", "unmatched")],
        key=lambda m: m["omega"])
    osc_rows = [m for m in modes if m["kind"] not in ("constant", "non-oscillatory")]
    out["counts"] = {
        "n_eigenvalues": len(lam), "n_constant": int(const.sum()),
        "n_non_oscillatory": int((~const & real & (lam.real > 0)).sum()),
        "n_oscillatory_pairs": len(osc_rows),
        "n_harmonic": sum(m["kind"] == "harmonic" for m in osc_rows),
        "n_harmonic_neutral": sum(m["kind"] == "harmonic" and abs(m["sigma"]) <= NEUTRAL_SIGMA for m in osc_rows),
        "max_omega_neutral": max([m["omega"] for m in osc_rows if abs(m["sigma"]) <= NEUTRAL_SIGMA], default=0.0),
        "n_near_fundamental": sum(m["kind"] == "near-fundamental" for m in osc_rows),
        "n_unmatched": sum(m["kind"] == "unmatched" for m in osc_rows),
        "n_oscillatory_not_neutral": sum(abs(m["sigma"]) > NEUTRAL_SIGMA for m in osc_rows),
        "max_omega": max([m["omega"] for m in osc_rows], default=0.0),
    }
    out["_lam"] = lam                                  # kept in memory for figures, dropped from JSON
    out["_kinds"] = kinds
    out["_A"] = res["A"]
    return out


def short_dmd(an: dict) -> str:
    f = an["fundamental"]
    if f is None:
        return f"rank {an['rank_used']}: no oscillatory mode"
    hs = ", ".join(f"{m['omega']:.2f}({m['ratio_to_fundamental']:.2f}x{'' if m['kind'] != 'unmatched' else '?'})"
                   for m in an["harmonics"])
    return (f"rank {an['rank_used']} (GD {an['gd_rank']}), fund {f['omega']:.4f} ({f['err_pct']:+.3f}%), "
            f"sigma {f['sigma']:+.4f}, resid {an['relative_residual']:.2e}; others: {hs or '-'}")


# --- forecasting --------------------------------------------------------------------------------------
def forecast_all(A: np.ndarray, Yte: np.ndarray, q: int | None) -> np.ndarray:
    """Plain (q None): (n, 52, d) from y_0. Hankel: (n, 52 - q + 1, d), newest block from [y_0..y_{q-1}]."""
    d = Yte.shape[2]
    if q is None:
        return np.stack([dmd.forecast(A, y[0], T_PAIRS - 1) for y in Yte])
    return np.stack([dmd.hankel_forecast(A, dmd.hankel(y, q)[0], T_PAIRS - q, d) for y in Yte])


def emb_error(pred: np.ndarray, true: np.ndarray, spread: float) -> np.ndarray:
    return np.sqrt(np.mean(np.sum((pred - true) ** 2, axis=2), axis=0)) / spread


def state_error(S_pred: np.ndarray, S_true: np.ndarray, s_std: np.ndarray) -> np.ndarray:
    """(H, 2): RMSE over clips of x and v at each horizon, divided by the training std of x and v."""
    return np.sqrt(np.mean((S_pred - S_true) ** 2, axis=0)) / s_std


def horizons(curves: dict) -> dict:
    """Per curve: first h exceeding each threshold (None = not within the window) and the window h = 0..max."""
    return {name: {**{f"{t}": first_exceed(c, t) for t in THRESHOLDS}, "window_max_h": len(c) - 1}
            for name, c in curves.items()}


def gd_reliability(q: int, d: int) -> dict:
    return {"n_rows": q * d + 1, "n_rows_without_constant": q * d, "gd_reliable": bool(q * d >= GD_MIN_ROWS)}


# --- figures ------------------------------------------------------------------------------------------
def fig_eigenvalues(R, sel):
    # one subfigure per (row, method) so each main panel's labels stay inside its own block
    fig = plt.figure(figsize=(21, 8.6), layout="constrained")
    sfs = fig.subfigures(2, 4, wspace=0.03, hspace=0.04)
    th = np.linspace(0, 2 * np.pi, 400)
    handles = {}
    for c, key in enumerate(METHODS):
        q = sel[key]["q"]
        hk = R[key]["hankel"][q]["gd"]
        rel = "" if hk["gd_reliable"] else ", GD UNRELIABLE (q·d < 20)"
        models = [(f"{LABEL[key]}\nplain DMD (rank {R[key]['plain']['rank_used']})", R[key]["plain"]),
                  (f"{LABEL[key]}\nHankel q = {q} (validation-selected)\nGD rank {hk['gd_rank']} (+1 const){rel}", hk)]
        for r, (title, an) in enumerate(models):
            lam, kinds = an["_lam"], an["_kinds"]
            sf = sfs[r, c]
            sf.suptitle(title, fontsize=10)
            axs = sf.subplots(1, 2, width_ratios=[1, 0.45])
            for z in (0, 1):
                ax = axs[z]
                ax.plot(np.cos(th), np.sin(th), color="#adb5bd", lw=1, zorder=1)
                for n in range(1, 5):
                    mu = np.exp(1j * n * OMEGA_TRUE * DT)
                    h, = ax.plot([mu.real, mu.real], [mu.imag, -mu.imag], "o", mfc="none", mec="#2b8a3e",
                                 ms=11 if z else 8, mew=1.4, zorder=2)
                    handles["true"] = h
                    if z:
                        ax.annotate(f"{n}ω", (mu.real, mu.imag), xytext=(-17, 4), textcoords="offset points",
                                    fontsize=8, color="#2b8a3e")
                for kind, st in KIND_STYLE.items():
                    pick = np.array([k == kind for k in kinds])
                    if pick.any():
                        h, = ax.plot(lam.real[pick], lam.imag[pick], ls="none", marker=st["marker"], color=st["color"],
                                     ms=st["ms"], mew=1.5, zorder=3, alpha=0.9)
                        handles[kind] = h
                ax.set_aspect("equal")
                if z == 0:
                    ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15)
                    ax.set_xlabel("Re λ"); ax.set_ylabel("Im λ")
                else:
                    ax.set_xlim(0.76, 1.03); ax.set_ylim(-0.03, 0.6)
                    ax.set_title("zoom (upper half)", fontsize=9)
                    ax.yaxis.tick_right()
                    ax.tick_params(labelsize=8)
    labels = {"true": "true exp(±i n ω dt), n = 1..4", **{k: v["label"] for k, v in KIND_STYLE.items()}}
    order = [k for k in ("true", *KIND_STYLE) if k in handles]
    fig.legend([handles[k] for k in order], [labels[k] for k in order], loc="outside lower center",
               ncol=len(order), frameon=False)
    fig.suptitle("Spring: DMD eigenvalues on the unit circle (dt = 1/60 s). Top: plain affine DMD. "
                 "Bottom: Hankel DMD at the q selected on the validation clips.")
    fig.savefig(OUT_FIG / "dmd_eigenvalues.png", dpi=150)
    plt.close(fig)


def _q_series(ax, vals, rel, sel_q):
    """vals against QS: filled markers where the GD rank is reliable, hollow where q*d < GD_MIN_ROWS."""
    qs, vals, rel = np.array(QS), np.asarray(vals, float), np.asarray(rel, bool)
    ax.plot(qs, vals, "-", color=C_HANKEL, lw=1.2)
    ax.plot(qs[rel], vals[rel], "o", color=C_HANKEL, ms=7)
    if (~rel).any():
        ax.plot(qs[~rel], vals[~rel], "o", mfc="white", mec=C_HANKEL, mew=1.6, ms=7)
    ax.plot(sel_q, vals[list(QS).index(sel_q)], "o", ms=14, mfc="none", mec="k", mew=1.3)
    ax.set_xticks(QS)
    ax.set_xlim(0.5, max(QS) + 1.5)
    ax.margins(y=0.12)


def fig_frequencies(R, sel):
    keys = list(METHODS)
    fig, axes = plt.subplots(4, 4, figsize=(19, 16), gridspec_kw={"height_ratios": [2.2, 1, 1, 1]})
    xlab = ["plain"] + [f"q={q}" for q in QS]
    ymax = 6.4
    for c, key in enumerate(keys):
        rel = [R[key]["hankel"][q]["gd"]["gd_reliable"] for q in QS]
        qs = sel[key]["q"]
        sel_txt = f"val-selected q = {qs}" + (" (largest tested)" if sel[key]["largest_q_selected"] else "")
        ax = axes[0, c]
        for j, ok in enumerate(rel):
            if not ok:
                ax.axvspan(j + 1 - 0.45, j + 1 + 0.45, color="#e9ecef", zorder=0, lw=0)
        for n in range(1, 7):
            ax.axhline(n, color="#2b8a3e", lw=0.8, ls="--", alpha=0.6)
            ax.text(-0.75, n, f"{n}ω", color="#2b8a3e", fontsize=8, va="center", ha="left")
        models = [(0, R[key]["plain"], None)] + [(j + 1, R[key]["hankel"][q]["gd"], R[key]["hankel"][q]["full"])
                                                  for j, q in enumerate(QS)]
        for x, an, full in models:
            if full is not None:                  # full-rank Hankel modes, faint, slightly to the left
                w = np.array([m["omega"] for m in full["modes"] if m["kind"] not in ("constant",)]) / OMEGA_TRUE
                over = w > ymax
                ax.plot(np.full((~over).sum(), x - 0.28), w[~over], ".", color="#ced4da", ms=4)
                if over.any():
                    ax.plot(x - 0.28, ymax - 0.05, "^", color="#adb5bd", ms=5)
                    ax.text(x - 0.28, ymax + 0.05, f"+{over.sum()}", fontsize=7, color="#868e96", ha="center")
            for m in an["modes"]:
                if m["kind"] == "constant":
                    continue
                st = KIND_STYLE[m["kind"]]
                w = m["omega"] / OMEGA_TRUE
                ax.plot(x + 0.08, min(w, ymax - 0.05), ls="none", marker="^" if w > ymax else st["marker"],
                        color=st["color"], ms=st["ms"], mew=1.5)
        ax.set_xticks(range(len(xlab)))
        ax.set_xticklabels(xlab, fontsize=9)
        ax.set_xlim(-0.8, len(xlab) - 0.5)
        ax.set_ylim(-0.1, ymax + 0.3)
        ax.set_title(f"{LABEL[key]}: mode frequencies", fontsize=11)
        if c == 0:
            ax.set_ylabel("ω / ω_true  (ω_true = √80 = 8.944 rad/s)")
        # fundamental error
        ax = axes[1, c]
        err = [R[key]["hankel"][q]["gd"]["fundamental"]["err_pct"] if R[key]["hankel"][q]["gd"]["fundamental"]
               else np.nan for q in QS]
        ax.axhline(0, color="k", lw=0.7)
        ax.axhline(R[key]["plain"]["fundamental"]["err_pct"], color=C_PLAIN, ls="--", lw=1.2)
        _q_series(ax, err, rel, qs)
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_title(f"fundamental error · plain DMD {R[key]['plain']['fundamental']['err_pct']:+.2f}%", fontsize=10)
        if c == 0:
            ax.set_ylabel("fundamental error (%)\n(symlog, linear within ±0.1%)")
        # fundamental damping
        ax = axes[2, c]
        sig = [R[key]["hankel"][q]["gd"]["fundamental"]["sigma"] if R[key]["hankel"][q]["gd"]["fundamental"]
               else np.nan for q in QS]
        ax.axhline(0, color="k", lw=0.7)
        ax.axhline(R[key]["plain"]["fundamental"]["sigma"], color=C_PLAIN, ls="--", lw=1.2)
        _q_series(ax, sig, rel, qs)
        ax.set_title(f"σ of fundamental · plain DMD {R[key]['plain']['fundamental']['sigma']:+.3f} 1/s", fontsize=10)
        if c == 0:
            ax.set_ylabel("σ of fundamental (1/s)\n(true: 0)")
        # validation forecast error: the q-selection criterion
        ax = axes[3, c]
        _q_series(ax, [sel[key]["val_err_by_q"][q] for q in QS], rel, qs)
        ax.set_xlabel("delays q")
        ax.set_title(f"validation error · {sel_txt}", fontsize=10)
        if c == 0:
            ax.set_ylabel(f"VALIDATION forecast error\n(emb. RMSE / spread, mean h=1..{VAL_H})")
    hs = [plt.Line2D([], [], ls="none", marker=st["marker"], color=st["color"], ms=st["ms"], label=st["label"])
          for k, st in KIND_STYLE.items() if k != "constant"]
    hs.append(plt.Line2D([], [], ls="none", marker=".", color="#ced4da", ms=8, label="full-rank Hankel (no GD) modes"))
    hs.append(plt.Line2D([], [], ls="none", marker="^", color="#868e96", label="off the top of the axis"))
    hs.append(matplotlib.patches.Patch(facecolor="#e9ecef", label=f"grey column: GD rank unreliable (q·d < {GD_MIN_ROWS})"))
    hs += [plt.Line2D([], [], color=C_HANKEL, marker="o", ms=7, label=f"rows 2-4: Hankel (GD), q·d ≥ {GD_MIN_ROWS}"),
           plt.Line2D([], [], color=C_HANKEL, marker="o", ms=7, mfc="white", mew=1.6,
                      label=f"rows 2-4: Hankel (GD), q·d < {GD_MIN_ROWS}: GD rank unreliable"),
           plt.Line2D([], [], ls="none", marker="o", ms=12, mfc="none", mec="k", mew=1.3,
                      label="rows 2-4: validation-selected q"),
           plt.Line2D([], [], color=C_PLAIN, ls="--", lw=1.2, label="rows 2-3: plain DMD")]
    fig.legend(handles=hs, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("Spring: DMD frequencies against the true ω and its multiples (top: every mode, one per "
                 "conjugate pair; rows 2-3: the fundamental; row 4: validation error used to select q).\n"
                 f"Hollow markers / grey columns: GD-Hankel fits with fewer than {GD_MIN_ROWS} delay rows "
                 "(q·d), where the GD rank is unreliable.", y=0.998)
    fig.tight_layout(rect=(0, 0.05, 1, 0.975))
    fig.savefig(OUT_FIG / "dmd_frequencies.png", dpi=150)
    plt.close(fig)


def fig_singular_values(R):
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))
    cmap = plt.get_cmap("viridis")
    for c, key in enumerate(METHODS):
        ax = axes[c]
        series = [("plain (q=1)", R[key]["plain"], "k")] + [
            (f"q={q}", R[key]["hankel"][q]["gd"], cmap(j / (len(QS) - 1) * 0.9)) for j, q in enumerate(QS)]
        nmax = 0
        for lab, an, col in series:
            s = np.asarray(an["singular_values_centred"])
            s0 = s[0]
            idx = np.arange(1, len(s) + 1)
            show = idx <= 60
            nmax = max(nmax, min(len(s), 60))
            flag = " (q·d<20: unreliable)" if lab.startswith("q=") and not an["gd_reliable"] else ""
            ax.semilogy(idx[show], s[show] / s0, "-", color=col, lw=1.2, marker=".", ms=3,
                        label=f"{lab}: GD rank {an['gd_rank']}{flag}")
            ax.hlines(an["gd_tau"] / s0, max(0.5, an["gd_rank"] - 2.5), an["gd_rank"] + 3.5, color=col, lw=2.2, alpha=0.8)
            if an["gd_rank"] >= 1:
                ax.plot(an["gd_rank"], s[an["gd_rank"] - 1] / s0, "o", mfc="none", mec=col, ms=8)
        ax.set_xlim(0.5, nmax + 0.5)
        ax.set_xlabel("index i (first 60 shown)")
        if c == 0:
            ax.set_ylabel("singular value s_i / s_1 (centred data)")
        ax.set_title(f"{LABEL[key]}", fontsize=11)
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("Spring: singular values of the centred (Hankel) snapshot matrix; thick bar = Gavish–Donoho "
                 "threshold τ, open circle = last kept value", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "gd_singular_values.png", dpi=150)
    plt.close(fig)


def fig_forecast_error(F, sel):
    fig, axes = plt.subplots(3, 4, figsize=(19, 11.5), sharex=True)
    rows = (("emb", "embedding-space RMSE / RMS spread"), ("x", "RMSE(x) / std(x)"), ("v", "RMSE(v) / std(v)"))
    for c, key in enumerate(METHODS):
        f = F[key]
        q = sel[key]["q"]
        for r, (what, ylab) in enumerate(rows):
            ax = axes[r, c]
            for t in THRESHOLDS:
                ax.axhline(t, color="#c92a2a", lw=0.8, ls=":")
            cv = f["curves"]
            ax.plot(cv["persistence_plain"][what], color=C_PERS, ls="--", lw=1.4, label="persistence (repeat y_0; clipped above 1.6)")
            if what != "emb":
                ax.plot(cv["readout_floor"][what], color=C_FLOOR, ls=":", lw=2, label="kNN read-out of TRUE embedding")
            ax.plot(cv["plain"][what], color=C_PLAIN, lw=1.8, label="plain DMD")
            ax.plot(cv["hankel"][what], color=C_HANKEL, lw=1.8, label="Hankel DMD, val-selected q (h=0 at k=q-1)")
            ax.set_ylim(0, 1.6)
            if r == 0:
                ax.set_title(f"{LABEL[key]} · Hankel q = {q} (val-selected)", fontsize=11)
            if r == 2:
                ax.set_xlabel(f"horizon h (frames; 1 period = {PERIOD_FRAMES:.1f})")
            if c == 0:
                ax.set_ylabel(ylab)
    hh, ll = axes[1, 0].get_legend_handles_labels()
    fig.legend(hh, ll, loc="lower center", ncol=len(ll), frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Spring: forecast error on the 120 TEST clips (RMS over clips), against horizon. "
                 "Dotted red: 0.25 and 0.5 thresholds.", y=0.995)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT_FIG / "forecast_error.png", dpi=150)
    plt.close(fig)


def fig_trajectories(Yte_all, F, sel, clip_rows, test_clips):
    fig, axes = plt.subplots(4, 4, figsize=(19, 13))
    k = np.arange(T_PAIRS)
    for r, key in enumerate(METHODS):
        q = sel[key]["q"]
        for j, row in enumerate(clip_rows):
            for coord in (0, 1):
                ax = axes[r, 2 * j + coord]
                ax.plot(k, Yte_all[key][row, :, coord], color=C_TRUE, lw=2, label="true (embedded test clip)")
                ax.plot(k, F[key]["plain_forecast"][row, :, coord], color=C_PLAIN, ls="--", lw=1.6, label="plain DMD")
                ax.plot(k[q - 1:], F[key]["hankel_forecast"][row, :, coord], color=C_HANKEL, lw=1.4,
                        label="Hankel DMD (val-selected q, from k=q-1)")
                ax.axvline(q - 1, color=C_HANKEL, lw=0.7, ls=":")
                ax.set_title(f"{LABEL[key]} (Hankel q={q}) · test clip {test_clips[row]} · coord {coord + 1}",
                             fontsize=9.5)
                if r == 3:
                    ax.set_xlabel("frame pair k (dt = 1/60 s)")
    hh, ll = axes[0, 0].get_legend_handles_labels()
    fig.legend(hh, ll, loc="lower center", ncol=len(ll), frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Spring: true vs DMD-predicted embedding coordinates on two test clips "
                 "(plain DMD starts at k=0, Hankel at k=q-1, dotted line)", y=0.995)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(OUT_FIG / "forecast_trajectories.png", dpi=150)
    plt.close(fig)


def fig_frames(lookup_fig, test_clips):
    nrow = len(lookup_fig) * (1 + len(LOOKUP_METHODS))
    fig, axes = plt.subplots(nrow, len(LOOKUP_H), figsize=(2.0 * len(LOOKUP_H), 2.4 * nrow))
    for ax in axes.ravel():
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.grid(False)
    r = 0
    for item in lookup_fig:
        tc = item["test_clip"]
        for j, h in enumerate(LOOKUP_H):
            ax = axes[r, j]
            ax.imshow(data.load_frame(NAME, tc, h))
            ax.set_title(f"h = {h}", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"test clip {tc}\nTRUE frame k=h", fontsize=9)
        r += 1
        for key in LOOKUP_METHODS:
            for j, h in enumerate(LOOKUP_H):
                ent = item["methods"][key][j]
                ax = axes[r, j]
                ax.imshow(data.load_frame(NAME, ent["train_clip"], ent["train_k"]))
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_xlabel(f"Δx={ent['dx_mid']:+.2f} Δv={ent['dv_mid']:+.1f}", fontsize=8)
                if j == 0:
                    ax.set_ylabel(f"{LABEL[key].split(' (')[0]}\nplain-DMD NN", fontsize=9)
            r += 1
    fig.suptitle("Spring: nearest TRAINING frame to the plain-DMD forecast (Δ = looked-up minus true midpoint state)",
                 y=1.0, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "forecast_frames.png", dpi=150)
    plt.close(fig)


# --- main ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-embeddings", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    plotting.set_style()
    OUT_RES.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    timing = {}

    split = data.load_split(NAME, settings.SPLIT_SEED)
    train_clips = np.array(sorted(split["train"]))
    test_clips = np.array(sorted(split["test"]))
    val_clips = np.array(sorted(split["val"]))         # used ONLY to choose the Hankel q
    assert not (set(val_clips) & set(test_clips)) and not (set(val_clips) & set(train_clips))
    idx_train, idx_test, idx_val = index_grid(train_clips), index_grid(test_clips), index_grid(val_clips)
    S_train = states_mid(NAME, idx_train, LAG).reshape(len(train_clips), T_PAIRS, 2)
    S_test = states_mid(NAME, idx_test, LAG).reshape(len(test_clips), T_PAIRS, 2)

    P = make_point_set(NAME, LAG, res=settings.RES, n=settings.N_POINTS, seed=settings.SEED)
    S_fit = P["states_mid"]
    s_std = S_fit.std(axis=0)
    T_fit, tlabels = evaluate.state_targets(NAME, S_fit)
    pos = {int(c): i for i, c in enumerate(train_clips)}
    fit_rows = np.array([pos[int(c)] for c in P["index"][:, 0]])
    fit_ks = P["index"][:, 1]
    print(f"{NAME}: {len(train_clips)} train / {len(val_clips)} val / {len(test_clips)} test clips, "
          f"{T_PAIRS} pairs each; fit set {P['X'].shape}", flush=True)

    # ---- 1. embeddings ----------------------------------------------------------------------------
    emb_path = OUT_RES / "embeddings.npz"
    Y_fit, Ytr_all, Yte_all, Yva_all, emb_info = {}, {}, {}, {}, {}
    if args.reuse_embeddings:
        with np.load(emb_path, allow_pickle=False) as z:
            if not (np.array_equal(z["train_index"], idx_train) and np.array_equal(z["test_index"], idx_test)
                    and "val_index" in z.files and np.array_equal(z["val_index"], idx_val)
                    and np.array_equal(z["fit_index"], P["index"])):
                raise RuntimeError("saved embeddings do not match the current split / point set")
            for key in METHODS:
                Y_fit[key], Ytr_all[key], Yte_all[key] = z[f"{key}_fit"], z[f"{key}_train"], z[f"{key}_test"]
                Yva_all[key] = z[f"{key}_val"]
            emb_info = json.loads(str(z["info_json"]))
        timing["embeddings_reused"] = True
    else:
        frames = load_processed_frames(NAME, settings.RES)
        X_fit = np.asarray(P["X"], dtype=np.float64)
        for key, (m, d, kw) in METHODS.items():
            t0 = time.perf_counter()
            emb = make_embedder(m, d, **kw).fit(X_fit)
            t1 = time.perf_counter()
            Ytr_all[key] = embed_trajectories(emb, frames, train_clips)
            Yte_all[key] = embed_trajectories(emb, frames, test_clips)
            Yva_all[key] = embed_trajectories(emb, frames, val_clips)
            Y_fit[key] = emb.Y_train
            t2 = time.perf_counter()
            info = emb.info()
            if m == "pca":
                info["explained_variance_ratio"] = emb.explained_variance_ratio.tolist()
            emb_info[key] = info
            timing[f"fit_{key}"], timing[f"transform_{key}"] = t1 - t0, t2 - t1
            n_tr = len(train_clips) + len(val_clips) + len(test_clips)
            print(f"  {key}: fit {t1 - t0:.1f}s, transform {n_tr} clips {t2 - t1:.1f}s", flush=True)
        np.savez_compressed(
            emb_path, train_index=idx_train, test_index=idx_test, val_index=idx_val, fit_index=P["index"],
            train_clips=train_clips, test_clips=test_clips, val_clips=val_clips,
            info_json=np.array(json.dumps(jsonable(emb_info))),
            **{f"{k}_fit": v for k, v in Y_fit.items()}, **{f"{k}_train": v for k, v in Ytr_all.items()},
            **{f"{k}_test": v for k, v in Yte_all.items()}, **{f"{k}_val": v for k, v in Yva_all.items()})
    t_emb = time.perf_counter()

    readout, spread = {}, {}
    for key in METHODS:
        Yf = Y_fit[key]
        spread[key] = float(np.sqrt(np.mean(np.sum((Yf - Yf.mean(0)) ** 2, axis=1))))
        r2 = evaluate.r2_scores(Yf, T_fit, tlabels, n_neighbors=KNN_K, seed=settings.SEED)
        # the fit pairs are a subset of the training trajectories: transform must reproduce Y_train there
        diff = Ytr_all[key][fit_rows, fit_ks] - Yf
        cons = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))) / spread[key]
        par = parity_even_fraction(Ytr_all[key].reshape(-1, Yf.shape[1]), S_train.reshape(-1, 2), KNN_K)
        readout[key] = {"r2_linear": r2["linear"], "r2_knn": r2["knn"],
                        "transform_vs_fit_relative_rms_difference": cons, "rms_spread": spread[key],
                        "parity_even_variance_fraction": par}
        print(f"  {key}: R2 lin x {r2['linear']['x']:.3f} v {r2['linear']['v']:.3f} | kNN x {r2['knn']['x']:.3f} "
              f"v {r2['knn']['v']:.3f} | transform-vs-fit rel diff {cons:.2e} | even-part fraction "
              f"{np.round(par['per_coordinate'][:4], 4)} (total {par['total']:.4f})", flush=True)

    # ---- 2-3. DMD ----------------------------------------------------------------------------------
    R = {}
    for key in METHODS:
        trajs = list(Ytr_all[key])
        X, Xp = dmd.snapshot_pairs(trajs)
        plain = analyse_dmd(dmd.exact_dmd(X, Xp, rank=None), X)
        print(f"\n{LABEL[key]}\n  plain: {short_dmd(plain)}", flush=True)
        hk = {}
        d = trajs[0].shape[1]
        for q in QS:
            H = [dmd.hankel(y, q) for y in trajs]
            Xh, Xhp = dmd.snapshot_pairs(H)
            gd = analyse_dmd(dmd.exact_dmd(Xh, Xhp, rank="gd"), Xh)
            gd.update(gd_reliability(q, d))
            full = analyse_dmd(dmd.exact_dmd(Xh, Xhp, rank=None), Xh)
            hk[q] = {"gd": gd, "full": full}
            print(f"  q={q:2d} GD:   {short_dmd(gd)}{'' if gd['gd_reliable'] else '  [GD UNRELIABLE: q*d < 20]'}",
                  flush=True)
            fc = full["counts"]
            print(f"       full: rank {full['rank_used']}, {fc['n_oscillatory_pairs']} osc pairs, "
                  f"{fc['n_unmatched']} unmatched, {fc['n_oscillatory_not_neutral']} with |sigma|>{NEUTRAL_SIGMA}, "
                  f"max omega {fc['max_omega']:.1f}", flush=True)
        R[key] = {"plain": plain, "hankel": hk}
    t_dmd = time.perf_counter()

    # ---- 3b. choose q on the VALIDATION clips (no true omega, no test clips) -------------------------
    sel = {}
    print(f"\nq selection on {len(val_clips)} validation clips (emb. RMSE / spread, mean h = 1..{VAL_H}):", flush=True)
    for key in METHODS:
        Yva = Yva_all[key]
        val_err = {}
        for q in QS:
            fq = forecast_all(R[key]["hankel"][q]["gd"]["_A"], Yva, q)
            val_err[q] = float(emb_error(fq, Yva[:, q - 1:], spread[key])[1:VAL_H + 1].mean())
        q_sel = min(QS, key=lambda q: val_err[q])
        largest = q_sel == max(QS)
        sel[key] = {"q": q_sel, "val_err_by_q": val_err, "largest_q_selected": largest,
                    "note": (f"validation error was still falling at the largest q tested ({max(QS)}); q = {q_sel} "
                             "is the best of the values tried, not an optimum") if largest else
                            f"validation error is lowest at q = {q_sel} among {list(QS)}",
                    "selected_gd_reliable": R[key]["hankel"][q_sel]["gd"]["gd_reliable"]}
        print(f"  {key}: " + "  ".join(f"q={q}: {val_err[q]:.4f}" for q in QS)
              + f"  -> q = {q_sel}{' (LARGEST TESTED: error still falling)' if largest else ''}", flush=True)
    report_qs = {key: sorted({sel[key]["q"], *FIXED_QS}) for key in METHODS}

    # ---- 4. forecasting ----------------------------------------------------------------------------
    F = {}
    for key in METHODS:
        Yf, Yte = Y_fit[key], Yte_all[key]
        d = Yte.shape[2]
        mu, sd = Yf.mean(0), Yf.std(0) + 1e-12
        knn = KNeighborsRegressor(n_neighbors=KNN_K).fit((Yf - mu) / sd, S_fit)

        def read(Y):
            return knn.predict((Y.reshape(-1, d) - mu) / sd).reshape(*Y.shape[:-1], 2)

        def curves_for(pred, true, S_true):
            se = state_error(read(pred), S_true, s_std)
            return {"emb": emb_error(pred, true, spread[key]), "x": se[:, 0], "v": se[:, 1]}

        fp = forecast_all(R[key]["plain"]["_A"], Yte, None)
        cur = {"plain": curves_for(fp, Yte, S_test),
               "persistence_plain": curves_for(np.repeat(Yte[:, :1], T_PAIRS, axis=1), Yte, S_test)}
        se_floor = state_error(read(Yte), S_test, s_std)
        cur["readout_floor"] = {"x": se_floor[:, 0], "v": se_floor[:, 1]}
        hank_all_q, fc_by_q = {}, {}
        for q in QS:
            fq = forecast_all(R[key]["hankel"][q]["gd"]["_A"], Yte, q)
            cq = curves_for(fq, Yte[:, q - 1:], S_test[:, q - 1:])
            hank_all_q[q] = {"gd_reliable": R[key]["hankel"][q]["gd"]["gd_reliable"],
                             "val_mean_emb_err_h1_%d" % VAL_H: sel[key]["val_err_by_q"][q],
                             "test_mean_emb_err_h1_%d" % VAL_H: float(cq["emb"][1:VAL_H + 1].mean()),
                             "horizons": horizons({f"{w}": cq[w] for w in ("emb", "x", "v")}),
                             "err_at_h": {w: {str(h): float(cq[w][h]) for h in (10, 20, 30) if h < len(cq[w])}
                                          for w in ("emb", "x", "v")}}
            if q in report_qs[key]:
                fc_by_q[q] = fq
                hank_all_q[q]["curves"] = cq
            if q == sel[key]["q"]:
                cur["hankel"] = cq
                pq = np.repeat(Yte[:, q - 1:q], T_PAIRS - q + 1, axis=1)
                cur["persistence_hankel"] = curves_for(pq, Yte[:, q - 1:], S_test[:, q - 1:])
        hz = {name: horizons({w: c[w] for w in c}) for name, c in cur.items()}
        F[key] = {"plain_forecast": fp, "hankel_forecast": fc_by_q[sel[key]["q"]], "hankel_fc_by_q": fc_by_q,
                  "curves": cur, "horizons": hz, "hankel_all_q": hank_all_q, "max_horizon_plain": T_PAIRS - 1,
                  "max_horizon_hankel": T_PAIRS - sel[key]["q"]}
        print(f"\n{LABEL[key]} forecast horizons, Hankel q = {sel[key]['q']} (first h > 0.25 / > 0.5; "
              f"'never' = not within the window):", flush=True)
        for name in hz:
            print("  " + f"{name:20s} " + "  ".join(
                f"{w}: {fmt_h(hz[name][w]['0.25'])}/{fmt_h(hz[name][w]['0.5'])} (window {hz[name][w]['window_max_h']})"
                for w in hz[name]), flush=True)
        for q in FIXED_QS:
            hq = hank_all_q[q]["horizons"]
            print("  " + f"{'hankel fixed q=' + str(q):20s} " + "  ".join(
                f"{w}: {fmt_h(hq[w]['0.25'])}/{fmt_h(hq[w]['0.5'])} (window {hq[w]['window_max_h']})" for w in hq),
                flush=True)

    t_fc = time.perf_counter()

    # ---- 5. nearest-neighbour image lookup ------------------------------------------------------------
    amp0 = np.sqrt(S_test[:, 0, 0] ** 2 + (S_test[:, 0, 1] / OMEGA_TRUE) ** 2)
    rng = np.random.default_rng(settings.SEED)
    eligible = np.flatnonzero(amp0 >= LOOKUP_MIN_AMPLITUDE)
    clip_rows = np.sort(rng.choice(eligible, size=2, replace=False))
    hs = np.array(LOOKUP_H)
    h_common = hs[hs <= T_PAIRS - max(QS)]           # (0, 8, 16, 24, 32): reachable by plain and every Hankel q
    lookup = {"test_clips": test_clips[clip_rows], "test_clip_amplitudes": amp0[clip_rows],
              "horizons": hs, "common_horizons": h_common,
              "note": "rmse_over_std of the looked-up training state (states_mid) vs the true test state, over all "
                      "120 test clips; Hankel horizons h count from k = q - 1; 'mean_over_common_horizons' "
                      "averages over common_horizons only, so it is comparable across plain and every q",
              "per_method": {}}
    lookup_fig = [{"test_clip": int(test_clips[r]), "methods": {}} for r in clip_rows]
    states_frame = data.load_states(NAME)          # state AT frame k (what a single frame shows)
    for key in METHODS:
        d = Ytr_all[key].shape[2]
        nn = NearestNeighbors(n_neighbors=1).fit(Ytr_all[key].reshape(-1, d))

        def look(Y):
            i = nn.kneighbors(Y.reshape(-1, d), return_distance=False)[:, 0]
            return idx_train[i].reshape(*Y.shape[:-1], 2)

        def lookup_stats(pred_pts, S_true):
            ij = look(pred_pts)                             # (n, H, 2) training (clip, k)
            S_l = S_train[np.searchsorted(train_clips, ij[..., 0]), ij[..., 1]]
            e = np.sqrt(np.mean((S_l - S_true) ** 2, axis=0)) / s_std
            return ij, S_l, {"x": e[:, 0], "v": e[:, 1]}

        def mean_common(e, hset):                           # mean over the horizons every q can reach
            m = np.isin(hset, h_common)
            return {w: float(e[w][m].mean()) for w in e}

        out = {}
        ij_p, S_lp, e_p = lookup_stats(F[key]["plain_forecast"][:, hs], S_test[:, hs])
        _, _, e_t = lookup_stats(Yte_all[key][:, hs], S_test[:, hs])
        out["plain_all_test_clips"] = {"rmse_over_std": e_p, "mean_over_horizons": {w: float(e_p[w].mean()) for w in e_p},
                                       "mean_over_common_horizons": mean_common(e_p, hs)}
        out["true_point_all_test_clips"] = {"rmse_over_std": e_t,
                                            "mean_over_horizons": {w: float(e_t[w].mean()) for w in e_t},
                                            "mean_over_common_horizons": mean_common(e_t, hs)}
        out["hankel_by_q"] = {}
        for q in report_qs[key]:
            hh = hs[hs <= T_PAIRS - q]
            _, _, e_h = lookup_stats(F[key]["hankel_fc_by_q"][q][:, hh], S_test[:, q - 1 + hh])
            out["hankel_by_q"][q] = {"q": q, "horizons": hh, "rmse_over_std": e_h,
                                     "mean_over_horizons": {w: float(e_h[w].mean()) for w in e_h},
                                     "mean_over_common_horizons": mean_common(e_h, hh)}
        out["hankel_all_test_clips"] = out["hankel_by_q"][sel[key]["q"]]   # the validation-selected q
        per_clip = []
        for j, r in enumerate(clip_rows):
            rows = []
            for a, h in enumerate(hs):
                tc, tk = int(ij_p[r, a, 0]), int(ij_p[r, a, 1])
                rows.append({"h": int(h), "train_clip": tc, "train_k": tk,
                             "dx_mid": float(S_lp[r, a, 0] - S_test[r, h, 0]),
                             "dv_mid": float(S_lp[r, a, 1] - S_test[r, h, 1]),
                             "dx_frame": float(states_frame[tc, tk, 0] - states_frame[test_clips[r], h, 0])})
            per_clip.append({"test_clip": int(test_clips[r]), "lookups": rows,
                             "rms_dx_mid": float(np.sqrt(np.mean([x["dx_mid"] ** 2 for x in rows]))),
                             "rms_dv_mid": float(np.sqrt(np.mean([x["dv_mid"] ** 2 for x in rows]))),
                             "rms_dx_frame": float(np.sqrt(np.mean([x["dx_frame"] ** 2 for x in rows])))})
            if key in LOOKUP_METHODS:
                lookup_fig[j]["methods"][key] = rows
        out["two_clips"] = per_clip
        lookup["per_method"][key] = out
        print(f"  lookup {key}: plain mean RMSE/std x {out['plain_all_test_clips']['mean_over_horizons']['x']:.3f} "
              f"v {out['plain_all_test_clips']['mean_over_horizons']['v']:.3f}; true-point floor x "
              f"{out['true_point_all_test_clips']['mean_over_horizons']['x']:.3f} "
              f"v {out['true_point_all_test_clips']['mean_over_horizons']['v']:.3f}; two clips: "
              + "; ".join(f"clip {p['test_clip']} rms dx {p['rms_dx_mid']:.3f} dv {p['rms_dv_mid']:.2f}"
                          for p in per_clip), flush=True)
        print("    Hankel lookup mean RMSE/std over common horizons " + "; ".join(
            f"q={q}: x {v['mean_over_common_horizons']['x']:.3f} v {v['mean_over_common_horizons']['v']:.3f}"
            for q, v in out["hankel_by_q"].items())
            + " | plain: x {x:.3f} v {v:.3f}".format(**out["plain_all_test_clips"]["mean_over_common_horizons"]),
            flush=True)
    t_lu = time.perf_counter()

    # ---- 6. figures ------------------------------------------------------------------------------------
    fig_eigenvalues(R, sel)
    fig_frequencies(R, sel)
    fig_singular_values(R)
    fig_forecast_error(F, sel)
    fig_trajectories(Yte_all, F, sel, clip_rows, test_clips)
    fig_frames(lookup_fig, test_clips)
    t_fig = time.perf_counter()

    # ---- 7. save ---------------------------------------------------------------------------------------
    np.savez_compressed(
        OUT_RES / "forecasts.npz", test_index=idx_test, test_clips=test_clips, test_states_mid=S_test,
        lookup_clip_rows=clip_rows,
        **{f"{k}_plain_forecast": F[k]["plain_forecast"] for k in METHODS},
        **{f"{k}_hankel_forecast": F[k]["hankel_forecast"] for k in METHODS},
        **{f"{k}_hankel_q": np.array(sel[k]["q"]) for k in METHODS},
        **{f"{k}_hankel_forecast_q{q}": F[k]["hankel_fc_by_q"][q] for k in METHODS for q in FIXED_QS})

    def strip(an):
        return {k: v for k, v in an.items() if not k.startswith("_")}

    side = {}                                            # plain vs val-selected q vs fixed q = 10, 20
    vkey = "val_mean_emb_err_h1_%d" % VAL_H
    tkey = "test_mean_emb_err_h1_%d" % VAL_H
    for k in METHODS:
        lp = lookup["per_method"][k]["plain_all_test_clips"]
        fp = R[k]["plain"]["fundamental"]
        side[k] = {"plain": {"fundamental_omega": fp["omega"], "fundamental_err_pct": fp["err_pct"],
                             "fundamental_sigma": fp["sigma"], tkey: float(F[k]["curves"]["plain"]["emb"][1:VAL_H + 1].mean()),
                             "horizons": F[k]["horizons"]["plain"],
                             "image_lookup_mean_over_common_horizons": lp["mean_over_common_horizons"]}}
        for tag, q in [("selected", sel[k]["q"])] + [(f"fixed_q{q}", q) for q in FIXED_QS]:
            g, hq = R[k]["hankel"][q]["gd"], F[k]["hankel_all_q"][q]
            f = g["fundamental"] or {}
            lk = lookup["per_method"][k]["hankel_by_q"][q]
            side[k][tag] = {"q": q, "gd_rank": g["gd_rank"], "n_rows": g["n_rows"], "gd_reliable": g["gd_reliable"],
                            "fundamental_omega": f.get("omega"), "fundamental_err_pct": f.get("err_pct"),
                            "fundamental_sigma": f.get("sigma"), vkey: hq[vkey], tkey: hq[tkey],
                            "horizons": hq["horizons"],
                            "image_lookup_mean_over_common_horizons": lk["mean_over_common_horizons"],
                            "image_lookup_mean_over_horizons": lk["mean_over_horizons"],
                            "image_lookup_horizons": lk["horizons"]}

    summary = {
        "description": "Phase 3 spring-mass: plain and Hankel DMD on PCA / Isomap / diffusion-map coordinates "
                       "of lag-8 frame pairs; forecasts on held-out test clips. See the script docstring for "
                       "definitions (fundamental, harmonic, selected q, GD reliability, horizon).",
        "settings": {
            "dataset": NAME, "lag": LAG, "res": settings.RES, "n_fit_points": settings.N_POINTS,
            "seed": settings.SEED, "split_seed": settings.SPLIT_SEED, "dt": DT, "omega_true": OMEGA_TRUE,
            "f_true_hz": OMEGA_TRUE / (2 * np.pi), "period_frames": PERIOD_FRAMES, "pairs_per_clip": T_PAIRS,
            "n_train_clips": len(train_clips), "n_test_clips": len(test_clips),
            "methods": {k: {"embedder": m, "d": d, **kw} for k, (m, d, kw) in METHODS.items()},
            "hankel_q": QS, "harmonic_tolerance": HARM_TOL, "neutral_sigma": NEUTRAL_SIGMA,
            "knn_k": KNN_K, "thresholds": THRESHOLDS, "lookup_horizons": LOOKUP_H,
            "lookup_min_amplitude": LOOKUP_MIN_AMPLITUDE,
            "plain_dmd_rank": "None (full numerical rank), affine", "hankel_dmd_rank": "gd (Gavish-Donoho), affine",
            "state_labels": "states_mid (state at k + lag/2)",
            "error_normalisation": {"embedding": "RMS over clips of ||y_pred - y_true|| / RMS spread of the 4000 "
                                                 "training-pair embedding about its mean",
                                    "state": "RMS over clips of the kNN read-out error / std of the 4000 training "
                                             "states_mid", "state_std_x_v": s_std},
            "q_selection_rule": f"q in hankel_q with the lowest mean VALIDATION forecast error in embedding space "
                                f"(RMSE over the {len(val_clips)} validation clips / RMS spread, mean over h = 1..{VAL_H}); "
                                "neither the true omega nor the test clips are used. If the largest q tested is "
                                "selected, 'largest_q_selected' is true: the error was still falling there and that "
                                "q is not an optimum.",
            "n_val_clips": len(val_clips), "val_horizon_max": VAL_H, "fixed_q_reported": FIXED_QS,
            "gd_reliability_rule": f"GD-Hankel results record n_rows = q*d + 1 (incl. the constant row) and "
                                   f"gd_reliable = (q*d >= {GD_MIN_ROWS}); see src/dmd.py",
            "horizon_convention": "first horizon h (frames) at which the normalised error EXCEEDS the threshold; "
                                  "null = not exceeded within the forecast window h = 0..window_max_h (stored with "
                                  "each curve: 51 for plain, 52 - q for Hankel, h = 0 at k = q - 1). For h <= 8 the "
                                  "first frame of the target pair was already seen as the second frame of an "
                                  "earlier input pair (lag 8), so very short horizons are not pure forecasts.",
        },
        "embedders": emb_info,
        "training_readout": readout,
        "dmd": {k: {"plain": strip(R[k]["plain"]),
                    "hankel": {str(q): {"gd": strip(R[k]["hankel"][q]["gd"]),
                                        "full_rank_counts": R[k]["hankel"][q]["full"]["counts"],
                                        "full_rank_rank": R[k]["hankel"][q]["full"]["rank_used"],
                                        "full_rank_fundamental": R[k]["hankel"][q]["full"]["fundamental"],
                                        "full_rank_modes": R[k]["hankel"][q]["full"]["modes"]}
                               for q in QS},
                    "selected_hankel_q": sel[k]["q"]} for k in METHODS},
        "q_selection": sel,
        "hankel_side_by_side": side,
        "forecast": {k: {"selected_hankel_q": sel[k]["q"], "curves": F[k]["curves"], "horizons": F[k]["horizons"],
                         "hankel_all_q": F[k]["hankel_all_q"], "max_horizon_plain": F[k]["max_horizon_plain"],
                         "max_horizon_hankel": F[k]["max_horizon_hankel"]} for k in METHODS},
        "image_lookup": lookup,
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
                     "platform": platform.platform()},
        "runtime_seconds": {**timing, "embeddings_total": t_emb - t_start, "dmd": t_dmd - t_emb,
                            "forecast": t_fc - t_dmd, "lookup": t_lu - t_fc, "figures": t_fig - t_lu,
                            "total": time.perf_counter() - t_start},
    }
    (OUT_RES / "summary.json").write_text(json.dumps(jsonable(summary), indent=1))
    print(f"\nwrote {OUT_RES / 'summary.json'}, embeddings.npz, forecasts.npz and 6 figures in {OUT_FIG}; "
          f"total {time.perf_counter() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
