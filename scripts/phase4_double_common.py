"""Phase 4A (double pendulum): helpers shared by the scripts/phase4_double_*.py scripts.

Nothing here changes src/; it only collects constants and small functions that the audit, geometry,
dynamics and comparison scripts all need, so they agree on definitions.

Physical parameters of the lab's double pendulum (rod model). Copied (not imported) from the lab's
external/lab_repo/utils/analysis/eval_physics_double_pendulum/physics_estimator.py, lines 10-14:
    L1, L2 = 0.205, 0.179 m (rod lengths), w1 = w2 = 0.038 m (rod widths), m1, m2 = 0.262, 0.110 kg, g = 9.81.
The lab's calc_energy() in the same file treats each arm as a uniform rectangular rod: center of mass
at L/2, moment of inertia about the center I = m (w^2 + L^2) / 12, arm 2 hinged at the end of arm 1.
Linearized about the hanging rest state this gives M theta'' + K theta = 0 with
    M = [[m1 L1^2/4 + I1 + m2 L1^2,  m2 L1 L2/2],
         [m2 L1 L2/2,                 m2 L2^2/4 + I2]],     K = g diag(m1 L1/2 + m2 L1,  m2 L2/2)
(theta1, theta2 both ABSOLUTE angles from the downward vertical, as in the reference values).
Normal-mode frequencies: omega^2 = eigenvalues of M^-1 K.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402

from src import data, evaluate, settings  # noqa: E402
from src.paths import FIGURES, RESULTS  # noqa: E402

NAME = settings.DOUBLE
COLOR = settings.DOUBLE_COLOR
RES = settings.RES
INFO = data.get_info(NAME)
DT = INFO.dt
FPS = INFO.fps
CLIPS_PER_REC = data.DOUBLE_PENDULUM_CLIPS_PER_RECORDING
N_FRAMES_REC = CLIPS_PER_REC * INFO.n_frames          # 660 frames = 11 s per recording
THREADS = 3

OUT_RES_ROOT = RESULTS / "phase4" / "double_pendulum"
OUT_FIG_ROOT = FIGURES / "phase4" / "double_pendulum"

# --- physics (lab's rod model) ----------------------------------------------------------------
L1, L2 = 0.205, 0.179
W1, W2 = 0.038, 0.038
M1, M2 = 0.262, 0.110
G = 9.81
I1 = M1 * (W1 ** 2 + L1 ** 2) / 12
I2 = M2 * (W2 ** 2 + L2 ** 2) / 12
E_REST = -G * (M1 * L1 / 2 + M2 * (L1 + L2 / 2))          # potential energy hanging at rest, J
E_FLIP_ARM2 = G * M2 * L2                                  # extra energy for arm 2 to point straight up (arm 1 down), J
E_FLIP_ARM1 = G * (M1 * L1 + 2 * M2 * L1)                  # extra energy to raise arm 1 to the top (arm 2 hanging), J


def normal_modes() -> dict:
    """Linearized normal modes of the lab's rod model (see module docstring)."""
    M = np.array([[M1 * L1 ** 2 / 4 + I1 + M2 * L1 ** 2, M2 * L1 * L2 / 2],
                  [M2 * L1 * L2 / 2, M2 * L2 ** 2 / 4 + I2]])
    K = G * np.diag([M1 * L1 / 2 + M2 * L1, M2 * L2 / 2])
    w2, V = np.linalg.eig(np.linalg.solve(M, K))
    order = np.argsort(w2.real)
    w2, V = w2.real[order], V.real[:, order]
    om = np.sqrt(w2)
    return {"omega_rad_s": om.tolist(), "f_hz": (om / (2 * np.pi)).tolist(),
            "mode_shape_theta2_over_theta1": (V[1] / V[0]).tolist(),
            "mass_matrix": M.tolist(), "stiffness_matrix": K.tolist(),
            "params": {"L1": L1, "L2": L2, "w1": W1, "w2": W2, "m1": M1, "m2": M2, "g": G,
                       "source": "external/lab_repo/utils/analysis/eval_physics_double_pendulum/physics_estimator.py:10-14, rod model of calc_energy()"},
            "E_rest_J": E_REST, "E_flip_arm2_J": E_FLIP_ARM2, "E_flip_arm1_J": E_FLIP_ARM1}


# --- paths ----------------------------------------------------------------------------------------
def out_dirs(lag: int | None = None) -> tuple[Path, Path]:
    r = OUT_RES_ROOT if lag is None else OUT_RES_ROOT / f"lag{lag}"
    f = OUT_FIG_ROOT if lag is None else OUT_FIG_ROOT / f"lag{lag}"
    r.mkdir(parents=True, exist_ok=True)
    f.mkdir(parents=True, exist_ok=True)
    return r, f


# --- targets ----------------------------------------------------------------------------------------
VARS = ("theta1", "theta2", "rel_angle", "omega1", "omega2")
VAR_LABELS = {"theta1": "θ1", "theta2": "θ2", "rel_angle": "θ2 − θ1", "omega1": "ω1", "omega2": "ω2"}


def targets(S: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """(n, 8) targets: sin/cos theta1, sin/cos theta2, omega1, omega2 (evaluate.state_targets) plus
    sin/cos of the relative angle theta2 - theta1. NaN rows stay NaN."""
    T, labels = evaluate.state_targets(NAME, S)
    rel = S[:, 1] - S[:, 0]
    return np.column_stack([T, np.sin(rel), np.cos(rel)]), labels + ["sin rel", "cos rel"]


def summarize_r2(r: dict) -> dict:
    """Per-variable R^2 (angles: mean of the sin and cos R^2) from evaluate.r2_scores output."""
    def pick(kind):
        v = r[kind]
        return {"theta1": 0.5 * (v["sin theta1"] + v["cos theta1"]),
                "theta2": 0.5 * (v["sin theta2"] + v["cos theta2"]),
                "rel_angle": 0.5 * (v["sin rel"] + v["cos rel"]),
                "omega1": v["omega1"], "omega2": v["omega2"]}
    out = {"knn": pick("knn"), "linear": pick("linear")}
    nv = r.get("n_valid")
    if nv:
        out["n_valid"] = {"theta1": nv["sin theta1"], "theta2": nv["sin theta2"], "rel_angle": nv["sin rel"],
                          "omega1": nv["omega1"], "omega2": nv["omega2"]}
    out["knn_mean4"] = float(np.mean([out["knn"][v] for v in ("theta1", "theta2", "omega1", "omega2")]))
    return out


def grouped_knn_r2(Y: np.ndarray, T: np.ndarray, labels: list[str], groups: np.ndarray, k: int = 10) -> dict:
    """kNN R^2 with 5-fold CV GROUPED BY RECORDING: a point's neighbors must come from other
    recordings. evaluate.r2_scores shuffles points, so a test point's neighbors are often the same
    trajectory one or two frames away; this version measures generalization to unseen recordings."""
    Ys = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    cv = GroupKFold(n_splits=5)
    out = {}
    for j, lab in enumerate(labels):
        m = np.isfinite(T[:, j])
        y, Z, g = T[m, j], Ys[m], groups[m]
        pred = np.empty_like(y)
        for tr, te in cv.split(Z, y, g):
            pred[te] = KNeighborsRegressor(n_neighbors=k).fit(Z[tr], y[tr]).predict(Z[te])
        out[lab] = float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return {"theta1": 0.5 * (out["sin theta1"] + out["cos theta1"]),
            "theta2": 0.5 * (out["sin theta2"] + out["cos theta2"]),
            "rel_angle": 0.5 * (out["sin rel"] + out["cos rel"]),
            "omega1": out["omega1"], "omega2": out["omega2"]}


# --- horizons ---------------------------------------------------------------------------------------
THRESHOLDS = (0.25, 0.5)


def horizon(curve: np.ndarray, tau: float) -> dict:
    """Phase 3 convention: FIRST h (frames) at which the error EXCEEDS tau (non-finite counts as
    exceeding); frames = None ('never') if not exceeded within the window h = 0..len(curve)-1."""
    bad = np.flatnonzero(~(np.asarray(curve) <= tau))
    window = int(len(curve) - 1)
    if len(bad) == 0:
        return {"frames": None, "seconds": None, "exceeded": False, "window": window}
    return {"frames": int(bad[0]), "seconds": float(bad[0] * DT), "exceeded": True, "window": window}


def horizon_vs_floor(curve: np.ndarray, floor_curve: np.ndarray | None, tau: float) -> dict:
    """horizon(), but NOT MEASURABLE (frames = None, measurable = False, with a reason) when the read-out
    of the TRUE embedding (floor_curve, same starts and h) exceeds tau anywhere in the window: then an
    exceedance can come from the read-out itself rather than from the forecast."""
    if floor_curve is not None:
        fc = np.asarray(floor_curve)
        if np.any(~(fc <= tau)):
            return {"frames": None, "seconds": None, "exceeded": None, "window": int(len(curve) - 1),
                    "measurable": False,
                    "reason": (f"not measurable: the read-out of the true embedding already exceeds {tau} of the spread "
                               f"(floor max {np.nanmax(fc):.2f}, at h = 0: {fc[0]:.2f})")}
    return {**horizon(curve, tau), "measurable": True}


def h_value(hz: dict) -> float:
    """Horizon in frames for plotting; 'never' is plotted at window + 1; NaN if not measurable."""
    if hz.get("measurable") is False:
        return float("nan")
    return float(hz["window"] + 1) if hz["frames"] is None else float(hz["frames"])


def recording_of_clip(clips: np.ndarray) -> np.ndarray:
    return np.asarray(clips) // CLIPS_PER_REC


def circular_spread(theta: np.ndarray) -> float:
    """RMS wrapped deviation from the circular mean (radians): the 'spread' of an angle."""
    th = theta[np.isfinite(theta)]
    mu = np.arctan2(np.sin(th).mean(), np.cos(th).mean())
    return float(np.sqrt((data.wrap_angle(th - mu) ** 2).mean()))


def jsonable(o, sig: int | None = None):
    """JSON-safe copy (non-finite floats -> null). sig: round floats to that many significant digits."""
    if isinstance(o, dict):
        return {str(k): jsonable(v, sig) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v, sig) for v in o]
    if isinstance(o, np.ndarray):
        if np.iscomplexobj(o):
            return [[jsonable(z.real, sig), jsonable(z.imag, sig)] for z in o.ravel()]
        return jsonable(o.tolist(), sig)
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (np.floating, float)):
        if not np.isfinite(o):
            return None
        return float(f"{float(o):.{sig}g}") if sig else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, complex):
        return [jsonable(o.real, sig), jsonable(o.imag, sig)]
    if isinstance(o, Path):
        return str(o)
    return o


# --- plotting helpers ---------------------------------------------------------------------------------
def bars_with_never(ax, x, vals, width, color, label=None, window: int = 60):
    """Bars of horizons (frames). 'Never within the window' (window + 1) bars are drawn light and hatched
    with a 'never' label; NOT MEASURABLE (NaN) entries get an empty slot marked 'n/m'."""
    x, vals = np.asarray(x, float), np.asarray(vals, float)
    top = window + 1
    fin = np.isfinite(vals)
    never = fin & (vals >= top)
    normal = fin & ~never
    if normal.any():
        ax.bar(x[normal], vals[normal], width, color=color, label=label)
    if never.any():
        ax.bar(x[never], vals[never], width, facecolor="white", edgecolor=color, hatch="////", lw=1.0,
               label=None if normal.any() else label)
        for xi in x[never]:
            ax.text(xi, top + 0.8, "never\nwithin 1 s", ha="center", va="bottom", fontsize=6, color=color, rotation=90)
    for xi in x[~fin]:
        ax.text(xi, 0.8, "n/m", ha="center", va="bottom", fontsize=7, color="k", rotation=90)


def break_wraps(t: np.ndarray, deg: np.ndarray, jump: float = 180.0):
    """Insert NaN where a wrapped angle (degrees) jumps by more than `jump`, so a line plot has no
    vertical strokes at the +-180 deg wrap."""
    t, d = np.asarray(t, float), np.asarray(deg, float)
    cut = np.flatnonzero(np.abs(np.diff(d)) > jump) + 1
    return np.insert(t, cut, np.nan), np.insert(d, cut, np.nan)
