"""Phase 4, sweep C: neighborhood size on the single pendulum.

What is varied (one thing at a time, everything else at the Phase 2-3 defaults: n = 4000 training pairs,
seed 0, lag 8, clean 32 x 32 gray frames):
  * diffusion maps: bandwidth eps = eps_scale x (rule-B eps), eps_scale in settings.SWEEP_EPS_SCALE
    (1/16 .. 16; 1 = rule B, the default);
  * Isomap: number of neighbors k in settings.SWEEP_ISOMAP_K (3 .. 60; 5 = the default).
PCA has no such parameter and is run once at the default as a reference line.

What is measured at every setting (shared code, src/robustness.py):
  full_pendulum_metrics   (dataset single_pendulum, d = 3): 5-fold CV R^2 of theta (mean of sin/cos)
                          and omega, linear and kNN (k = 10); trustworthiness (k = 10).
  small_angle_frequency   (dataset single_pendulum_small, d = 2): Hankel DMD (q = 20, Gavish-Donoho rank)
                          dominant frequency, error in % against the A^2-weighted exact value.
At the defaults these reproduce Phases 2-3 exactly; the script checks this FIRST and stops if not.

Extra diagnostics computed here (none of them changes the metrics above):
  * diffusion maps: the actual eps, the selected eigenvectors, the first N_R_SHOW Dsilva r_k and
    eigenvalues; "effective neighbors" q_i - 1 = sum_{j != i} K_ij (the kernel weight a point gives to
    all OTHER points; below ~1 the kernel is nearly diagonal and the random walk barely moves);
    the fraction of off-diagonal kernel weight that sits on "far" pairs (see saturation below).
  * Isomap: kNN-graph components (from robustness), residual variance 1 - corr^2(geodesic, embedding
    distance) at d = 1, 2, 3 (Tenenbaum et al. 2000, as residual_variance() in phase3_pendulum_small.py),
    and the fraction of kNN-graph edges that join "far" pairs (candidate short circuits).
  * pixel-distance saturation: the Euclidean distance between two single 32 x 32 frames as a function
    of the rod-angle difference |dtheta| (3000 random training frames). theta_sat = the smallest
    |dtheta| at which the binned median distance reaches SAT_FRAC = 90 % of its plateau (median over
    |dtheta| > PLATEAU_FROM rad). Two frame PAIRS are called "far" when, for the first or the second
    frame, the rod angles differ by more than theta_sat: their distance then carries almost no
    information about how far apart they are on the cylinder.

Spike guard (shared code, added 2026-11-27 after the first version of this sweep): the diffusion map
now picks its coordinates with src.diffusion_maps.select_coordinates_guarded, which skips eigenvectors
concentrated on a few points (localization n sum p^4 / (sum p^2)^2 > 30) and caps r_k at 1. The main
"dm" results use the guard (guard=True, passed explicitly). The first version's results, made with the
plain top-r_k rule, are kept as "dm_before_guard" (read from their cache files dm_eps*_*.npz), and the
script re-runs ONE of them with guard=False to show the current code reproduces them. The guard cutoff
30 was chosen by the project lead from {20, 30, 50, 100} after seeing the small-eps results (disclosed
in summary.json notes); below 1/2 x rule B the outcome depends on that cutoff.

How the fitted models are reached without refitting: robustness.fit_embedder is wrapped at run time
(_fit_and_keep below) so that each call ALSO keeps a reference to the fitted embedder; the original
function is called unchanged with the same arguments. Nothing in src/ is edited.

Failures are results: every call is wrapped in try/except; errors, NaNs and warnings are recorded and
the sweep continues.

"As good as the default" (my tolerance choice, stated in summary.json):
  full pendulum: each of theta/omega linear/kNN R^2 at least (default - TOL_R2) and trustworthiness at
  least (default - TOL_TRUST);  small angle: |frequency error| <= TOL_FREQ % (the oracle embedding,
  true (theta, omega), gets -0.14 % through the same q = 20 pipeline in Phase 3, so differences
  below ~0.2 % are within the method's own error).

Outputs: results/phase4/sweep_scale/summary.json (every plotted number)
         results/phase4/sweep_scale/cache/*.npz (per-setting results and embeddings; git-ignored)
         figures/phase4/sweep_scale/*.png

Usage:  python -I scripts/phase4_sweep_scale.py [--check-only] [--recompute] [--plots-only]
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import traceback
import warnings
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.spatial.distance import pdist, squareform  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from src import data, plotting, robustness, settings  # noqa: E402
from src import diffusion_maps as dmap  # noqa: E402
from src.embeddings import knn_graph_components  # noqa: E402
from src.linear import squared_distances  # noqa: E402
from src.paths import FIGURES, RESULTS  # noqa: E402
from src.preprocess import load_processed_frames, sample_pair_index, states_mid  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

FULL, SMALL, LAG = settings.PENDULUM, settings.PENDULUM_SMALL, settings.MAIN_LAG
N, SEED, RES = settings.N_POINTS, settings.SEED, settings.RES
EPS_SCALES = tuple(float(s) for s in settings.SWEEP_EPS_SCALE)
ISO_KS = tuple(int(k) for k in settings.SWEEP_ISOMAP_K)
DEF_EPS, DEF_K = 1.0, robustness.ISOMAP_K
N_R_SHOW = 12                  # minimum number of eigenvector columns in the table (widened to the largest pick)
N_R_SAVE = 40                  # r_k / eigenvalues / localization saved to summary.json (all that are checked)
TOL_R2, TOL_TRUST, TOL_FREQ = 0.02, 0.005, 0.2
CHECK_TOL, CHECK_TOL_PCT = 1e-4, 1e-3     # reproduction check against Phases 2-3
SAT_FRAC, PLATEAU_FROM, N_SAT = 0.9, 1.0, 3000
DM_THUMBS = (1 / 16, 1 / 4, 1 / 2, 1.0, 16.0)
ISO_THUMBS = (3, 5, 20, 40, 60)
SPIKE = 20.0                   # spike ratio above which a coordinate counts as 'a spike on a few points'
BLAS_THREADS = 3
CACHE_VERSION = "sweep_scale-v1"
REPLICATE_EPS = 1 / 8          # the before-guard setting re-run with guard=False as a replication check
EPS_WINDOW = (1.4, 1.9)        # absolute eps window with a nearly linear omega coordinate (see notes)

NOTES = {
    "spike_guard": "Main diffusion-map results ('dm') use src.diffusion_maps.select_coordinates_guarded "
                   "(skip eigenvectors with localization n sum p^4 / (sum p^2)^2 > 30, cap r_k at 1). The first "
                   "version of this sweep used the plain top-r_k rule; those results are kept as "
                   "'dm_before_guard'. verification.guard_false_replicates_before_guard re-runs one of them "
                   "(1/8 x rule B) with guard=False and the current code.",
    "guard_cutoff_disclosure": "The cutoff 30 was chosen by the project lead from {20, 30, 50, 100} after seeing "
                               "omega recovery in these small-eps cases. All four cutoffs leave every setting "
                               ">= 1/2 x rule B (and every Phase 2-3 setting) unchanged, but below 1/2 x rule B "
                               "the result depends on the cutoff (omega kNN R^2 0.6 to 0.97 in the lead's check).",
    "fragile_below_half_rule_b": "Below 1/2 x rule B the diffusion map is fragile whatever the cutoff: the kernel is "
                                 "nearly diagonal (median kernel weight on other points < 2), the leading "
                                 "eigenvectors are spikes on isolated points, and the guard has to reach far down "
                                 "the spectrum for usable coordinates. Do not read the guarded small-eps numbers "
                                 "as a working regime. In particular, with the guard 1/4 x rule B passes the 'as "
                                 "good as the default' tolerance (good_ranges.dm.contiguous_full starts at 1/4), "
                                 "but its omega coordinate is the high eigenvector psi_10 (linear omega R^2 ~ 0) "
                                 "and the pick depends on the cutoff; for robust use read the range as 1/2 to 1 x "
                                 "rule B, and only at n = 4000 (see absolute_bandwidth).",
    "absolute_bandwidth": "The nearly linear omega coordinate at 1/2 x rule B (eps = 1.66, n = 4000) tracks the "
                          "ABSOLUTE bandwidth, not the multiple. Independent review: the useful window is "
                          "eps ~ 1.4-1.9. Rule B's eps shrinks with n (11.9 at n = 500, 3.33 at 4000, 1.9 at 8000; "
                          "results/phase4/sweep_n/summary.json eps_swap_check), so rule B reaches the window only at "
                          "large n. At n = 2000 (review's numbers, not reproduced here) 0.5 x rule B (eps 2.70) "
                          "gives linear omega R^2 0.03, while eps 1.68-1.93 gives 0.59-0.75. Consistent: sweep_n's "
                          "n = 4000 run at eps 1.915 gives 0.635. So '1/2 x rule B' is specific to n = 4000 and is "
                          "not a general recommendation.",
}

OUT_RES = RESULTS / "phase4" / "sweep_scale"
OUT_CACHE = OUT_RES / "cache"
OUT_FIG = FIGURES / "phase4" / "sweep_scale"

# method colors as in the report figures (scripts/make_report_figures.py)
COL = {"pca": "#495057", "isomap": "#1c7ed6", "dm": "#e8590c"}
NAMES = {"pca": "PCA", "isomap": "Isomap", "dm": "Diffusion map"}
C_FAIL = "#c92a2a"
R2_KEYS = ("theta_linear", "theta_knn", "omega_linear", "omega_knn")
STYLE = {"omega_knn": dict(ls="-", marker="o", label=r"$\omega$, kNN $R^2$"),
         "omega_linear": dict(ls="--", marker="s", label=r"$\omega$, linear $R^2$"),
         "theta_knn": dict(ls=":", marker="^", label=r"$\theta$, kNN $R^2$")}


# --- keep a handle on each fitted embedder (robustness.fit_embedder itself is unchanged) ------------
CAPTURED: list[dict] = []
_fit_original = robustness.fit_embedder


def _fit_and_keep(method, d, X, **kw):
    e = _fit_original(method, d, X, **kw)
    CAPTURED.append({"method": method, "d": d, "X": X, "emb": e})
    return e


robustness.fit_embedder = _fit_and_keep


# --- helpers ----------------------------------------------------------------------------------
def to_json(o):
    if isinstance(o, dict):
        return {str(k): to_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_json(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, (complex, np.complexfloating)):
        return [float(o.real), float(o.imag)]
    return o


def frac_label(s: float) -> str:
    if s >= 1:
        return f"{s:g}"
    return f"1/{round(1 / s):d}"


def param_tag(method: str, p) -> str:
    if method == "pca":
        return "default"
    return f"guard_eps{p:g}" if method == "dm" else f"k{p}"    # "eps{p}" = before-guard (old) cache files


class Ctx:
    """Everything that is computed once: frames, frame-pair rod angles, saturation angle."""

    def __init__(self):
        t = time.time()
        self.frames_full = load_processed_frames(FULL, RES)
        self.frames_small = load_processed_frames(SMALL, RES)
        self.index = sample_pair_index(FULL, N, seed=SEED)          # = robustness.pair_set's index
        st = data.load_states(FULL)
        c, k = self.index[:, 0], self.index[:, 1]
        self.th_a, self.th_b = st[c, k, 0], st[c, k + LAG, 0]       # rod angle in frame 1 and frame 2
        S = states_mid(FULL, self.index, LAG)
        self.theta_mid, self.omega_mid = data.wrap_angle(S[:, 0]), S[:, 1]
        self.sat = saturation_curve(self.frames_full, st)
        self.theta_sat = self.sat["theta_sat"]
        print(f"frames + saturation curve ready in {time.time() - t:.0f} s "
              f"(theta_sat = {self.theta_sat:.3f} rad = {np.degrees(self.theta_sat):.1f} deg)", flush=True)

    def far(self, rows: np.ndarray, cols: np.ndarray | None = None) -> np.ndarray:
        """True where pair rows[i] and pair cols[j] are 'far' (either frame's rod angle differs > theta_sat)."""
        if cols is None:
            cols = np.arange(len(self.th_a))
        da = np.abs(data.wrap_angle(self.th_a[rows][:, None] - self.th_a[cols][None, :]))
        db = np.abs(data.wrap_angle(self.th_b[rows][:, None] - self.th_b[cols][None, :]))
        return np.maximum(da, db) > self.theta_sat

    def edge_angle(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        da = np.abs(data.wrap_angle(self.th_a[i] - self.th_a[j]))
        db = np.abs(data.wrap_angle(self.th_b[i] - self.th_b[j]))
        return np.maximum(da, db)


def saturation_curve(frames, states) -> dict:
    """Median single-frame pixel distance vs rod-angle difference (see module docstring)."""
    idx = sample_pair_index(FULL, N_SAT, seed=SEED + 1)
    F = np.asarray(frames[idx[:, 0], idx[:, 1]], dtype=np.float64).reshape(len(idx), -1)
    th = states[idx[:, 0], idx[:, 1], 0]
    iu = np.triu_indices(len(idx), k=1)
    D = np.sqrt(squared_distances(F)[iu])
    dth = np.abs(data.wrap_angle(th[:, None] - th[None, :]))[iu]
    edges = np.linspace(0, np.pi, 73)
    b = np.clip(np.digitize(dth, edges) - 1, 0, len(edges) - 2)
    centers = 0.5 * (edges[1:] + edges[:-1])
    med = np.full(len(centers), np.nan)
    q25, q75 = med.copy(), med.copy()
    for i in range(len(centers)):
        v = D[b == i]
        if len(v):
            med[i], q25[i], q75[i] = np.median(v), np.percentile(v, 25), np.percentile(v, 75)
    plateau = float(np.median(D[dth > PLATEAU_FROM]))
    above = np.flatnonzero(med >= SAT_FRAC * plateau)
    return {"n_frames": int(N_SAT), "bin_centers": centers, "median": med, "q25": q25, "q75": q75,
            "plateau": plateau, "sat_frac": SAT_FRAC, "plateau_from_rad": PLATEAU_FROM,
            "theta_sat": float(centers[above[0]]), "theta_sat_deg": float(np.degrees(centers[above[0]]))}


def coord_diag(Y: np.ndarray, th: np.ndarray, om: np.ndarray) -> dict:
    """What the 3 embedding coordinates are, from the cached Y_train (no refitting).

    per coordinate: |corr| with sin theta, cos theta, omega, |omega|, and the spike ratio
    max|y - mean| / std (sqrt(n - 1) = 63.2 when the coordinate is nonzero on ONE point only);
    third coordinate: in-sample R^2 of a linear fit on omega, on omega x (1, cos, sin theta), and on
    omega x (1, cos, sin, cos 2, sin 2 theta) (<= 5 features on 4000 points, so in-sample is fine).
    """
    per = []
    for c in range(Y.shape[1]):
        y = Y[:, c]
        per.append({"abs_corr": {k: float(abs(np.corrcoef(y, v)[0, 1])) for k, v in
                                 (("sin_theta", np.sin(th)), ("cos_theta", np.cos(th)), ("omega", om),
                                  ("abs_omega", np.abs(om)))},
                    "spike_ratio": float(np.max(np.abs(y - y.mean())) / y.std())})
    y = Y[:, 2]
    c1, s1, c2, s2 = np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)
    feats = {"omega": [om], "omega_x_first_harmonic": [om, om * c1, om * s1],
             "omega_x_up_to_second_harmonic": [om, om * c1, om * s1, om * c2, om * s2]}
    r2 = {}
    for name, F in feats.items():
        F = np.column_stack(F)
        r2[name] = float(LinearRegression().fit(F, y).score(F, y))
    return {"per_coordinate": per, "third_coordinate_r2": r2,
            "max_spike_ratio": float(max(p["spike_ratio"] for p in per)),
            "spiky": bool(max(p["spike_ratio"] for p in per) > SPIKE)}


def spike_names(coords: dict, rec: dict, method: str) -> list[str]:
    """Names of the embedding coordinates whose spike ratio exceeds SPIKE (DM: psi index)."""
    per = coords.get("per_coordinate") or []
    sel = (rec.get("diag") or {}).get("selected") if method == "dm" else None
    return [(f"ψ{sel[c]}" if sel else f"coordinate {c + 1}") for c, q in enumerate(per) if q["spike_ratio"] > SPIKE]


def residual_variance(D_geo, Y, dims) -> dict:
    """Tenenbaum et al. (2000): 1 - corr^2(geodesic, embedding distances) over all pairs."""
    g = squareform(np.asarray(D_geo, dtype=np.float64), checks=False)
    return {d: float(1.0 - np.corrcoef(g, pdist(Y[:, :d]))[0, 1] ** 2) for d in dims}


# --- diagnostics on the captured models ------------------------------------------------------
def dm_diag(e, ctx: Ctx | None) -> dict:
    lam, r, q = np.asarray(e.dm["lam"]), np.asarray(e.r), np.asarray(e.dm["q"])
    eff = q - 1.0                                   # K_ii = 1, so q_i - 1 = weight on the other points
    loc = dmap.localization(e.dm["psi"][:, 1:][:, :len(r)])
    out = {"eps": float(e.dm["eps"]), "eps_scale": float(e.eps_scale),
           "guard": bool(getattr(e, "guard", False)), "guard_info": getattr(e, "guard_info", None),
           "localization_first": loc[:N_R_SAVE].tolist(),
           "localization_max": float(getattr(dmap, "LOCALIZATION_MAX", np.nan)),
           "selected": (np.asarray(e.selected) + 1).tolist(),
           "r_first": r[:N_R_SAVE].tolist(), "lambda_first": lam[1:N_R_SAVE + 1].tolist(),
           "eff_neighbors_median": float(np.median(eff)), "eff_neighbors_p05": float(np.percentile(eff, 5)),
           "eff_neighbors_p95": float(np.percentile(eff, 95)),
           "frac_points_eff_below_0p1": float(np.mean(eff < 0.1))}
    if ctx is not None:                             # full pendulum only: far-pair kernel weight
        D2 = squared_distances(e.X_train)
        eps = float(e.dm["eps"])
        tot = far = 0.0
        n = len(D2)
        for a in range(0, n, 500):
            rows = np.arange(a, min(a + 500, n))
            K = np.exp(-D2[rows] / eps)
            K[np.arange(len(rows)), rows] = 0.0
            tot += K.sum()
            far += K[ctx.far(rows)].sum()
        out["frac_kernel_weight_far"] = float(far / tot) if tot > 0 else None
        out["nn1_d2_over_eps_median"] = float(np.median(np.partition(D2, 1, axis=1)[:, 1]) / eps)
    return out


def isomap_diag(e, X, ctx: Ctx | None) -> dict:
    model = e.model
    out = {"n_neighbors": int(e.k)}
    if ctx is None:
        out["knn_graph_components"] = knn_graph_components(X, e.k)
        return out
    out["residual_variance"] = residual_variance(model.dist_matrix_, e.Y_train, (1, 2, 3))
    ind = model.nbrs_.kneighbors(return_distance=False)          # (n, k), self excluded
    i = np.repeat(np.arange(len(ind)), ind.shape[1])
    j = ind.ravel()
    und = np.unique(np.stack([np.minimum(i, j), np.maximum(i, j)], 1), axis=0)   # the undirected graph
    ang = ctx.edge_angle(und[:, 0], und[:, 1])
    out.update({"n_edges_undirected": int(len(und)), "frac_edges_far": float(np.mean(ang > ctx.theta_sat)),
                "n_edges_far": int(np.sum(ang > ctx.theta_sat)),
                "edge_angle_deg": {"median": float(np.degrees(np.median(ang))),
                                   "p99": float(np.degrees(np.percentile(ang, 99))),
                                   "max": float(np.degrees(ang.max()))}})
    return out


# --- one run (one method, one setting, one test) ---------------------------------------------
def run_one(test: str, method: str, p, ctx: Ctx) -> tuple[dict, dict]:
    kw = {"dm": {"eps_scale": p, "guard": True}, "isomap": {"n_neighbors": p}, "pca": {}}[method]
    rec = {"test": test, "method": method, "param": p, "kw": kw, "status": "ok"}
    arrays = {}
    CAPTURED.clear()
    t0 = time.time()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try:
            if test == "full":
                out = robustness.full_pendulum_metrics(ctx.frames_full, n=N, seed=SEED, methods=(method,),
                                                       emb_kw={method: kw}, dims=False)
                res = out[method]
                for key in R2_KEYS + ("trustworthiness", "fit_s", "info", "r2", "knn_graph_components"):
                    if key in res:
                        rec[key] = res[key]
                if not all(np.isfinite(rec[k]) for k in R2_KEYS + ("trustworthiness",)):
                    rec["status"] = "nan"
            else:
                out = robustness.small_angle_frequency(ctx.frames_small, n=N, seed=SEED, methods=(method,),
                                                       emb_kw={method: kw})
                res = out[method]
                rec.update({k: res[k] for k in ("omega", "err_pct", "rank", "fundamental", "info")})
                rec["omega_reference"] = out["omega_reference"]
                if res["omega"] is None:
                    rec["status"] = "no_oscillatory_mode"
                elif not np.isfinite(res["omega"]):
                    rec["status"] = "nan"
        except Exception as exc:  # noqa: BLE001 - a failure is a result
            rec["status"] = "error"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["traceback_tail"] = traceback.format_exc().strip().splitlines()[-4:]
        # diagnostics on whatever was fitted (also after a later failure, e.g. in Nystrom)
        if CAPTURED:
            cap = CAPTURED[-1]
            e = cap["emb"]
            try:
                if method == "dm":
                    rec["diag"] = dm_diag(e, ctx if test == "full" else None)
                elif method == "isomap":
                    rec["diag"] = isomap_diag(e, cap["X"], ctx if test == "full" else None)
                if test == "full":
                    arrays["Y"] = np.asarray(e.Y_train, dtype=np.float64)
                    if rec.get("param") in (None, DEF_EPS if method == "dm" else DEF_K) or method == "pca":
                        # the reproduction check: the captured X is the expected pair set
                        X_exp, _ = robustness.pair_set(FULL, ctx.frames_full, N, SEED)
                        rec["captured_X_matches"] = bool(np.array_equal(cap["X"], X_exp))
            except Exception as exc:  # noqa: BLE001
                rec["diag_error"] = f"{type(exc).__name__}: {exc}"
    cnt = Counter(f"{w.category.__name__}: {str(w.message)[:200]}" for w in wl)
    rec["warnings"] = [{"message": m, "count": c} for m, c in cnt.most_common(8)]
    rec["time_s"] = time.time() - t0
    CAPTURED.clear()
    return rec, arrays


def cached_run(test, method, p, ctx, recompute: bool) -> tuple[dict, dict]:
    path = OUT_CACHE / f"{method}_{param_tag(method, p)}_{test}.npz"
    if path.exists() and not recompute:
        z = np.load(path, allow_pickle=False)
        rec = json.loads(str(z["json"]))
        if rec.get("cache_version") == CACHE_VERSION:
            return rec, {k: z[k] for k in z.files if k != "json"}
    if ctx is None:
        raise RuntimeError(f"no cached result {path.name}; run without --plots-only")
    rec, arrays = run_one(test, method, p, ctx)
    rec["cache_version"] = CACHE_VERSION
    rec = to_json(rec)
    np.savez(path, json=np.array(json.dumps(rec)), **arrays)
    rec["computed_this_run"] = True
    return rec, arrays


def load_before_guard() -> tuple[list, dict]:
    """The first version's diffusion-map results (plain top-r_k rule), from their cache files."""
    rows, arrays = [], {}
    for p in EPS_SCALES:
        row = {"param": p, "label": frac_label(p)}
        for test in ("full", "small"):
            path = OUT_CACHE / f"dm_eps{p:g}_{test}.npz"
            if not path.exists():
                row[test] = {"status": "missing", "error": f"no cache file {path.name}"}
                continue
            z = np.load(path, allow_pickle=False)
            row[test] = json.loads(str(z["json"]))
            if test == "full" and "Y" in z.files:
                arrays[p] = z["Y"]
        rows.append(row)
    return rows, arrays


def verification_runs(ctx: Ctx, before_rows: list, results: dict) -> dict:
    """(1) guard=False at REPLICATE_EPS with the CURRENT code reproduces the before-guard cache;
    (2) the cached PCA and Isomap (k = 5) full-pendulum results equal a fresh run with the current code."""
    keys = R2_KEYS + ("trustworthiness",)
    out = {}
    old = next(r for r in before_rows if r["param"] == REPLICATE_EPS)["full"]
    t = time.time()
    new = robustness.full_pendulum_metrics(ctx.frames_full, n=N, seed=SEED, methods=("dm",),
                                           emb_kw={"dm": {"eps_scale": REPLICATE_EPS, "guard": False}})["dm"]
    CAPTURED.clear()
    diff = max(abs(new[k] - old[k]) for k in keys)
    out["guard_false_replicates_before_guard"] = {
        "eps_scale": REPLICATE_EPS, "selected_now": new["info"]["selected_eigenvectors"],
        "selected_before": old["info"]["selected_eigenvectors"], "max_abs_diff": diff,
        "match": bool(diff < 1e-10 and new["info"]["selected_eigenvectors"] == old["info"]["selected_eigenvectors"]),
        "time_s": time.time() - t}
    for m, p in (("pca", None), ("isomap", DEF_K)):
        cached = results[(m, p, "full")]
        new = robustness.full_pendulum_metrics(ctx.frames_full, n=N, seed=SEED, methods=(m,),
                                               emb_kw={m: {} if m == "pca" else {"n_neighbors": p}})[m]
        CAPTURED.clear()
        diff = max(abs(new[k] - cached[k]) for k in keys)
        out[f"cached_{m}_matches_current_code"] = {"max_abs_diff": diff, "match": bool(diff < 1e-10)}
    return out


def brief(rec: dict) -> str:
    if rec["status"] not in ("ok",):
        return f"[{rec['status']}] {rec.get('error', '')}"
    if rec["test"] == "full":
        s = (f"omega lin/kNN {rec['omega_linear']:.3f}/{rec['omega_knn']:.3f}  theta kNN {rec['theta_knn']:.4f}  "
             f"trust {rec['trustworthiness']:.4f}")
    else:
        s = f"freq err {rec['err_pct']:+.3f} %  (rank {rec['rank']})"
    d = rec.get("diag", {})
    if "selected" in d:
        s += f"  psi {d['selected']}"
    if "knn_graph_components" in rec:
        s += f"  components {rec['knn_graph_components']}"
    elif "knn_graph_components" in d:
        s += f"  components {d['knn_graph_components']}"
    return s + f"  ({rec['time_s']:.0f} s)"


# --- reproduction check ----------------------------------------------------------------------
def reference_values() -> dict:
    c = json.load(open(RESULTS / "phase2" / "comparison.json"))["pendulum"]
    s = json.load(open(RESULTS / "phase3" / "pendulum_small" / "summary.json"))
    ref = {"dm_selected": c["dm_selected_eigenvectors"]}
    for m, key, hk in (("pca", "PCA", "pca2"), ("isomap", "Isomap", "isomap2"), ("dm", "Diffusion map", "dm2")):
        r = c["methods"][key]["r2_d3"]
        ref[m] = {"omega_linear": r["linear"]["omega"], "omega_knn": r["knn"]["omega"],
                  "theta_linear": 0.5 * (r["linear"]["sin theta"] + r["linear"]["cos theta"]),
                  "theta_knn": 0.5 * (r["knn"]["sin theta"] + r["knn"]["cos theta"]),
                  "trustworthiness": c["methods"][key]["trustworthiness_d3"],
                  "err_pct": s["hankel_dmd"][hk]["20"]["fundamental"]["err_pct"]["corrected"]}
    return ref


def check_defaults(full: dict, small: dict) -> dict:
    ref = reference_values()
    rows, ok = {}, True
    for m in ("pca", "isomap", "dm"):
        f, s = full[m], small[m]
        row = {}
        for k in R2_KEYS + ("trustworthiness",):
            row[k] = {"now": f.get(k), "phase2": ref[m][k],
                      "match": f.get(k) is not None and abs(f[k] - ref[m][k]) < CHECK_TOL}
        row["err_pct"] = {"now": s.get("err_pct"), "phase3": ref[m]["err_pct"],
                          "match": s.get("err_pct") is not None and abs(s["err_pct"] - ref[m]["err_pct"]) < CHECK_TOL_PCT}
        if m == "dm":
            row["selected"] = {"now": f["diag"]["selected"], "phase2": ref["dm_selected"],
                               "match": f["diag"]["selected"] == ref["dm_selected"]}
        row["captured_X_matches"] = f.get("captured_X_matches")
        ok &= all(v["match"] for v in row.values() if isinstance(v, dict)) and bool(f.get("captured_X_matches"))
        rows[m] = row
    return {"all_match": bool(ok), "tolerance_r2_trust": CHECK_TOL, "tolerance_err_pct": CHECK_TOL_PCT, "rows": rows}


# --- "as good as the default" ranges -------------------------------------------------------------
def good_ranges(rows: list[dict], default) -> dict:
    by = {r["param"]: r for r in rows}
    d = by[default]
    ok_full, ok_small = [], []
    for p, r in by.items():
        f, s = r["full"], r["small"]
        if f["status"] == "ok" and all(f[k] >= d["full"][k] - TOL_R2 for k in R2_KEYS) \
                and f["trustworthiness"] >= d["full"]["trustworthiness"] - TOL_TRUST:
            ok_full.append(p)
        if s["status"] == "ok" and abs(s["err_pct"]) <= TOL_FREQ:
            ok_small.append(p)
    params = sorted(by)

    def contiguous(ok):
        if default not in ok:
            return None
        i = params.index(default)
        lo = hi = i
        while lo - 1 >= 0 and params[lo - 1] in ok:
            lo -= 1
        while hi + 1 < len(params) and params[hi + 1] in ok:
            hi += 1
        return [params[lo], params[hi]]

    both = sorted(set(ok_full) & set(ok_small))
    return {"full_ok": sorted(ok_full), "small_ok": sorted(ok_small), "both_ok": both,
            "contiguous_full": contiguous(ok_full), "contiguous_small": contiguous(ok_small),
            "contiguous_both": contiguous(both)}


# --- figures -----------------------------------------------------------------------------------
PLOT_EPS_B = None        # rule-B eps at n = 4000, set in main() before plotting (for absolute-eps tick labels)
C_FRAGILE, C_WINDOW = "#c92a2a", "#6250d6"


def setup_x(ax, method):
    if method == "dm":
        ax.set_xscale("log", base=2)
        ax.set_xticks(EPS_SCALES)
        if PLOT_EPS_B:
            ax.set_xticklabels([f"{frac_label(s)}\n{s * PLOT_EPS_B:.2g}" for s in EPS_SCALES], fontsize=9)
            ax.set_xlabel(r"bandwidth $\varepsilon$: multiple of rule B (top line) and absolute $\varepsilon$ "
                          "(bottom line), log scale")
        else:
            ax.set_xticklabels([frac_label(s) for s in EPS_SCALES])
            ax.set_xlabel(r"bandwidth $\varepsilon$ as a multiple of the rule-B $\varepsilon$ (log scale)")
        ax.set_xlim(EPS_SCALES[0] / 1.4, EPS_SCALES[-1] * 1.4)
        ax.axvline(DEF_EPS, color="0.25", ls="--", lw=1.0, zorder=1)
    else:
        ax.set_xscale("log")
        ax.set_xticks(ISO_KS)
        ax.set_xticklabels([str(k) for k in ISO_KS])
        ax.minorticks_off()
        ax.set_xlim(ISO_KS[0] / 1.15, ISO_KS[-1] * 1.15)
        ax.set_xlabel("number of neighbors $k$ (log scale)")
        ax.axvline(DEF_K, color="0.25", ls="--", lw=1.0, zorder=1)


def shade_fragile(ax, text=True, y=0.5):
    """Hatched zone below 1/2 x rule B: the guarded result there depends on the spike-guard cutoff."""
    x1 = np.sqrt(0.25 * 0.5)
    ax.axvspan(EPS_SCALES[0] / 1.4, x1, facecolor="none", edgecolor=C_FRAGILE, hatch="///", alpha=0.25, lw=0,
               zorder=0)
    if text:
        ax.text(np.sqrt(EPS_SCALES[0] / 1.4 * x1), y, "fragile:\nresult depends\non the spike-\nguard cutoff",
                transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=8, color=C_FRAGILE,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5), zorder=7)


def shade_abs_window(ax):
    """Absolute eps window 1.4-1.9 (nearly linear omega coordinate) at n = 4000."""
    if not PLOT_EPS_B:
        return
    ax.axvspan(EPS_WINDOW[0] / PLOT_EPS_B, EPS_WINDOW[1] / PLOT_EPS_B, color=C_WINDOW, alpha=0.18, lw=0, zorder=0)


def overlay_before(ax, S, test, key, color, lo=None, hi=None):
    """Hollow markers: the before-guard value, only where it differs from the guarded one."""
    after = {r["param"]: r[test] for r in S["dm"]}
    for r in S["dm_before_guard"]:
        b, a = r[test], after.get(r["param"], {})
        vb, va = b.get(key) if key != "sigma" else sigma_of(b), a.get(key) if key != "sigma" else sigma_of(a)
        if b.get("status") != "ok" or vb is None or (va is not None and abs(vb - va) < 1e-9):
            continue
        y = vb if lo is None else float(np.clip(vb, lo, hi))
        ax.plot([r["param"]], [y], ls="none", marker=STYLE.get(key, {"marker": "o"})["marker"], ms=7,
                mfc="white", mec=color, mew=1.4, alpha=0.9, zorder=4)
        if lo is not None and (vb < lo or vb > hi):
            ax.annotate(f"old {vb:.0f}" if abs(vb) >= 10 else f"old {vb:.2f}", (r["param"], y), xytext=(0, 19),
                        textcoords="offset points", fontsize=7, color=color, ha="center", alpha=0.8)


def default_label(ax, method, y=0.02):
    x = DEF_EPS if method == "dm" else DEF_K
    txt = "rule B\n(default)" if method == "dm" else "k = 5\n(default)"
    ax.text(x, y, " " + txt.replace("\n", "\n "), transform=ax.get_xaxis_transform(), fontsize=8,
            color="0.25", ha="left", va="bottom")


def shade_good(ax, method, rng, label=True):
    if rng is None:
        return
    lo, hi = rng
    f = 1.25 if method == "dm" else 1.07
    ax.axvspan(lo / f, hi * f, color="0.5", alpha=0.15, lw=0, zorder=0,
               label="as good as the default\n(all R² and trustworthiness within tolerance)" if label else None)


def mark_fail(ax, x, text, y=0.04):
    ax.plot([x], [y], marker="x", color=C_FAIL, ms=9, mew=2, transform=ax.get_xaxis_transform(),
            clip_on=False, zorder=6)
    ax.annotate(text, (x, y), xycoords=("data", "axes fraction"), xytext=(0, 8), textcoords="offset points",
                fontsize=7, color=C_FAIL, ha="center", va="bottom", rotation=90)


def mark_offscale(ax, x, y, lo, hi, color):
    up = y > hi
    yy = hi if up else lo
    ax.plot([x], [yy], marker="^" if up else "v", color=color, ms=7, clip_on=False, zorder=5)
    ax.annotate(f"{y:.2f}", (x, yy), xytext=(0, -9 if up else 6), textcoords="offset points", fontsize=7,
                color=color, ha="center", va="top" if up else "bottom", annotation_clip=False)


def series(rows, test, key):
    xs, ys = [], []
    for r in rows:
        rec = r[test]
        if rec["status"] == "ok" and rec.get(key) is not None:
            xs.append(r["param"])
            ys.append(rec[key])
    return np.array(xs, dtype=float), np.array(ys, dtype=float)


def fail_text(rec):
    if rec["status"] == "error":
        return "failed: " + rec["error"].split(":")[0]
    return {"nan": "NaN", "no_oscillatory_mode": "no oscillation\nfound"}.get(rec["status"], rec["status"])


def fig_r2(S, path):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4), sharey=True)
    lo, hi = -0.1, 1.03
    for ax, method in zip(axes, ("dm", "isomap")):
        rows = S[method]
        setup_x(ax, method)
        shade_good(ax, method, S["good"][method]["contiguous_full"], label=False)
        if method == "dm":
            shade_fragile(ax, y=0.47)
            shade_abs_window(ax)
        for key, st in STYLE.items():
            xs, ys = series(rows, "full", key)
            ax.plot(xs, np.clip(ys, lo, hi), color=COL[method], lw=1.8, ms=6, ls=st["ls"], marker=st["marker"],
                    zorder=3)
            for x, y in zip(xs, ys):
                if y < lo or y > hi:
                    mark_offscale(ax, x, y, lo, hi, COL[method])
            if method == "dm":
                overlay_before(ax, S, "full", key, COL[method], lo, hi)
        p = S["pca"]["full"]
        ax.axhline(p["omega_knn"], color=COL["pca"], lw=1.1, ls="-", alpha=0.8, zorder=2)
        ax.axhline(p["omega_linear"], color=COL["pca"], lw=1.1, ls="--", alpha=0.8, zorder=2)
        for r in rows:
            if r["full"]["status"] != "ok":
                mark_fail(ax, r["param"], fail_text(r["full"]), y=0.3)
        ax.set_ylim(lo, hi)
        default_label(ax, method, y=0.12)
        ax.set_title(f"{NAMES[method]}: " + ("bandwidth sweep" if method == "dm" else "neighbor-count sweep"))
    ax = axes[0]
    ax.annotate("ω enters only as ω × (sign-\nchanging pattern in θ):\nlinear $R^2$ ≈ 0",
                (5.5, 0.30), ha="center", va="center", fontsize=8, color="0.2")
    if PLOT_EPS_B:
        xm = np.sqrt(EPS_WINDOW[0] * EPS_WINDOW[1]) / PLOT_EPS_B
        ax.annotate(f"absolute ε {EPS_WINDOW[0]:g}–{EPS_WINDOW[1]:g}:\nnearly linear ω here.\n"
                    "This is an ABSOLUTE ε window,\nnot '½ × rule B': rule B's ε\nshrinks with n "
                    "(11.9 at n = 500,\n3.33 at 4000, 1.9 at 8000)",
                    (xm, 0.55), xytext=(2.6, 0.58), textcoords="data", ha="left", va="center", fontsize=8,
                    color=C_WINDOW, arrowprops=dict(arrowstyle="->", color=C_WINDOW, lw=1),
                    bbox=dict(fc="white", ec=C_WINDOW, lw=0.6, alpha=0.95, pad=3))
    handles = [Line2D([], [], color="0.2", lw=1.8, ms=6, ls=st["ls"], marker=st["marker"], label=st["label"])
               for st in STYLE.values()]
    p = S["pca"]["full"]
    handles += [Line2D([], [], ls="none", marker="o", ms=7, mfc="white", mec="0.2", mew=1.4,
                       label="diffusion map before the spike guard\n(old rule; shown only where different)"),
                Line2D([], [], color=COL["pca"], lw=1.1, ls="-", label=rf"PCA (no parameter): $\omega$ kNN {p['omega_knn']:.2f}"),
                Line2D([], [], color=COL["pca"], lw=1.1, ls="--", label=rf"PCA: $\omega$ linear {p['omega_linear']:.2f}"),
                Patch(color="0.85", label="as good as the default\n(all R² and trustworthiness within tolerance)"),
                Patch(facecolor="none", edgecolor=C_FRAGILE, hatch="///", alpha=0.5, label="fragile zone (ε < ½ × rule B)"),
                Patch(color=C_WINDOW, alpha=0.25, label=f"absolute ε {EPS_WINDOW[0]:g}–{EPS_WINDOW[1]:g}")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    axes[0].set_ylabel(r"cross-validated $R^2$ (1 = perfect)")
    fig.suptitle("Full pendulum, d = 3: how well do the coordinates encode the true angle $\\theta$ and "
                 "angular velocity $\\omega$?\nHigher is better. Linear $R^2$ asks whether $\\omega$ is a "
                 "straight-line function of the coordinates (what linear DMD needs); kNN $R^2$ asks whether "
                 "it is recoverable at all.", fontsize=11)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def fig_trust(S, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    allv = [r["full"]["trustworthiness"] for m in ("dm", "isomap") for r in S[m] if r["full"]["status"] == "ok"]
    allv.append(S["pca"]["full"]["trustworthiness"])
    lo = max(0.5, np.floor((min(allv) - 0.01) * 50) / 50)
    hi = 1.002
    for ax, method in zip(axes, ("dm", "isomap")):
        rows = S[method]
        setup_x(ax, method)
        shade_good(ax, method, S["good"][method]["contiguous_full"])
        if method == "dm":
            shade_fragile(ax, y=0.62)
        xs, ys = series(rows, "full", "trustworthiness")
        ax.plot(xs, ys, color=COL[method], lw=1.8, marker="o", ms=6, label=f"{NAMES[method]}", zorder=3)
        if method == "dm":
            overlay_before(ax, S, "full", "trustworthiness", COL[method])
            ax.plot([], [], ls="none", marker="o", ms=7, mfc="white", mec=COL[method], mew=1.4,
                    label="before the spike guard (only where different)")
        # the y-axis is zoomed: say so, and draw break marks at its foot
        ax.text(0.01, 0.015, f"y-axis starts at {lo:.2f}, not 0 (zoomed in)", transform=ax.transAxes,
                fontsize=8, color="0.3", ha="left", va="bottom", style="italic")
        kw = dict(transform=ax.transAxes, color="0.3", clip_on=False, lw=1)    # two strokes = axis break
        ax.plot([-0.015, 0.015], [0.035, 0.065], **kw)
        ax.plot([-0.015, 0.015], [0.065, 0.095], **kw)
        ax.axhline(S["pca"]["full"]["trustworthiness"], color=COL["pca"], lw=1.1, alpha=0.8,
                   label=f"PCA reference (no parameter): {S['pca']['full']['trustworthiness']:.4f}")
        for r in rows:
            if r["full"]["status"] != "ok":
                mark_fail(ax, r["param"], fail_text(r["full"]), y=0.3)
        ax.set_ylim(lo, hi)
        default_label(ax, method, y=0.45)
        ax.set_title(f"{NAMES[method]}")
        ax.legend(loc="lower right", fontsize=8, framealpha=0.95)
    axes[0].set_ylabel(f"trustworthiness (k = 10; 1 = perfect)\n[zoomed: axis starts at {lo:.2f}]")
    fig.suptitle("Full pendulum, d = 3: are a point's 10 nearest neighbors in the embedding also near it in "
                 "pixel space?\nTrustworthiness 1 means the embedding invents no false neighbors. Higher is better.",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def sigma_of(rec):
    f = rec.get("fundamental") or {}
    return f.get("sigma")


def fig_freq(S, path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.4), sharey="row", sharex="col",
                             gridspec_kw={"height_ratios": [1.25, 1]})
    vals = [abs(r["small"]["err_pct"]) for m in ("dm", "isomap") for r in S[m] if r["small"]["status"] == "ok"]
    lim = float(np.clip(1.25 * max(vals + [TOL_FREQ]), 0.3, 2.0))
    sig = [sigma_of(r["small"]) for m in ("dm", "isomap", "dm_before_guard") for r in S[m]
           if sigma_of(r["small"]) is not None]
    slo = 1.2 * min(sig + [-0.05])
    shi = max(0.02, 1.2 * max(sig + [0.0]))
    for col, method in enumerate(("dm", "isomap")):
        rows = S[method]
        # top: frequency error
        ax = axes[0, col]
        setup_x(ax, method)
        ax.set_xlabel("")
        ax.axhspan(-TOL_FREQ, TOL_FREQ, color="0.85", alpha=0.6, lw=0, zorder=0,
                   label=f"$\\pm${TOL_FREQ:g} % (the true state itself gets -0.14 % here)")
        ax.axhline(0, color="0.3", lw=0.8, zorder=1)
        if method == "dm":
            shade_fragile(ax, y=0.78)
        xs, ys = series(rows, "small", "err_pct")
        ax.plot(xs, np.clip(ys, -lim, lim), color=COL[method], lw=1.8, marker="o", ms=6,
                label=f"{NAMES[method]} (d = 2)", zorder=3)
        if method == "dm":
            overlay_before(ax, S, "small", "err_pct", COL[method], -lim, lim)
            ax.plot([], [], ls="none", marker="o", ms=7, mfc="white", mec=COL[method], mew=1.4,
                    label="before the spike guard (only where different)")
        for x, y in zip(xs, ys):
            if abs(y) > lim:
                mark_offscale(ax, x, y, -lim, lim, COL[method])
        pe = S["pca"]["small"]["err_pct"]
        ax.axhline(pe, color=COL["pca"], lw=1.1, ls="--", alpha=0.8,
                   label=f"PCA reference (d = 2, no parameter): {pe:+.3f} %")
        for r in rows:
            s = r["small"]
            if s["status"] != "ok":
                mark_fail(ax, r["param"], fail_text(s), y=0.3)
            elif abs(s["err_pct"]) > TOL_FREQ:
                why = (f"DMD rank {s['rank']}, ψ{', ψ'.join(map(str, s['diag']['selected']))}" if method == "dm"
                       else f"kNN graph in {s['diag']['knn_graph_components']} pieces")
                ax.annotate(f"{s['err_pct']:+.2f} %\n{why}", (r["param"], np.clip(s["err_pct"], -lim, lim)),
                            xytext=(10, 0), textcoords="offset points", fontsize=8, va="center", ha="left",
                            color="0.2", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        ax.set_ylim(-lim, lim)
        default_label(ax, method, y=0.04)
        ax.set_title(f"{NAMES[method]}")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.95)
        # bottom: decay rate of the same mode
        ax = axes[1, col]
        setup_x(ax, method)
        ax.axhline(0, color="0.3", lw=0.8, zorder=1, label="exact pendulum: 0 (energy is conserved)")
        xs = np.array([r["param"] for r in rows if sigma_of(r["small"]) is not None], dtype=float)
        ys = np.array([sigma_of(r["small"]) for r in rows if sigma_of(r["small"]) is not None], dtype=float)
        ax.plot(xs, ys, color=COL[method], lw=1.8, marker="o", ms=6, label=f"{NAMES[method]} (d = 2)", zorder=3)
        if method == "dm":
            shade_fragile(ax, text=False)
            overlay_before(ax, S, "small", "sigma", COL[method])
            ax.plot([], [], ls="none", marker="o", ms=7, mfc="white", mec=COL[method], mew=1.4,
                    label="before the spike guard (only where different)")
        ps = sigma_of(S["pca"]["small"])
        if ps is not None:
            ax.axhline(ps, color=COL["pca"], lw=1.1, ls="--", alpha=0.8, label=f"PCA reference: {ps:+.4f} 1/s")
        ax.set_ylim(slo, shi)
        default_label(ax, method, y=0.45)
        ax.legend(loc="lower right", fontsize=8, framealpha=0.95)
    axes[0, 0].set_ylabel("frequency error vs exact value (%)")
    axes[1, 0].set_ylabel("decay rate σ of the same DMD mode (1/s)\n(negative = spurious damping)")
    fig.suptitle("Small-angle pendulum: the DMD oscillation (Hankel DMD, q = 20) fitted to the embedded clips.\n"
                 "Top: frequency error, closer to 0 is better (exact amplitude-weighted frequency "
                 f"{S['omega_reference']:.4f} rad/s). Bottom: decay rate of the same mode, closer to 0 is better.",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_eigvecs(S, path):
    rows = [r for r in S["dm"] if r["full"].get("diag")]
    before = {r["param"]: r for r in S["dm_before_guard"]}
    picks = [s for r in rows for s in r["full"]["diag"]["selected"]]
    picks += [s for r in S["dm_before_guard"] for s in ((r["full"].get("diag") or {}).get("selected") or [])]
    ncol = int(min(N_R_SAVE, max([N_R_SHOW] + picks)))
    R = np.full((len(rows), ncol), np.nan)
    L = np.full((len(rows), ncol), np.nan)
    for i, r in enumerate(rows):
        rr = r["full"]["diag"]["r_first"][:ncol]
        R[i, :len(rr)] = rr
        ll = (r["full"]["diag"].get("localization_first") or [])[:ncol]
        L[i, :len(ll)] = ll
    lmax = rows[0]["full"]["diag"].get("localization_max") or 30.0
    fs = 8 if ncol <= 16 else 6.6
    fig, ax = plt.subplots(figsize=(0.46 * ncol + 8.0, 0.62 * len(rows) + 2.9))
    im = ax.imshow(np.minimum(R, 1.0), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, r in enumerate(rows):
        for j in range(ncol):
            if np.isfinite(L[i, j]) and L[i, j] > lmax:      # spike: the guard will not pick it
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="white", edgecolor=C_FRAGILE,
                                       hatch="xxx", lw=0, alpha=0.55, zorder=2))
            if np.isfinite(R[i, j]):
                ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=fs, zorder=3,
                        color="white" if (R[i, j] > 0.6 and not L[i, j] > lmax) else "0.1")
        for s_ in r["full"]["diag"]["selected"]:
            ax.add_patch(Rectangle((s_ - 1.5, i - 0.5), 1, 1, fill=False, ec="#0b0b0b", lw=2.4, zorder=4))
        b = before.get(r["param"])
        old_sel = ((b or {}).get("full", {}).get("diag") or {}).get("selected") or []
        if sorted(old_sel) != sorted(r["full"]["diag"]["selected"]):
            for s_ in old_sel:
                ax.add_patch(Rectangle((s_ - 1.5 + 0.12, i - 0.5 + 0.12), 0.76, 0.76, fill=False, ec=C_FRAGILE,
                                       lw=1.6, ls="--", zorder=5))
        f, sm = r["full"], r["small"]
        okk = f"{f['omega_linear']:.2f} / {f['omega_knn']:.2f}" if f["status"] == "ok" else "failed"
        line = f"  ω R² lin / kNN: {okk}"
        bf = (b or {}).get("full") or {}
        if old_sel and sorted(old_sel) != sorted(f["diag"]["selected"]) and bf.get("status") == "ok":
            line += f"   (before guard: {bf['omega_linear']:.2f} / {bf['omega_knn']:.2f})"
        gi = (f.get("info") or {}).get("guard_info") or {}
        if gi.get("n_ineligible_selected"):
            line += f"\n  only {gi['n_eligible']} eligible eigenvector(s): {gi['n_ineligible_selected']} spike(s) used"
        small_sel = sm.get("diag", {}).get("selected") or (sm.get("info") or {}).get("selected_eigenvectors")
        small_txt = ", ".join(f"ψ{s_}" for s_ in small_sel) if small_sel else "-"
        bs = ((b or {}).get("small", {}).get("diag") or {}).get("selected")
        if bs and small_sel and sorted(bs) != sorted(small_sel):
            small_txt += f" (before guard: {', '.join(f'ψ{s_}' for s_ in bs)})"
        ax.text(ncol - 0.3, i, f"{line}\n  small-angle set (d = 2) uses {small_txt}",
                ha="left", va="center", fontsize=8.3, linespacing=1.35)
    ax.set_xticks(range(ncol))
    ax.set_xticklabels([f"ψ{j + 1}" for j in range(ncol)], fontsize=9 if ncol <= 16 else 7.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{frac_label(r['param'])} × rule B  (ε = {r['full']['diag']['eps']:.3g})" for r in rows])
    ax.set_xlim(-0.5, ncol - 0.5)
    ax.grid(False)
    ax.set_xlabel("diffusion-map eigenvector (in order of eigenvalue)")
    cb = fig.colorbar(im, ax=ax, fraction=0.015, pad=0.17)
    cb.set_label("Dsilva $r_k$, capped at 1\n(0 = harmonic of earlier ones, 1 = new direction)")
    ax.set_title("Which diffusion eigenvectors are used at each bandwidth? (full pendulum, d = 3)\n"
                 "Solid box = selected now (the 3 with the largest $r_k$ among non-spike eigenvectors). "
                 "Dashed red box = what the old rule picked, where different.\n"
                 f"Red cross-hatch = spike (nonzero on only a few points; localization > {lmax:g}), skipped by the "
                 "guard. Low $r_k$ = a harmonic (e.g. cos 2θ), skipped by both rules.", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_why(S, path):
    sat = S["saturation"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
    # (a) saturation
    ax = axes[0, 0]
    x = np.degrees(np.asarray(sat["bin_centers"], dtype=float))
    ax.fill_between(x, sat["q25"], sat["q75"], color="0.75", alpha=0.6, lw=0, label="middle 50 % of frame pairs")
    ax.plot(x, sat["median"], color="0.15", lw=1.8, label="median")
    ax.axhline(sat["plateau"], color="0.4", ls=":", lw=1)
    ax.axvline(sat["theta_sat_deg"], color=C_FAIL, ls="--", lw=1.2,
               label=f"$\\theta_{{sat}}$ = {sat['theta_sat_deg']:.0f}° ({int(SAT_FRAC * 100)} % of plateau)")
    ax.set_xlabel("rod-angle difference between two frames |Δθ| (degrees)")
    ax.set_ylabel("pixel distance between the frames")
    ax.set_title("(a) Pixel distances saturate:\nbeyond $\\theta_{sat}$ the rods no longer overlap")
    ax.set_xlim(0, 180)
    ax.legend(loc="lower right", fontsize=8)
    # (b) DM effective neighbors
    dm = [r for r in S["dm"] if r["full"].get("diag")]
    xs = np.array([r["param"] for r in dm])
    ax = axes[0, 1]
    setup_x(ax, "dm")
    eff = np.array([r["full"]["diag"]["eff_neighbors_median"] for r in dm])
    p05 = np.array([r["full"]["diag"]["eff_neighbors_p05"] for r in dm])
    ax.plot(xs, eff, color=COL["dm"], marker="o", lw=1.8, label="median over points")
    ax.plot(xs, np.maximum(p05, 1e-6), color=COL["dm"], marker="v", lw=1.0, ls="--", label="5th percentile")
    ax.axhline(1, color="0.4", ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_ylabel("kernel weight on OTHER points\n(\"effective neighbors\", $\\sum_{j\\neq i} K_{ij}$)")
    ax.set_title("(b) Diffusion map, small ε:\nthe kernel becomes nearly diagonal")
    ax.legend(loc="upper left", fontsize=8)
    default_label(ax, "dm", y=0.04)
    # (c) DM far-pair kernel weight
    ax = axes[0, 2]
    setup_x(ax, "dm")
    far = np.array([r["full"]["diag"].get("frac_kernel_weight_far", np.nan) for r in dm], dtype=float)
    ax.plot(xs, 100 * far, color=COL["dm"], marker="o", lw=1.8)
    ax.set_ylabel("% of kernel weight on 'far' pairs\n(rods not overlapping)")
    ax.set_ylim(0, 100)
    ax.set_title("(c) Diffusion map, large ε:\nweight spreads onto uninformative far pairs")
    default_label(ax, "dm", y=0.82)
    # (d) Isomap components
    iso = [r for r in S["isomap"] if r["full"]["status"] == "ok" or r["full"].get("knn_graph_components")]
    ks = np.array([r["param"] for r in iso])
    ax = axes[1, 0]
    setup_x(ax, "isomap")
    comp = np.array([r["full"].get("knn_graph_components", np.nan) for r in iso], dtype=float)
    comp_s = np.array([(r["small"].get("diag") or {}).get("knn_graph_components", np.nan) for r in iso], dtype=float)
    ax.plot(ks, comp, color=COL["isomap"], marker="o", lw=1.8, label="full pendulum (R² test)")
    ax.plot(ks, comp_s, color=COL["isomap"], marker="o", mfc="white", lw=1.2, ls="--",
            label="small-angle set (frequency test)")
    for k, c in list(zip(ks, comp)) + list(zip(ks, comp_s)):
        if c > 1:
            ax.annotate(f"{int(c)}", (k, c), xytext=(5, 2), textcoords="offset points", fontsize=8)
    ax.set_ylim(0, max(np.nanmax(comp_s), np.nanmax(comp)) + 2)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylabel("connected pieces of the kNN graph")
    ax.set_title("(d) Isomap, small k:\nthe neighbor graph falls apart (1 = connected)")
    default_label(ax, "isomap", y=0.6)
    # (e) Isomap far edges
    ax = axes[1, 1]
    setup_x(ax, "isomap")
    fe = np.array([r["full"].get("diag", {}).get("frac_edges_far", np.nan) for r in iso], dtype=float)
    ax.plot(ks, 100 * fe, color=COL["isomap"], marker="o", lw=1.8)
    ax.set_ylabel("% of graph edges joining 'far' pairs\n(candidate short circuits)")
    ax.set_title("(e) Isomap, large k:\nedges start to jump between non-overlapping poses")
    ax.set_ylim(bottom=0)
    default_label(ax, "isomap", y=0.6)
    # (f) residual variance
    ax = axes[1, 2]
    setup_x(ax, "isomap")
    for d, ls, mk in ((2, "--", "s"), (3, "-", "o")):
        rv = np.array([(r["full"].get("diag", {}).get("residual_variance") or {}).get(str(d), np.nan)
                       for r in iso], dtype=float)
        ax.plot(ks, rv, color=COL["isomap"], ls=ls, marker=mk, lw=1.8, label=f"d = {d}")
    ax.set_ylim(0, None)
    ax.set_ylabel("residual variance\n1 − corr²(graph distance, embedding distance)")
    ax.set_title("(f) Isomap: how much of the graph geometry\n3 (or 2) coordinates fail to explain (lower = better)")
    ax.legend(loc="upper center", fontsize=8)
    default_label(ax, "isomap", y=0.55)
    fig.suptitle("Why the results break at the ends of each sweep (full pendulum, n = 4000). "
                 f"'Far' pair = in the first or second frame the rod angles differ by more than "
                 f"$\\theta_{{sat}}$ = {sat['theta_sat_deg']:.0f}°.", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_thumbs(S, arrays, omega, path):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    picks = [("dm", p) for p in DM_THUMBS] + [("isomap", p) for p in ISO_THUMBS]
    ncol = max(len(DM_THUMBS), len(ISO_THUMBS))
    fig = plt.figure(figsize=(3.4 * ncol + 1.2, 7.4))
    m = np.max(np.abs(omega))
    sc = None
    for idx, (method, p) in enumerate(picks):
        row = 0 if method == "dm" else 1
        col = idx if method == "dm" else idx - len(DM_THUMBS)
        ax = fig.add_subplot(2, ncol, row * ncol + col + 1, projection="3d")
        Y = arrays.get((method, p))
        rec = next(r for r in S[method] if r["param"] == p)["full"]
        lab = (f"ε = {frac_label(p)} × rule B = {rec['diag']['eps']:.2f}" if method == "dm" and rec.get("diag")
               else f"k = {p}") + (" (default)" if p == (DEF_EPS if method == "dm" else DEF_K) else "")
        if Y is None or rec["status"] != "ok":
            ax.set_title(f"{NAMES[method]}, {lab}\n{fail_text(rec)}", fontsize=9, color=C_FAIL)
            continue
        Ys = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
        sc = ax.scatter(Ys[:, 0], Ys[:, 1], Ys[:, 2], c=omega, cmap="coolwarm", vmin=-m, vmax=m, s=1.2,
                        linewidths=0, rasterized=True)
        sel = ""
        if method == "dm":
            sel = "  ψ" + ",".join(map(str, rec["diag"]["selected"]))
        ax.set_title(f"{NAMES[method]}, {lab}{sel}\nω R² lin {rec['omega_linear']:.2f} / kNN {rec['omega_knn']:.2f}",
                     fontsize=9)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        ax.view_init(elev=22, azim=-58)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.pane.set_facecolor("white")
        rc = next(r for r in S[method] if r["param"] == p).get("full_coords") or {}
        if method == "dm" and p < 0.5:
            ax.text2D(0.5, 0.97, "fragile zone: picks depend on the spike-guard cutoff", transform=ax.transAxes,
                      ha="center", va="top", fontsize=7.5, color=C_FRAGILE,
                      bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.5))
        sp = spike_names(rc, rec, method)
        if sp:
            txt = ("almost every point sits on one dot:\nall 3 axes are spikes on a few\nisolated points "
                   "(kernel nearly diagonal)" if len(sp) == 3 else
                   f"{', '.join(sp)} {'is a spike' if len(sp) == 1 else 'are spikes'} on a few isolated\n"
                   "points (kernel nearly diagonal)")
            ax.text2D(0.5, 0.80, txt, transform=ax.transAxes, ha="center", va="center", fontsize=8, color=C_FAIL,
                      bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.5))
    if sc is not None:
        cax = fig.add_axes([0.93, 0.25, 0.012, 0.5])
        cb = fig.colorbar(sc, cax=cax)
        cb.set_label("true angular velocity ω (rad/s)")
    fig.suptitle("What the 3-D embeddings look like across the sweep (each axis standardized; color = true ω). "
                 "Good = a smooth tube (cylinder) whose colors change smoothly.\nDiffusion map: the nearly linear ω "
                 "at ε = 1.66 belongs to an ABSOLUTE ε window (about 1.4–1.9), not to '½ × rule B'; rule B's ε "
                 "shrinks with n.", fontsize=10.5)
    fig.subplots_adjust(left=0.02, right=0.91, top=0.86, bottom=0.03, wspace=0.05, hspace=0.18)
    fig.savefig(path)
    plt.close(fig)


# --- main --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true", help="only the default settings + reproduction check")
    ap.add_argument("--recompute", action="store_true", help="ignore cached per-setting results")
    ap.add_argument("--plots-only", action="store_true", help="figures + summary from the cache, no fitting")
    ap.add_argument("--no-check", action="store_true", help="continue even if the defaults do not reproduce")
    args = ap.parse_args()
    t_start = time.time()
    threadpool_limits(limits=BLAS_THREADS)
    plotting.set_style()
    for p in (OUT_RES, OUT_CACHE, OUT_FIG):
        p.mkdir(parents=True, exist_ok=True)

    ctx = None if args.plots_only else Ctx()
    jobs = [("pca", None), ("dm", DEF_EPS), ("isomap", DEF_K)]
    if not args.check_only:
        jobs += [("dm", s) for s in EPS_SCALES if s != DEF_EPS] + [("isomap", k) for k in ISO_KS if k != DEF_K]
    results = {}
    arrays = {}
    for j, (method, p) in enumerate(jobs):
        for test in ("full", "small"):
            rec, arr = cached_run(test, method, p, ctx, args.recompute)
            results[(method, p, test)] = rec
            if test == "full" and "Y" in arr:
                arrays[(method, p)] = arr["Y"]
            print(f"[{j + 1}/{len(jobs)}] {NAMES[method]:13s} {'' if p is None else param_tag(method, p):9s} "
                  f"{test:5s}: {brief(rec)}   elapsed {time.time() - t_start:.0f} s", flush=True)
        if j == 2:
            check = check_defaults({m: results[(m, q, "full")] for m, q in jobs[:3]},
                                   {m: results[(m, q, "small")] for m, q in jobs[:3]})
            print("reproduction check:", "PASS" if check["all_match"] else "FAIL", flush=True)
            if not check["all_match"]:
                print(json.dumps(check, indent=1), flush=True)
                if not args.no_check:
                    raise SystemExit("defaults do not reproduce Phases 2-3; stopping (see above)")
    if args.check_only:
        print(f"check-only run done in {time.time() - t_start:.0f} s", flush=True)
        return

    before_rows, before_arrays = load_before_guard()
    prev = json.load(open(OUT_RES / "summary.json")) if (OUT_RES / "summary.json").exists() else None
    if ctx is not None:
        print("verification runs (guard=False replication, cached PCA / Isomap vs current code) ...", flush=True)
        verification = verification_runs(ctx, before_rows, results)
        print(json.dumps(to_json(verification)), flush=True)
    else:
        verification = (prev or {}).get("verification")

    # --- assemble summary ---
    S = {"pca": {"full": results[("pca", None, "full")], "small": results[("pca", None, "small")]}}
    for method, params in (("dm", EPS_SCALES), ("isomap", ISO_KS)):
        S[method] = [{"param": p, "label": frac_label(p) if method == "dm" else str(p),
                      "full": results[(method, p, "full")], "small": results[(method, p, "small")]}
                     for p in params]
    S["good"] = {"dm": good_ranges(S["dm"], DEF_EPS), "isomap": good_ranges(S["isomap"], DEF_K)}
    S["omega_reference"] = S["pca"]["small"]["omega_reference"]
    idx = sample_pair_index(FULL, N, seed=SEED)
    S_mid = states_mid(FULL, idx, LAG)
    th_mid, om_mid = S_mid[:, 0], S_mid[:, 1]
    for method in ("dm", "isomap"):
        for r in S[method]:
            Y = arrays.get((method, r["param"]))
            r["full_coords"] = to_json(coord_diag(Y, th_mid, om_mid)) if Y is not None else None
    S["pca"]["full_coords"] = to_json(coord_diag(arrays[("pca", None)], th_mid, om_mid))
    for r in before_rows:
        Y = before_arrays.get(r["param"])
        r["full_coords"] = to_json(coord_diag(Y, th_mid, om_mid)) if Y is not None else None
    S["dm_before_guard"] = before_rows
    S["good"]["dm_before_guard"] = good_ranges(before_rows, DEF_EPS)
    S["eps_rule_b"] = next(r for r in S["dm"] if r["param"] == DEF_EPS)["full"]["diag"]["eps"]
    if ctx is not None:
        sat = ctx.sat
    else:
        sat = prev["saturation"]
    S["saturation"] = to_json(sat)
    S["check"] = check

    # compact table of every plotted number
    table = {}
    for method in ("dm", "dm_before_guard", "isomap"):
        tab = []
        for r in S[method]:
            f, s = r["full"], r["small"]
            row = {"param": r["param"], "label": r["label"], "full_status": f["status"], "small_status": s["status"]}
            for k in R2_KEYS + ("trustworthiness",):
                row[k] = f.get(k)
            row["freq_err_pct"] = s.get("err_pct")
            row["freq_omega"] = s.get("omega")
            row["dmd_rank"] = s.get("rank")
            row["freq_decay_sigma"] = sigma_of(s)
            fc = r.get("full_coords") or {}
            row["max_spike_ratio"] = fc.get("max_spike_ratio")
            row["third_coordinate_r2"] = fc.get("third_coordinate_r2")
            fd, sd = f.get("diag", {}), s.get("diag", {})
            if method in ("dm", "dm_before_guard"):
                row.update({"eps": fd.get("eps"), "selected_full": fd.get("selected"),
                            "guard_info_full": (f.get("info") or {}).get("guard_info"),
                            "guard_info_small": (s.get("info") or {}).get("guard_info"),
                            "r_first": (fd.get("r_first") or [])[:N_R_SHOW],
                            "lambda_first": (fd.get("lambda_first") or [])[:N_R_SHOW],
                            "localization_first": (fd.get("localization_first") or [])[:N_R_SHOW],
                            "eff_neighbors_median": fd.get("eff_neighbors_median"),
                            "eff_neighbors_p05": fd.get("eff_neighbors_p05"),
                            "frac_kernel_weight_far": fd.get("frac_kernel_weight_far"),
                            "eps_small": sd.get("eps"), "selected_small": sd.get("selected"),
                            "r_first_small": (sd.get("r_first") or [])[:N_R_SHOW]})
            else:
                row.update({"knn_graph_components": f.get("knn_graph_components"),
                            "residual_variance": fd.get("residual_variance"),
                            "frac_edges_far": fd.get("frac_edges_far"),
                            "edge_angle_deg": fd.get("edge_angle_deg"),
                            "knn_graph_components_small": sd.get("knn_graph_components")})
            tab.append(row)
        table[method] = tab
    p = S["pca"]
    table["pca"] = {**{k: p["full"].get(k) for k in R2_KEYS + ("trustworthiness",)},
                    "freq_err_pct": p["small"].get("err_pct"), "freq_omega": p["small"].get("omega"),
                    "freq_decay_sigma": sigma_of(p["small"]),
                    "third_coordinate_r2": p["full_coords"]["third_coordinate_r2"]}

    n_computed = sum(1 for r in results.values() if r.pop("computed_this_run", False))
    prev_rt = (prev or {}).get("runtime_s") or {}
    first_full = prev_rt.get("first_full_sweep_wall_s") or prev_rt.get("last_full_sweep_wall_s")
    global PLOT_EPS_B
    PLOT_EPS_B = S["eps_rule_b"]
    print("making figures ...", flush=True)
    fig_r2(S, OUT_FIG / "r2_vs_scale.png")
    fig_trust(S, OUT_FIG / "trustworthiness_vs_scale.png")
    fig_freq(S, OUT_FIG / "frequency_error_vs_scale.png")
    fig_eigvecs(S, OUT_FIG / "dm_selected_eigenvectors.png")
    fig_why(S, OUT_FIG / "why_it_breaks.png")
    omega = (ctx.omega_mid if ctx is not None
             else states_mid(FULL, sample_pair_index(FULL, N, seed=SEED), LAG)[:, 1])
    fig_thumbs(S, arrays, omega, OUT_FIG / "embedding_thumbnails.png")

    summary = {
        "description": "Phase 4 sweep C (neighborhood size): diffusion-map bandwidth eps = eps_scale x rule B, "
                       "and Isomap neighbor count k, on the single pendulum (full: d = 3 R^2 and "
                       "trustworthiness; small angle: d = 2 Hankel-DMD frequency). PCA = reference at default.",
        "settings": {"n": N, "seed": SEED, "lag": LAG, "res": RES, "eps_scales": EPS_SCALES, "isomap_k": ISO_KS,
                     "default_eps_scale": DEF_EPS, "default_k": DEF_K, "d_full": robustness.D_FULL,
                     "d_small": robustness.D_SMALL, "hankel_q": robustness.Q, "knn_r2_k": 10,
                     "trustworthiness_k": 10, "blas_threads": BLAS_THREADS},
        "criteria_as_good_as_default": {
            "tol_r2": TOL_R2, "tol_trust": TOL_TRUST, "tol_freq_pct": TOL_FREQ,
            "rule": "full: every theta/omega linear/kNN R^2 >= default - tol_r2 and trustworthiness >= default - "
                    "tol_trust; small angle: |frequency error| <= tol_freq_pct. Ranges are the contiguous runs of "
                    "tested settings around the default that pass. Tolerances are my choice."},
        "reproduction_check": check,
        "verification": verification,
        "notes": NOTES,
        "good_ranges": S["good"],
        "table": table,
        "saturation": S["saturation"],
        "omega_reference_small": S["omega_reference"],
        "eps_rule_b": S["eps_rule_b"],
        "runs": {"pca": S["pca"], "dm": S["dm"], "dm_before_guard": S["dm_before_guard"], "isomap": S["isomap"]},
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__},
        "runtime_s": {"this_invocation": time.time() - t_start,
                      "first_full_sweep_wall_s": first_full,
                      "last_compute_run_wall_s": (time.time() - t_start) if n_computed
                      else prev_rt.get("last_compute_run_wall_s"),
                      "n_settings_computed_last_compute_run": n_computed if n_computed
                      else prev_rt.get("n_settings_computed_last_compute_run"),
                      "sum_of_setting_runs": float(sum(r["time_s"] for r in results.values()))},
    }
    with open(OUT_RES / "summary.json", "w") as f:
        json.dump(to_json(summary), f, indent=1)
    print(f"done in {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
