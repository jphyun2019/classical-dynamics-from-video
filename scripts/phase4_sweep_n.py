"""Phase 4, sweep B: how many frame pairs n does each method need?

Everything except n is held at the Phase 2-3 settings (lag 8, 32 x 32 gray frames, clean pixels; PCA d = 3,
Isomap d = 3 with k = 5, diffusion map d = 3 with the rule-B bandwidth and top-r_k coordinates; small-angle
test at d = 2, Hankel DMD q = 20, Gavish-Donoho rank). All metrics come from src/robustness.py:

  full_pendulum_metrics   (dataset single_pendulum)   5-fold CV R^2 of theta (mean of sin/cos) and omega,
                          linear and kNN (k = 10); trustworthiness (k = 10); Isomap kNN-graph components;
                          diffusion-map eigenvectors chosen; TwoNN and Levina-Bickel (k = 5, 10, 20)
                          dimension of the n frame pairs themselves.
  small_angle_frequency   (dataset single_pendulum_small) dominant Hankel-DMD frequency of the embedded
                          960 training clips vs the A^2-weighted exact value 5.3969 rad/s.

Grid: n in settings.SWEEP_N = (500, 1000, 2000, 4000, 8000). Seeds 0, 1, 2 for n <= 4000 (the seed only
changes WHICH training pairs are drawn; the clips used for DMD are always the same 960 training clips).
n = 8000: seed 0, plus seed 1 only if the seed-0 point took under BIG_SECOND_SEED_MAX_S seconds.

Order: (4000, seed 0) first, checked against Phases 1-3 (results/phase1/single_pendulum/summary.json,
results/phase2/comparison.json, results/phase3/pendulum_small/summary.json); the run stops if it does not
reproduce them. Then n = 500 ... 4000, and n = 8000 last (about 0.5 GB per n x n float64 matrix).

Implementation notes
  * Each method is evaluated in its own call (methods=(m,)), wrapped in try/except, so a failure at small n
    (e.g. a Nystrom point too far from every training pair) is recorded instead of losing the other
    methods. This gives the same numbers as one call with all three methods: each fit is independent,
    Isomap re-seeds numpy itself, the CV folds use a fixed seed, and PCA / diffusion maps are deterministic.
    The dimension estimate is a separate call with methods=() and dims=True.
  * fit_s (full pendulum) is the embedding fit alone; total_s adds the R^2 and trustworthiness scoring.
    time_s (small angle) is fit + out-of-sample embedding of 49,920 clip pairs + DMD.
  * summary.json is rewritten after every (n, seed) point; --resume continues a partial run and
    --plot-only redraws the figures from summary.json (and refreshes summary.json["notes"]["interpretation"]).
  * --dm-guard (run after the sweep) reruns the diffusion-map part of every point with the guarded
    coordinate picker now used by src.embedders (summary.json["dm_guard_check"]; old values, if any differ,
    under run["dm_before_guard"]).
  * --eps-check (run after the sweep) swaps the rule-B bandwidth between n = 4000 and n = 8000 for the
    diffusion map, to tell an effect of n from an effect of the (n-dependent) bandwidth
    (summary.json["eps_swap_check"]).
  * --diagnostics (run after the sweep) refits every (n, seed) embedding and scores it on ONE fixed set of
    4000 validation-clip pairs, to separate a worse embedding from a sparser kNN read-out at small n, and
    records which diffusion-map eigenvector carries omega (summary.json["diagnostics"],
    sweep_n_readout_control.png).

Outputs: results/phase4/sweep_n/summary.json
         figures/phase4/sweep_n/sweep_n_recovery.png, sweep_n_dimension_structure.png,
         sweep_n_readout_control.png (--diagnostics)

Usage:  python -I scripts/phase4_sweep_n.py [--resume | --plot-only | --diagnostics | --eps-check | --dm-guard]
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from src import plotting, settings  # noqa: E402
from src import robustness as rb  # noqa: E402
from src.paths import FIGURES, RESULTS  # noqa: E402
from src.preprocess import load_processed_frames  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

NS = tuple(int(n) for n in settings.SWEEP_N)
SEEDS = (0, 1, 2)
N_BIG = max(NS)
BIG_SECOND_SEED_MAX_S = 360.0          # add seed 1 at n = 8000 only if seed 0 took less than this
BASE_N, BASE_SEED = settings.N_POINTS, settings.SEED
METHODS = rb.METHODS
R2_PASS = 0.9                          # "recovers omega" threshold
BLAS_THREADS = 3

OUT_RES = RESULTS / "phase4" / "sweep_n"
OUT_FIG = FIGURES / "phase4" / "sweep_n"
SUMMARY = OUT_RES / "summary.json"
REPO = Path(__file__).resolve().parents[1]

# method colors = the report figures' (scripts/make_report_figures.py); markers as a second encoding
LABEL = {"pca": "PCA", "isomap": "Isomap (k = 5)", "dm": "Diffusion map"}
COLOR = {"pca": "#495057", "isomap": "#1c7ed6", "dm": "#e8590c"}
MARKER = {"pca": "s", "isomap": "o", "dm": "^"}
INK, MUTED, REF = "#212529", "#868e96", "#2f9e44"

# baseline tolerances (absolute): R^2 / trustworthiness, dimension, frequency error in percentage points
TOL = {"r2": 5e-4, "dim": 1e-3, "err_pct": 1e-3}

# Useful ABSOLUTE diffusion-map bandwidth window for a near-linear omega coordinate on the single pendulum
# (lag 8, 32 x 32): from the Phase 4 review / bandwidth sweep (not measured by this script). Used only in
# the panel (a) note and in summary.json["notes"]["interpretation"].
EPS_WINDOW = (1.4, 1.9)
INTERPRETATION = {
    "dm_linear_omega_jump_at_n8000": (
        "The diffusion map's linear R^2 of omega jumps from about 0.01 (every n <= 4000) to 0.68 (n = 8000). "
        "It tracks the ABSOLUTE bandwidth eps, not n itself: rule B's eps (median squared distance to the 10th "
        "neighbor) shrinks as n grows (about 11.9 at n = 500, 3.33 at 4000, 1.91 at 8000) and reaches the useful "
        "absolute window eps ~ 1.4-1.9 only at large n. Own check (eps_swap_check): n = 4000 at eps 1.915 gives "
        "0.635; n = 8000 at eps 3.33 gives 0.007. From the Phase 4 review / bandwidth sweep: at n = 2000, 0.5x "
        "rule B (eps 2.70) gives only 0.03, while eps 1.68-1.93 gives 0.59-0.75. So the right description is an "
        "absolute eps window, reached by rule B only at large n, not a fixed multiple of rule B."),
    "readout_density": (
        "The R^2 values in 'aggregate' are cross-validated on the n fitted pairs, so at small n the kNN read-out "
        "(k = 10) is also coarser. 'diagnostics' scores every embedding on one fixed set of 4000 held-out "
        "validation-clip pairs; there PCA's kNN R^2(omega) is flat at 0.86-0.90 for every n and Isomap's is "
        "0.96-0.975 already at n = 500."),
}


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
    return o


def peak_rss_gb() -> float:
    """Peak resident memory of this process so far (macOS reports bytes, Linux kilobytes)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


def err_text(e: Exception) -> str:
    return f"{type(e).__name__}: {e}"


# --- one (n, seed) point ----------------------------------------------------------------------
def run_point(frames, frames_small, n: int, seed: int) -> dict:
    t_point = time.time()
    rec = {"n": n, "seed": seed}

    t = time.time()
    rec["dimension"] = rb.full_pendulum_metrics(frames, n=n, seed=seed, methods=(), dims=True)["dimension"]
    rec["dimension_s"] = time.time() - t
    dm_ = rec["dimension"]
    print(f"  [n={n} s={seed}] dimension: TwoNN {dm_['twonn']:.3f}, MLE k=5/10/20 "
          f"{dm_['mle'][5]:.3f}/{dm_['mle'][10]:.3f}/{dm_['mle'][20]:.3f} ({rec['dimension_s']:.0f} s)", flush=True)

    rec["full"] = {}
    for m in METHODS:
        t = time.time()
        try:
            r = rb.full_pendulum_metrics(frames, n=n, seed=seed, methods=(m,))[m]
            r["total_s"] = time.time() - t
            msg = (f"omega R2 lin {r['omega_linear']:.3f} kNN {r['omega_knn']:.3f}, theta kNN {r['theta_knn']:.4f}, "
                   f"trust {r['trustworthiness']:.4f}, fit {r['fit_s']:.1f} s")
            if m == "isomap":
                msg += f", graph components {r['knn_graph_components']}"
            if m == "dm":
                msg += f", eigenvectors {r['info']['selected_eigenvectors']}"
        except Exception as e:   # noqa: BLE001  (record and continue; reported in summary.json)
            r = {"error": err_text(e), "total_s": time.time() - t}
            msg = "FAILED " + r["error"]
        rec["full"][m] = r
        gc.collect()
        print(f"  [n={n} s={seed}] full {m:6s}: {msg} (total {r['total_s']:.1f} s)", flush=True)

    rec["small"] = {}
    for m in METHODS:
        t = time.time()
        try:
            out = rb.small_angle_frequency(frames_small, n=n, seed=seed, methods=(m,))
            r = out[m]
            r["omega_reference"] = out["omega_reference"]
            msg = ("no oscillatory mode" if r["omega"] is None else
                   f"omega {r['omega']:.4f} rad/s, error {r['err_pct']:+.3f} %, rank {r['rank']}")
        except Exception as e:   # noqa: BLE001
            r = {"error": err_text(e), "omega": None, "err_pct": None, "time_s": time.time() - t}
            msg = "FAILED " + r["error"]
        rec["small"][m] = r
        gc.collect()
        print(f"  [n={n} s={seed}] small {m:6s}: {msg} ({r['time_s']:.1f} s)", flush=True)

    rec["wall_s"] = time.time() - t_point
    rec["peak_rss_gb_so_far"] = peak_rss_gb()
    return rec


# --- baseline check against Phases 1-3 --------------------------------------------------------
def baseline_reference() -> dict:
    p1 = json.loads((RESULTS / "phase1" / "single_pendulum" / "summary.json").read_text())
    dim = p1["per_setting"]["lag8_res32"]["intrinsic_dim"]
    p2 = json.loads((RESULTS / "phase2" / "comparison.json").read_text())["pendulum"]
    p3 = json.loads((RESULTS / "phase3" / "pendulum_small" / "summary.json").read_text())["fundamental_side_by_side"]
    name = {"pca": "PCA", "isomap": "Isomap", "dm": "Diffusion map"}
    ref = {"twonn": dim["twonn"], "mle": {k: dim["mle_vs_k"][str(k)] for k in (5, 10, 20)},
           "dm_selected_eigenvectors": p2["dm_selected_eigenvectors"]}
    for m in METHODS:
        r = p2["methods"][name[m]]
        r3 = r["r2_d3"]
        ref[m] = {"theta_linear": 0.5 * (r3["linear"]["sin theta"] + r3["linear"]["cos theta"]),
                  "theta_knn": 0.5 * (r3["knn"]["sin theta"] + r3["knn"]["cos theta"]),
                  "omega_linear": r3["linear"]["omega"], "omega_knn": r3["knn"]["omega"],
                  "trustworthiness": r["trustworthiness_d3"],
                  "err_pct": p3[f"{'dm' if m == 'dm' else m}2"]["q20"]["err_pct_vs_corrected"]}
    return ref


def baseline_check(rec: dict) -> dict:
    ref = baseline_reference()
    rows, ok = [], True

    def cmp(label, got, want, tol):
        nonlocal ok
        dev = None if got is None else abs(got - want)
        good = dev is not None and dev <= tol
        ok &= good
        rows.append({"quantity": label, "this_run": got, "reference": want, "abs_dev": dev, "tol": tol, "ok": good})

    cmp("TwoNN", rec["dimension"]["twonn"], ref["twonn"], TOL["dim"])
    for k in (5, 10, 20):
        cmp(f"MLE k={k}", rec["dimension"]["mle"][k], ref["mle"][k], TOL["dim"])
    for m in METHODS:
        f = rec["full"][m]
        for key in ("theta_linear", "theta_knn", "omega_linear", "omega_knn", "trustworthiness"):
            cmp(f"{m} {key}", f.get(key), ref[m][key], TOL["r2"])
        cmp(f"{m} small-angle err_pct (q=20)", rec["small"][m].get("err_pct"), ref[m]["err_pct"], TOL["err_pct"])
    sel = rec["full"]["dm"].get("info", {}).get("selected_eigenvectors")
    sel_ok = sel == ref["dm_selected_eigenvectors"]
    ok &= sel_ok
    rows.append({"quantity": "dm selected eigenvectors", "this_run": sel,
                 "reference": ref["dm_selected_eigenvectors"], "ok": sel_ok})
    return {"ok": bool(ok), "rows": rows, "max_abs_dev": max((r["abs_dev"] or 0.0) for r in rows if "abs_dev" in r),
            "sources": ["results/phase1/single_pendulum/summary.json (lag8_res32)",
                        "results/phase2/comparison.json (pendulum, d=3)",
                        "results/phase3/pendulum_small/summary.json (fundamental_side_by_side, q20)"]}


# --- aggregation over seeds -------------------------------------------------------------------
FULL_KEYS = ("theta_linear", "theta_knn", "omega_linear", "omega_knn", "trustworthiness", "fit_s", "total_s")
SMALL_KEYS = ("err_pct", "omega", "rank", "time_s")


def stats(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return {"mean": None, "min": None, "max": None, "values": vals, "n_ok": 0}
    return {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "values": vals,
            "n_ok": len(v)}


def aggregate(runs: list[dict]) -> dict:
    ns = sorted({r["n"] for r in runs})
    agg = {"n": ns, "seeds": {n: sorted(r["seed"] for r in runs if r["n"] == n) for n in ns},
           "full": {m: {k: {} for k in FULL_KEYS} for m in METHODS},
           "small": {m: {k: {} for k in SMALL_KEYS} for m in METHODS},
           "dimension": {k: {} for k in ("twonn", "mle_5", "mle_10", "mle_20")},
           "isomap_graph_components": {}, "dm_selected_eigenvectors": {}, "dm_eps": {},
           "errors": [], "wall_s": {}}
    for n in ns:
        rs = sorted((r for r in runs if r["n"] == n), key=lambda r: r["seed"])
        for m in METHODS:
            for k in FULL_KEYS:
                agg["full"][m][k][n] = stats([r["full"][m].get(k) for r in rs])
            for k in SMALL_KEYS:
                agg["small"][m][k][n] = stats([r["small"][m].get(k) for r in rs])
            for part in ("full", "small"):
                for r in rs:
                    if "error" in r[part][m]:
                        agg["errors"].append({"n": n, "seed": r["seed"], "part": part, "method": m,
                                              "error": r[part][m]["error"]})
        agg["dimension"]["twonn"][n] = stats([r["dimension"]["twonn"] for r in rs])
        for k in (5, 10, 20):
            agg["dimension"][f"mle_{k}"][n] = stats([r["dimension"]["mle"][k] for r in rs])
        agg["isomap_graph_components"][n] = [r["full"]["isomap"].get("knn_graph_components") for r in rs]
        agg["dm_selected_eigenvectors"][n] = {
            "full_d3": [r["full"]["dm"].get("info", {}).get("selected_eigenvectors") for r in rs],
            "small_d2": [r["small"]["dm"].get("info", {}).get("selected_eigenvectors") for r in rs]}
        agg["dm_eps"][n] = [r["full"]["dm"].get("info", {}).get("eps") for r in rs]
        agg["wall_s"][n] = [r["wall_s"] for r in rs]
    return agg


def loglog_slope(ns, ts) -> float | None:
    x, y = np.log(np.asarray(ns, float)), np.log(np.asarray(ts, float))
    return float(np.polyfit(x, y, 1)[0]) if len(x) >= 2 else None


def scaling(agg: dict) -> dict:
    out = {}
    for part, key in (("full", "fit_s"), ("full", "total_s"), ("small", "time_s")):
        for m in METHODS:
            d = agg[part][m][key]
            ns = [n for n in agg["n"] if d[n]["mean"] is not None]
            ts = [d[n]["mean"] for n in ns]
            big = [i for i, n in enumerate(ns) if n >= 2000]
            out[f"{part}_{key}_{m}"] = {"slope_all_n": loglog_slope(ns, ts),
                                        "slope_n_ge_2000": loglog_slope([ns[i] for i in big], [ts[i] for i in big]),
                                        "mean_s": dict(zip(ns, ts))}
    return out


def thresholds(agg: dict) -> dict:
    """Where does each method stop recovering omega? Per n: does every seed / the seed mean pass R2_PASS?"""
    out = {}
    crits = [(m, "omega_knn") for m in METHODS] + [("isomap", "omega_linear")]
    for m, key in crits:
        d = agg["full"][m][key]
        per_n = {n: {"min": d[n]["min"], "mean": d[n]["mean"],
                     "all_seeds_pass": d[n]["min"] is not None and d[n]["min"] >= R2_PASS and d[n]["n_ok"] == len(d[n]["values"]),
                     "mean_pass": d[n]["mean"] is not None and d[n]["mean"] >= R2_PASS} for n in agg["n"]}
        ns = agg["n"]
        # smallest tested n from which EVERY larger tested n passes for every seed
        n_from = None
        for i, n in enumerate(ns):
            if all(per_n[nn]["all_seeds_pass"] for nn in ns[i:]):
                n_from = n
                break
        fails = [n for n in ns if not per_n[n]["all_seeds_pass"]]
        out[f"{m}_{key}"] = {"threshold": R2_PASS, "per_n": per_n, "passes_for_all_n_from": n_from,
                             "largest_failing_n": max(fails) if fails else None}
    return out


# --- figures ----------------------------------------------------------------------------------
def _series(agg, part, m, key):
    d = agg[part][m][key]
    ns = [n for n in agg["n"] if d[n]["mean"] is not None]
    return (np.array(ns, float), np.array([d[n]["mean"] for n in ns]), np.array([d[n]["min"] for n in ns]),
            np.array([d[n]["max"] for n in ns]))


def _band_plot(ax, agg, part, key, methods=METHODS, label_suffix=""):
    for m in methods:
        x, mu, lo, hi = _series(agg, part, m, key)
        if not len(x):
            continue
        ax.fill_between(x, lo, hi, color=COLOR[m], alpha=0.18, lw=0)
        ax.plot(x, mu, "-", marker=MARKER[m], ms=6, lw=2, color=COLOR[m], label=LABEL[m] + label_suffix,
                mec="white", mew=1)
    ax.set_xscale("log")
    ax.set_xticks(agg["n"])
    ax.set_xticklabels([str(n) for n in agg["n"]])
    ax.minorticks_off()
    ax.set_xlabel("number of training frame pairs n (log scale)")


def _hline(ax, y, text, color=REF, loc="left", va="top", x=None):
    """Dashed reference line with a small label (white backing so data never hides it)."""
    ax.axhline(y, color=color, ls="--", lw=1.2, zorder=0)
    x = {"right": 0.99, "left": 0.01, "center": 0.5}[loc] if x is None else x
    ax.text(x, y, text, transform=ax.get_yaxis_transform(), ha=loc, va=va, fontsize=8, color=color,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0), zorder=1)


def _zoom_note(ax):
    """Say plainly that a y-axis does not start at 0 (small differences look large)."""
    lo = ax.get_ylim()[0]
    ax.text(0.98, 0.03, f"y-axis zoomed: starts at {lo:.3f}, not 0", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=8, color="#c92a2a", bbox=dict(fc="white", ec="#c92a2a", lw=0.8, pad=2.0))


def seed_note(agg) -> str:
    big = agg["seeds"].get(N_BIG, [])
    return (f"lines = mean over seeds 0-2 (n = 8000: {len(big)} seed{'s' if len(big) != 1 else ''}), "
            "shaded band = min-max over seeds")


def omega_reference(runs) -> float | None:
    for r in runs:
        for m in METHODS:
            if r["small"][m].get("omega_reference") is not None:
                return r["small"][m]["omega_reference"]
    return None


def fig_recovery(runs: list[dict], path: Path):
    agg = aggregate(runs)
    sc = scaling(agg)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.6))

    ax = axes[0, 0]
    _band_plot(ax, agg, "full", "omega_linear")
    _hline(ax, R2_PASS, f"threshold {R2_PASS}", loc="center")
    _hline(ax, 1.0, "perfect = 1", color=MUTED)
    ax.set_ylabel(r"cross-validated $R^2$ of $\omega$ (linear fit)")
    ax.set_title(r"(a) Is $\omega$ a LINEAR function of the 3 coordinates?" "\n"
                 "above the dashed line = yes (what linear DMD needs)", fontsize=11)
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.5), frameon=False)
    eps_n = {n: np.mean([e for e in agg["dm_eps"][n] if e is not None]) for n in agg["n"]}
    ax.text(0.04, 0.13, "diffusion-map jump at n = 8000 tracks the ABSOLUTE $\\varepsilon$:\n"
            "rule-B $\\varepsilon$ = " + " / ".join(f"{eps_n[n]:.1f}" for n in agg["n"])
            + f" (n = {agg['n'][0]} ... {agg['n'][-1]})\n"
            f"reaches the useful window $\\varepsilon \\approx$ {EPS_WINDOW[0]}-{EPS_WINDOW[1]} only at large n",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, color=INK,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))

    ax = axes[0, 1]
    _band_plot(ax, agg, "full", "omega_knn")
    _hline(ax, R2_PASS, f"threshold {R2_PASS}", loc="center")
    _hline(ax, 1.0, "perfect = 1", color=MUTED)
    ax.set_ylabel(r"cross-validated $R^2$ of $\omega$ (kNN, k = 10)")
    ax.set_title(r"(b) Is $\omega$ recoverable AT ALL from the 3 coordinates?" "\n"
                 "above the dashed line = method recovers the velocity", fontsize=11)

    ax = axes[0, 2]
    _band_plot(ax, agg, "full", "theta_knn")
    _hline(ax, 1.0, "perfect = 1", color=MUTED)
    ax.set_ylabel(r"cross-validated $R^2$ of $\theta$ (kNN; mean of sin, cos)")
    ax.set_title(r"(c) Angle $\theta$ (kNN read-out)" "\n" "closer to 1 = better", fontsize=11)
    _zoom_note(ax)

    ax = axes[1, 0]
    _band_plot(ax, agg, "full", "trustworthiness")
    _hline(ax, 1.0, "perfect = 1 (no false neighbors)", color=MUTED)
    ax.set_ylabel("trustworthiness (k = 10)")
    ax.set_title("(d) Trustworthiness of the 3-D embedding\n"
                 "1 = embedding neighbors are true neighbors in pixel space", fontsize=11)
    _zoom_note(ax)

    ax = axes[1, 1]
    _band_plot(ax, agg, "small", "err_pct")
    ref = omega_reference(runs)
    ax.axhline(0.0, color=REF, ls="--", lw=1.2, zorder=0)
    w0 = rb.W0
    ax.text(0.02, 0.03, f"dashed green 0 = exact A$^2$-weighted frequency {ref:.4f} rad/s\n"
            f"(for scale: the small-angle $\\omega_0$ = {w0:.4f} would read {100 * (w0 / ref - 1):+.2f} %)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=INK,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.3 * (hi - lo), hi)
    ax.set_ylabel("DMD frequency error (%)")
    ax.set_title("(e) Small-angle pendulum: dominant Hankel-DMD frequency\n"
                 "(d = 2, q = 20 delays) vs exact; 0 = perfect", fontsize=11)

    ax = axes[1, 2]
    for m in METHODS:
        x, mu, lo, hi = _series(agg, "full", m, "fit_s")
        s = sc[f"full_fit_s_{m}"]
        ax.fill_between(x, lo, hi, color=COLOR[m], alpha=0.18, lw=0)
        fmt = lambda v: "n/a" if v is None else f"{v:.2f}"   # noqa: E731
        ax.plot(x, mu, "-", marker=MARKER[m], ms=6, lw=2, color=COLOR[m], mec="white", mew=1,
                label=f"{LABEL[m]}: slope {fmt(s['slope_n_ge_2000'])} (n $\\geq$ 2000), {fmt(s['slope_all_n'])} (all n)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(agg["n"])
    ax.set_xticklabels([str(n) for n in agg["n"]])
    ax.minorticks_off()
    # reference slopes, drawn from n = 1000 below the data
    x0 = np.array([1000.0, float(max(agg["n"]))])
    t1000 = [agg["full"][m]["fit_s"].get(1000, {}).get("mean") for m in METHODS]
    y0 = 0.35 * min([t for t in t1000 if t] or [1.0])
    for p, ls in ((1, (0, (1, 1))), (2, ":"), (3, "-.")):
        ax.plot(x0, y0 * (x0 / x0[0]) ** p, ls=ls, color=MUTED, lw=1)
        ax.text(x0[1] * 1.05, y0 * (x0[1] / x0[0]) ** p, f"$\\propto n^{p}$", color=MUTED, fontsize=9,
                va="center", clip_on=False)
    ax.set_xlabel("number of training frame pairs n (log scale)")
    ax.set_ylabel("embedding fit time (s, log scale)")
    ax.set_title("(f) Cost: fit time vs n (3 BLAS threads, shared machine)\n"
                 "slope = exponent of a power-law fit", fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=8)

    fig.suptitle("Sweep B: sample size n. Single pendulum (lag 8, 32 x 32 frames), each method at its "
                 "Phase 2-3 settings\n" + seed_note(agg), fontsize=13, y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_dimension_structure(runs: list[dict], path: Path, diagnostics: dict | None = None):
    agg = aggregate(runs)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1.15, 0.85, 1.2]})

    ax = axes[0]
    est = (("twonn", "TwoNN", "#7048e8", "D", "-"), ("mle_10", "MLE (Levina-Bickel), k = 10", "#0c8599", "o", "-"),
           ("mle_5", "MLE, k = 5", "#0c8599", "", ":"), ("mle_20", "MLE, k = 20", "#0c8599", "", "--"))
    for key, lab, col, mk, ls in est:
        d = agg["dimension"][key]
        ns = np.array(agg["n"], float)
        mu = np.array([d[n]["mean"] for n in agg["n"]])
        lo = np.array([d[n]["min"] for n in agg["n"]])
        hi = np.array([d[n]["max"] for n in agg["n"]])
        main = bool(mk)
        if main:
            ax.fill_between(ns, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(ns, mu, ls, marker=mk or None, ms=6, lw=2 if main else 1.2, color=col, label=lab,
                mec="white", mew=1, alpha=1 if main else 0.8)
    _hline(ax, 2.0, r"true dimension = 2 (state $(\theta, \omega)$)", loc="left")
    ax.set_xscale("log")
    ax.set_xticks(agg["n"])
    ax.set_xticklabels([str(n) for n in agg["n"]])
    ax.minorticks_off()
    ax.set_xlabel("number of training frame pairs n (log scale)")
    ax.set_ylabel("estimated intrinsic dimension")
    ax.set_title("(a) Intrinsic dimension of the n frame pairs\ncloser to the dashed line = better", fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=8)

    ax = axes[1]
    for r in runs:
        c = r["full"]["isomap"].get("knn_graph_components")
        if c is None:
            continue
        ax.plot(r["n"] * (1 + 0.06 * (r["seed"] - 1)), c, MARKER["isomap"], color=COLOR["isomap"], ms=7,
                mec="white", mew=1)
    ax.axhline(1, color=REF, ls="--", lw=1.2, zorder=0)
    ax.text(0.99, 1, "1 = connected (good)", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=8, color=REF)
    ax.set_xscale("log")
    ax.set_xticks(agg["n"])
    ax.set_xticklabels([str(n) for n in agg["n"]])
    ax.minorticks_off()
    cmax = max([c for v in agg["isomap_graph_components"].values() for c in v if c is not None] + [1])
    ax.set_ylim(0, cmax + 1)
    ax.set_yticks(range(0, cmax + 2))
    ax.set_xlabel("number of training frame pairs n (log scale)")
    ax.set_ylabel("connected components of the kNN graph")
    ax.set_title("(b) Isomap neighbor graph (k = 5)\none dot per seed", fontsize=11)
    if diagnostics:
        notes = [f"n = {p['n']}, seed {p['seed']}: {p['isomap']['component_sizes'][1]}-point island cut off"
                 for p in diagnostics["points"] if p["isomap"].get("graph_components", 1) > 1]
        if notes:
            ax.text(0.03, 0.97, "\n".join(notes) + "\n(scikit-learn joins the pieces by their\nshortest edges; "
                    "R$^2$ stays > 0.99)", transform=ax.transAxes, ha="left", va="top", fontsize=8, color=INK,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))

    ax = axes[2]
    # which diffusion-map eigenvectors are chosen (full pendulum, d = 3), one column per (n, seed)
    cols, labels = [], []
    for n in agg["n"]:
        for s, sel in zip(agg["seeds"][n], agg["dm_selected_eigenvectors"][n]["full_d3"]):
            cols.append(sel or [])
            labels.append((n, s))
    kmax = max([k for c in cols for k in c] + [6]) + 1
    by_key = {(r["n"], r["seed"]): r for r in runs}
    for i, sel in enumerate(cols):
        ax.scatter([i] * (kmax - 1), range(1, kmax), s=30, facecolors="none", edgecolors="#dee2e6", lw=1)
        ax.scatter([i] * len(sel), sel, s=60, color=COLOR["dm"], edgecolors="white", lw=1, zorder=3)
        w = by_key[labels[i]]["full"]["dm"].get("omega_knn")
        ax.text(i, 0.05, "fail" if w is None else f"{w:.2f}", ha="center", va="center", fontsize=8,
                color=INK if (w is not None and w >= R2_PASS) else "#c92a2a")
    starts = [i for i, (n, s) in enumerate(labels) if i == 0 or labels[i - 1][0] != n]
    for i in starts[1:]:
        ax.axvline(i - 0.5, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([f"s{s}" for _, s in labels], fontsize=8)
    for i0, n in zip(starts, agg["n"]):
        i1 = i0 + len(agg["seeds"][n]) - 1
        ax.text(0.5 * (i0 + i1), kmax - 0.1, f"n = {n}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(-0.4, kmax + 0.6)
    ax.axhline(0.5, color=MUTED, lw=0.8)
    ax.set_yticks([0.05] + list(range(1, kmax)))
    ax.set_yticklabels([r"kNN $R^2(\omega)$"] + [f"$\\psi_{{{k}}}$" for k in range(1, kmax)])
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.grid(False)
    ax.set_xlabel("seed (columns grouped by n)")
    ax.set_ylabel("diffusion-map eigenvector")
    ax.set_title("(c) Diffusion-map coordinates chosen (largest Dsilva $r_k$, d = 3)\n"
                 "filled = selected (Phase 2: $\\psi_1, \\psi_2, \\psi_5$); bottom row: kNN $R^2(\\omega)$ "
                 "on the n fitted pairs, red < 0.9", fontsize=10.5)

    fig.suptitle("Sweep B: sample size n. Dimension estimates and graph / eigenvector structure "
                 "(single pendulum, lag 8)", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_runs(summary: dict) -> list[dict]:
    """runs from a JSON summary, with the MLE dict keys turned back into ints (JSON made them strings)."""
    runs = summary["runs"]
    for r in runs:
        r["dimension"]["mle"] = {int(k): v for k, v in r["dimension"]["mle"].items()}
    return runs


def make_figures(runs: list[dict], diagnostics: dict | None = None):
    """The figures, recomputed from the per-(n, seed) records (the same numbers as summary.json)."""
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    plotting.set_style()
    fig_recovery(runs, OUT_FIG / "sweep_n_recovery.png")
    fig_dimension_structure(runs, OUT_FIG / "sweep_n_dimension_structure.png", diagnostics)
    if diagnostics:
        fig_readout_control(runs, diagnostics, OUT_FIG / "sweep_n_readout_control.png")
    print(f"figures written to {OUT_FIG.relative_to(REPO)}", flush=True)


# --- diagnostic: read-out density vs embedding quality ----------------------------------------
DIAG_N_VAL = 4000        # fixed held-out set: pairs from the VALIDATION clips (never in any fitting set)
DIAG_K_MAX = 12          # diffusion-map eigenvectors psi_1 .. psi_12 examined


def run_diagnostics(frames, runs: list[dict]) -> dict:
    """Refit each (n, seed) embedding and score it on ONE fixed set of 4000 validation pairs.

    The main sweep's R^2 is cross-validated on the n fitted pairs themselves, so at small n the kNN
    read-out (k = 10) also has fewer, sparser points to work with. Here every embedding, whatever its n,
    is read out on the same 4000 out-of-sample pairs (5-fold CV among them), which separates "the
    embedding lost omega" from "the read-out had too few points". For the diffusion map it also records
    r_k for psi_1..psi_12 and, for each k >= 3, the kNN R^2 of omega from (psi_1, psi_2, psi_k), on the
    fitted pairs and on the validation pairs (Nystrom), i.e. which eigenvector actually carries omega.
    """
    from src import diffusion_maps as dmap
    from src import evaluate
    from src.preprocess import build_pairs, sample_pair_index, states_mid

    t0 = time.time()
    vidx = sample_pair_index(rb.FULL, DIAG_N_VAL, subset="val", seed=0)
    X_val = build_pairs(frames, vidx, rb.LAG).astype(np.float64)
    T_val, labels = evaluate.state_targets(rb.FULL, states_mid(rb.FULL, vidx, rb.LAG))
    out = {"description": run_diagnostics.__doc__.strip(), "n_val": int(len(vidx)),
           "val_set": "sample_pair_index(single_pendulum, 4000, subset='val', split_seed=1, seed=0)",
           "points": []}
    pts = sorted({(r["n"], r["seed"]) for r in runs})
    for n, seed in pts:
        X, index = rb.pair_set(rb.FULL, frames, n, seed)
        T, _ = evaluate.state_targets(rb.FULL, states_mid(rb.FULL, index, rb.LAG))
        rec = {"n": n, "seed": seed}
        for m in METHODS:
            t = time.time()
            e = rb.fit_embedder(m, rb.D_FULL, X)
            r = evaluate.r2_scores(e.transform(X_val), T_val, labels, n_neighbors=10, seed=settings.SEED)
            res = {"omega_knn_val": r["knn"]["omega"], "omega_linear_val": r["linear"]["omega"],
                   "theta_knn_val": 0.5 * (r["knn"]["sin theta"] + r["knn"]["cos theta"]),
                   "theta_linear_val": 0.5 * (r["linear"]["sin theta"] + r["linear"]["cos theta"])}
            if m == "isomap":
                # same graph as src.embeddings.knn_graph_components; sizes + states of any cut-off points
                from scipy.sparse.csgraph import connected_components
                from sklearn.neighbors import kneighbors_graph
                nc, lab = connected_components(kneighbors_graph(X, n_neighbors=e.k, mode="connectivity"),
                                               directed=False)
                sizes = np.bincount(lab)
                res["graph_components"] = int(nc)
                res["component_sizes"] = sorted(sizes.tolist(), reverse=True)
                if nc > 1:
                    S = states_mid(rb.FULL, index, rb.LAG)
                    small = np.flatnonzero(lab != np.argmax(sizes))
                    res["cut_off_points"] = [{"clip": int(index[i, 0]), "k": int(index[i, 1]),
                                              "theta_wrapped": float(np.angle(np.exp(1j * S[i, 0]))),
                                              "omega": float(S[i, 1])} for i in small[:20]]
            if m == "dm":
                K = min(DIAG_K_MAX, e.dm["psi"].shape[1] - 1)
                psi_tr = e.dm["psi"][:, 1:K + 1]
                psi_val = dmap.nystrom(e.dm, e.X_train, X_val)[:, 1:K + 1]
                res.update({"selected_eigenvectors": (e.selected + 1).tolist(), "r_k": e.r[:K].tolist(),
                            "lambda_k": e.dm["lam"][1:K + 1].tolist(), "eps": e.dm["eps"],
                            "omega_knn_psi12k_fitted": {}, "omega_knn_psi12k_val": {}, "omega_linear_psi12k_val": {},
                            "omega_corr_psik_val": {}})
                for k in range(3, K + 1):
                    cols = [0, 1, k - 1]
                    res["omega_knn_psi12k_fitted"][k] = evaluate.r2_scores(psi_tr[:, cols], T, labels)["knn"]["omega"]
                    rv = evaluate.r2_scores(psi_val[:, cols], T_val, labels)
                    res["omega_knn_psi12k_val"][k] = rv["knn"]["omega"]
                    res["omega_linear_psi12k_val"][k] = rv["linear"]["omega"]
                    # Pearson correlation of psi_k alone with omega (held-out pairs)
                    res["omega_corr_psik_val"][k] = float(np.corrcoef(psi_val[:, k - 1], T_val[:, labels.index("omega")])[0, 1])
            res["time_s"] = time.time() - t
            rec[m] = res
            del e
            gc.collect()
        out["points"].append(rec)
        print(f"  [diag n={n} s={seed}] omega kNN R2 on validation pairs: "
              + ", ".join(f"{m} {rec[m]['omega_knn_val']:.3f}" for m in METHODS)
              + f"; Isomap linear {rec['isomap']['omega_linear_val']:.3f}; DM r_k top: "
              + f"{rec['dm']['selected_eigenvectors']}, (psi1, psi2, psi_k) best k on val = "
              + f"{max(rec['dm']['omega_knn_psi12k_val'], key=rec['dm']['omega_knn_psi12k_val'].get)}", flush=True)
    out["runtime_s"] = time.time() - t0
    return out


GUARD_KEYS_FULL = ("theta_linear", "theta_knn", "omega_linear", "omega_knn", "trustworthiness")


def dm_guard_rerun(frames, frames_small, summary: dict) -> dict:
    """Rerun the diffusion-map part of every (n, seed) point with the guarded coordinate picker.

    src.embedders.DiffusionMapEmbedder now selects with dmap.select_coordinates_guarded (skips eigenvectors
    with localization > 30, caps r_k at 1). Only the selection step changed, so a point whose selection is
    unchanged must reproduce its old numbers exactly; that is checked here. Points whose selection (or any
    number) changed get the new values, and the old ones are kept under run["dm_before_guard"]. Unchanged
    points keep their old record (including the original timings) plus the new guard_info.
    """
    runs = summary["runs"]
    rep = {"description": dm_guard_rerun.__doc__.strip(), "points": []}
    for r in sorted(runs, key=lambda r: (r["n"], r["seed"])):
        n, seed = r["n"], r["seed"]
        t = time.time()
        nf = rb.full_pendulum_metrics(frames, n=n, seed=seed, methods=("dm",))["dm"]
        nf["total_s"] = time.time() - t
        out = rb.small_angle_frequency(frames_small, n=n, seed=seed, methods=("dm",))
        ns_ = out["dm"]
        ns_["omega_reference"] = out["omega_reference"]
        of, os_ = r["full"]["dm"], r["small"]["dm"]
        sel = {"full_before": of["info"]["selected_eigenvectors"], "full_after": nf["info"]["selected_eigenvectors"],
               "small_before": os_["info"]["selected_eigenvectors"], "small_after": ns_["info"]["selected_eigenvectors"]}
        dev_full = max(abs(nf[k] - of[k]) for k in GUARD_KEYS_FULL)
        if (ns_["omega"] is None) != (os_["omega"] is None):
            dev_small = float("inf")
        else:
            dev_small = 0.0 if ns_["omega"] is None else abs(ns_["omega"] - os_["omega"])
        changed = sel["full_before"] != sel["full_after"] or sel["small_before"] != sel["small_after"]
        identical = (not changed) and dev_full == 0.0 and dev_small == 0.0
        if identical:
            for old, new in ((of, nf), (os_, ns_)):
                old["info"]["guard"] = new["info"]["guard"]
                old["info"]["guard_info"] = new["info"]["guard_info"]
        else:
            r["dm_before_guard"] = {"full": of, "small": os_}
            r["full"]["dm"], r["small"]["dm"] = nf, ns_
        row = {"n": n, "seed": seed, **sel, "selection_changed": changed, "numbers_identical": identical,
               "max_abs_dev_full_r2_trust": dev_full, "abs_dev_small_omega": dev_small,
               "guard_info_full": nf["info"]["guard_info"], "guard_info_small": ns_["info"]["guard_info"]}
        rep["points"].append(row)
        print(f"  [guard n={n} s={seed}] full {sel['full_before']} -> {sel['full_after']}, small "
              f"{sel['small_before']} -> {sel['small_after']}; identical {identical} (dev full {dev_full:.1e}, "
              f"small {dev_small:.1e}); max localization of selected {max(nf['info']['guard_info']['localization_selected']):.2f}"
              f" / {max(ns_['info']['guard_info']['localization_selected']):.2f}", flush=True)
        gc.collect()
    rep["any_selection_changed"] = any(p["selection_changed"] for p in rep["points"])
    rep["all_numbers_identical"] = all(p["numbers_identical"] for p in rep["points"])
    return rep


def eps_swap_check(frames, runs: list[dict]) -> dict:
    """Is the diffusion map's jump in linear R^2(omega) at n = 8000 caused by n or by the smaller rule-B eps?

    Rule B ties eps to n (median squared distance to the 10th neighbor shrinks as n grows), so the n sweep
    changes both. Swap them for seed 0: n = 4000 with the eps rule B gives at n = 8000, and n = 8000 with
    the eps rule B gives at n = 4000 (through eps_scale; everything else as in the sweep).
    """
    eps = {r["n"]: r["full"]["dm"]["info"]["eps"] for r in runs if r["seed"] == 0}
    lo_n, hi_n = BASE_N, N_BIG
    out = {"description": eps_swap_check.__doc__.strip(), "rule_b_eps_seed0": eps, "cases": []}
    for n, target in ((lo_n, hi_n), (hi_n, lo_n)):
        scale = eps[target] / eps[n]
        t = time.time()
        r = rb.full_pendulum_metrics(frames, n=n, seed=0, methods=("dm",), emb_kw={"dm": {"eps_scale": scale}},
                                     trust=False)["dm"]
        case = {"n": n, "eps_of_n": target, "eps_scale": scale, "eps": r["info"]["eps"],
                "omega_linear": r["omega_linear"], "omega_knn": r["omega_knn"], "theta_knn": r["theta_knn"],
                "selected_eigenvectors": r["info"]["selected_eigenvectors"], "r_selected": r["info"]["r_selected"],
                "time_s": time.time() - t}
        out["cases"].append(case)
        print(f"  [eps swap] n = {n} with eps of n = {target} (eps {case['eps']:.3f}, x{scale:.3f}): "
              f"omega R2 lin {case['omega_linear']:.3f} kNN {case['omega_knn']:.3f}, eigenvectors "
              f"{case['selected_eigenvectors']} ({case['time_s']:.0f} s)", flush=True)
        gc.collect()
    return out


def _diag_series(diag, m, key, ns):
    mu, lo, hi = [], [], []
    for n in ns:
        v = [p[m][key] for p in diag["points"] if p["n"] == n]
        mu.append(np.mean(v))
        lo.append(np.min(v))
        hi.append(np.max(v))
    return np.array(mu), np.array(lo), np.array(hi)


def fig_readout_control(runs: list[dict], diag: dict, path: Path):
    agg = aggregate(runs)
    ns = agg["n"]
    x = np.array(ns, float)
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), gridspec_kw={"width_ratios": [1, 1, 1.45]})
    for ax, key_main, key_val, ylab, title in (
            (axes[0], "omega_knn", "omega_knn_val", r"$R^2$ of $\omega$ (kNN, k = 10)",
             r"(a) kNN $R^2$ of $\omega$: read out on the n fitted pairs (solid)" "\n"
             "vs on a FIXED set of 4000 held-out pairs (dashed)"),
            (axes[1], "omega_linear", "omega_linear_val", r"$R^2$ of $\omega$ (linear fit)",
             r"(b) Linear $R^2$ of $\omega$, same two read-outs" "\n" "above the dashed green line = passes 0.9")):
        for m in METHODS:
            _, mu, lo, hi = _series(agg, "full", m, key_main)
            ax.fill_between(x, lo, hi, color=COLOR[m], alpha=0.12, lw=0)
            ax.plot(x, mu, "-", marker=MARKER[m], ms=6, lw=2, color=COLOR[m], mec="white", mew=1,
                    label=f"{LABEL[m]}, n fitted pairs")
            mu, lo, hi = _diag_series(diag, m, key_val, ns)
            ax.fill_between(x, lo, hi, color=COLOR[m], alpha=0.12, lw=0)
            ax.plot(x, mu, "--", marker=MARKER[m], ms=6, lw=1.6, color=COLOR[m], mfc="white", mec=COLOR[m],
                    label=f"{LABEL[m]}, 4000 held-out pairs")
        _hline(ax, R2_PASS, f"threshold {R2_PASS}", loc="left", va="bottom", x=0.3)
        _hline(ax, 1.0, "perfect = 1", color=MUTED)
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.minorticks_off()
        ax.set_xlabel("n pairs used to FIT the embedding (log scale)")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=11)
    axes[0].legend(loc="lower right", frameon=False, fontsize=7.5, ncol=1)

    # (c) which eigenvector carries omega: kNN R^2 of omega from (psi_1, psi_2, psi_k) on the held-out pairs
    ax = axes[2]
    pts = sorted(diag["points"], key=lambda p: (p["n"], p["seed"]))
    ks = sorted(int(k) for k in pts[0]["dm"]["omega_knn_psi12k_val"])
    M = np.array([[p["dm"]["omega_knn_psi12k_val"][k if k in p["dm"]["omega_knn_psi12k_val"] else str(k)]
                   for p in pts] for k in ks])
    im = ax.imshow(M, origin="lower", aspect="auto", cmap="Oranges", vmin=0, vmax=1,
                   extent=(-0.5, len(pts) - 0.5, ks[0] - 0.5, ks[-1] + 0.5))
    for j, p in enumerate(pts):
        for i, k in enumerate(ks):
            v = M[i, j]
            ax.text(j, k, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v > 0.6 else INK)
        third = [s for s in p["dm"]["selected_eigenvectors"] if s not in (1, 2)]
        for s in third:
            ax.add_patch(plt.Rectangle((j - 0.5, s - 0.5), 1, 1, fill=False, ec="#1c7ed6", lw=2.2))
    starts = [j for j, p in enumerate(pts) if j == 0 or pts[j - 1]["n"] != p["n"]]
    for j in starts[1:]:
        ax.axvline(j - 0.5, color="white", lw=2.5)
    ax.set_xticks(range(len(pts)))
    ax.set_xticklabels([f"{p['n']}\ns{p['seed']}" for p in pts], fontsize=7.5)
    ax.set_yticks(ks)
    ax.set_yticklabels([f"$\\psi_{{{k}}}$" for k in ks])
    ax.grid(False)
    ax.set_xlabel("n (top) and seed (bottom)")
    ax.set_ylabel(r"third coordinate $\psi_k$ (with $\psi_1, \psi_2$)")
    ax.set_title(r"(c) Diffusion map: which eigenvector carries $\omega$?" "\n"
                 r"kNN $R^2(\omega)$ from $(\psi_1, \psi_2, \psi_k)$ on held-out pairs; blue box = chosen by $r_k$",
                 fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label=r"kNN $R^2$ of $\omega$")

    fig.suptitle("Sweep B diagnostic: is the small-n drop in the embedding itself, or in the read-out?\n"
                 "dashed = embedding fitted on n pairs, scored on the same 4000 validation-clip pairs for every n",
                 fontsize=13, y=1.03)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- main ---------------------------------------------------------------------------------------
def write_summary(runs, baseline, t_start, complete: bool, notes: dict, prior_s: float = 0.0) -> dict:
    agg = aggregate(runs)
    summary = {
        "description": "Phase 4 sweep B: sample size n (single pendulum, lag 8; small-angle DMD frequency test)",
        "complete": complete,
        "settings": {"n_grid": NS, "seeds": SEEDS, "n_big": N_BIG, "big_second_seed_max_s": BIG_SECOND_SEED_MAX_S,
                     "lag": rb.LAG, "res": settings.RES, "d_full": rb.D_FULL, "d_small": rb.D_SMALL,
                     "isomap_k": rb.ISOMAP_K, "dm_bandwidth": "rule B (median sq. distance to 10th NN)",
                     "dm_selection": "top Dsilva r_k", "q": rb.Q, "rank": "Gavish-Donoho",
                     "r2_threshold": R2_PASS, "blas_threads": BLAS_THREADS,
                     "evaluation": "one call per method (methods=(m,)); dims from a methods=() call"},
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__,
                     "machine": platform.machine()},
        "baseline_check": baseline,
        "notes": {**notes, "interpretation": INTERPRETATION},
        "aggregate": agg,
        "scaling": scaling(agg) if len(agg["n"]) >= 2 else None,
        "thresholds": thresholds(agg),
        "runs": runs,
        "runtime_s": prior_s + (time.time() - t_start),
        "peak_rss_gb": peak_rss_gb(),
    }
    summary = to_json(summary)
    SUMMARY.write_text(json.dumps(summary, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="continue a partial results/phase4/sweep_n/summary.json")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figures from summary.json")
    ap.add_argument("--diagnostics", action="store_true",
                    help="after the sweep: score every (n, seed) embedding on 4000 held-out pairs (see run_diagnostics)")
    ap.add_argument("--dm-guard", action="store_true",
                    help="rerun the diffusion-map part with the guarded coordinate picker (dm_guard_rerun)")
    ap.add_argument("--eps-check", action="store_true",
                    help="after the sweep: swap rule-B eps between n = 4000 and 8000 for the diffusion map (eps_swap_check)")
    args = ap.parse_args()
    _limits = threadpool_limits(limits=BLAS_THREADS)  # noqa: F841  (kept alive for the whole run)
    OUT_RES.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        old = json.loads(SUMMARY.read_text())
        old.setdefault("notes", {})["interpretation"] = INTERPRETATION
        SUMMARY.write_text(json.dumps(old, indent=1))
        make_figures(load_runs(old), old.get("diagnostics"))
        return

    if args.dm_guard:
        t0 = time.time()
        old = json.loads(SUMMARY.read_text())
        frames = load_processed_frames(settings.PENDULUM, settings.RES)
        frames_small = load_processed_frames(settings.PENDULUM_SMALL, settings.RES)
        runs = load_runs(old)
        rep = dm_guard_rerun(frames, frames_small, old)
        # epsilon-swap check (diffusion map only): rerun with the guard, keep the old one if anything differs
        if "eps_swap_check" in old:
            new_eps = to_json(eps_swap_check(frames, runs))
            same = all(a["selected_eigenvectors"] == b["selected_eigenvectors"] and a["omega_linear"] == b["omega_linear"]
                       and a["omega_knn"] == b["omega_knn"] for a, b in zip(old["eps_swap_check"]["cases"], new_eps["cases"]))
            rep["eps_swap_identical"] = bool(same)
            if not same:
                old["eps_swap_check_before_guard"] = old["eps_swap_check"]
                old["eps_swap_check"] = new_eps
        # held-out diagnostic: its diffusion-map fits are the same fits as the main sweep's full-pendulum
        # ones (same pairs, d = 3), so it only needs a rerun if one of those selections changed
        full_changed = [p for p in rep["points"] if p["full_before"] != p["full_after"]]
        rep["diagnostics_rerun"] = bool(full_changed)
        if full_changed and "diagnostics" in old:
            old["diagnostics_before_guard"] = old["diagnostics"]
            old["diagnostics"] = to_json(run_diagnostics(frames, runs))
        rep["runtime_s"] = time.time() - t0
        old["dm_guard_check"] = to_json(rep)
        agg = aggregate(runs)
        old["aggregate"], old["scaling"], old["thresholds"] = to_json(agg), to_json(scaling(agg)), to_json(thresholds(agg))
        old["runs"] = to_json(runs)
        SUMMARY.write_text(json.dumps(old, indent=1))
        make_figures(load_runs(json.loads(SUMMARY.read_text())), old.get("diagnostics"))
        print(f"guard rerun done in {rep['runtime_s']:.0f} s; any selection changed: {rep['any_selection_changed']}; "
              f"all numbers identical: {rep['all_numbers_identical']}", flush=True)
        return

    if args.eps_check:
        old = json.loads(SUMMARY.read_text())
        frames = load_processed_frames(settings.PENDULUM, settings.RES)
        old["eps_swap_check"] = to_json(eps_swap_check(frames, load_runs(old)))
        SUMMARY.write_text(json.dumps(old, indent=1))
        return

    if args.diagnostics:
        old = json.loads(SUMMARY.read_text())
        if not old.get("complete"):
            raise SystemExit("run the sweep to completion first")
        frames = load_processed_frames(settings.PENDULUM, settings.RES)
        runs = load_runs(old)
        print(f"diagnostics on {len(runs)} (n, seed) points", flush=True)
        old["diagnostics"] = to_json(run_diagnostics(frames, runs))
        SUMMARY.write_text(json.dumps(old, indent=1))
        make_figures(runs, old["diagnostics"])
        print(f"diagnostics done in {old['diagnostics']['runtime_s']:.0f} s", flush=True)
        return

    t_start = time.time()
    runs, baseline, notes, prior_s = [], None, {}, 0.0
    if args.resume and SUMMARY.exists():
        old = json.loads(SUMMARY.read_text())
        runs, baseline, notes, prior_s = load_runs(old), old["baseline_check"], old.get("notes", {}), old["runtime_s"]
        print(f"resuming: {len(runs)} points already done", flush=True)
    done = {(r["n"], r["seed"]) for r in runs}

    frames = load_processed_frames(settings.PENDULUM, settings.RES)
    frames_small = load_processed_frames(settings.PENDULUM_SMALL, settings.RES)
    print(f"frames {frames.shape}, small-angle frames {frames_small.shape}", flush=True)

    def do(n, seed):
        if (n, seed) in done:
            return next(r for r in runs if r["n"] == n and r["seed"] == seed)
        print(f"=== n = {n}, seed = {seed} ===", flush=True)
        rec = run_point(frames, frames_small, n, seed)
        runs.append(rec)
        done.add((n, seed))
        print(f"=== n = {n}, seed = {seed} done in {rec['wall_s']:.0f} s (peak RSS so far "
              f"{rec['peak_rss_gb_so_far']:.2f} GB; elapsed {prior_s + time.time() - t_start:.0f} s) ===", flush=True)
        write_summary(runs, baseline, t_start, False, notes, prior_s)
        return rec

    # 1. baseline first; stop if it does not reproduce Phases 1-3
    rec = do(BASE_N, BASE_SEED)
    if baseline is None:
        baseline = baseline_check(rec)
        write_summary(runs, baseline, t_start, False, notes, prior_s)
    print(f"baseline check vs Phases 1-3: {'OK' if baseline['ok'] else 'FAILED'} "
          f"(max abs deviation {baseline['max_abs_dev']:.2e})", flush=True)
    if not baseline["ok"]:
        for row in baseline["rows"]:
            if not row["ok"]:
                print("  mismatch:", row, flush=True)
        raise SystemExit("baseline does not reproduce Phases 1-3; stopping (see summary.json)")

    # 2. n <= 4000, seeds 0-2
    for n in [n for n in NS if n < N_BIG]:
        for s in SEEDS:
            do(n, s)

    # 3. n = 8000 last: seed 0, then seed 1 only if seed 0 was quick enough
    rec = do(N_BIG, 0)
    notes["n_big_seed0_wall_s"] = rec["wall_s"]
    if rec["wall_s"] < BIG_SECOND_SEED_MAX_S:
        notes["n_big_seed1"] = f"run (seed-0 point took {rec['wall_s']:.0f} s < {BIG_SECOND_SEED_MAX_S:.0f} s)"
        do(N_BIG, 1)
    else:
        notes["n_big_seed1"] = f"skipped (seed-0 point took {rec['wall_s']:.0f} s >= {BIG_SECOND_SEED_MAX_S:.0f} s)"
    print(notes["n_big_seed1"], flush=True)

    summary = write_summary(runs, baseline, t_start, True, notes, prior_s)
    make_figures(runs)
    print(f"done in {summary['runtime_s']:.0f} s; summary at {SUMMARY.relative_to(REPO)}", flush=True)


if __name__ == "__main__":
    main()
