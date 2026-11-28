"""Phase 4A, step 4: compare the double-pendulum pipeline at tau = 4 and tau = 8 (key numbers only).

Reads results/phase4/double_pendulum/lag{4,8}/{geometry,dynamics}.json (written by
phase4_double_geometry.py and phase4_double_dynamics.py) and makes one figure:
  (a) kNN R^2 per reference variable for PCA-20, Isomap-8 (k = 5) and DM-8 (n = 4000, shuffled CV);
  (b) intrinsic dimension vs n: TwoNN and Levina-Bickel MLE at k = 10 for the frame pairs (all neighbors),
      and the same two estimators on the reference states;
  (c) forecast horizon (first h with embedding NRMSE > 0.5) of the validation-picked DMD model, the analog
      forecast and persistence, per embedding (all on identical test start points);
  (d) the same for the read-out angles theta1, theta2 and (e) the read-out velocities omega1, omega2
      (> 0.5 of the variable's spread);
  (f) validation error vs the Hankel delay q, with the pick (q = 90 is the largest q tried).
Bars: hatched = never exceeded within 1 s (61); "n/m" = not measurable, i.e. the read-out of the TRUE
embedding already exceeds the threshold, so no forecast horizon can be read (JSON: frames = null,
measurable = false, with the reason).
Isomap labels show the neighbor count (dynamics: k = 5 at tau = 4, k = 10 at tau = 8).
Run:  python -I scripts/phase4_double_compare.py
Outputs: results/phase4/double_pendulum/lag_comparison.json, figures/phase4/double_pendulum/lag_comparison.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from scripts import phase4_double_common as C  # noqa: E402
from src import plotting, settings  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

LAGS = settings.DOUBLE_LAGS
R2_EMB = ("PCA-20", "Isomap-k5-8", "DM-8", "t-SNE-2")
DIM_KEYS = ("frame_pairs_all_neighbors", "frame_pairs_other_recordings", "reference_states_all_neighbors",
            "reference_states_other_recordings")
METRICS = ("emb_nrmse", "theta1_norm", "theta2_norm", "omega1_norm", "omega2_norm")
MODELS = (("dmd_pick", "#e8590c", "Hankel DMD (validation pick)"), ("analog", "#2f9e44", "analog"),
          ("persistence", "#868e96", "persistence"))


def pretty(lab: str) -> str:
    """'Isomap-k5-8' -> 'Isomap-8 (k = 5)'."""
    if lab.startswith("Isomap-k"):
        k, d = lab[len("Isomap-k"):].split("-")
        return f"Isomap-{d} (k = {k})"
    return lab


def frames_text(hz: dict):
    if hz.get("measurable") is False:
        return "not measurable"
    return "never within 60" if hz["frames"] is None else hz["frames"]


def main():
    out_res, out_fig = C.out_dirs(None)
    plotting.set_style()
    geo = {lag: json.loads((C.OUT_RES_ROOT / f"lag{lag}" / "geometry.json").read_text()) for lag in LAGS}
    dyn = {lag: json.loads((C.OUT_RES_ROOT / f"lag{lag}" / "dynamics.json").read_text()) for lag in LAGS}
    comp = {"r2_knn": {}, "r2_knn_by_recording": {}, "grouped_cv_gap": {}, "dimension": {}, "dynamics_embeddings": {},
            "headline_horizons": {}, "headline_horizons_compact": {}, "validation": {}, "readout_on_test": {},
            "low_energy_frequency": {}}
    for lag in LAGS:
        g, d = geo[lag], dyn[lag]
        comp["r2_knn"][lag] = {e: g["embeddings"][e]["knn"] for e in R2_EMB}
        comp["r2_knn_by_recording"][lag] = {e: g["embeddings"][e]["knn_by_recording"] for e in R2_EMB}
        comp["grouped_cv_gap"][lag] = g["notes"]["grouped_cv_gap"]
        dim = g["intrinsic_dimension"]
        comp["dimension"][lag] = {
            key: {n: {"TwoNN": dim[key][n]["twonn"], "MLE_k10": dim[key][n]["mle"]["10"], "MLE_k20": dim[key][n]["mle"]["20"],
                      "MLE_k80": dim[key][n]["mle"]["80"]} for n in dim[key]} for key in DIM_KEYS}
        comp["dimension"][lag]["ranges"] = g["notes"]["dimension"]
        labs = list(d["settings"]["embeddings"])
        comp["dynamics_embeddings"][lag] = {"embeddings": labs, "pick": d["validation"]["pick"],
                                            "pick_is_largest_q_tried": d["validation"]["pick_is_largest_q"],
                                            "grid": d["validation"]["grid"]}
        hd = d["test"]["headline"]
        comp["headline_horizons"][lag] = hd
        comp["headline_horizons_compact"][lag] = {
            lab: {name: {m: frames_text(hd[lab][name][m]) for m in METRICS if m in hd[lab][name]}
                  for name in ("dmd_pick", "dmd_q30_secondary", "plain", "persistence", "analog", "readout_floor")}
            for lab in labs}
        comp["validation"][lag] = d["validation"]["scores_mean_emb_nrmse_h1_15"]
        comp["readout_on_test"][lag] = {lab: {v: d["readout_on_test_recordings"][lab][v]["r2"]
                                              for v in ("theta1", "theta2", "omega1", "omega2")} for lab in labs}
        comp["low_energy_frequency"][lag] = {
            lab: {k: {"top_f_hz": [m["f_hz"] for m in fit["top_modes"][:4]],
                      "closest_to_mode1_hz": fit["closest_to_mode1"]["f_hz"] if fit["closest_to_mode1"] else None,
                      "closest_to_mode2_hz": fit["closest_to_mode2"]["f_hz"] if fit["closest_to_mode2"] else None}
                  for k, fit in fits.items()}
            for lab, fits in d["frequencies"]["low_energy"]["fits"].items()}
    comp["not_measurable"] = {lag: [f"{lab} {m}" for lab in comp["headline_horizons"][lag]
                                    for m in METRICS if m in comp["headline_horizons"][lag][lab]["dmd_pick"]
                                    and comp["headline_horizons"][lag][lab]["dmd_pick"][m].get("measurable") is False]
                              for lag in LAGS}
    comp["notes"] = {
        "horizons": "frames (1/60 s) at threshold 0.5 of the spread, test recordings, identical start points for every model; "
                    "'never within 60' = not exceeded within 1 s; 'not measurable' = the read-out of the TRUE embedding already "
                    "exceeds the threshold in the window (reason string in headline_horizons)",
        "dmd_pick": "validation pick over plain DMD and Hankel q in {2, 4, 8, 15, 30, 45, 60, 90}; q = 90 is the largest q tried, "
                    "so a pick of q = 90 sits at the edge of the grid. The first run's q = 30 pick is kept as dmd_q30_secondary",
        "dimension": "always name the estimator: TwoNN, or Levina-Bickel MLE at the stated k. Frame-pair estimates fall with n; "
                     "reference-state estimates are flat in n",
        "isomap": "dynamics Isomap: k = 5 at tau = 4, k = 10 at tau = 8 (label Isomap-k<k>-<d>); panel (a) uses k = 5 at both lags",
    }
    with open(out_res / "lag_comparison.json", "w") as f:
        json.dump(C.jsonable(comp, sig=4), f, indent=1)

    # ---- figure ----
    fig, axes = plt.subplots(3, 2, figsize=(16, 15.5))
    # (a) R^2
    ax = axes[0, 0]
    emb_show = ("PCA-20", "Isomap-k5-8", "DM-8")
    hatches = {"PCA-20": "", "Isomap-k5-8": "//", "DM-8": ".."}
    w = 0.13
    x = np.arange(len(C.VARS))
    i = 0
    for e in emb_show:
        for lag in LAGS:
            ax.bar(x + (i - 2.5) * w, [comp["r2_knn"][lag][e][v] for v in C.VARS], w, color=plotting.LAG_COLORS[lag],
                   hatch=hatches[e], edgecolor="white", label=f"{pretty(e)}, τ = {lag}")
            i += 1
    ax.set_xticks(x)
    ax.set_xticklabels([C.VAR_LABELS[v] for v in C.VARS])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("kNN R² (n = 4000, shuffled 5-fold CV)")
    ax.set_title("(a) Reading the reference values off the embedding\n(blue τ = 4, orange τ = 8; hatching = method)")
    ax.legend(fontsize=7.5, ncol=3, loc="upper right")
    # (b) dimension
    ax = axes[0, 1]
    for lag in LAGS:
        col = plotting.LAG_COLORS[lag]
        dd = comp["dimension"][lag]
        ns = sorted(int(n) for n in dd["frame_pairs_all_neighbors"])
        fp, rs = dd["frame_pairs_all_neighbors"], dd["reference_states_all_neighbors"]
        ax.plot(ns, [fp[str(n)]["MLE_k10"] for n in ns], "o-", color=col, label=f"frame pairs τ = {lag}: Levina–Bickel MLE, k = 10")
        ax.plot(ns, [fp[str(n)]["TwoNN"] for n in ns], "D--", color=col, label=f"frame pairs τ = {lag}: TwoNN")
        ax.plot(ns, [rs[str(n)]["MLE_k10"] for n in ns], "s:", color=col, mfc="white", label=f"reference states τ = {lag}: MLE, k = 10")
        ax.plot(ns, [rs[str(n)]["TwoNN"] for n in ns], "^:", color=col, mfc="white", label=f"reference states τ = {lag}: TwoNN")
    ax.axhline(4, color="k", lw=1, ls="--")
    ax.text(ns[0], 4.05, "4 = dimension of the state space", fontsize=8.5, va="bottom")
    ax.set_ylim(3.5, 9.4)                       # headroom for the legend
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("number of training pairs n")
    ax.set_ylabel("intrinsic dimension estimate")
    ax.set_title("(b) Intrinsic dimension vs n (all neighbors): frame-pair estimates (TwoNN,\n"
                 "MLE k = 10) fall with n but stay above 4; reference states flat at ≈3.8 (≈4.0 with\nneighbors from other recordings only)")
    ax.legend(fontsize=7, ncol=2, loc="upper right")

    # (c)-(e) horizons
    def horizon_panel(ax, metrics, title):
        groups = [(lag, lab, m) for lag in LAGS for lab in comp["dynamics_embeddings"][lag]["embeddings"] for m in metrics]
        xg = np.arange(len(groups))
        for j, (name, col, _) in enumerate(MODELS):
            vals = [C.h_value(comp["headline_horizons"][lag][lab][name][m]) for lag, lab, m in groups]
            C.bars_with_never(ax, xg + (j - 1) * 0.27, vals, 0.27, col)
        ax.set_xticks(xg)
        pk = lambda lag, lab: comp["dynamics_embeddings"][lag]["pick"][lab].replace("hankel_", "")
        ax.set_xticklabels([f"{pretty(lab)}, {'' if len(metrics) == 1 else C.VAR_LABELS[m.split('_')[0]] + ', '}τ = {lag}"
                            f" [{pk(lag, lab)}]" for lag, lab, m in groups], fontsize=7.5, rotation=35, ha="right")
        for lag in LAGS:
            ax.axhline(lag, color=plotting.LAG_COLORS[lag], lw=0.9, ls=":")
        ax.set_ylim(0, 80)
        ax.set_ylabel("horizon (frames, 1/60 s)")
        ax.set_title(title, fontsize=10.5)

    horizon_panel(axes[1, 0], ("emb_nrmse",), "(c) Forecast horizon in the embedding (NRMSE > 0.5)\n[DMD pick in brackets]; "
                                              "dotted lines: h = τ (target's first frame already seen below)")
    horizon_panel(axes[1, 1], ("theta1_norm", "theta2_norm"), "(d) Horizon of the read-out angles (error > 0.5 spread)\n"
                                                              "n/m = not measurable: even the read-out of the TRUE embedding exceeds it")
    horizon_panel(axes[2, 0], ("omega1_norm", "omega2_norm"), "(e) Horizon of the read-out velocities (error > 0.5 spread)\n"
                                                              "n/m = not measurable (read-out floor above the threshold)")
    # (f) validation vs q
    ax = axes[2, 1]
    lsty = {4: "-", 8: "--"}
    mk = {0: "o", 1: "s", 2: "^"}
    for lag in LAGS:
        de = comp["dynamics_embeddings"][lag]
        for i, lab in enumerate(de["embeddings"]):
            sc = comp["validation"][lag][lab]
            qs = [int(k[len("hankel_q"):]) for k in de["grid"] if k.startswith("hankel_q")]
            ax.plot(qs, [sc[f"hankel_q{q}"] for q in qs], lsty[lag], marker=mk[i], color=plotting.LAG_COLORS[lag], ms=5,
                    label=f"{pretty(lab)}, τ = {lag}")
            pq = de["pick"][lab]
            if pq.startswith("hankel_q"):
                ax.plot([int(pq[len("hankel_q"):])], [sc[pq]], marker="*", ms=14, color="k", ls="")
    ax.axvline(90, color="0.4", lw=1, ls=":")
    ax.text(88, ax.get_ylim()[1], "largest q tried ", ha="right", va="top", fontsize=8.5, color="0.3")
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks([2, 4, 8, 15, 30, 45, 60, 90])
    ax.set_xticklabels(["2", "4", "8", "15", "30", "45", "60", "90"])
    ax.set_xlabel("Hankel delay q (frames of history)")
    ax.set_ylabel("validation: mean embedding NRMSE, h = 1..15")
    ax.set_title("(f) Validation error keeps falling with q: the pick (★) is the\nlargest q tried, so the optimum may lie beyond the grid")
    ax.legend(fontsize=7.5, ncol=2)
    fig.legend([Patch(color=c) for _, c, _ in MODELS] + [Patch(facecolor="white", edgecolor="k", hatch="////")],
               [t for _, _, t in MODELS] + ["never exceeded within 1 s"], loc="lower center", ncol=4, fontsize=10,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Double pendulum: τ = 4 vs τ = 8 on the key numbers (horizons on identical test start points)", y=1.0, fontsize=14)
    fig.tight_layout(rect=(0, 0.03, 1, 0.99))
    fig.savefig(out_fig / "lag_comparison.png", dpi=150)
    plt.close(fig)
    print(json.dumps(C.jsonable(comp["headline_horizons_compact"]), indent=1))
    print("not measurable:", comp["not_measurable"])


if __name__ == "__main__":
    main()
