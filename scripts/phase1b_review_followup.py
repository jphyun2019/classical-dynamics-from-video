"""Phase 1 follow-up to the independent review.

1. Mid-pair labels. Phase 1 labelled each pair (frame k, frame k + lag) with the state at frame
   k, but the leading PCs encode the average of the two poses. This recomputes every Phase 1 R^2
   (both systems, lags 1/4/8, res 32 and 64, same top-d PCs, same CV) against the state at the
   pair's midpoint k + lag/2, from the PCA scores saved by the Phase 1 scripts.
2. Estimator validation on shapes of known dimension (the Phase 1 scripts only cross-checked
   against scikit-dimension, which uses the same formulas).

Outputs: results/phase1/<system>/r2_midpair.json, results/phase1/estimator_validation.json,
         figures/phase1/<system>/r2_frame_k_vs_midpair.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src import evaluate, intrinsic_dim as idm, plotting  # noqa: E402
from src.paths import FIGURES, RESULTS  # noqa: E402
from src.preprocess import states_mid  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

SYSTEMS = ("spring_mass", "single_pendulum", "spring_mass_randphase")
LAGS = (1, 4, 8)
DIMS = {32: (2, 3, 5, 10), 64: (3,)}
SEED = 0


def relabel(name: str) -> dict:
    old = json.loads((RESULTS / "phase1" / name / "summary.json").read_text())
    out = {"label": "state at time k + lag/2 (exact frame for even lag; short-arc average for lag 1)",
           "runs": {}}
    for res, dims in DIMS.items():
        for lag in LAGS:
            path = RESULTS / "phase1" / name / f"pca_lag{lag}_res{res}.npz"
            if not path.exists():          # spring_mass_randphase was run at res 32 only
                continue
            z = np.load(path, allow_pickle=False)
            scores, index = z["scores"], z["index"]
            if "dedupe_kept_rows" in z.files:
                # spring_mass saved scores for the de-duplicated rows only; index/states follow them
                if len(index) != len(scores):
                    index = index[z["dedupe_kept_rows"]]
            if len(index) != len(scores):
                raise ValueError(f"{name} lag {lag} res {res}: {len(index)} labels vs {len(scores)} scores")
            T, labels = evaluate.state_targets(name, states_mid(name, index, lag))
            out["runs"][f"lag{lag}_res{res}"] = {
                str(d): evaluate.r2_scores(scores[:, :d], T, labels, seed=SEED) for d in dims}
    # the old (frame-k) numbers, side by side, for the figure
    out["frame_k"] = _old_r2(name, old)
    return out


def _old_r2(name: str, old: dict) -> dict:
    if name.startswith("spring_mass"):
        return {k: v["r2"] for k, v in old["runs"].items()}
    return {k: v["r2"] for k, v in old["per_setting"].items()}


def figure(name: str, new: dict):
    targets = list(next(iter(new["runs"]["lag8_res32"].values()))["knn"].keys())
    fig, axes = plt.subplots(2, len(targets), figsize=(4.2 * len(targets), 7), sharey=True, sharex=True)
    dims = DIMS[32]
    for col, t in enumerate(targets):
        for row, kind in enumerate(("knn", "linear")):
            ax = axes[row, col]
            for lag in LAGS:
                c = plotting.LAG_COLORS[lag]
                old = new["frame_k"][f"lag{lag}_res32"]
                mid = new["runs"][f"lag{lag}_res32"]
                ax.plot(dims, [old[str(d)][kind][t] for d in dims], ":", color=c, marker="o", mfc="white")
                ax.plot(dims, [mid[str(d)][kind][t] for d in dims], "-", color=c, marker="o", label=f"lag {lag}")
            ax.set_xscale("log")
            ax.set_xticks(dims)
            ax.set_xticklabels([str(d) for d in dims])
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
            ax.axhline(0, color="k", lw=0.6)
            ax.set_title(f"{t.replace('theta', 'θ').replace('omega', 'ω')}: {'kNN' if kind == 'knn' else 'linear'}")
            if row == 1:
                ax.set_xlabel("number of PCs d")
        axes[0, 0].set_ylabel("5-fold CV R²")
        axes[1, 0].set_ylabel("5-fold CV R²")
    axes[0, -1].plot([], [], ":", color="grey", marker="o", mfc="white", label="label at frame k (Phase 1)")
    axes[0, -1].plot([], [], "-", color="grey", marker="o", label="label at midpoint k + lag/2")
    axes[0, -1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    axes[0, 0].set_ylim(-0.12, 1.03)
    fig.suptitle(f"{name}, res 32: R² of the true state from top-d PCs, frame-k vs midpoint labels")
    fig.tight_layout()
    out = FIGURES / "phase1" / name / "r2_frame_k_vs_midpair.png"
    fig.savefig(out)
    plt.close(fig)


def validate_estimators(n: int = 4000) -> dict:
    rng = np.random.default_rng(SEED)
    u = lambda *s: rng.uniform(size=s)
    th, ph = 2 * np.pi * u(n), 2 * np.pi * u(n)
    z = rng.normal(size=(n, 3))
    t = 1.5 * np.pi * (1 + 2 * u(n))
    shapes = {
        "circle (d=1)": (1, np.c_[np.cos(th), np.sin(th)]),
        "square (d=2)": (2, u(n, 2)),
        "sphere S2 (d=2)": (2, z / np.linalg.norm(z, axis=1, keepdims=True)),
        "swiss roll (d=2)": (2, np.c_[t * np.cos(t), 21 * u(n), t * np.sin(t)]),
        "torus in R3 (d=2)": (2, np.c_[(2 + np.cos(ph)) * np.cos(th), (2 + np.cos(ph)) * np.sin(th), np.sin(ph)]),
        "cube (d=3)": (3, u(n, 3)),
        "5-cube in R10 (d=5)": (5, np.c_[u(n, 5), np.zeros((n, 5))] @ np.linalg.qr(rng.normal(size=(10, 10)))[0]),
    }
    out = {}
    for name, (d, X) in shapes.items():
        out[name] = {"true": d, "twonn": idm.twonn(X)["dimension"],
                     "levina_bickel_k20": idm.levina_bickel(X, k=20)["dimension"]}
        print(f"  {name:22s} TwoNN {out[name]['twonn']:.2f}   LB(k=20) {out[name]['levina_bickel_k20']:.2f}")
    return {"n_points": n, "seed": SEED, "shapes": out}


def main():
    plotting.set_style()
    for name in SYSTEMS:
        new = relabel(name)
        (RESULTS / "phase1" / name / "r2_midpair.json").write_text(json.dumps(new, indent=1))
        figure(name, new)
        for key in ("lag1_res32", "lag4_res32", "lag8_res32"):
            r = new["runs"][key]["3"]
            o = new["frame_k"][key]["3"]
            fmt = lambda d: " ".join(f"{k}={v:.3f}" for k, v in d.items())
            print(f"{name} {key} d=3\n   frame k  kNN {fmt(o['knn'])} | lin {fmt(o['linear'])}"
                  f"\n   midpoint kNN {fmt(r['knn'])} | lin {fmt(r['linear'])}")
    print("estimator validation:")
    val = validate_estimators()
    (RESULTS / "phase1" / "estimator_validation.json").write_text(json.dumps(val, indent=1))


if __name__ == "__main__":
    main()
