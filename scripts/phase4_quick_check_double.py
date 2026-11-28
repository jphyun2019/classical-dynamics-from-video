"""Phase 4, step 0: quick checks on the double pendulum before the full run.

1. Gray mix: standard luma 'gray' vs the higher-contrast 'redgray' = (4R - B)/3 (see src/preprocess.py).
2. Frame gap: lag 1, 2, 4, 8 (Phase 1 picked 8 for the single-arm systems; user expects 8 again).

Data: 4000 random (clip, k) frame pairs from the TRAINING recordings (split by recording, 80/10/10),
the same (clip, k) for every lag and color. Labels: the lab's image-estimated reference values at
the pair's midpoint, scored only where finite. Measured, from PCA (top 3, 6, 10, 20 coordinates) and
Isomap (k = 5; 4, 6, 8 coordinates; lags 2, 4, 8): 5-fold cross-validated R^2 (linear / kNN) of
sin/cos theta1, sin/cos theta2, omega1, omega2, plus theta2 at the pair's FIRST frame (to tell an
invisible arm from a blurred midpoint label), and the number of PCs for 90 % variance.

Outputs: results/phase4/quick_check/summary.json, figures/phase4/quick_check/quick_check.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from src import data, evaluate, linear, plotting, settings  # noqa: E402
from src.embedders import make_embedder  # noqa: E402
from src.paths import FIGURES, RESULTS  # noqa: E402
from src.preprocess import build_pairs, load_processed_frames, sample_pair_index, states_mid  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

NAME = settings.DOUBLE
LAGS = (1, 2, 4, 8)
COLORS = ("gray", "redgray")
N, SEED = settings.N_POINTS, settings.SEED
PCA_DIMS = (3, 6, 10, 20)
ISO_DIMS = (4, 6, 8)
ISO_LAGS = (2, 4, 8)
OUT_RES = RESULTS / "phase4" / "quick_check"
OUT_FIG = FIGURES / "phase4" / "quick_check"


def summarize(r: dict) -> dict:
    lin, knn = r["linear"], r["knn"]
    return {"theta1_knn": 0.5 * (knn["sin theta1"] + knn["cos theta1"]),
            "theta2_knn": 0.5 * (knn["sin theta2"] + knn["cos theta2"]),
            "omega1_knn": knn["omega1"], "omega2_knn": knn["omega2"],
            "theta1_linear": 0.5 * (lin["sin theta1"] + lin["cos theta1"]),
            "theta2_linear": 0.5 * (lin["sin theta2"] + lin["cos theta2"]),
            "omega1_linear": lin["omega1"], "omega2_linear": lin["omega2"],
            "n_valid": r.get("n_valid")}


def main():
    t0 = time.time()
    threadpool_limits(limits=4)
    OUT_RES.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    split = data.get_split(NAME, settings.SPLIT_SEED)
    index = sample_pair_index(NAME, N, seed=SEED)
    out = {"n": N, "seed": SEED, "split_recordings": {s: split[f"{s}_recordings"] for s in ("train", "val", "test")},
           "n_clips": {s: len(split[s]) for s in ("train", "val", "test")}, "results": {}}
    for color in COLORS:
        t = time.time()
        frames = load_processed_frames(NAME, settings.RES, color)
        print(f"{color}: frames {frames.shape} ready in {time.time() - t:.0f} s", flush=True)
        out["results"][color] = {}
        for lag in LAGS:
            X = build_pairs(frames, index, lag).astype(np.float64)
            S = states_mid(NAME, index, lag)
            T, labels = evaluate.state_targets(NAME, S)
            # extra targets: theta2 at the FIRST frame k (is arm 2 visible at all, or is only the
            # midpoint label blurred when arm 2 moves far within the gap?)
            S_k = data.load_states(NAME)[index[:, 0], index[:, 1]]
            T_x = np.column_stack([np.sin(S_k[:, 1]), np.cos(S_k[:, 1])])
            lab_x = ["sin theta2(k)", "cos theta2(k)"]
            p = linear.pca(X, max(PCA_DIMS))   # explained_variance_ratio covers ALL components
            res = {"n_pcs_90": linear.n_components_for(p["explained_variance_ratio"])}
            Y = p["scores"]
            for d in PCA_DIMS:
                res[f"pca{d}"] = summarize(evaluate.r2_scores(Y[:, :d], T, labels))
                rx = evaluate.r2_scores(Y[:, :d], T_x, lab_x)["knn"]
                res[f"pca{d}"]["theta2_at_k_knn"] = 0.5 * (rx[lab_x[0]] + rx[lab_x[1]])
            if lag in ISO_LAGS:
                np.random.seed(SEED)
                iso = make_embedder("isomap", max(ISO_DIMS), n_neighbors=5).fit(X)
                for d in ISO_DIMS:       # Isomap coordinates are nested (classical MDS eigenvectors)
                    res[f"isomap{d}"] = summarize(evaluate.r2_scores(iso.Y_train[:, :d], T, labels))
                    rx = evaluate.r2_scores(iso.Y_train[:, :d], T_x, lab_x)["knn"]
                    res[f"isomap{d}"]["theta2_at_k_knn"] = 0.5 * (rx[lab_x[0]] + rx[lab_x[1]])
            res["frac_pairs_with_all_reference"] = float(np.isfinite(S).all(axis=1).mean())
            out["results"][color][lag] = res
            print(f"  lag {lag}: PCs90 {res['n_pcs_90']}", flush=True)
            for key in [f"pca{d}" for d in PCA_DIMS] + [f"isomap{d}" for d in ISO_DIMS if lag in ISO_LAGS]:
                r = res[key]
                print(f"    {key:8s} kNN th1 {r['theta1_knn']:.3f} th2 {r['theta2_knn']:.3f} (th2 at k {r['theta2_at_k_knn']:.3f}) "
                      f"w1 {r['omega1_knn']:.3f} w2 {r['omega2_knn']:.3f} | lin w1 {r['omega1_linear']:.2f}", flush=True)
    out["runtime_s"] = time.time() - t0
    with open(OUT_RES / "summary.json", "w") as f:
        json.dump(out, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    plot(out)
    print(f"done in {out['runtime_s']:.0f} s", flush=True)


def plot(out: dict):
    """Figure from the summary (lag keys may be ints, or strings after a JSON round trip)."""
    res = {c: {int(l): v for l, v in out["results"][c].items()} for c in COLORS}
    plotting.set_style()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, var in zip(axes, ("theta1", "theta2", "omega1", "omega2")):
        for color, ls in zip(COLORS, ("-", "--")):
            r = res[color]
            name = "standard gray" if color == "gray" else "red-weighted gray"
            ax.plot(LAGS, [r[l]["pca20"][f"{var}_knn"] for l in LAGS], ls, marker="o", color="#1c7ed6",
                    label=f"PCA-20, {name}")
            ax.plot(ISO_LAGS, [r[l]["isomap8"][f"{var}_knn"] for l in ISO_LAGS], ls, marker="s", color="#e8590c",
                    label=f"Isomap-8, {name}")
        ax.set_title(var)
        ax.set_xlabel("frame gap τ")
        ax.set_xticks(LAGS)
        ax.axhline(0, color="0.6", lw=0.6)
    axes[0].set_ylabel("kNN R² (5-fold CV)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False, handlelength=4)
    fig.suptitle("Double pendulum: how well each reference variable can be read off the embedding (1 = perfect)")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT_FIG / "quick_check.png", dpi=150)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        with open(OUT_RES / "summary.json") as f:
            plot(json.load(f))
    else:
        main()
