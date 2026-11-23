"""Phase 2 comparison: PCA vs Isomap vs t-SNE vs diffusion maps at the main lag (8), both systems.

Reads the saved embeddings of the same 4000 training pairs (Phase 1 PCA scores; Phase 2 Isomap /
t-SNE and diffusion-map runs), checks that they really are the same points, and re-scores every
method with ONE evaluation (5-fold CV R^2 against midpoint labels, trustworthiness k = 10), so the
numbers are directly comparable.

Choices:
  PCA            first 3 principal components
  Isomap         k = 5 neighbours: the pre-registered best-k rule of phase2_isomap_tsne.py, which
                 also used k = 5 for its out-of-sample check (k = 10 is tied on every metric),
                 first 3 coordinates
  t-SNE          perplexity 30, seed 0, 2-D only (no 3-D run, no out-of-sample map)
  Diffusion map  rule-B bandwidth, the 3 Dsilva-selected (non-harmonic) eigenvectors

Outputs: results/phase2/comparison.json, figures/phase2/comparison_{spring,pendulum}.png,
         figures/phase2/comparison_r2.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src import evaluate, plotting, settings  # noqa: E402
from src.paths import FIGURES, RESULTS  # noqa: E402
from src.preprocess import make_point_set  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

LAG = settings.MAIN_LAG
SYSTEMS = {"spring": settings.SPRING, "pendulum": settings.PENDULUM}
OUT_FIG = FIGURES / "phase2"
METHODS = ("PCA", "Isomap", "t-SNE", "Diffusion map")
OUT_OF_SAMPLE = {"PCA": "yes (projection)", "Isomap": "yes (transform)", "t-SNE": "no",
                 "Diffusion map": "yes (Nystrom)"}


def load_embeddings(short: str, name: str) -> tuple[dict, np.ndarray, np.ndarray]:
    pca = np.load(RESULTS / "phase1" / name / f"pca_lag{LAG}_res32.npz", allow_pickle=False)
    it = np.load(RESULTS / "phase2" / "isomap_tsne" / f"embeddings_{short}.npz", allow_pickle=False)
    dm = np.load(RESULTS / "phase2" / f"dm_{short}" / f"dm_lag{LAG}.npz", allow_pickle=False)
    sel = dm["selected_3"] if "selected_3" in dm.files else dm["sel3"]       # 0-based into psi[:, 1:]
    emb = {
        "PCA": pca["scores"][:, :3].astype(np.float64),
        "Isomap": it["isomap_k5"][:, :3],
        "t-SNE": it["tsne_perp30_seed0"],
        "Diffusion map": dm["psi"][:, 1:][:, sel],
    }
    # all four must describe the same (clip, k) points in the same order
    idx = it["index"]
    for src, z in (("phase1 PCA", pca), ("diffusion map", dm)):
        if not np.array_equal(z["index"], idx):
            raise ValueError(f"{short}: {src} index differs from the Isomap/t-SNE index")
    return emb, idx, np.array([int(s) + 1 for s in sel])


def score(short: str, name: str) -> dict:
    emb, idx, sel = load_embeddings(short, name)
    P = make_point_set(name, LAG, res=settings.RES, n=settings.N_POINTS, seed=settings.SEED)
    if not np.array_equal(P["index"], idx):
        raise ValueError(f"{short}: make_point_set index differs from the saved embeddings")
    X = np.asarray(P["X"], dtype=np.float64)
    T, labels = evaluate.state_targets(name, P["states_mid"])
    out = {"dataset": name, "lag": LAG, "dm_selected_eigenvectors": sel.tolist(), "methods": {}}
    for m, Y in emb.items():
        res = {"out_of_sample": OUT_OF_SAMPLE[m]}
        for d in (2, 3):
            if Y.shape[1] < d:
                continue
            res[f"r2_d{d}"] = evaluate.r2_scores(Y[:, :d], T, labels, seed=settings.SEED)
            res[f"trustworthiness_d{d}"] = evaluate.trustworthiness(X, Y[:, :d], 10)
        out["methods"][m] = res
        print(f"{short:8s} {m:14s} " + "  ".join(
            f"d={d}: lin {res[f'r2_d{d}']['linear_mean']:.3f} kNN {res[f'r2_d{d}']['knn_mean']:.3f} "
            f"T {res[f'trustworthiness_d{d}']:.4f}" for d in (2, 3) if f"r2_d{d}" in res), flush=True)
    return out, emb, P


def _rot_type(name, states):
    from src.data import get_info
    p = get_info(name).params
    c = 3 * p["g"] / (2 * p["l"])
    E = 0.5 * states[:, 1] ** 2 - c * np.cos(states[:, 0])
    return (E > c).astype(float)


def fig_spring(emb, P, out):
    specs = plotting.state_color_specs(SYSTEMS["spring"], P["states_mid"])
    fig, axes = plt.subplots(len(METHODS), 2, figsize=(9.5, 4.0 * len(METHODS)))
    for r, m in enumerate(METHODS):
        Y = emb[m]
        for c, (label, vals, cmap) in enumerate(specs):
            res = out["methods"][m]["r2_d2"]
            key = label.split(" ")[0]
            plotting.scatter(axes[r, c], Y[:, :2], vals, cmap=cmap, s=3,
                             title=f"{m}: colour = {label}\nR² (2 coords) lin {res['linear'][key]:.2f} / kNN {res['knn'][key]:.2f}",
                             xlabel="coord 1", ylabel="coord 2")
    fig.suptitle(f"Spring (random phase), lag {LAG}: first two coordinates of each method", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "comparison_spring.png")
    plt.close(fig)


def fig_pendulum(emb, P, out):
    name = SYSTEMS["pendulum"]
    st = P["states_mid"]
    theta_spec, omega_spec = plotting.state_color_specs(name, st)
    rot = _rot_type(name, st)
    fig = plt.figure(figsize=(14, 4.3 * len(METHODS)))
    for r, m in enumerate(METHODS):
        Y = emb[m]
        three_d = Y.shape[1] >= 3
        dkey = "r2_d3" if three_d else "r2_d2"
        res = out["methods"][m][dkey]
        cols = [(theta_spec[0], theta_spec[1], theta_spec[2], f"sin θ {res['knn']['sin theta']:.2f}"),
                (omega_spec[0], omega_spec[1], omega_spec[2], f"ω lin {res['linear']['omega']:.2f} / kNN {res['knn']['omega']:.2f}"),
                ("motion type", rot, "PiYG", "green = swinging, pink = spinning")]
        for c, (label, vals, cmap, note) in enumerate(cols):
            if three_d:
                ax = fig.add_subplot(len(METHODS), 3, 3 * r + c + 1, projection="3d")
                kw = {}
                if cmap == "twilight":
                    kw = {"vmin": -np.pi, "vmax": np.pi}
                elif cmap == "coolwarm":
                    mm = np.abs(vals).max()
                    kw = {"vmin": -mm, "vmax": mm}
                ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2], c=vals, cmap=cmap, s=2, linewidths=0, **kw)
                ax.set_xlabel("coord 1", fontsize=8); ax.set_ylabel("coord 2", fontsize=8); ax.set_zlabel("coord 3", fontsize=8)
                ax.tick_params(labelsize=7)
                ax.view_init(elev=24, azim=-58)
            else:
                ax = fig.add_subplot(len(METHODS), 3, 3 * r + c + 1)
                plotting.scatter(ax, Y[:, :2], vals, cmap=cmap, s=3, colorbar=False, xlabel="coord 1", ylabel="coord 2")
            ax.set_title(f"{m} ({'3' if three_d else '2'} coords): {label}\n{note}", fontsize=10)
    fig.suptitle(f"Single pendulum, lag {LAG}: each method's coordinates "
                 f"(3-D where the method gives 3; t-SNE is 2-D)", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "comparison_pendulum.png")
    plt.close(fig)


def fig_r2(results):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (short, out) in zip(axes, results.items()):
        vel = "v" if short == "spring" else "omega"
        pos = ["x"] if short == "spring" else ["sin theta", "cos theta"]
        x = np.arange(len(METHODS))
        w = 0.2
        for j, (kind, d, hatch) in enumerate((("linear", 2, ""), ("knn", 2, ""), ("linear", 3, "//"), ("knn", 3, "//"))):
            vals = []
            for m in METHODS:
                res = out["methods"][m].get(f"r2_d{d}")
                vals.append(np.nan if res is None else res[kind][vel])
            col = "#868e96" if kind == "linear" else "#1c7ed6"
            ax.bar(x + (j - 1.5) * w, vals, w, color=col, hatch=hatch, edgecolor="white",
                   label=f"{'linear' if kind == 'linear' else 'kNN'}, {d} coords")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(METHODS)
        ax.set_ylim(-0.1, 1.05)
        ax.set_title(f"{'Spring' if short == 'spring' else 'Pendulum'}: R² of velocity "
                     f"({'v' if short == 'spring' else 'ω'}), lag {LAG}")
    axes[0].set_ylabel("5-fold CV R²")
    axes[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(OUT_FIG / "comparison_r2.png")
    plt.close(fig)


def main():
    plotting.set_style()
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    results, embs, pts = {}, {}, {}
    for short, name in SYSTEMS.items():
        results[short], embs[short], pts[short] = score(short, name)
    fig_spring(embs["spring"], pts["spring"], results["spring"])
    fig_pendulum(embs["pendulum"], pts["pendulum"], results["pendulum"])
    fig_r2(results)
    (RESULTS / "phase2" / "comparison.json").write_text(json.dumps(results, indent=1))
    print("wrote results/phase2/comparison.json and figures/phase2/comparison_*.png")


if __name__ == "__main__":
    main()
