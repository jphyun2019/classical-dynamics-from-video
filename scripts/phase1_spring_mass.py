"""Phase 1 for spring_mass: linear baselines (PCA, classical MDS) and intrinsic-dimension estimates.

Data points are frame pairs (frame k, frame k + lag), grayscale, block-averaged to res x res
(src/preprocess.make_point_set). True state (x, v), so the expected intrinsic dimension is 2.

Run from the project root (all seeds fixed, reproduces every number and figure):
    python scripts/phase1_spring_mass.py                                   # lab data, res 32 + 64
    python scripts/phase1_spring_mass.py --dataset spring_mass_randphase --res 32
The second form runs the same analysis on our random-phase spring set (outputs go to
results/phase1/spring_mass_randphase/ and figures/phase1/spring_mass_randphase/).

Outputs
    results/phase1/spring_mass/summary.json
    results/phase1/spring_mass/pca_lag{L}_res{R}.npz   top-10 PCA scores, explained-variance ratio,
                                                        (clip, k) index, states, rows kept by dedupe
    figures/phase1/spring_mass/
        pca_scatter_res32.png        PC1-PC2 coloured by x and v, 3-D PC1-PC3 (one row per lag)
        pca_spectrum.png             explained-variance ratio + cumulative variance (res 32 and 64)
        r2_vs_d_res32.png            CV R^2 of x and v from the top d PCs (linear and kNN)
        mds_vs_pca_lag4.png          classical MDS coordinates vs PCA scores (sanity check)
        intrinsic_dimension.png      MLE vs k (all lags, res 32/64, state-space controls) +
                                     TwoNN diagnostic for lag 4, res 32
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
import matplotlib  # noqa: E402

from src import data, evaluate, intrinsic_dim, linear, plotting, preprocess  # noqa: E402
from src.paths import FIGURES, RESULTS  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (backend set to Agg by src.plotting)
from matplotlib.lines import Line2D  # noqa: E402

# --- settings ---------------------------------------------------------------------------------
NAME = "spring_mass"
LAGS = (1, 4, 8)
RESOLUTIONS = (32, 64)
MAIN_RES = 32
N_POINTS = 4000
SEED = 0
DS = (2, 3, 5, 10)                 # number of PCs used to predict the state
DS_CHECK = (3,)                    # d used at the check resolution (res 64)
KS = (5, 10, 20, 40, 80, 160)      # neighbourhood sizes for the MLE-vs-k curve
LB_K = 20
TRUST_K = 10
N_EVR = 50                         # explained-variance ratios reported in summary.json
N_SAVE = 10                        # PCA scores saved per run
N_MDS = 10
MDS_FIG_LAG = 4
TWONN_FIG = (4, 32)                # (lag, res) for the TwoNN diagnostic panel

INFO = data.get_info(NAME)
OMEGA = INFO.params["omega"]       # sqrt(k/m) = sqrt(80)
DT = INFO.dt

OUT_RES = RESULTS / "phase1" / NAME
OUT_FIG = FIGURES / "phase1" / NAME


def configure(name: str, resolutions: tuple):
    """Point the script at another spring dataset (same physics) and/or resolutions."""
    global NAME, RESOLUTIONS, INFO, OMEGA, DT, OUT_RES, OUT_FIG
    NAME, RESOLUTIONS = name, tuple(resolutions)
    INFO = data.get_info(NAME)
    OMEGA, DT = INFO.params["omega"], INFO.dt
    OUT_RES = RESULTS / "phase1" / NAME
    OUT_FIG = FIGURES / "phase1" / NAME


def _clean(obj):
    """Make numpy scalars / arrays / int keys JSON-serialisable."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def id_estimates(X: np.ndarray) -> dict:
    """Dedupe, then TwoNN, Levina-Bickel (k = LB_K) and the MLE-vs-k curve."""
    Xu, keep, n_removed = preprocess.dedupe(X)
    tw = intrinsic_dim.twonn(Xu)
    lb = intrinsic_dim.levina_bickel(Xu, k=LB_K)
    curve = intrinsic_dim.mle_vs_k(Xu, KS)
    return {
        "n_points": int(len(X)), "n_duplicates_removed": int(n_removed), "n_unique": int(len(Xu)),
        "twonn": tw["dimension"],
        "levina_bickel_k20": lb["dimension"],
        "levina_bickel_k20_lb_average": lb["dimension_lb_average"],
        "levina_bickel_k20_local_quantiles": dict(zip(
            ("q10", "q25", "q50", "q75", "q90"),
            np.quantile(lb["local"], [0.1, 0.25, 0.5, 0.75, 0.9]))),
        "mle_vs_k": curve,
        "_twonn_diag": (tw["log_mu"], tw["neg_log_survival"]),   # for the figure; not saved
        "_Xu": Xu, "_keep": keep,
    }


def lag_geometry(lag: int) -> dict:
    """How the frame pair encodes the state.

    The pair shows positions (x_k, x_{k+lag}), and for the harmonic oscillator
        x_{k+lag} = x_k cos(theta) + (v_k / omega) sin(theta),   theta = omega * lag * dt.
    So (x, v/omega) -> (x_k, x_{k+lag}) is the linear map A = [[1, 0], [cos, sin]]; its
    condition number says how much the velocity direction is squashed relative to position.
    The renderer quantises x to steps of 1/250 (one 800-px canvas column), so v/omega is
    resolved only to ~ (1/250) / sin(theta).
    """
    theta = OMEGA * lag * DT
    A = np.array([[1.0, 0.0], [np.cos(theta), np.sin(theta)]])
    sv = np.linalg.svd(A, compute_uv=False)
    return {"theta_rad": theta, "theta_over_quarter_period": theta / (np.pi / 2),
            "sin_theta": np.sin(theta), "condition_number": sv[0] / sv[-1],
            "v_over_omega_resolution": (1 / 250) / np.sin(theta)}


def main():
    t_start = time.time()
    OUT_RES.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    plotting.set_style()
    all_states = data.load_states(NAME)

    runs, keep_for_figs = {}, {}
    timings = {}
    for res in RESOLUTIONS:
        for lag in LAGS:
            key = f"lag{lag}_res{res}"
            t0 = time.time()
            ps = preprocess.make_point_set(NAME, lag, res, n=N_POINTS, seed=SEED)
            X = np.asarray(ps["X"], dtype=np.float64)
            index, states = ps["index"], ps["states"]
            T, labels = evaluate.state_targets(NAME, states)

            # 1. PCA
            p = linear.pca(X, n_components=N_SAVE)
            evr = p["explained_variance_ratio"]
            run = {
                "lag": lag, "res": res, "X_shape": list(X.shape),
                "explained_variance_ratio_first50": evr[:N_EVR],
                "cumulative_variance_first50": np.cumsum(evr)[:N_EVR],
                "n_pcs_for_variance": linear.n_components_for(evr),
            }

            # duplicates are explained by the renderer's integer mass column (pos = int(400 + 250 x))
            c, k = index[:, 0], index[:, 1]
            pos = np.stack([(400 + 250 * all_states[c, k, 0]).astype(int),
                            (400 + 250 * all_states[c, k + lag, 0]).astype(int)], 1)
            run["n_distinct_integer_column_pairs"] = int(len(np.unique(pos, axis=0)))

            # 3. R^2 from the top d PCs, trustworthiness of the 2-D / 3-D PCA embeddings
            ds = DS if res == MAIN_RES else DS_CHECK
            run["r2"] = {d: evaluate.r2_scores(p["scores"][:, :d], T, labels, seed=SEED) for d in ds}
            run["trustworthiness_k10"] = {d: evaluate.trustworthiness(X, p["scores"][:, :d], TRUST_K)
                                          for d in (2, 3)}

            # 4. classical MDS (main resolution only)
            if res == MAIN_RES:
                mds = linear.classical_mds(linear.squared_distances(X), N_MDS)
                cmp = linear.compare_mds_to_pca(mds["embedding"], p["scores"][:, :N_MDS])
                s2 = p["singular_values"][:N_MDS] ** 2
                signs = np.sign((mds["embedding"] * p["scores"][:, :N_MDS]).sum(0))
                per_axis = np.abs(mds["embedding"] * signs - p["scores"][:, :N_MDS]).max(0)
                run["mds"] = {**cmp, "eigenvalue_over_singular_value_sq": mds["eigenvalues"] / s2,
                              "max_abs_diff_per_axis": per_axis,
                              "eigenvalues": mds["eigenvalues"], "singular_values_sq": s2}
                if lag == MDS_FIG_LAG:
                    keep_for_figs["mds"] = (mds["embedding"] * signs, p["scores"][:, :N_MDS],
                                            mds["eigenvalues"], s2)

            # 5. intrinsic dimension (after removing exact duplicates)
            idr = id_estimates(X)
            if idr["n_duplicates_removed"] != len(X) - run["n_distinct_integer_column_pairs"]:
                print(f"WARNING {key}: duplicates are not fully explained by integer mass columns")
            if res == MAIN_RES:   # cross-check against scikit-dimension, one setting per lag
                import skdim
                run["skdim_crosscheck"] = {
                    "twonn_ours": idr["twonn"],
                    "twonn_skdim": float(skdim.id.TwoNN().fit(idr["_Xu"]).dimension_),
                    "mle_k20_ours": idr["levina_bickel_k20"],
                    "mle_k20_skdim": float(skdim.id.MLE().fit(idr["_Xu"], n_neighbors=LB_K).dimension_),
                }
            if (lag, res) == TWONN_FIG:
                keep_for_figs["twonn_diag"] = idr["_twonn_diag"]
            run["intrinsic_dim"] = {k_: v for k_, v in idr.items() if not k_.startswith("_")}
            run["lag_geometry"] = lag_geometry(lag)
            runs[key] = run

            np.savez_compressed(
                OUT_RES / f"pca_lag{lag}_res{res}.npz",
                scores=p["scores"][:, :N_SAVE].astype(np.float32),
                explained_variance_ratio=evr,
                index=index, states=states, dedupe_kept_rows=idr["_keep"], lag=lag, res=res)
            keep_for_figs[key] = {"scores": p["scores"][:, :3], "states": states, "evr": evr}
            timings[key] = time.time() - t0
            print(f"{key}: {timings[key]:.1f}s  dups={idr['n_duplicates_removed']}  "
                  f"PCs95={run['n_pcs_for_variance'][0.95]}  TwoNN={idr['twonn']:.2f}  "
                  f"LB20={idr['levina_bickel_k20']:.2f}  curve={ {k_: round(v, 2) for k_, v in idr['mle_vs_k'].items()} }",
                  flush=True)

    # 6. control: intrinsic dimension of the TRUE state cloud (same 4000 (clip, k) points)
    index = preprocess.sample_pair_index(NAME, N_POINTS, seed=SEED)
    S = all_states[index[:, 0], index[:, 1]]
    C = np.column_stack([S[:, 0], S[:, 1] / OMEGA])
    control = {"true_states": id_estimates(C)}
    starts_at_rest = bool(np.all(all_states[:, 0, 1] == 0))
    control["all_clips_start_at_rest"] = starts_at_rest
    if starts_at_rest:
        _ray_controls(control, all_states, index)
    keep_for_figs["control_diag"] = control["true_states"]["_twonn_diag"]
    for v in control.values():
        if isinstance(v, dict):
            for k_ in [k_ for k_ in v if k_.startswith("_")]:
                v.pop(k_)
    print("control:", {k_: (round(v["twonn"], 2), round(v["levina_bickel_k20"], 2),
                            {kk: round(vv, 2) for kk, vv in v["mle_vs_k"].items()})
                       for k_, v in control.items() if isinstance(v, dict) and "twonn" in v}, flush=True)
    _figures_and_summary(runs, control, keep_for_figs, timings, t_start)


def _ray_controls(control, all_states, index):
    """Lab data only: every clip starts at rest on one time grid, so the states lie on lines."""
    # Same radii |x0| but a continuous random phase: removes the ray structure (all clips start
    # at rest and share one time grid, so (x, v/omega) = x0 (cos wt_k, -sin wt_k) lies on 52 lines).
    x0 = all_states[index[:, 0], 0, 0]
    phi = np.random.default_rng(SEED).uniform(0, 2 * np.pi, N_POINTS)
    C_norays = np.column_stack([x0 * np.cos(phi), -x0 * np.sin(phi)])
    control["same_radii_random_phase"] = id_estimates(C_norays)
    line_angles = np.sort(np.mod(OMEGA * DT * np.arange(INFO.n_frames - preprocess.MAX_LAG), np.pi))
    gaps = np.diff(np.r_[line_angles, line_angles[0] + np.pi])
    control["ray_structure"] = {
        "n_lines_through_origin": int(len(line_angles)),
        "angle_step_per_frame_rad": OMEGA * DT,
        "gaps_between_line_angles_rad": {"min": gaps.min(), "max": gaps.max(),
                                         "n_gaps_below_0.05": int((gaps < 0.05).sum())},
        "note": "lines at frames k, k+21, k+42 nearly coincide (21 frames ~ half a period), so the "
                "52 lines form 21 bundles of 2-3 lines ~0.011 rad apart; bundles are ~0.149 rad apart",
    }


def _figures_and_summary(runs, control, keep_for_figs, timings, t_start):
    # --- figures --------------------------------------------------------------------------------
    fig_pca_scatter(keep_for_figs)
    fig_spectrum(keep_for_figs, runs)
    fig_r2(runs)
    fig_mds(keep_for_figs["mds"], runs[f"lag{MDS_FIG_LAG}_res{MAIN_RES}"]["mds"])
    fig_intrinsic_dim(runs, control, keep_for_figs)

    summary = {
        "dataset": NAME,
        "description": "Phase 1: PCA, classical MDS, intrinsic dimension of frame-pair point clouds",
        "settings": {"lags": LAGS, "resolutions": RESOLUTIONS, "main_res": MAIN_RES, "n_points": N_POINTS,
                     "seed": SEED, "split": "train clips of (lab-style) split seed 1",
                     "k_range": [0, INFO.n_frames - 1 - preprocess.MAX_LAG],
                     "ds": DS, "ds_check_res": DS_CHECK, "mle_ks": KS, "levina_bickel_k": LB_K,
                     "trustworthiness_k": TRUST_K, "r2": "5-fold CV, linear and kNN (k=10, z-scored axes)",
                     "omega": OMEGA, "dt": DT},
        "runs": runs,
        "control_state_space": control,
        "timings_seconds": timings,
        "runtime_seconds": time.time() - t_start,
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__,
                     "skdim": __import__("skdim").__version__},
    }
    with open(OUT_RES / "summary.json", "w") as f:
        json.dump(_clean(summary), f, indent=1)
    print(f"done in {time.time() - t_start:.1f}s")


# --- figures -------------------------------------------------------------------------------------
def fig_pca_scatter(kf):
    fig = plt.figure(figsize=(15, 4.4 * len(LAGS)))
    for r, lag in enumerate(LAGS):
        d = kf[f"lag{lag}_res{MAIN_RES}"]
        Y, specs = d["scores"], plotting.state_color_specs(NAME, d["states"])
        for cidx, (label, vals, cmap) in enumerate(specs):
            ax = fig.add_subplot(len(LAGS), 3, 3 * r + cidx + 1)
            plotting.scatter(ax, Y[:, :2], vals, cmap=cmap, s=3, xlabel="PC1", ylabel="PC2",
                             title=f"lag {lag}: PC1-PC2, colour = {label}")
        label, vals, cmap = specs[1]
        ax = fig.add_subplot(len(LAGS), 3, 3 * r + 3, projection="3d")
        m = np.abs(vals).max()
        sc = ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2], c=vals, cmap=cmap, vmin=-m, vmax=m, s=2, linewidths=0)
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")
        ax.set_title(f"lag {lag}: PC1-PC3, colour = {label}")
        ax.view_init(elev=22, azim=-55)
        fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.08, shrink=0.7)
    fig.suptitle(f"{NAME}, res {MAIN_RES}, n = {N_POINTS}: PCA scores of frame pairs (frame k, k + lag)",
                 y=1.0)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "pca_scatter_res32.png")
    plt.close(fig)


def fig_spectrum(kf, runs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    comp = np.arange(1, N_EVR + 1)
    for lag in LAGS:
        for res, ls in zip(RESOLUTIONS, ("-", "--")):
            evr = kf[f"lag{lag}_res{res}"]["evr"][:N_EVR]
            kw = dict(color=plotting.LAG_COLORS[lag], ls=ls, lw=1.6, label=f"lag {lag}, res {res}")
            axes[0].semilogy(comp, evr, **kw)
            axes[1].plot(comp, np.cumsum(evr), **kw)
    for t in (0.90, 0.95, 0.99):
        axes[1].axhline(t, color="0.4", lw=0.8, ls=":")
        axes[1].text(N_EVR, t, f"{t:.0%}", va="bottom", ha="right", fontsize=8, color="0.3")
    for ax in axes:
        ax.axvline(2, color="k", lw=0.8, ls=":")
    axes[0].text(2.3, axes[0].get_ylim()[1] * 0.6, "true dim = 2", fontsize=8)
    n95 = ", ".join(f"lag {l}: {runs[f'lag{l}_res{MAIN_RES}']['n_pcs_for_variance'][0.95]}" for l in LAGS)
    axes[0].set(xlabel="principal component", ylabel="explained-variance ratio",
                title="Explained variance per PC (first 50)")
    axes[1].set(xlabel="number of PCs", ylabel="cumulative explained variance", ylim=(0, 1.02),
                title=f"Cumulative variance; PCs for 95% at res {MAIN_RES}: {n95}")
    axes[0].legend(ncol=2)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "pca_spectrum.png")
    plt.close(fig)


def fig_r2(runs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, target in zip(axes, ("x", "v")):
        for lag in LAGS:
            r2 = runs[f"lag{lag}_res{MAIN_RES}"]["r2"]
            col = plotting.LAG_COLORS[lag]
            ax.plot(DS, [r2[d]["linear"][target] for d in DS], "-o", color=col, ms=6, lw=1.6)
            ax.plot(DS, [r2[d]["knn"][target] for d in DS], "--s", color=col, ms=6, lw=1.6, mfc="white")
        ax.axhline(1, color="0.5", lw=0.8)
        ax.set(xlabel="number of PCs d", xticks=DS, title=f"R$^2$ of {target} from the top d PCs (res {MAIN_RES})")
    axes[0].set_ylabel("5-fold CV R$^2$")
    lo = min(min(runs[f"lag{l}_res{MAIN_RES}"]["r2"][d][m][t] for l in LAGS for d in DS
                 for m in ("linear", "knn") for t in ("x", "v")), 0)
    axes[0].set_ylim(max(lo - 0.05, -0.5), 1.05)
    handles = [Line2D([], [], color=plotting.LAG_COLORS[l], lw=2, label=f"lag {l}") for l in LAGS]
    handles += [Line2D([], [], color="0.3", ls="-", marker="o", label="linear"),
                Line2D([], [], color="0.3", ls="--", marker="s", mfc="white", label="kNN (k=10)")]
    axes[1].legend(handles=handles, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "r2_vs_d_res32.png")
    plt.close(fig)


def fig_mds(mdsfig, mds_summary):
    emb, scores, evals, s2 = mdsfig
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for i in range(3):
        ax = axes[i]
        ax.scatter(scores[:, i], emb[:, i], s=3, color=plotting.LAG_COLORS[MDS_FIG_LAG], linewidths=0)
        lim = np.abs(scores[:, i]).max() * 1.05
        ax.plot([-lim, lim], [-lim, lim], color="k", lw=0.8, ls=":")
        ax.set(xlabel=f"PCA score {i + 1}", ylabel=f"MDS coordinate {i + 1} (sign-matched)",
               title=f"axis {i + 1}: max |diff| = {mds_summary['max_abs_diff_per_axis'][i]:.1e}")
    ax = axes[3]
    j = np.arange(1, len(evals) + 1)
    ax.semilogy(j, s2, "o", color="0.3", ms=8, mfc="white", label="PCA  s$_i^2$")
    ax.semilogy(j, evals, "x", color=plotting.LAG_COLORS[MDS_FIG_LAG], ms=7, label="MDS eigenvalue")
    ax.set(xlabel="component i", ylabel="value", xticks=j,
           title=f"eigenvalue / s$^2$ in [{np.min(evals / s2):.6f}, {np.max(evals / s2):.6f}]")
    ax.legend()
    fig.suptitle(f"Classical MDS vs PCA, lag {MDS_FIG_LAG}, res {MAIN_RES}: max |diff| over 10 axes = "
                 f"{mds_summary['max_abs_diff']:.1e} ({mds_summary['relative_to_max_score']:.1e} of max score)",
                 y=1.03)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "mds_vs_pca_lag4.png")
    plt.close(fig)


def fig_intrinsic_dim(runs, control, kf):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    xs = np.array(KS)
    for lag in LAGS:
        col = plotting.LAG_COLORS[lag]
        for res, ls in zip(RESOLUTIONS, ("-", "--")):
            idr = runs[f"lag{lag}_res{res}"]["intrinsic_dim"]
            ys = [idr["mle_vs_k"][k] for k in KS]
            ax.plot(xs, ys, ls=ls, marker="o", ms=5, color=col, lw=1.6,
                    mfc=col if res == MAIN_RES else "white")
            ax.plot(2, idr["twonn"], marker="*" if res == MAIN_RES else "P", ms=11 if res == MAIN_RES else 8,
                    color=col, mfc=col if res == MAIN_RES else "white", ls="none")
    ct, cn = control["true_states"], control.get("same_radii_random_phase")
    ax.plot(xs, [ct["mle_vs_k"][k] for k in KS], "-D", color="k", ms=4, lw=1.4)
    ax.plot(2, ct["twonn"], "*", color="k", ms=11)
    if cn is not None:
        ax.plot(xs, [cn["mle_vs_k"][k] for k in KS], ":D", color="0.55", ms=4, lw=1.4)
        ax.plot(2, cn["twonn"], "*", color="0.55", ms=11)
    ax.axhline(2, color="k", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xticks([2, *KS])
    ax.set_xticklabels(["TwoNN", *map(str, KS)])
    ax.set(xlabel="neighbourhood size k (Levina-Bickel MLE); TwoNN at the left",
           ylabel="intrinsic-dimension estimate",
           title="Dimension estimate vs scale (duplicates removed)")
    handles = [Line2D([], [], color=plotting.LAG_COLORS[l], lw=2, label=f"lag {l}") for l in LAGS]
    handles += [Line2D([], [], color="0.3", ls=ls, marker="o", mfc="0.3" if i == 0 else "white", label=f"res {r}")
                for i, (r, ls) in enumerate(zip(RESOLUTIONS, ("-", "--")))]
    handles += [Line2D([], [], color="k", marker="D", ms=4, label="true states (x, v/$\\omega$)")]
    if cn is not None:
        handles += [Line2D([], [], color="0.55", ls=":", marker="D", ms=4, label="same radii, random phase")]
    ax.legend(handles=handles, ncol=2, loc="upper left", fontsize=8)

    ax = axes[1]
    lag, res = TWONN_FIG
    xlm, ylm = kf["twonn_diag"]
    d = runs[f"lag{lag}_res{res}"]["intrinsic_dim"]["twonn"]
    ax.scatter(xlm, ylm, s=4, color=plotting.LAG_COLORS[lag], linewidths=0, label=f"lag {lag}, res {res} images")
    xx = np.array([0, xlm.max()])
    ax.plot(xx, d * xx, color=plotting.LAG_COLORS[lag], lw=1.6, label=f"fit: slope d = {d:.2f}")
    cx, cy = kf["control_diag"]
    dc = control["true_states"]["twonn"]
    ax.scatter(cx, cy, s=4, color="0.6", linewidths=0, label="true states (x, v/$\\omega$)")
    ax.plot([0, cx.max()], [0, dc * cx.max()], color="k", lw=1.2, ls="--", label=f"fit: slope d = {dc:.2f}")
    ax.set(xlabel="log $\\mu$  ($\\mu = r_2 / r_1$)", ylabel="$-\\log(1 - F(\\mu))$",
           title="TwoNN diagnostic (largest 10% of $\\mu$ discarded)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "intrinsic_dimension.png")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="spring_mass")
    ap.add_argument("--res", default="32,64", help="comma-separated resolutions; the first must be 32")
    a = ap.parse_args()
    configure(a.dataset, tuple(int(r) for r in a.res.split(",")))
    main()
