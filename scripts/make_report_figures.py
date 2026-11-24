"""Figures for the mid-project pre-draft (reports/pre_draft_proposal.tex).

Everything is drawn from saved Phase 1-3 results (no re-fitting except one quick plain-DMD fit
for the pipeline overview). Output: reports/figures/fig*.png at 300 dpi, sized for the IEEE
two-column layout (one column = 3.5 in, two columns = 7.16 in).

Run:  python -I scripts/make_report_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy.integrate import quad  # noqa: E402
from scipy.special import ellipk  # noqa: E402

from src import data, dmd, settings  # noqa: E402
from src.preprocess import states_mid  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

OUT = ROOT / "reports" / "figures"
RES = ROOT / "results"
ONE, TWO = 3.5, 7.16
COL = {"PCA": "#495057", "Isomap": "#1c7ed6", "t-SNE": "#ae3ec9", "Diffusion map": "#e8590c"}
LAG = settings.MAIN_LAG
G, L = 9.81, 0.5
C = 3 * G / (2 * L)
W0 = np.sqrt(C)


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.grid": True, "grid.alpha": 0.25,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "lines.linewidth": 1.2,
    })


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def sc(ax, Y, c, cmap, s=1.2, three_d=False, angle=False):
    kw = {}
    if angle:
        kw = {"vmin": -np.pi, "vmax": np.pi}
    elif cmap == "coolwarm":
        m = np.abs(c).max()
        kw = {"vmin": -m, "vmax": m}
    if three_d:
        return ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2], c=c, cmap=cmap, s=s, linewidths=0, **kw)
    return ax.scatter(Y[:, 0], Y[:, 1], c=c, cmap=cmap, s=s, linewidths=0, rasterized=True, **kw)


def clean3d(ax):
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.view_init(elev=24, azim=-58)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor("white")


def wrap(t):
    return data.wrap_angle(t)


# --- Fig 1: pipeline overview (spring) ---------------------------------------------------------
def fig_pipeline():
    name = settings.SPRING
    E = np.load(RES / "phase3/spring/embeddings.npz", allow_pickle=False)
    F = np.load(RES / "phase3/spring/forecasts.npz", allow_pickle=False)
    test_clips = F["test_clips"]
    row = int(F["lookup_clip_rows"][0])
    clip = int(test_clips[row])
    frames32 = np.load(ROOT / "data/processed" / f"{name}_frames_gray32.npy", mmap_mode="r")
    k = 5
    fit_idx = E["fit_index"]
    Yfit = E["isomap2_fit"]
    v = states_mid(name, fit_idx, LAG)[:, 1]
    trajs = [E["isomap2_train"][i] for i in range(E["isomap2_train"].shape[0])]
    X, Xp = dmd.snapshot_pairs(trajs)
    r = dmd.exact_dmd(X, Xp, rank=None)
    lam = r["lam"]

    fig = plt.figure(figsize=(TWO, 1.75))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 1.0, 1.25, 1.2, 1.2], wspace=0.6)
    for j, (kk, lab) in enumerate(((k, f"frame $k$"), (k + LAG, f"frame $k+{LAG}$"))):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(data.load_frame(name, clip, kk)[16:112, :], interpolation="nearest")
        ax.set_title(lab); ax.axis("off")
    ax = fig.add_subplot(gs[0, 2])
    pair = np.concatenate([frames32[clip, k], np.ones((32, 2)), frames32[clip, k + LAG]], axis=1)
    ax.imshow(pair, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title("gray, $32\\times32$, stacked\n$\\mathbf{x}_k\\in\\mathbb{R}^{2048}$"); ax.axis("off")
    ax = fig.add_subplot(gs[0, 3])
    s = sc(ax, Yfit, v, "coolwarm", s=1.0)
    tr = E["isomap2_test"][row]
    ax.plot(tr[:, 0], tr[:, 1], color="k", lw=0.9)
    ax.annotate("", xy=tr[6], xytext=tr[3], arrowprops=dict(arrowstyle="->", color="k", lw=0.9))
    ax.set_title("Isomap embedding\n(color = velocity $v$)")
    ax.set_xticks([]); ax.set_yticks([])
    ax = fig.add_subplot(gs[0, 4])
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), color="0.6", lw=0.8)
    ax.scatter(lam.real, lam.imag, s=14, color=COL["Isomap"], zorder=3)
    w = dmd.oscillation_frequencies(lam, 1 / 60)
    w = w[w > 1][0]
    top = lam[np.argmax(lam.imag)]
    ax.annotate(f"$\\omega=\\arg\\lambda/\\Delta t$\n$={w:.2f}$ rad/s\n(true 8.94)", xy=(top.real, top.imag),
                xytext=(-0.9, -0.62), fontsize=6.2, arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.set_aspect("equal"); ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15)
    ax.set_title("DMD eigenvalues\n$y_{k+1}\\approx A y_k$")
    ax.set_xlabel("Re $\\lambda$"); ax.set_ylabel("Im $\\lambda$", labelpad=1)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    axs = fig.axes
    inv = fig.transFigure.inverted()
    for a, b in ((axs[1], axs[2]), (axs[2], axs[3]), (axs[3], axs[4])):
        ra = a.get_window_extent(rend).transformed(inv)
        rb = b.get_tightbbox(rend).transformed(inv)
        y = 0.5 * (ra.y0 + ra.y1)
        fig.add_artist(FancyArrowPatch((ra.x1 + 0.006, y), (rb.x0 - 0.006, y), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=8, color="0.3", lw=0.9))
    save(fig, "fig1_pipeline.png")


# --- Teaser (first page): the whole paper on the pendulum ---------------------------------------
def physics_constants():
    """g from the small-angle pendulum (Isomap Hankel DMD per amplitude bin, extrapolated to A = 0,
    with the known rod length L) and k/m from the spring (Isomap, q = 10): omega^2."""
    Ssm = json.load(open(RES / "phase3/pendulum_small/summary.json"))
    st = data.load_states(settings.PENDULUM_SMALL)
    train = np.array(sorted(data.load_split(settings.PENDULUM_SMALL, 1)["train"]))
    th, om = st[train, 0, 0], st[train, 0, 1]
    A = np.arccos(np.clip(-(0.5 * om**2 - C * np.cos(th)) / C, -1, 1))
    edges = np.quantile(A, [0, 0.25, 0.5, 0.75, 1.0])
    b = np.clip(np.searchsorted(edges, A, side="right") - 1, 0, 3)
    A2 = np.array([np.sum(A[b == i] ** 4) / np.sum(A[b == i] ** 2) for i in range(4)])
    w = np.array(Ssm["frequency_vs_amplitude"]["results"]["isomap2"]["hankel"]["omega"])
    w0 = np.polyfit(A2, w, 1)[1]
    Ssp = json.load(open(RES / "phase3/spring/summary.json"))
    ws = Ssp["dmd"]["isomap2"]["hankel"]["10"]["gd"]["fundamental"]["omega"]
    return {"omega0": float(w0), "g": float(2 * L * w0**2 / 3), "km": float(ws**2)}


PHYS = {}


def fig_teaser():
    name = settings.PENDULUM
    pca = np.load(RES / f"phase1/{name}/pca_lag{LAG}_res32.npz", allow_pickle=False)
    it = np.load(RES / "phase2/isomap_tsne/embeddings_pendulum.npz", allow_pickle=False)
    dm = np.load(RES / "phase2/dm_pendulum/dm_lag8.npz", allow_pickle=False)
    for z in (pca, dm):
        if not np.array_equal(z["index"], it["index"]):
            raise ValueError("embeddings are not on the same point set")
    st = it["states_mid"]
    th, om = wrap(st[:, 0]), st[:, 1]
    sel = dm["sel3"] if "sel3" in dm.files else dm["selected_3"]
    emb = [("PCA", pca["scores"][:, :3], "PCA", (22, -58)),
           ("Isomap", it["isomap_k5"][:, :3], "Isomap", (30, -62)),
           ("t-SNE", it["tsne_perp30_seed0"], "t-SNE", None),
           ("Diffusion map", dm["psi"][:, 1:][:, sel], "Diffusion map", (24, -48))]
    comp = json.load(open(RES / "phase2/comparison.json"))["pendulum"]["methods"]
    S = json.load(open(RES / "phase3/pendulum/summary.json"))
    Z = np.load(RES / "phase3/pendulum/trajectories.npz", allow_pickle=False)

    fig = plt.figure(figsize=(TWO, 3.05))
    T = dict(fontsize=7.2, linespacing=1.15)

    # (a) input frames
    clip, k = 4, 20
    for (kk, lab), box in zip(((k, "frame $k$"), (k + LAG, "frame $k+8$")),
                              ([0.010, 0.50, 0.072, 0.29], [0.010, 0.14, 0.072, 0.29])):
        ax = fig.add_axes(box)
        ax.imshow(data.load_frame(name, clip, kk)[8:120, 8:120], interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_ylabel(lab, fontsize=6.2, labelpad=1)
    fig.text(0.046, 0.83, "(a) video:\nframe pairs", ha="center", va="bottom", **T)

    # (b) the four embeddings, colored by angle (top) and velocity (bottom)
    x0, w, gap = 0.13, 0.122, 0.005
    rows = ((0.49, th, "twilight", True), (0.09, om, "coolwarm", False))
    for j, (lab, Y, key, view) in enumerate(emb):
        left = x0 + j * (w + gap)
        for (bottom, col, cmap, is_angle) in rows:
            three = view is not None
            ax = fig.add_axes([left, bottom, w, 0.37], projection="3d" if three else None)
            sc(ax, Y, col, cmap, s=0.35 if three else 0.45, three_d=three, angle=is_angle)
            if three:
                ax.view_init(elev=view[0], azim=view[1])
                ax.set_box_aspect(None, zoom=1.25)
            ax.set_axis_off()
        d = 3 if view is not None else 2
        r = comp[key][f"r2_d{d}"]
        fig.text(left + w / 2, 0.865, f"{lab} ({d}-D)", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        fig.text(left + w / 2, 0.035, f"{r['linear']['omega']:.2f} / {r['knn']['omega']:.2f}",
                 ha="center", va="bottom", fontsize=6.3, color="0.2")
    fig.text(x0 + 2 * (w + gap) - gap / 2, 0.93, "(b) four embeddings of the same frame pairs",
             ha="center", va="bottom", **T)
    fig.text(x0 - 0.008, 0.675, "color = angle $\\theta$", rotation=90, ha="center", va="center", fontsize=6.3)
    fig.text(x0 - 0.008, 0.275, "color = velocity $\\omega$", rotation=90, ha="center", va="center", fontsize=6.3)
    fig.text(x0 - 0.004, 0.035, "$R^2$ of $\\omega$ (linear / kNN):", ha="right", va="bottom", fontsize=6.0, color="0.2")
    cx = x0 + 4 * (w + gap) + 0.002
    for (bottom, col, cmap, is_angle), lab in zip(rows, ("$\\theta$", "$\\omega$")):
        cax = fig.add_axes([cx, bottom + 0.06, 0.006, 0.25])
        if is_angle:
            norm = plt.Normalize(-np.pi, np.pi)
        else:
            m = np.abs(om).max(); norm = plt.Normalize(-m, m)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cb.ax.tick_params(labelsize=5.5, length=2, pad=1)
        if is_angle:
            cb.set_ticks([-3, 0, 3])
        cb.ax.set_title(lab, fontsize=6.3, pad=2)

    # (c) DMD: frequency vs energy
    ax = fig.add_axes([0.80, 0.625, 0.19, 0.27])
    tr = Z["clips_train"]
    ax.scatter(Z["E_over_c"][tr], Z["exact_omega"][tr], s=0.5, color="0.78", rasterized=True)
    ee = np.r_[np.linspace(-0.999, 0.995, 160), np.linspace(1.005, 2.8, 120)]
    ax.plot(ee, [omega_exact(e) for e in ee], "k-", lw=0.9, label="exact")
    xs = [b["E_over_c_mean"] for b in S["frequency_vs_energy"]]
    ys = [b["methods"]["Isomap-3"]["dominant_omega"] for b in S["frequency_vs_energy"]]
    ax.scatter(xs, ys, s=12, color=COL["Isomap"], edgecolor="white", lw=0.5, zorder=4, label="DMD")
    ax.axvline(1, color="0.5", lw=0.6, ls="--")
    ax.set_xlabel("energy $E/c$", labelpad=0, fontsize=6.3); ax.set_ylabel("freq. (rad/s)", labelpad=1, fontsize=6.3)
    ax.tick_params(labelsize=5.6, pad=1)
    ax.set_ylim(0, 13)
    ax.set_title("(c) DMD frequency vs energy", **T)
    ax.legend(frameon=False, fontsize=5.6, loc="upper left", handletextpad=0.3, borderaxespad=0.1)

    # (d) physics recovered: phase portrait from Isomap coordinates + constants from DMD frequencies
    Ytr, sttr = Z["Y_train_Isomap-3"], Z["train_states_mid"]
    cen = Ytr[:, :2].mean(0)
    phi = np.arctan2(Ytr[:, 1] - cen[1], Ytr[:, 0] - cen[0])
    best = None
    for sgn in (1, -1):                       # one global rotation / reflection fixes the angle origin
        dlt = np.angle(np.mean(np.exp(1j * (sttr[:, 0] - sgn * phi))))
        Rlen = np.abs(np.mean(np.exp(1j * (sttr[:, 0] - sgn * phi))))
        if best is None or Rlen > best[2]:
            best = (sgn, dlt, Rlen)
    sgn, dlt, _ = best
    a_, b_ = np.polyfit(Ytr[:, 2], sttr[:, 1], 1)  # one global scale fixes the velocity units
    ax = fig.add_axes([0.80, 0.205, 0.19, 0.29])
    te = Z["clips_test"]
    for c in te:
        Y = Z["traj_Isomap-3"][c]
        th_h = wrap(sgn * np.arctan2(Y[:, 1] - cen[1], Y[:, 0] - cen[0]) + dlt)
        om_h = a_ * Y[:, 2] + b_
        colr = "#ae3ec9" if Z["rotating"][c] else "#2f9e44"
        ax.scatter(th_h, om_h, s=0.6, color=colr, linewidths=0, rasterized=True)
    tt = np.linspace(-np.pi, np.pi, 300)
    w0 = np.sqrt(C)
    ax.plot(tt, 2 * w0 * np.cos(tt / 2), "k--", lw=0.7)
    ax.plot(tt, -2 * w0 * np.cos(tt / 2), "k--", lw=0.7)
    ax.set_xlim(-np.pi, np.pi); ax.set_ylim(-16, 16)
    ax.set_xticks([-3, 0, 3]); ax.tick_params(labelsize=5.6, pad=1)
    ax.set_xlabel("recovered angle (rad)", labelpad=0, fontsize=6.3)
    ax.set_ylabel("velocity (rad/s)", labelpad=1, fontsize=6.3)
    ax.set_title("(d) physics recovered from video", **T)
    ax.plot([], [], "o", ms=2.5, color="#2f9e44", label="swinging")
    ax.plot([], [], "o", ms=2.5, color="#ae3ec9", label="spinning")
    ax.plot([], [], "k--", lw=0.7, label="separatrix (theory)")
    ax.legend(frameon=False, fontsize=5.4, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.215),
              handletextpad=0.2, columnspacing=0.6, handlelength=1.2)
    fig.text(0.895, 0.012, f"from DMD frequencies:  $g$ = {PHYS['g']:.2f} m/s$^2$ (true 9.81)\nspring $k/m$ = {PHYS['km']:.1f} (true 80)",
             ha="center", va="bottom", fontsize=5.8, color="0.1", linespacing=1.2,
             bbox=dict(boxstyle="round,pad=0.25", fc="#f1f3f5", ec="none"))

    for xa, xb in ((0.085, 0.108), (0.71, 0.75)):
        fig.add_artist(FancyArrowPatch((xa, 0.47), (xb, 0.47), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=9, color="0.3", lw=1.0))
    fig.savefig(OUT / "fig0_teaser.png", bbox_inches=None, pad_inches=0)
    plt.close(fig)
    print("wrote fig0_teaser.png")


# --- Fig 2: example frames ----------------------------------------------------------------------
def fig_frames():
    rows = [(settings.SPRING, 777, "spring\u2013mass"), (settings.PENDULUM, 4, "pendulum")]
    fig, axes = plt.subplots(2, 1, figsize=(ONE, 1.35))
    for ax, (name, clip, lab) in zip(axes, rows):
        ims = []
        for k in range(0, 60, 10):
            im = data.load_frame(name, clip, k)
            if name == settings.SPRING:
                im = im[24:104]
            ims += [im, np.full((im.shape[0], 4, 3), 255, np.uint8)]
        ax.imshow(np.concatenate(ims[:-1], axis=1))
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_ylabel(lab, rotation=0, ha="right", va="center", labelpad=4)
    axes[1].set_xlabel("frames 0, 10, 20, 30, 40, 50 (one every 1/6 s)")
    save(fig, "fig2_frames.png")


# --- Fig 3: PCA at lag 1 vs lag 8 (pendulum) ---------------------------------------------------
def fig_pca_lag():
    name = settings.PENDULUM
    fig, axes = plt.subplots(2, 2, figsize=(ONE, 3.0))
    for r_, lag in enumerate((1, 8)):
        z = np.load(RES / f"phase1/{name}/pca_lag{lag}_res32.npz", allow_pickle=False)
        st = states_mid(name, z["index"], lag)
        Y = z["scores"][:, :2]
        a = sc(axes[r_, 0], Y, wrap(st[:, 0]), "twilight", angle=True)
        b = sc(axes[r_, 1], Y, st[:, 1], "coolwarm")
        axes[r_, 0].set_ylabel(f"$\\tau={lag}$\nPC2")
        for ax in axes[r_]:
            ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_title("color = angle $\\theta$")
    axes[0, 1].set_title("color = angular velocity $\\omega$")
    for ax in axes[1]:
        ax.set_xlabel("PC1")
    fig.colorbar(a, ax=axes[:, 0], fraction=0.05, pad=0.02, ticks=[-3, 0, 3])
    fig.colorbar(b, ax=axes[:, 1], fraction=0.05, pad=0.02)
    save(fig, "fig3_pca_lag.png")


# --- Fig 4: PCA variance and intrinsic dimension ----------------------------------------------
def fig_dimension():
    fig, axes = plt.subplots(1, 2, figsize=(ONE, 1.75))
    ax = axes[0]
    for name, lab, colr in ((settings.SPRING, "spring", "#1c7ed6"), (settings.PENDULUM, "pendulum", "#e8590c")):
        z = np.load(RES / f"phase1/{name}/pca_lag{LAG}_res32.npz", allow_pickle=False)
        cum = np.cumsum(z["explained_variance_ratio"])
        n90 = int(np.searchsorted(cum, 0.9) + 1)
        ax.plot(np.arange(1, 201), cum[:200], color=colr, label=lab)
        ax.plot([n90], [0.9], "o", ms=3, color=colr)
        ax.annotate(str(n90), (n90, 0.9), xytext=(n90 * 1.15, 0.78), fontsize=6, color=colr)
    ax.axhline(0.9, color="0.4", lw=0.7, ls=":")
    ax.axvline(2, color="k", lw=0.7, ls="--")
    ax.text(2.3, 0.03, "true $d=2$", fontsize=6)
    ax.text(0.85, 0.92, "90%", fontsize=5.5, color="0.4", ha="left", va="bottom")
    ax.set_xscale("log"); ax.set_ylim(0, 1.02)
    ax.set_xlabel("number of PCs"); ax.set_ylabel("cumulative variance")
    ax.set_title("(a) PCA"); ax.legend(loc="center right", frameon=False)
    ax = axes[1]
    sp = json.load(open(RES / f"phase1/{settings.SPRING}/summary.json"))
    pe = json.load(open(RES / f"phase1/{settings.PENDULUM}/summary.json"))
    ks = [5, 10, 20, 40, 80, 160]
    curves = [
        ("spring, frames", sp["runs"][f"lag{LAG}_res32"]["intrinsic_dim"]["mle_vs_k"], "#1c7ed6", "-"),
        ("spring, true states", sp["control_state_space"]["true_states"]["mle_vs_k"], "#1c7ed6", ":"),
        ("pendulum, frames", pe["per_setting"][f"lag{LAG}_res32"]["intrinsic_dim"]["mle_vs_k"], "#e8590c", "-"),
        ("pendulum, true states", pe["control_true_state"]["mle_vs_k"], "#e8590c", ":"),
    ]
    for lab, cv, colr, ls in curves:
        ax.plot(ks, [cv[str(k)] for k in ks], ls, color=colr, marker="o", ms=2.5, label=lab)
    ax.axhline(2, color="k", lw=0.7, ls="--")
    ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
    ax.minorticks_off()
    ax.set_ylim(1.5, 5); ax.set_xlabel("neighbors $k$"); ax.set_ylabel("estimated $d$")
    ax.set_title("(b) neighbor-counting estimate"); ax.legend(loc="upper left", frameon=False, fontsize=5.5)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig4_dimension.png")


# --- Fig 5: method comparison at lag 8 ---------------------------------------------------------
def _embeddings(short, name):
    pca = np.load(RES / f"phase1/{name}/pca_lag{LAG}_res32.npz", allow_pickle=False)
    it = np.load(RES / f"phase2/isomap_tsne/embeddings_{short}.npz", allow_pickle=False)
    dm = np.load(RES / f"phase2/dm_{short}/dm_lag{LAG}.npz", allow_pickle=False)
    sel = dm["selected_3"] if "selected_3" in dm.files else dm["sel3"]
    if short == "spring":
        sel = (dm["selected_2"] if "selected_2" in dm.files else dm["sel2"])
    return {"PCA": pca["scores"][:, :3], "Isomap": it["isomap_k5"][:, :3], "t-SNE": it["tsne_perp30_seed0"],
            "Diffusion map": dm["psi"][:, 1:][:, sel]}, it["states_mid"]


def fig_comparison():
    comp = json.load(open(RES / "phase2/comparison.json"))
    methods = ("PCA", "Isomap", "t-SNE", "Diffusion map")
    fig = plt.figure(figsize=(TWO, 3.4))
    for r_, (short, name, vel, vlab) in enumerate((("spring", settings.SPRING, "v", "$v$"),
                                                  ("pendulum", settings.PENDULUM, "omega", "$\\omega$"))):
        emb, st = _embeddings(short, name)
        for c_, m in enumerate(methods):
            Y = emb[m]
            three = short == "pendulum" and Y.shape[1] >= 3
            d = 3 if three else 2
            res = comp[short]["methods"][m].get(f"r2_d{d}") or comp[short]["methods"][m]["r2_d2"]
            ax = fig.add_subplot(2, 4, 4 * r_ + c_ + 1, projection="3d" if three else None)
            sc(ax, Y, st[:, 1], "coolwarm", s=0.8 if three else 1.0, three_d=three)
            if three:
                clean3d(ax)
            else:
                ax.set_xticks([]); ax.set_yticks([])
            ttl = f"{m} ({d}-D)\n{vlab}: R$^2$ lin {res['linear'][vel]:.2f} / kNN {res['knn'][vel]:.2f}"
            ax.set_title(ttl, fontsize=7, pad=2)
        fig.text(0.005, 0.75 - 0.47 * r_, "spring" if r_ == 0 else "pendulum", rotation=90, va="center",
                 fontsize=8, fontweight="bold")
    fig.subplots_adjust(left=0.03, right=0.99, wspace=0.12, hspace=0.32, top=0.92, bottom=0.02)
    save(fig, "fig5_comparison.png")


# --- Fig 6: Isomap residual variance and t-SNE perplexity --------------------------------------
def fig_isomap_tsne():
    d = json.load(open(RES / "phase2/isomap_tsne/summary.json"))["systems"]
    it = np.load(RES / "phase2/isomap_tsne/embeddings_pendulum.npz", allow_pickle=False)
    om = it["states_mid"][:, 1]
    fig = plt.figure(figsize=(TWO, 1.75))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 1, 1, 1], wspace=0.25)
    ax = fig.add_subplot(gs[0, 0])
    for sys_, lab, colr in (("spring_mass_randphase", "spring", "#1c7ed6"), ("single_pendulum", "pendulum", "#e8590c")):
        for k, ls in (("5", "-"), ("40", ":")):
            rv = d[sys_]["isomap"][k]["residual_variance"]
            ax.plot([1, 2, 3, 4, 5], [rv[str(i)] for i in range(1, 6)], ls, color=colr, marker="o", ms=2.5,
                    label=f"{lab}, $k={k}$")
    ax.set_xlabel("Isomap dimension"); ax.set_ylabel("residual variance")
    ax.set_xticks([1, 2, 3, 4, 5]); ax.set_title("(a) Isomap: elbow at 2 vs 3")
    ax.legend(frameon=False, fontsize=5.5)
    for j, p in enumerate((10, 30, 100)):
        ax = fig.add_subplot(gs[0, j + 1])
        sc(ax, it[f"tsne_perp{p}_seed0"], om, "coolwarm", s=0.8)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(("(b) " if j == 0 else "") + f"t-SNE, perplexity {p}")
    save(fig, "fig6_isomap_tsne.png")


# --- Fig 7: diffusion-map harmonics (pendulum, lag 1) -----------------------------------------
def fig_harmonics():
    z = np.load(RES / "phase2/dm_pendulum/dm_lag1.npz", allow_pickle=False)
    r, mu = z["r"], z["mu"]
    fig, axes = plt.subplots(1, 2, figsize=(ONE, 1.55), gridspec_kw={"width_ratios": [1.7, 1]})
    ax = axes[0]
    k = np.arange(1, len(r) + 1)
    hi = {1, 2, 27}
    ax.bar(k, r, color=["#e8590c" if i in hi else "#adb5bd" for i in k], width=0.8)
    ax.text(1.5, r[0] + 0.03, "$\\psi_1,\\psi_2$", ha="left", fontsize=6)
    ax.text(27, r[26] + 0.03, "$\\psi_{27}$", ha="center", fontsize=6)
    ax.set_xlabel("eigenvector $k$"); ax.set_ylabel("$r_k$ (new direction?)")
    ax.set_title("(a) harmonic test, $\\tau=1$"); ax.set_ylim(0, 1.15)
    ax = axes[1]
    ratio = mu[1:27] / mu[1]
    m = np.repeat(np.arange(1, 14), 2)
    ax.plot(m, ratio, "o", ms=2.5, color="#e8590c", label="measured $\\mu_k/\\mu_1$")
    mm = np.linspace(1, 13, 100)
    ax.plot(mm, mm**2, "k-", lw=0.8, label="$m^2$ (circle)")
    ax.set_xlabel("harmonic order $m$"); ax.set_title("(b) eigenvalue ratios")
    ax.legend(frameon=False, fontsize=5.5, loc="lower right")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig7_harmonics.png")


# --- Fig 8: small-angle pendulum frequency vs amplitude ----------------------------------------
def omega_lib(A):
    return np.pi * W0 / (2 * ellipk(np.sin(A / 2) ** 2))


def fig_small_amplitude():
    S = json.load(open(RES / "phase3/pendulum_small/summary.json"))
    st = data.load_states(settings.PENDULUM_SMALL)
    train = np.array(sorted(data.load_split(settings.PENDULUM_SMALL, 1)["train"]))
    th, om = st[train, 0, 0], st[train, 0, 1]
    E = 0.5 * om**2 - C * np.cos(th)
    A = np.arccos(np.clip(-E / C, -1, 1))
    edges = np.quantile(A, [0, 0.25, 0.5, 0.75, 1.0])
    b = np.clip(np.searchsorted(edges, A, side="right") - 1, 0, 3)
    ref = np.array([np.sum(A[b == i] ** 2 * omega_lib(A[b == i])) / np.sum(A[b == i] ** 2) for i in range(4)])
    Amean = np.array([np.degrees(A[b == i].mean()) for i in range(4)])
    pooled_ref = np.sum(A**2 * omega_lib(A)) / np.sum(A**2)
    fig, ax = plt.subplots(figsize=(ONE, 2.0))
    aa = np.linspace(0, np.radians(21), 200)
    ax.plot(np.degrees(aa), omega_lib(aa), "k-", lw=1, label="exact $2\\pi/T(A)$")
    ax.plot(Amean, ref, "s", mfc="white", mec="k", ms=5, label="exact, bin average", zorder=2)
    ax.axhline(W0, color="0.5", lw=0.7, ls=":")
    ax.text(0.3, W0 + 0.0012, "$\\omega_0=\\sqrt{3g/2L}$", fontsize=6, color="0.35")
    res = S["frequency_vs_amplitude"]["results"]
    for j, (key, lab) in enumerate((("isomap2", "Isomap"), ("dm2", "Diffusion map"), ("pca10", "PCA"))):
        h = res[key]["hankel"]
        y = np.array(h["omega"]); ci = np.array(h["boot_ci95"])
        lab2 = f"{lab} ($q={h['q']}$)" if key != "pca10" else f"PCA-10 ($q={h['q']}$)"
        ax.errorbar(Amean + (j - 1) * 0.35, y, yerr=[y - ci[:, 0], ci[:, 1] - y], fmt="o", ms=3,
                    color=COL[lab], capsize=1.5, lw=0.8, label=lab2, zorder=3)
    ax.set_xlabel("amplitude $A$ (degrees)"); ax.set_ylabel("$\\omega$ (rad/s)")
    ax.set_xlim(0, 21)
    ax.legend(frameon=False, fontsize=5.8, loc="lower left", ncol=2)
    save(fig, "fig8_small_amplitude.png")
    return {"pooled_A2_ref": float(pooled_ref), "bin_ref": ref.tolist(), "A_mean_deg": Amean.tolist()}


# --- Fig 9: full pendulum frequency vs energy ---------------------------------------------------
def omega_exact(e):  # e = E / c
    if e < 1:
        return omega_lib(np.arccos(-e))
    T = quad(lambda t: 1 / np.sqrt(2 * C * (e + np.cos(t))), 0, 2 * np.pi, limit=200)[0]
    return 2 * np.pi / T


def fig_energy():
    S = json.load(open(RES / "phase3/pendulum/summary.json"))
    Z = np.load(RES / "phase3/pendulum/trajectories.npz", allow_pickle=False)
    tr = Z["clips_train"]
    fig, ax = plt.subplots(figsize=(ONE, 2.1))
    ax.scatter(Z["E_over_c"][tr], Z["exact_omega"][tr], s=1, color="0.75", label="training clips (exact)", rasterized=True)
    ee = np.r_[np.linspace(-0.999, 0.995, 200), np.linspace(1.005, 2.8, 150)]
    ax.plot(ee, [omega_exact(e) for e in ee], "k-", lw=0.9)
    er = ee[ee > 1]
    ax.plot(er, [2 * omega_exact(e) for e in er], color="#e8590c", lw=0.7, ls=(0, (3, 2)), alpha=0.6,
            label="2 $\\times$ exact (second harmonic)")
    ax.axvline(1, color="0.4", lw=0.7, ls="--")
    ax.text(1.03, 0.6, "separatrix", fontsize=6, color="0.35", ha="left")
    for b in S["frequency_vs_energy"]:
        x = b["E_over_c_mean"]
        ax.plot([x - 0.07, x + 0.07], [b["Omega_mean"]] * 2, "k-", lw=2)
    for m, colr, mk, zo in (("DM-4", COL["Diffusion map"], "s", 3), ("Isomap-3", COL["Isomap"], "o", 4)):
        xs = [b["E_over_c_mean"] for b in S["frequency_vs_energy"]]
        ys = [b["methods"][m]["dominant_omega"] for b in S["frequency_vs_energy"]]
        ax.scatter(xs, ys, s=16, marker=mk, color=colr, edgecolor="white", lw=0.5, zorder=zo,
                   label=("Isomap" if m.startswith("Iso") else "Diffusion map") + " + Hankel DMD")
    ax.plot([], [], "k-", lw=2, label="bin mean (exact)")
    ax.set_xlabel("energy $E/c$  (swinging $<1<$ spinning)"); ax.set_ylabel("$\\omega$ (rad/s)")
    ax.set_ylim(0, 23)
    ax.legend(frameon=False, fontsize=5.8, loc="upper left")
    save(fig, "fig9_energy.png")


# --- Fig 10: forecast as video (spring) ---------------------------------------------------------
def fig_forecast_frames():
    name = settings.SPRING
    E = np.load(RES / "phase3/spring/embeddings.npz", allow_pickle=False)
    F = np.load(RES / "phase3/spring/forecasts.npz", allow_pickle=False)
    row = int(F["lookup_clip_rows"][0])
    clip = int(F["test_clips"][row])
    pred = F["isomap2_plain_forecast"][row]                      # (52, 2), from pair k = 0
    tr_Y = E["isomap2_train"].reshape(-1, 2)
    tr_idx = E["train_index"]
    hs = [0, 8, 16, 24, 32, 40, 48]
    fig, axes = plt.subplots(2, len(hs), figsize=(TWO, 1.05))
    errs = []
    for j, h in enumerate(hs):
        nn = int(np.argmin(((tr_Y - pred[h]) ** 2).sum(1)))
        c2, k2 = tr_idx[nn]
        for r_, (cc, kk) in enumerate(((clip, h), (int(c2), int(k2)))):
            ax = axes[r_, j]
            ax.imshow(data.load_frame(name, cc, kk)[30:98], interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        x_true = data.load_states(name)[clip, h + LAG // 2, 0]
        x_pred = data.load_states(name)[int(c2), int(k2) + LAG // 2, 0]
        errs.append(abs(x_true - x_pred))
        axes[0, j].set_title(f"$h={h}$ ({h / 60:.2f} s)", fontsize=6.5)
    axes[0, 0].set_ylabel("true", fontsize=7)
    axes[1, 0].set_ylabel("DMD", fontsize=7)
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    save(fig, "fig10_forecast_frames.png")
    return {"clip": clip, "abs_x_error_per_h": [float(e) for e in errs]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    info = {}
    PHYS.update(physics_constants())
    info["physics_constants"] = dict(PHYS)
    fig_teaser()
    fig_pipeline()
    fig_frames()
    fig_pca_lag()
    fig_dimension()
    fig_comparison()
    fig_isomap_tsne()
    fig_harmonics()
    info["small_amplitude"] = fig_small_amplitude()
    fig_energy()
    info["forecast_frames"] = fig_forecast_frames()
    (OUT / "figure_numbers.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
