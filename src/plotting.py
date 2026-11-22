"""Shared plotting style and helpers (light background, readable labels)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LAG_COLORS = {1: "#868e96", 4: "#1c7ed6", 8: "#e8590c"}


def set_style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "legend.fontsize": 9,
        "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 150, "savefig.bbox": "tight",
    })


def state_color_specs(name: str, states: np.ndarray):
    """(label, values, cmap) for colouring scatter plots by each ground-truth state variable.

    Angles are wrapped to (-pi, pi] and shown with a cyclic colour map so that -pi and pi get
    the same colour; velocities use a diverging map centred on zero.
    """
    from .data import get_info, wrap_angle
    info = get_info(name)
    specs = []
    for j, label in enumerate(info.state_names):
        v = states[:, j]
        if j in info.angle_cols:
            specs.append((f"{label} (wrapped)", wrap_angle(v), "twilight"))
        elif label in ("v", "omega"):
            specs.append((label, v, "coolwarm"))
        else:
            specs.append((label, v, "viridis"))
    return specs


def scatter(ax, Y, c, cmap="viridis", title="", s=4, xlabel="coord 1", ylabel="coord 2", colorbar=True):
    """2-D scatter of an embedding coloured by c. Diverging maps are centred on 0."""
    kw = {}
    if cmap in ("coolwarm", "RdBu_r"):
        m = np.nanmax(np.abs(c))
        kw = {"vmin": -m, "vmax": m}
    if cmap == "twilight":
        kw = {"vmin": -np.pi, "vmax": np.pi}
    sc = ax.scatter(Y[:, 0], Y[:, 1], c=c, cmap=cmap, s=s, linewidths=0, **kw)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if colorbar:
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    return sc
