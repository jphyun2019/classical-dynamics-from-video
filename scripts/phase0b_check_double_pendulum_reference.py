"""Phase 0b: sanity-check the lab's image-estimated double-pendulum angles.

The lab measured theta_1, theta_2 from each frame (OpenCV colour threshold + minimum-area
rectangle fit). Here we measure them again with an independent, simpler method and compare:

  * arm 1 = largest blob of dark, non-bluish pixels (max(R,G,B) <= 140 and B - R < 60;
    measured on 1200 arm pixels: grey arm B-R is 16-34, blue arm 179-240);
    arm 2 = largest blob of blue pixels (B - R > 60) not in arm 1
  * each arm's direction = first principal axis of its pixel coordinates, oriented away from
    a reference point (the pivot at (64, 64) for arm 1; the elbow for arm 2)
  * angle convention (same as the lab): theta = atan2(dx, dy) in image coordinates, i.e.
    0 = pointing straight down, increasing counter-clockwise on screen, wrapped to [0, 2pi).

Outputs: figures/phase0/double_pendulum_reference_check.png
         results/phase0/double_pendulum_reference_check.json
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data  # noqa: E402
from src.paths import FIGURES, RESULTS  # noqa: E402

SEED = 0
N_CHECK = 600          # accepted frames to compare
PIVOT = np.array([64.0, 64.0])   # (x, y) as assumed by the lab's estimator


def largest_component(mask):
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def segment(img):
    img = img.astype(int)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    # dark AND not bluish (shaded edges of the blue arm are dark but have b >> r)
    arm1 = largest_component((img.max(-1) <= 140) & (b - r < 60))
    arm2 = largest_component((b - r > 60) & ~arm1)   # largest blob drops background specks
    return arm1, arm2


def principal_direction(mask, ref_pt):
    """Unit (dx, dy) along the long axis of the pixel blob, pointing away from ref_pt."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None, None
    pts = np.c_[xs, ys].astype(float)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    d = vt[0]
    if np.dot(d, c - ref_pt) < 0:
        d = -d
    return d, c


def angle_of(d):
    return np.mod(np.arctan2(d[0], d[1]), 2 * np.pi)


def circ_diff(a, b):
    """Signed smallest difference a - b, in (-pi, pi]."""
    return data.wrap_angle(a - b)


def measure(img):
    arm1, arm2 = segment(img)
    d1, c1 = principal_direction(arm1, PIVOT)
    if d1 is None:
        return np.nan, np.nan, None
    elbow = 2 * c1 - PIVOT          # same construction as the lab (arm-1 centre reflected through pivot)
    d2, c2 = principal_direction(arm2, elbow)
    if d2 is None:
        return angle_of(d1), np.nan, (c1, elbow, None)
    return angle_of(d1), angle_of(d2), (c1, elbow, c2)


def main():
    rng = np.random.default_rng(SEED)
    ref = data.load_reference_states("double_pendulum")
    th1, th2, rej = ref["theta_1"], ref["theta_2"], ref["reject"]

    acc_idx = np.argwhere(~rej)
    pick = acc_idx[rng.choice(len(acc_idx), N_CHECK, replace=False)]
    m1, m2, arm_len1, arm_len2 = [], [], [], []
    for t, k in pick:
        a1, a2, geo = measure(data.load_frame("double_pendulum", t, k))
        m1.append(a1)
        m2.append(a2)
        if geo is not None:
            c1, elbow, c2 = geo
            arm_len1.append(np.linalg.norm(elbow - PIVOT))
            if c2 is not None:
                arm_len2.append(2 * np.linalg.norm(c2 - elbow))
    m1, m2 = np.array(m1), np.array(m2)
    lab1, lab2 = th1[pick[:, 0], pick[:, 1]], th2[pick[:, 0], pick[:, 1]]
    e1, e2 = np.degrees(circ_diff(m1, lab1)), np.degrees(circ_diff(m2, lab2))
    L1, L2 = float(np.median(arm_len1)), float(np.median(arm_len2))

    def stats(e):
        a = np.abs(e[np.isfinite(e)])
        return {"n": int(a.size), "median_abs_deg": float(np.median(a)),
                "p95_abs_deg": float(np.percentile(a, 95)), "max_abs_deg": float(a.max()),
                "frac_over_10deg": float((a > 10).mean()), "frac_over_90deg": float((a > 90).mean())}

    # rejection pattern
    runs = []
    for row in rej:
        n = 0
        for v in row:
            if v:
                n += 1
            elif n:
                runs.append(n)
                n = 0
        if n:
            runs.append(n)
    runs = np.array(runs)

    summary = {
        "method": "independent PCA-axis measurement vs lab phys_vars (accepted frames only)",
        "n_frames_checked": int(N_CHECK), "seed": SEED,
        "theta_1_error": stats(e1), "theta_2_error": stats(e2),
        "arm_length_px_estimate": {"L1": L1, "L2": L2},
        "reject_fraction": float(rej.mean()),
        "clips_with_any_reject": int(rej.any(1).sum()),
        "clips_fully_accepted": int((~rej.any(1)).sum()),
        "reject_run_length": {"median": float(np.median(runs)), "max": int(runs.max()),
                              "n_runs": int(runs.size)},
        "frac_frames_with_finite_velocity": float(np.isfinite(ref["vel_theta_1"]).mean()),
    }
    (RESULTS / "phase0").mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "phase0" / "double_pendulum_reference_check.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    # ---------------- figure ----------------
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10})
    fig = plt.figure(figsize=(15, 10.5), facecolor="white")
    gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 1.15], hspace=0.45, wspace=0.25)

    def draw_lab_arms(ax, t, k, title_color="black", label=""):
        img = data.load_frame("double_pendulum", t, k)
        ax.imshow(img)
        if not rej[t, k]:
            a, b = th1[t, k], th2[t, k]
            p0 = PIVOT
            p1 = p0 + L1 * np.array([np.sin(a), np.cos(a)])
            p2 = p1 + L2 * np.array([np.sin(b), np.cos(b)])
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], "-", color="#e8a400", lw=2.2)
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], "-", color="#d6336c", lw=2.2)
            ax.plot(*p0, "o", color="#e8a400", ms=4)
            sub = f"θ₁={np.degrees(a):.0f}°  θ₂={np.degrees(b):.0f}°"
        else:
            sub = "REJECTED by lab"
        ax.set_title(f"clip {t}, frame {k}\n{sub}", color=title_color)
        ax.set_xticks([]); ax.set_yticks([])

    # row 0: random accepted frames with lab angles overlaid
    show_acc = pick[:6]
    for j, (t, k) in enumerate(show_acc):
        draw_lab_arms(fig.add_subplot(gs[0, j]), t, k)
    # row 1: rejected frames
    rej_idx = np.argwhere(rej)
    show_rej = rej_idx[rng.choice(len(rej_idx), 6, replace=False)]
    for j, (t, k) in enumerate(show_rej):
        draw_lab_arms(fig.add_subplot(gs[1, j]), t, k, title_color="#b02020")

    # row 2: agreement plots
    ax = fig.add_subplot(gs[2, 0:2])
    ax.scatter(np.degrees(lab1), np.degrees(m1), s=6, alpha=0.6, color="#e8a400", label="θ₁ (arm 1)")
    ax.scatter(np.degrees(lab2), np.degrees(m2), s=6, alpha=0.6, color="#d6336c", label="θ₂ (arm 2)")
    ax.plot([0, 360], [0, 360], "k--", lw=0.8)
    ax.set_xlim(0, 360); ax.set_ylim(0, 360)
    ax.set_xlabel("lab's angle [deg]"); ax.set_ylabel("our independent measurement [deg]")
    ax.set_title(f"Agreement on {N_CHECK} random accepted frames"); ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[2, 2:4])
    bins = np.linspace(-15, 15, 61)
    ax.hist(np.clip(e1, -15, 15), bins=bins, alpha=0.6, color="#e8a400",
            label=f"θ₁: median |err| {summary['theta_1_error']['median_abs_deg']:.1f}°")
    ax.hist(np.clip(e2, -15, 15), bins=bins, alpha=0.6, color="#d6336c",
            label=f"θ₂: median |err| {summary['theta_2_error']['median_abs_deg']:.1f}°")
    ax.set_xlabel("ours − lab [deg] (clipped to ±15°)"); ax.set_ylabel("frames")
    ax.set_title("Disagreement histogram"); ax.legend(); ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[2, 4:6])
    ax.imshow(rej[:110].T, aspect="auto", cmap="Greys", interpolation="nearest")
    ax.set_xlabel("clip id (first 110 = recordings 0–9)"); ax.set_ylabel("frame")
    for r in range(1, 10):
        ax.axvline(r * 11 - 0.5, color="#1c7ed6", lw=0.6)
    ax.set_title(f"Rejected frames (black); overall {100 * rej.mean():.1f}%")

    fig.suptitle("Double pendulum: lab's image-estimated angles (lines drawn from their θ₁, θ₂) "
                 "and an independent re-measurement", fontsize=12)
    out = FIGURES / "phase0" / "double_pendulum_reference_check.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
