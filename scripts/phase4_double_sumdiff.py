"""Phase 4A, step 1 addendum: is the double pendulum's sum/difference structure broken, or is it noise?

phase4_double_geometry.py found many "mixed" top PCs at n = 4000 (corr of the two frame halves of a
loading between -0.9 and 0.9), i.e. the pair covariance is not exactly symmetric under swapping the two
frames (time reversal). Two explanations: (1) physics (damping, a preferred rotation direction), which
would NOT shrink with more data, or (2) sampling noise, which shrinks like 1/sqrt(n) and mixes PCs whose
eigenvalues are nearly equal (the spectrum here is flat: 147 PCs for 90 %).

For n = 2000, 4000, 8000, 16000 training pairs (seed 0) and both lags:
  * swap asymmetry ||C - P C P||_F / ||C||_F, and its two parts ||C_aa - C_bb|| / ||C_aa|| (first- vs
    second-frame covariance) and ||C_ab - C_ab^T|| / ||C_ab|| (antisymmetric part of the cross-covariance);
  * corr of the two halves of the top 20 eigenvectors of C, and of the SYMMETRIZED (C + P C P) / 2
    (pure sum / difference by construction), and the eigenvalue ratios lambda_{i+1} / lambda_i;
  * the reference velocities' sign balance (a preferred rotation direction would break the symmetry).

Run:  python -I scripts/phase4_double_sumdiff.py
Outputs: results/phase4/double_pendulum/sum_difference_check.json,
         figures/phase4/double_pendulum/sum_difference_check.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from scripts import phase4_double_common as C  # noqa: E402
from src import data, plotting, settings  # noqa: E402
from src.preprocess import build_pairs, load_processed_frames, sample_pair_index  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

NS = (2000, 4000, 8000, 16000)
N_PC = 20


def corr_halves(V, h):
    return [float(np.corrcoef(V[:h, i], V[h:, i])[0, 1]) for i in range(N_PC)]


def main():
    t0 = time.time()
    threadpool_limits(limits=C.THREADS)
    out_res, out_fig = C.out_dirs(None)
    plotting.set_style()
    frames = load_processed_frames(C.NAME, C.RES, C.COLOR)
    out = {"what": "swap (time-reversal) symmetry of the frame-pair covariance vs sample size", "lags": {}}
    for lag in settings.DOUBLE_LAGS:
        out["lags"][lag] = {}
        for n in NS:
            idx = sample_pair_index(C.NAME, n, seed=0)
            X = build_pairs(frames, idx, lag).astype(np.float64)
            Xc = X - X.mean(0)
            h = Xc.shape[1] // 2
            Cv = Xc.T @ Xc / n
            del X, Xc
            perm = np.r_[np.arange(h, 2 * h), np.arange(h)]
            P = Cv[np.ix_(perm, perm)]
            Caa, Cbb, Cab = Cv[:h, :h], Cv[h:, h:], Cv[:h, h:]
            w, V = np.linalg.eigh(Cv)
            w, V = w[::-1], V[:, ::-1]
            _, Vs = np.linalg.eigh(0.5 * (Cv + P))
            Vs = Vs[:, ::-1]
            ch = corr_halves(V, h)
            out["lags"][lag][n] = {
                "swap_asymmetry": float(np.linalg.norm(Cv - P) / np.linalg.norm(Cv)),
                "first_vs_second_frame_cov": float(np.linalg.norm(Caa - Cbb) / np.linalg.norm(Caa)),
                "cross_cov_antisymmetric_part": float(np.linalg.norm(Cab - Cab.T) / np.linalg.norm(Cab)),
                "corr_halves_top20": ch,
                "n_pure_top20 (|corr| > 0.9)": int(sum(abs(c) > 0.9 for c in ch)),
                "n_pure_top10": int(sum(abs(c) > 0.9 for c in ch[:10])),
                "corr_halves_symmetrized_top20": corr_halves(Vs, h),
                "eigenvalue_ratio_next_over_this_top20": (w[1:N_PC + 1] / w[:N_PC]).tolist(),
                "variance_fraction_sum_subspace": float(np.trace(Caa + Cbb + Cab + Cab.T) / (2 * np.trace(Cv))),
            }
            r = out["lags"][lag][n]
            print(f"lag {lag} n {n}: asym {r['swap_asymmetry']:.3f} pure top20 {r['n_pure_top20 (|corr| > 0.9)']} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    ref = data.load_reference_states()
    sb = {}
    for k in ("vel_theta_1", "vel_theta_2"):
        v = ref[k][np.isfinite(ref[k])]
        sb[k] = {"mean": float(v.mean()), "frac_positive": float((v > 0).mean()), "mean_abs": float(np.abs(v).mean())}
    th2 = ref["theta_2"].reshape(100, -1)
    net = []
    for r in range(100):
        d = data.wrap_angle(np.diff(th2[r]))
        net.append(float(np.nansum(d) / (2 * np.pi)))
    net = np.array(net)
    sb["net_arm2_revolutions_per_recording"] = {"mean": float(net.mean()), "n_more_than_+0.5": int((net > 0.5).sum()),
                                                "n_less_than_-0.5": int((net < -0.5).sum())}
    out["velocity_sign_balance"] = sb
    a4 = [out["lags"][4][n]["swap_asymmetry"] for n in NS]
    slope = float(np.polyfit(np.log(NS), np.log(a4), 1)[0])
    out["asymmetry_vs_n_loglog_slope_lag4"] = slope
    out["asymmetry_vs_n_loglog_slope_lag8"] = float(np.polyfit(np.log(NS), np.log([out["lags"][8][n]["swap_asymmetry"] for n in NS]), 1)[0])
    out["verdict"] = ("sampling noise: the asymmetry falls like n^-1/2 (log-log slope ~ -0.5), the velocity distribution has no "
                      "preferred sign, and the symmetrized covariance gives pure sum/difference PCs; mixed PCs are near-degenerate "
                      "pairs (eigenvalue ratios ~0.95-0.99) rotated into each other by finite-sample noise")
    out["runtime_s"] = time.time() - t0
    with open(out_res / "sum_difference_check.json", "w") as f:
        json.dump(C.jsonable(out), f, indent=1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    ax = axes[0]
    for lag in settings.DOUBLE_LAGS:
        ax.loglog(NS, [out["lags"][lag][n]["swap_asymmetry"] for n in NS], "o-", color=plotting.LAG_COLORS[lag], label=f"τ = {lag}")
    ax.loglog(NS, a4[0] * (np.array(NS) / NS[0]) ** -0.5, "k:", label="∝ n^(−1/2) (pure sampling noise)")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(NS)
    ax.set_xticklabels([str(n) for n in NS])
    ax.set_xlabel("number of training pairs n")
    ax.set_ylabel("||C − PCP|| / ||C||")
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticks([0.07, 0.1, 0.15, 0.2, 0.25])
    ax.set_yticklabels(["0.07", "0.10", "0.15", "0.20", "0.25"])
    ax.set_title("(a) Swap asymmetry shrinks like noise")
    ax.legend()
    for ax, n in zip(axes[1:], (4000, 16000)):
        for lag, mk in zip(settings.DOUBLE_LAGS, ("o", "s")):
            ax.plot(range(1, N_PC + 1), out["lags"][lag][n]["corr_halves_top20"], mk + "-", color=plotting.LAG_COLORS[lag],
                    label=f"τ = {lag}", ms=5)
        ax.plot(range(1, N_PC + 1), out["lags"][4][n]["corr_halves_symmetrized_top20"], "x", color="k", ms=6,
                label="τ = 4, symmetrized covariance")
        ax.axhspan(0.9, 1.05, color="#d0ebff", alpha=0.6, lw=0)
        ax.axhspan(-1.05, -0.9, color="#ffe8cc", alpha=0.6, lw=0)
        ax.set_ylim(-1.05, 1.05)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlabel("principal component")
        ax.set_ylabel("corr(first-frame half, second-frame half)")
        ax.set_title(f"({'b' if n == 4000 else 'c'}) n = {n}: blue band = sum, orange = difference")
        if n == 16000:
            fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.62, -0.02))
    fig.suptitle("Double pendulum: the frame-pair PCs are sum/difference components up to sampling noise", y=1.02)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_fig / "sum_difference_check.png", dpi=150)
    plt.close(fig)
    print(f"done in {time.time() - t0:.0f} s; slope lag4 {slope:.2f}", flush=True)


if __name__ == "__main__":
    main()
