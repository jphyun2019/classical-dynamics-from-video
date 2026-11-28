"""Phase 4A, step 0: audit of the double pendulum's REFERENCE values (lag-independent).

The double pendulum is real footage; its reference values are the lab's image estimates
(data.load_reference_states), not ground truth. This script checks three things the later steps rely on.

1. Missing values and the velocity bounds.
   * Frames the lab rejected (reject = True): fraction, by recording, and how they relate to the pose.
     Result: rejections border STRONGLY BENT poses (|theta2 - theta1| > 120 deg on ~46 % of the accepted frames
     next to a rejected run vs ~12 % of all labeled frames); only ~3 % of those border frames are folded
     (> 160 deg), so "mostly folded" would overstate it.
     (relative angle of the arms on the accepted frames right next to a rejected run).
   * Velocities: the lab computes them per 60-frame clip with a cubic spline over each run of accepted
     frames (physics_estimator.calc_velocity), so an isolated accepted frame gets NaN. Then
     eval_physics_double_pendulum/__init__.py:81-92 REMOVES outliers: every frame with
     |omega1| >= 98th percentile of |omega1| OR |omega2| >= 98th percentile of |omega2| gets NaN for
     both velocities and for kinetic and total energy (potential energy is kept). So the observed
     bounds +-12.96 and +-29.06 rad/s are not clipping: they are the largest values that survived a
     cut just above them. We count values at / near the bounds and split the velocity NaNs into
     "isolated accepted frame" and "removed by the 98th-percentile cut".
2. Energy along each 11-s recording: is the system stationary or does it lose energy (damping)?
   Excess energy E - E_rest (E_rest = potential energy hanging at rest in the lab's rod model) per
   second (median over the second's frames), and an exponential-decay fit per recording.
3. Linearized normal-mode frequencies of the lab's rod model (scripts/phase4_double_common.py).

Run:  python -I scripts/phase4_double_audit.py
Outputs: results/phase4/double_pendulum/reference_audit.json,
         figures/phase4/double_pendulum/reference_energy_and_missing.png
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
from src import data, plotting  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402


def runs_of_accepted(rej_clip: np.ndarray) -> list[tuple[int, int]]:
    """(start, stop) of each maximal run of accepted frames in one 60-frame clip."""
    out, start = [], None
    for k, r in enumerate(rej_clip):
        if not r and start is None:
            start = k
        if r and start is not None:
            out.append((start, k))
            start = None
    if start is not None:
        out.append((start, len(rej_clip)))
    return out


def main():
    t0 = time.time()
    threadpool_limits(limits=C.THREADS)
    out_res, out_fig = C.out_dirs(None)
    plotting.set_style()
    ref = data.load_reference_states()
    rej = ref["reject"].astype(bool)
    th1, th2 = ref["theta_1"], ref["theta_2"]
    w1, w2 = ref["vel_theta_1"], ref["vel_theta_2"]
    E = ref["total energy"]
    n_clips, n_fr = rej.shape
    summary = {"what": "audit of the lab's image-estimated reference values (NOT ground truth)"}

    # ---- 1a. rejected frames ----
    rec_rej = rej.reshape(100, -1).mean(1)
    accepted_vel_nan = (~rej) & ~np.isfinite(w1)
    isolated = np.zeros_like(rej)
    for c in range(n_clips):
        for a, b in runs_of_accepted(rej[c]):
            if b - a == 1:
                isolated[c, a] = True
    cut = accepted_vel_nan & ~isolated
    # relative angle on accepted frames that border a rejected run vs on all accepted frames
    border = np.zeros_like(rej)
    border[:, :-1] |= (~rej[:, :-1]) & rej[:, 1:]
    border[:, 1:] |= (~rej[:, 1:]) & rej[:, :-1]
    rel = np.abs(data.wrap_angle(th2 - th1))
    rel_deg = np.degrees(rel)
    frac = lambda m, cond: float(np.mean(cond(rel_deg[m])))
    summary["rejected_frames"] = {
        "fraction": float(rej.mean()), "n": int(rej.sum()),
        "per_recording_fraction": {"min": float(rec_rej.min()), "median": float(np.median(rec_rej)),
                                   "max": float(rec_rej.max()),
                                   "n_recordings_over_25pct": int((rec_rej > 0.25).sum()),
                                   "top5": {int(r): float(rec_rej[r]) for r in np.argsort(-rec_rej)[:5]}},
        "pose_summary": (f"rejections border strongly bent poses: |theta2 - theta1| > 120 deg on "
                         f"{100 * frac(border, lambda x: x > 120):.0f} % of the accepted frames next to a rejected run vs "
                         f"{100 * frac(~rej, lambda x: x > 120):.0f} % of all labeled frames; only "
                         f"{100 * frac(border, lambda x: x > 160):.1f} % of those border frames are folded (> 160 deg; "
                         f"{100 * frac(~rej, lambda x: x > 160):.1f} % of labeled frames)"),
        "pose_next_to_rejections": {
            "frac_folded_gt160deg_border": frac(border, lambda x: x > 160),
            "frac_folded_gt160deg_all_accepted": frac(~rej, lambda x: x > 160),
            "frac_gt120deg_border": frac(border, lambda x: x > 120),
            "frac_gt120deg_all_accepted": frac(~rej, lambda x: x > 120),
            "frac_straight_lt20deg_border": frac(border, lambda x: x < 20),
            "frac_straight_lt20deg_all_accepted": frac(~rej, lambda x: x < 20),
            "median_abs_relative_angle_deg_border": float(np.median(rel_deg[border])),
            "median_abs_relative_angle_deg_all_accepted": float(np.nanmedian(rel_deg[~rej])),
            "note": "border = accepted frame immediately before/after a rejected run; "
                    "folded (arm 2 doubled back over arm 1) = |wrap(theta2 - theta1)| > 160 deg; straight = < 20 deg"},
    }

    # ---- 1b. velocities: bounds and the lab's 98th-percentile removal ----
    vel = {}
    for name, v in (("omega1", w1), ("omega2", w2)):
        f = np.isfinite(v)
        mx = float(np.nanmax(np.abs(v)))
        vel[name] = {
            "min": float(np.nanmin(v)), "max": float(np.nanmax(v)), "max_abs": mx,
            "n_finite": int(f.sum()),
            "n_exactly_at_max_abs": int((np.abs(v[f]) == mx).sum()),
            "n_within_0.01_of_max_abs": int((np.abs(v[f]) >= mx - 0.01).sum()),
            "n_within_0.1_of_max_abs": int((np.abs(v[f]) >= mx - 0.1).sum()),
            "n_within_1pct_of_max_abs": int((np.abs(v[f]) >= 0.99 * mx).sum()),
            "percentiles_abs": {str(p): float(np.nanpercentile(np.abs(v), p)) for p in (50, 90, 98, 99, 99.9)},
        }
        # a clipped variable would pile up AT the bound; a cut leaves a thin tail below it
        hist, edges = np.histogram(np.abs(v[f]), bins=20, range=(0.8 * mx, mx))
        vel[name]["histogram_top_20pct_of_range"] = {"counts": hist.tolist(), "edges": edges.tolist()}
    summary["velocities"] = {
        **vel,
        "verdict": ("NOT clipped. The lab's eval_physics_double_pendulum/__init__.py:81-92 sets omega1, omega2, "
                    "kinetic and total energy to NaN on every frame where |omega1| >= 98th pct of |omega1| or "
                    "|omega2| >= 98th pct of |omega2| (percentiles over all raw velocities). The observed bounds are "
                    "the largest values just below those thresholds; only one value sits exactly at each bound "
                    "(it is the maximum), and there is no pile-up at the bound."),
        "frames_with_velocity_nan": {
            "rejected": float(rej.mean()),
            "accepted_but_isolated (no spline possible)": float(isolated.mean()),
            "accepted_removed_by_98th_pct_cut": float(cut.mean()),
            "total": float((~np.isfinite(w1)).mean()),
            "omega1_and_omega2_nan_together": bool(np.array_equal(np.isfinite(w1), np.isfinite(w2))),
        },
        "energy_nan_matches_velocity_nan": bool(np.array_equal(np.isfinite(E), np.isfinite(w1))),
        "potential_energy_finite_fraction": float(np.isfinite(ref["potential energy"]).mean()),
        "consequence": ("the fastest ~4% of accepted frames have no velocity or energy label: velocity R^2 and "
                        "energy statistics are computed on a range with the top 2% of each |omega| removed"),
    }

    # ---- 2. energy along recordings ----
    exc = E - C.E_REST
    per_sec = np.nanmedian(exc.reshape(100, C.CLIPS_PER_REC, n_fr), axis=2)      # (100, 11)
    rej_sec = rej.reshape(100, C.CLIPS_PER_REC, n_fr).mean(2)
    velnan_sec = (~np.isfinite(w1)).reshape(100, C.CLIPS_PER_REC, n_fr).mean(2)
    tsec = np.arange(C.CLIPS_PER_REC) + 0.5
    rates, r2s = [], []
    for r in range(100):
        y = per_sec[r]
        m = np.isfinite(y) & (y > 0)
        if m.sum() < 4:
            rates.append(np.nan); r2s.append(np.nan); continue
        A = np.column_stack([np.ones(m.sum()), tsec[m]])
        coef, *_ = np.linalg.lstsq(A, np.log(y[m]), rcond=None)
        pred = A @ coef
        ss = ((np.log(y[m]) - np.log(y[m]).mean()) ** 2).sum()
        rates.append(-coef[1]); r2s.append(1 - ((np.log(y[m]) - pred) ** 2).sum() / ss)
    rates, r2s = np.array(rates), np.array(r2s)
    first, last = per_sec[:, 0], per_sec[:, -1]
    # fraction of seconds whose median energy is above the arm-2 flip energy
    summary["energy"] = {
        "definition": "excess energy = lab total energy - E_rest (rod model, hanging at rest), median over each "
                      "second's frames with a finite value; frames with high velocity have NaN energy (98th-pct cut), "
                      "so high-energy seconds are biased LOW",
        "E_rest_J": C.E_REST, "min_observed_total_energy_J": float(np.nanmin(E)),
        "frac_recordings_last_second_below_first": float(np.mean(last < first)),
        "median_excess_first_second_J": float(np.nanmedian(first)),
        "median_excess_last_second_J": float(np.nanmedian(last)),
        "median_ratio_last_over_first": float(np.nanmedian(last / first)),
        "decay_rate_per_s": {"median": float(np.nanmedian(rates)), "q25": float(np.nanpercentile(rates, 25)),
                             "q75": float(np.nanpercentile(rates, 75)), "min": float(np.nanmin(rates)),
                             "max": float(np.nanmax(rates)), "n_negative (energy rising)": int((rates < 0).sum())},
        "half_life_s_at_median_rate": float(np.log(2) / np.nanmedian(rates)),
        "fit_r2_log_linear": {"median": float(np.nanmedian(r2s)), "q25": float(np.nanpercentile(r2s, 25))},
        "median_excess_by_second_J": np.nanmedian(per_sec, axis=0).tolist(),
        "rejected_fraction_by_second": rej_sec.mean(0).tolist(),
        "velocity_nan_fraction_by_second": velnan_sec.mean(0).tolist(),
        "frac_seconds_above_arm2_flip_energy": float(np.nanmean(per_sec > C.E_FLIP_ARM2)),
        "corr_rejected_fraction_vs_excess_energy_per_second": float(
            np.corrcoef(rej_sec[np.isfinite(per_sec)], per_sec[np.isfinite(per_sec)])[0, 1]),
        "stationary": False,
    }
    summary["normal_modes"] = C.normal_modes()
    summary["runtime_s"] = time.time() - t0
    with open(out_res / "reference_audit.json", "w") as f:
        json.dump(C.jsonable(summary), f, indent=1)

    # ---- figure ----
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))
    ax = axes[0]
    for r in range(100):
        ax.plot(tsec, per_sec[r], color="0.6", lw=0.6, alpha=0.6)
    ax.plot(tsec, np.nanmedian(per_sec, axis=0), color="#1c7ed6", lw=2.5, label="median of 100 recordings")
    ax.axhline(C.E_FLIP_ARM2, color="#e8590c", ls="--", lw=1.2, label=f"arm 2 can point up ({C.E_FLIP_ARM2:.2f} J)")
    ax.set_yscale("log")
    ax.set_xlabel("time in recording (s)")
    ax.set_ylabel("excess energy E − E_rest (J, log scale)")
    ax.set_title("(a) Energy falls in every recording\n(the system is damped, not stationary)")
    ax.legend(loc="lower left")
    ax = axes[1]
    ax.hist(rates[np.isfinite(rates)], bins=25, color="#1c7ed6", alpha=0.85)
    ax.axvline(np.nanmedian(rates), color="k", lw=1.2, label=f"median {np.nanmedian(rates):.2f} /s "
                                                              f"(half-life {np.log(2) / np.nanmedian(rates):.1f} s)")
    ax.set_xlabel("exponential decay rate of excess energy (1/s)")
    ax.set_ylabel("number of recordings")
    ax.set_title("(b) Decay rate per recording\n(fit of log excess energy vs time)")
    ax.legend()
    ax = axes[2]
    ax.plot(tsec, 100 * rej_sec.mean(0), "o-", color="#e8590c", label="frame rejected by the lab")
    ax.plot(tsec, 100 * velnan_sec.mean(0), "s-", color="#1c7ed6", label="no velocity label (rejected or fast)")
    ax.set_xlabel("time in recording (s)")
    ax.set_ylabel("frames without a label (%)")
    ax.set_ylim(bottom=0)
    ax.set_title("(c) Missing labels are concentrated early,\nwhen the pendulum moves fastest")
    ax.legend()
    fig.suptitle("Double pendulum reference values: energy along the 11-s recordings and where labels are missing",
                 y=1.03)
    fig.tight_layout()
    fig.savefig(out_fig / "reference_energy_and_missing.png", dpi=150)
    plt.close(fig)
    nm = summary["normal_modes"]
    print(f"rejected {rej.mean():.3f}; isolated {isolated.mean():.4f}; 98th-pct cut {cut.mean():.4f}", flush=True)
    print(f"omega bounds: {vel['omega1']['max_abs']:.3f} ({vel['omega1']['n_exactly_at_max_abs']} at bound, "
          f"{vel['omega1']['n_within_0.1_of_max_abs']} within 0.1), {vel['omega2']['max_abs']:.3f} "
          f"({vel['omega2']['n_exactly_at_max_abs']} at bound, {vel['omega2']['n_within_0.1_of_max_abs']} within 0.1)")
    print(f"energy: median rate {np.nanmedian(rates):.3f}/s, last<first in {np.mean(last < first):.2f} of recordings")
    print(f"normal modes (rod model): {nm['f_hz'][0]:.3f} Hz, {nm['f_hz'][1]:.3f} Hz; shapes {nm['mode_shape_theta2_over_theta1']}")
    print(f"pose near rejections: {summary['rejected_frames']['pose_next_to_rejections']}")
    print(f"done in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
