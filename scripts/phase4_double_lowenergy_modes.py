"""Phase 4A, step 3 addendum: which low-energy DMD frequencies are normal modes and which are harmonics?

phase4_double_dynamics.py fitted Hankel DMD (q = 15) on the 10 % lowest-energy 2-s windows and found, in
the PCA and Isomap embeddings, 1.07-1.08 Hz and 2.15-2.18 Hz, close to the rod model's normal modes
(1.02 and 2.23 Hz). But 2.15 Hz is also 2 x 1.075 Hz, and frame pairs are a NONLINEAR function of the
angles, so the embedding contains harmonics of every oscillation (the PCA fit also has 3.2 and 4.3 Hz).
And the "low-energy" windows are not small-angle: arm 2 still swings up to ~85 deg there.

Two checks:
1. Reference angles (lag-independent; per frame): Hankel DMD (q = 15, Gavish-Donoho rank) of
   (theta1, theta2) (wrapped; windows with any missing angle dropped) on the lowest 10 %, 5 % and 2.5 %
   of 2-s training windows by median excess energy. Angles are LINEAR observables near rest, so their
   DMD modes carry the mode SHAPE: theta2 / theta1 of the mode vector (complex; linear theory: +1.73 for
   mode 1, in phase; -2.90 for mode 2, in anti-phase). Amplitudes of the windows (95th pct |theta|).
2. Embeddings (both lags, cached trajectories): the same Hankel fit on the same energy cuts (windows of
   120 pairs as in the main script), and for each of the top modes its ratio f / f_fund, where f_fund
   is the largest-amplitude mode between 0.8 and 1.4 Hz; ratios within 3 % of an integer >= 2 are
   flagged as possible harmonics.

Run:  python -I scripts/phase4_double_lowenergy_modes.py   (after phase4_double_dynamics.py for both lags)
Outputs: results/phase4/double_pendulum/low_energy_modes.json,
         figures/phase4/double_pendulum/low_energy_modes.png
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
from src import data, dmd, plotting, settings  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

FRACS = (0.10, 0.05, 0.025)
WIN, Q = 120, 15
N_TOP = 8


def fit(trajs, q=Q):
    Hs = [dmd.hankel(t, q) for t in trajs]
    X, Xp = dmd.snapshot_pairs(Hs)
    res = dmd.exact_dmd(X, Xp, rank="gd")
    lam, Phi = res["lam"], res["modes"]
    norms = np.linalg.norm(Phi, axis=0)
    i_const = int(np.argmax(np.abs(Phi[-1]) / norms))
    coef = np.linalg.pinv(Phi) @ X[:, ::5].astype(complex)
    amp = norms * np.sqrt((np.abs(coef) ** 2).mean(axis=1))
    cs = dmd.continuous_spectrum(lam, C.DT)
    d = trajs[0].shape[1]
    modes = []
    for j in range(len(lam)):
        if j == i_const or lam[j].imag <= 1e-12:
            continue
        m = {"f_hz": float(cs["f"][j]), "sigma": float(cs["sigma"][j]), "amplitude": float(amp[j])}
        if d == 2:      # mode shape theta2 / theta1 from the first delay block
            r = Phi[1, j] / Phi[0, j]
            m["shape_theta2_over_theta1"] = {"abs": float(abs(r)), "phase_deg": float(np.degrees(np.angle(r))),
                                             "real": float(r.real)}
        modes.append(m)
    modes.sort(key=lambda m: -m["amplitude"])
    amax = max([m["amplitude"] for m in modes], default=1.0)
    for m in modes:
        m["amplitude_rel"] = m["amplitude"] / amax
    fund = [m for m in modes if 0.8 <= m["f_hz"] <= 1.4]
    f0 = fund[0]["f_hz"] if fund else None
    if f0:
        for m in modes:
            ratio = m["f_hz"] / f0
            m["ratio_to_fundamental"] = ratio
            m["possible_harmonic"] = bool(round(ratio) >= 2 and abs(ratio - round(ratio)) < 0.03 * round(ratio))
    return {"rank": res["rank"], "n_rows": X.shape[0], "gd_reliable": bool(Q * d >= 20), "n_windows": len(trajs),
            "fundamental_hz": f0, "top_modes": modes[:N_TOP]}


def windows(E_rows, n_len, recs):
    """(recording, start) of non-overlapping WIN-long windows and their median excess energy."""
    starts = list(range(0, n_len - WIN + 1, WIN))
    w = [(int(r), s) for r in recs for s in starts]
    e = np.array([np.nanmedian(E_rows[r][s:s + WIN]) if np.isfinite(E_rows[r][s:s + WIN]).mean() >= 0.5 else np.nan
                  for r, s in w])
    return w, e


def main():
    t0 = time.time()
    threadpool_limits(limits=C.THREADS)
    out_res, out_fig = C.out_dirs(None)
    plotting.set_style()
    nm = C.normal_modes()
    ref = data.load_reference_states()
    split = data.get_split(C.NAME, settings.SPLIT_SEED)
    tr = split["train_recordings"]
    rc = data.recording_clips(C.NAME)
    th = np.stack([np.concatenate([np.stack([ref["theta_1"][c], ref["theta_2"][c]], -1) for c in rc[r]]) for r in range(100)])
    E = np.stack([np.concatenate([ref["total energy"][c] for c in rc[r]]) for r in range(100)]) - C.E_REST
    out = {"normal_modes_rod_model": {"f_hz": nm["f_hz"], "shape_theta2_over_theta1": nm["mode_shape_theta2_over_theta1"]},
           "settings": {"window": WIN, "q": Q, "energy_fractions": FRACS, "rank": "Gavish-Donoho"},
           "reference_angles": {}, "embeddings": {}}
    w, e = windows(E, C.N_FRAMES_REC, tr)
    for frac in FRACS:
        cut = np.nanpercentile(e, 100 * frac)
        sel = [wi for wi, ei in zip(w, e) if np.isfinite(ei) and ei <= cut]
        trajs = [data.wrap_angle(th[r][s:s + WIN]) for r, s in sel if np.isfinite(th[r][s:s + WIN]).all()]
        allang = np.concatenate([th[r][s:s + WIN] for r, s in sel])
        out["reference_angles"][str(frac)] = {
            "energy_cut_excess_J": float(cut), "n_windows": len(sel), "n_windows_all_finite": len(trajs),
            "theta1_abs_p95_deg": float(np.degrees(np.nanpercentile(np.abs(data.wrap_angle(allang[:, 0])), 95))),
            "theta2_abs_p95_deg": float(np.degrees(np.nanpercentile(np.abs(data.wrap_angle(allang[:, 1])), 95))),
            **(fit(trajs) if len(trajs) >= 3 else {"note": "fewer than 3 complete windows"})}
        r_ = out["reference_angles"][str(frac)]
        print(f"reference angles, lowest {frac:.1%}: cut {cut:.3f} J, {len(trajs)}/{len(sel)} windows, |th1|95 "
              f"{r_['theta1_abs_p95_deg']:.0f} |th2|95 {r_['theta2_abs_p95_deg']:.0f}: "
              + "; ".join(f"{m['f_hz']:.2f} Hz (a {m['amplitude_rel']:.2f}, shape {m['shape_theta2_over_theta1']['abs']:.2f}"
                          f"@{m['shape_theta2_over_theta1']['phase_deg']:.0f}deg)" for m in r_.get("top_modes", [])[:4]), flush=True)
    for lag in settings.DOUBLE_LAGS:
        z = np.load(C.OUT_RES_ROOT / f"lag{lag}" / "trajectories.npz", allow_pickle=False)
        labs = [k[len("traj_"):] for k in z.files if k.startswith("traj_")]
        n_pairs = C.N_FRAMES_REC - lag
        Ep = E[:, lag // 2: lag // 2 + n_pairs]
        wp, ep = windows(Ep, n_pairs, tr)
        out["embeddings"][lag] = {}
        for lab in labs:
            traj = z[f"traj_{lab}"]
            out["embeddings"][lag][lab] = {}
            for frac in FRACS:
                cut = np.nanpercentile(ep, 100 * frac)
                sel = [wi for wi, ei in zip(wp, ep) if np.isfinite(ei) and ei <= cut]
                f_ = fit([traj[r][s:s + WIN] for r, s in sel])
                f_["energy_cut_excess_J"] = float(cut)
                out["embeddings"][lag][lab][str(frac)] = f_
                print(f"lag {lag} {lab} lowest {frac:.1%}: f0 {f_['fundamental_hz']}; top "
                      + ", ".join(f"{m['f_hz']:.2f}{'(h)' if m.get('possible_harmonic') else ''}" for m in f_["top_modes"][:6]), flush=True)
    ra = out["reference_angles"]
    mode2 = {}
    for frac in FRACS:
        anti = [m for m in ra[str(frac)].get("top_modes", []) if abs(m["shape_theta2_over_theta1"]["phase_deg"]) > 150]
        if anti:
            m = max(anti, key=lambda m: m["amplitude"])
            mode2[str(frac)] = {"f_hz": m["f_hz"], "shape_abs": m["shape_theta2_over_theta1"]["abs"],
                                "shape_phase_deg": m["shape_theta2_over_theta1"]["phase_deg"],
                                "amplitude_rank": ra[str(frac)]["top_modes"].index(m) + 1,
                                "below_model_pct": 100 * (1 - m["f_hz"] / nm["f_hz"][1]),
                                "theta2_abs_p95_deg": ra[str(frac)]["theta2_abs_p95_deg"]}
    f0s = [f["fundamental_hz"] for lag in out["embeddings"] for lab in out["embeddings"][lag]
           for f in out["embeddings"][lag][lab].values() if f["fundamental_hz"]]
    out["interpretation"] = {
        "mode2_in_reference_angles": mode2,
        "embedding_fundamental_hz_range": [min(f0s), max(f0s)],
        "harmonic_band_hz": [2 * min(f0s) * 0.97, 2 * max(f0s) * 1.03],
        "text": ("Mode 2 IS present: in the reference-angle DMD the largest anti-phase mode (shape close to the model's "
                 "theta2/theta1 = -2.90) sits at " + "/".join(f"{v['f_hz']:.2f}" for v in mode2.values()) + " Hz for the "
                 + "/".join(f"{100 * float(k):g} %" for k in mode2) + " lowest-energy windows, i.e. "
                 + "/".join(f"{v['below_model_pct']:.0f}" for v in mode2.values()) + " % below the model's "
                 f"{nm['f_hz'][1]:.2f} Hz (amplitude softening; |theta2| still reaches 60-85 deg). The ~2.15-2.19 Hz line in "
                 "the embedding fits is 2x the fundamental (a harmonic), not mode 2. Caveat: the +-3 % harmonic band around "
                 f"2 f0 ({2 * min(f0s) * 0.97:.2f}-{2 * max(f0s) * 1.03:.2f} Hz over all fits' fundamentals; "
                 f"{2 * 1.075 * 0.97:.2f}-{2 * 1.075 * 1.03:.2f} Hz around 2 x 1.075 Hz) "
                 + ("includes" if 2 * max(f0s) * 1.03 >= nm["f_hz"][1] else "nearly reaches")
                 + f" the model's {nm['f_hz'][1]:.2f} Hz, so frequency alone cannot separate a harmonic from an unsoftened "
                 "mode 2; the mode SHAPE in the angles does."),
    }
    print(out["interpretation"]["text"], flush=True)
    out["runtime_s"] = time.time() - t0
    with open(out_res / "low_energy_modes.json", "w") as f:
        json.dump(C.jsonable(out), f, indent=1)

    # figure: frequency vs energy cut, reference angles and embeddings
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    ax = axes[0]
    for i, frac in enumerate(FRACS):
        r_ = out["reference_angles"][str(frac)]
        for m in r_.get("top_modes", [])[:5]:
            sh = m["shape_theta2_over_theta1"]
            col = "#1c7ed6" if abs(sh["phase_deg"]) < 90 else "#e8590c"
            ax.scatter(m["f_hz"], i, s=250 * m["amplitude_rel"] + 10, color=col, alpha=0.8, edgecolor="k", lw=0.4)
    for f in nm["f_hz"]:
        ax.axvline(f, color="k", ls="--", lw=1)
    ax.set_yticks(range(len(FRACS)))
    ax.set_yticklabels([f"lowest {f:.1%}\n|θ2| ≲ {out['reference_angles'][str(f)]['theta2_abs_p95_deg']:.0f}°" for f in FRACS])
    ax.set_xlim(0, 6)
    ax.set_xlabel("DMD frequency (Hz)")
    ax.set_title("(a) Reference angles (θ1, θ2): Hankel DMD\nblue = arms in phase, orange = anti-phase; size = amplitude")
    for ax, lag in zip(axes[1:], settings.DOUBLE_LAGS):
        labs = list(out["embeddings"][lag])
        for i, lab in enumerate(labs):
            for k, frac in enumerate(FRACS):
                y = i * (len(FRACS) + 1) + k
                for m in out["embeddings"][lag][lab][str(frac)]["top_modes"][:6]:
                    col = "#868e96" if m.get("possible_harmonic") else "#2f9e44"
                    ax.scatter(m["f_hz"], y, s=200 * m["amplitude_rel"] + 8, color=col, alpha=0.85, edgecolor="k", lw=0.4)
        for f in nm["f_hz"]:
            ax.axvline(f, color="k", ls="--", lw=1)
        ax.set_yticks([i * (len(FRACS) + 1) + k for i in range(len(labs)) for k in range(len(FRACS))])
        ax.set_yticklabels([f"{lab}, lowest {f:.1%}" for lab in labs for f in FRACS], fontsize=8)
        ax.set_xlim(0, 8)
        ax.set_xlabel("DMD frequency (Hz)")
        ax.set_title(f"({'b' if lag == 4 else 'c'}) Embeddings, τ = {lag}: green = mode,\n"
                     "gray = integer multiple of the ~1.1 Hz fundamental (harmonic)")
    fig.suptitle("Low-energy DMD frequencies vs the rod model's normal modes (dashed: 1.02 and 2.23 Hz)", y=1.03)
    fig.tight_layout()
    fig.savefig(out_fig / "low_energy_modes.png", dpi=150)
    plt.close(fig)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
