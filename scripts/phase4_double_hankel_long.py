"""Phase 4A, step 3 addendum: do LONGER delay windows keep helping Hankel DMD on the double pendulum?

SUPERSEDED for the headline numbers: after the Phase 4 review, phase4_double_dynamics.py itself tests
q up to 90 on these same start points (t0 = 89, 99, ...) and its validation pick over that grid is the
headline model. This script is kept as an independent cross-check (embedding NRMSE only); its
horizons agree with dynamics.json.

The FIRST run of phase4_double_dynamics.py (q <= 30) picked the largest q tested (q = 30, 0.5 s of history) for every embedding,
with the validation error still falling steeply from q = 15 to 30. This script extends the q range on
the cached trajectories (results/phase4/double_pendulum/lag{lag}/trajectories.npz) without changing the
main run: Hankel DMD with the Gavish-Donoho rank for q in {15, 30, 45, 60, 90}, fitted on the 80
training recordings, scored on COMMON start points t0 = 89, 99, ... (every 10 pairs, so q = 90 has its
window) of the validation and test recordings, horizon 0..60. Baselines on the same starts: persistence
and the analog forecast (as in the main script). Embedding NRMSE only (normalized by the RMS spread of
the 4000 training pairs); horizons = first h with NRMSE > 0.25 / 0.5.

Run:  python -I scripts/phase4_double_hankel_long.py --lag 4
Outputs: results/phase4/double_pendulum/lag{lag}/hankel_long.json,
         figures/phase4/double_pendulum/lag{lag}/hankel_long.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from scripts import phase4_double_common as C  # noqa: E402
from scripts.phase4_double_dynamics import H, fit_dmd, forecast_batch, mkey  # noqa: E402
from src import data, plotting, settings  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

QS = (15, 30, 45, 60, 90)
T0 = max(QS) - 1
STEP = 10
VAL_HMAX = 15


def main(lag):
    t0 = time.time()
    threadpool_limits(limits=C.THREADS)
    out_res, out_fig = C.out_dirs(lag)
    plotting.set_style()
    dyn = json.loads((out_res / "dynamics.json").read_text())
    labs = list(dyn["settings"]["embeddings"])
    z = np.load(out_res / "trajectories.npz", allow_pickle=False)
    split = data.get_split(C.NAME, settings.SPLIT_SEED)
    recs = {s: np.array(split[f"{s}_recordings"]) for s in ("train", "val", "test")}
    n_pairs = C.N_FRAMES_REC - lag
    out = {"settings": {"lag": lag, "qs": QS, "t0_min": T0, "step": STEP, "horizon": H, "rank": "Gavish-Donoho",
                        "validation_score": f"mean embedding NRMSE over h = 1..{VAL_HMAX}"}, "embeddings": {}}
    fig, axes = plt.subplots(1, len(labs), figsize=(5.5 * len(labs), 4.0), squeeze=False)
    for ax, lab in zip(axes[0], labs):
        traj, Ytr = z[f"traj_{lab}"], z[f"Y_train_{lab}"]
        spread = float(np.sqrt(((Ytr - Ytr.mean(0)) ** 2).sum(1).mean()))
        trajs = [traj[r] for r in recs["train"]]
        res = {"spread": spread, "models": {}}
        curves = {}
        for sub in ("val", "test"):
            st = [(int(r), t) for r in recs[sub] for t in range(T0, n_pairs - H, STEP)]
            true = np.stack([traj[r][t:t + H + 1] for r, t in st])
            res[f"n_starts_{sub}"] = len(st)
            preds = {}
            for q in QS:
                key = mkey(q)
                if key not in res["models"]:
                    m = fit_dmd(trajs, q, "gd")
                    res["models"][key] = {"rank": m["rank"], "n_rows": m["n_rows"], "n_unstable": m["n_unstable"],
                                          "max_abs_lambda": m["max_abs_lambda"], "relative_residual": m["relative_residual"]}
                    res["models"][key]["_A"] = m
                preds[key] = forecast_batch(res["models"][key]["_A"], traj, st, H)
            preds["persistence"] = np.repeat(true[:, :1], H + 1, axis=1)
            pool_idx = [(int(r), j) for r in recs["train"] for j in range(0, n_pairs - H)]
            pool = np.stack([traj[r][j] for r, j in pool_idx])
            _, ii = NearestNeighbors(n_neighbors=1, algorithm="brute").fit(pool).kneighbors(true[:, 0])
            preds["analog"] = np.stack([traj[pool_idx[i][0]][pool_idx[i][1]:pool_idx[i][1] + H + 1] for i in ii[:, 0]])
            curves[sub] = {}
            for k, p in preds.items():
                with np.errstate(over="ignore", invalid="ignore"):
                    c = np.sqrt(((p - true) ** 2).sum(-1).mean(0)) / spread
                curves[sub][k] = c
            res[sub] = {k: {"mean_nrmse_h1_15": float(np.mean(c[1:VAL_HMAX + 1])),
                            "nrmse_at_h": {str(h): float(c[h]) for h in (1, 5, 10, 15, 30, 60)},
                            "horizon": {str(t): C.horizon(c, t) for t in C.THRESHOLDS}} for k, c in curves[sub].items()}
            res[sub]["curves"] = curves[sub]
        for k in list(res["models"]):
            res["models"][k].pop("_A")
        res["val_pick"] = min([mkey(q) for q in QS], key=lambda k: res["val"][k]["mean_nrmse_h1_15"])
        out["embeddings"][lab] = res
        print(f"{lab}: val h1-15 " + ", ".join(f"{mkey(q)} {res['val'][mkey(q)]['mean_nrmse_h1_15']:.3f}" for q in QS)
              + f" | analog {res['val']['analog']['mean_nrmse_h1_15']:.3f} pers {res['val']['persistence']['mean_nrmse_h1_15']:.3f}"
              + f" -> pick {res['val_pick']}; test horizon(0.5) "
              + ", ".join(f"{k} {C.h_value(res['test'][k]['horizon']['0.5']):.0f}" for k in [mkey(q) for q in QS] + ["analog", "persistence"])
              + f" ({time.time() - t0:.0f} s)", flush=True)
        cmap = plt.get_cmap("Oranges")
        for i, q in enumerate(QS):
            ax.plot(np.arange(H + 1), curves["test"][mkey(q)], color=cmap(0.35 + 0.65 * i / (len(QS) - 1)), lw=1.6, label=f"Hankel q = {q}")
        ax.plot(np.arange(H + 1), curves["test"]["analog"], color="#2f9e44", lw=1.8, label="analog")
        ax.plot(np.arange(H + 1), curves["test"]["persistence"], "--", color="#868e96", lw=1.6, label="persistence")
        for thr in C.THRESHOLDS:
            ax.axhline(thr, color="0.5", ls=":", lw=0.8)
        ax.axvspan(0, lag, color="#fff3bf", alpha=0.7, lw=0)
        ax.set_ylim(0, 1.6)
        ax.set_xlabel("horizon h (frames, 1/60 s)")
        ax.set_ylabel("embedding NRMSE (test)")
        ax.set_title(f"{lab}: longer delay windows (validation pick {res['val_pick']})", fontsize=10.5)
        ax.legend(fontsize=7.5, loc="lower right")
    fig.suptitle(f"Does more history help Hankel DMD? τ = {lag}, test recordings, common starts t0 ≥ {T0} "
                 f"(q = 90 uses 1.5 s of history)", y=1.03)
    fig.tight_layout()
    fig.savefig(out_fig / "hankel_long.png", dpi=150)
    plt.close(fig)
    out["runtime_s"] = time.time() - t0
    with open(out_res / "hankel_long.json", "w") as f:
        json.dump(C.jsonable(out), f, indent=1)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lag", type=int, required=True, choices=(4, 8))
    main(ap.parse_args().lag)
