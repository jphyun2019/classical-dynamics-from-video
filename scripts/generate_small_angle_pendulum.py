"""Generate a supplementary SMALL-ANGLE single-pendulum dataset (for the Phase 3 frequency test).

Identical to the lab's utils/data_collect/single_pendulum/make_data.py (same ODE, l, g, fps,
renderer, 1200 clips x 60 frames, 128x128 PNGs, states.npy) EXCEPT the initial conditions:

    lab:   theta0 ~ U(0, 2pi),  omega0 ~ U(-10, 10)          -> mostly large swings / rotations
    here:  amplitude A = A_MAX * sqrt(U(0,1)),  phase phi ~ U(0, 2pi)
           theta0 = A cos(phi),  omega0 = -A * w0 * sin(phi)   with w0 = sqrt(3g / 2l)

so the clips uniformly fill the small-angle disk of phase space with amplitude A <= 20 deg.
(A is defined in linearised coordinates, A^2 = theta0^2 + (omega0 / w0)^2; the true swing
amplitude from the energy is slightly larger, max 20.1 deg over the 1200 clips.)
At 20 deg the exact period is only ~0.8% longer than the small-angle period 2pi / w0.

The renderer is a line-for-line copy of the lab's render(); a self-test re-renders frames of the
downloaded lab dataset from its states.npy and requires a pixel-exact match before generating.

Usage:  python scripts/generate_small_angle_pendulum.py
Output: data/generated/single_pendulum_small/{<traj>/<k>.png, states.npy, datainfo/data_split_dict_1.json}
"""
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import GENERATED, LAB_REPO, RAW  # noqa: E402

L, G, FPS = 0.5, 9.81, 60          # from the lab's make_data.py
N_SEQ, N_FRM, SEED = 1200, 60, 0
A_MAX = np.deg2rad(20.0)
W0 = np.sqrt(3 * G / (2 * L))
ASSET = LAB_REPO / "utils" / "data_collect" / "single_pendulum" / "pendulum.png"
OUT = GENERATED / "single_pendulum_small"

_PENDULUM_IM = None


def render(theta):
    """Line-for-line copy of the lab's render() (asset path made absolute, asset loaded once)."""
    global _PENDULUM_IM
    if _PENDULUM_IM is None:
        _PENDULUM_IM = Image.open(ASSET)
        _PENDULUM_IM.load()
    bg_color = (215, 205, 192)
    im = Image.new('RGB', (800, 800), bg_color)
    im.paste(_PENDULUM_IM, (363, 400))
    im = im.rotate(theta * 180 / np.pi, fillcolor=bg_color)
    im = im.resize((128, 128))
    return im


def engine(rng, num_frm, fps=FPS):
    """The lab's engine() with only the initial-condition sampling changed."""
    dt = 1.0 / fps
    t_eval = np.arange(num_frm) * dt
    f = lambda t, y: [y[1], -3 * G / (2 * L) * np.sin(y[0])]
    amp = A_MAX * np.sqrt(rng.uniform())
    phi = rng.uniform(0, 2 * np.pi)
    initial_state = [amp * np.cos(phi), -amp * W0 * np.sin(phi)]
    sol = solve_ivp(f, [t_eval[0], t_eval[-1]], initial_state, t_eval=t_eval, rtol=1e-6)
    return sol.y.T


def self_test():
    """Our render() must reproduce the downloaded lab frames exactly."""
    lab_root = RAW / "single_pendulum" / "single_pendulum"
    states = np.load(lab_root / "states.npy", allow_pickle=False)
    worst = 0
    for t, k in [(0, 0), (1, 30), (417, 59), (873, 12), (1199, 45)]:
        ours = np.asarray(render(states[t, k, 0]), dtype=int)
        theirs = np.asarray(Image.open(lab_root / str(t) / f"{k}.png").convert("RGB"), dtype=int)
        worst = max(worst, int(np.abs(ours - theirs).max()))
    if worst != 0:
        raise SystemExit(f"self-test FAILED: renderer differs from lab frames by up to {worst}")
    print("self-test passed: renderer reproduces lab frames pixel-exactly")


def write_clip(args):
    n, states_n = args
    d = OUT / str(n)
    d.mkdir(parents=True, exist_ok=True)
    for k in range(states_n.shape[0]):
        render(states_n[k, 0]).save(d / f"{k}.png")
    return n


def lab_style_split(seed, num_vids, ratio=0.8):
    """Same logic as the lab's utils/create_seed.py."""
    random.seed(seed)
    ids = list(range(num_vids))
    random.shuffle(ids)
    return {"test": ids[int(num_vids * (ratio + (1 - ratio) / 2)):],
            "val": ids[int(num_vids * ratio):int(num_vids * (ratio + (1 - ratio) / 2))],
            "train": ids[:int(num_vids * ratio)]}


def main():
    self_test()
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f"{OUT} already exists and is not empty; refusing to overwrite")
    OUT.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    states = np.stack([engine(rng, N_FRM) for _ in range(N_SEQ)])
    np.save(OUT / "states.npy", states)
    print(f"states {states.shape}; max |theta| = {np.degrees(np.abs(states[..., 0]).max()):.2f} deg")

    with Pool(8) as pool:
        for i, _ in enumerate(pool.imap_unordered(write_clip, [(n, states[n]) for n in range(N_SEQ)], chunksize=10)):
            if (i + 1) % 200 == 0:
                print(f"  rendered {i + 1}/{N_SEQ} clips", flush=True)

    (OUT / "datainfo").mkdir(exist_ok=True)
    with open(OUT / "datainfo" / "data_split_dict_1.json", "w") as f:
        json.dump(lab_style_split(1, N_SEQ), f, indent=4)
    print("done:", OUT)


if __name__ == "__main__":
    main()
