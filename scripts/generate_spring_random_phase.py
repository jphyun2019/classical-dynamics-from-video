"""Generate a spring-mass dataset with RANDOM PHASE (replaces the lab's start-from-rest sampling).

Why: in the lab's spring_mass data every clip starts at rest (x0 ~ U(-1, 1), v0 = 0) on the same
time grid, so at frame k every clip is at the same phase and the sampled states lie on a few dozen
lines through the origin of the (x, v/omega) plane. That makes the data locally 1-dimensional
(the dimension estimators read 1.3 on the true states) and is not a fair test of "is the state 2-D?".

Identical to the lab's utils/data_collect/spring_mass/make_data.py (same ODE x'' = -80 x, fps,
solver, renderer incl. the integer mass column, 1200 clips x 60 frames, 128x128 PNGs, states.npy)
EXCEPT the initial conditions:

    lab:   x0 ~ U(-1, 1),  v0 = 0
    here:  amplitude A = sqrt(U(0, 1)),  phase phi ~ U(0, 2pi)
           x0 = A cos(phi),  v0 = -A * omega * sin(phi)        with omega = sqrt(80)

so the states fill the unit disk of the (x, v/omega) plane uniformly and |x| <= 1 as in the lab's
data (the mass covers the same range of the picture). Same recipe as generate_small_angle_pendulum.py.

The renderer is a line-for-line copy of the lab's preprocess_spring_image() + render(); a self-test
re-renders frames of the downloaded lab dataset from its states.npy and requires a pixel-exact match
before generating. The processed spring sprite is written to data/generated/_assets/ (the lab repo
is not modified).

Usage:  python scripts/generate_spring_random_phase.py
Output: data/generated/spring_mass_randphase/{<traj>/<k>.png, states.npy, datainfo/data_split_dict_1.json}
"""
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import GENERATED, LAB_REPO, RAW  # noqa: E402

K_SPRING, FPS = 80, 60                 # from the lab's make_data.py
N_SEQ, N_FRM, SEED = 1200, 60, 0
OMEGA = np.sqrt(K_SPRING)
ASSET_SRC = LAB_REPO / "utils" / "data_collect" / "spring_mass" / "spring.png"
ASSET = GENERATED / "_assets" / "spring_processed.png"
OUT = GENERATED / "spring_mass_randphase"

_SPRING_IM = None


def preprocess_spring_image():
    """Line-for-line copy of the lab's preprocess_spring_image() (paths changed)."""
    bg_color = (215, 205, 192)
    im = Image.open(ASSET_SRC)
    px = im.load()
    for i in range(im.size[0]):
        for j in range(im.size[1]):
            if (px[i, j][0] > 128) and (px[i, j][1] > 128):
                px[i, j] = bg_color
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    im.save(ASSET)


def render(x):
    """Line-for-line copy of the lab's render() (asset path made absolute, asset loaded once)."""
    global _SPRING_IM
    if _SPRING_IM is None:
        _SPRING_IM = Image.open(ASSET)
        _SPRING_IM.load()
    bg_color = (215, 205, 192)
    mass_color = (63, 66, 85)
    im = Image.new('RGB', (800, 800), bg_color)
    # x in [-1, 1] -> pos in [150, 650]
    pos = int(400 + x * 250)
    spring_im = _SPRING_IM.resize((pos - 100, 200))
    im.paste(spring_im, (0, 300))
    draw = ImageDraw.Draw(im)
    draw.rectangle((pos - 100, 300, pos + 100, 500), fill=mass_color)  # set position to center of mass
    im = im.resize((128, 128))
    return im


def engine(rng, num_frm, fps=FPS):
    """The lab's engine() with only the initial-condition sampling changed."""
    k = K_SPRING
    dt = 1.0 / fps
    t_eval = np.arange(num_frm) * dt
    f = lambda t, y: [y[1], -k * y[0]]
    amp = np.sqrt(rng.uniform())
    phi = rng.uniform(0, 2 * np.pi)
    initial_state = [amp * np.cos(phi), -amp * OMEGA * np.sin(phi)]
    sol = solve_ivp(f, [t_eval[0], t_eval[-1]], initial_state, t_eval=t_eval, rtol=1e-6)
    return sol.y.T


def self_test():
    """Our render() must reproduce the downloaded lab frames exactly."""
    lab_root = RAW / "spring_mass" / "spring_mass"
    states = np.load(lab_root / "states.npy", allow_pickle=False)
    rng = np.random.default_rng(123)
    cases = [(0, 0), (1, 30), (417, 59), (873, 12), (1199, 45)]
    cases += [(int(t), int(k)) for t, k in zip(rng.integers(0, 1200, 35), rng.integers(0, 60, 35))]
    worst = 0
    for t, k in cases:
        ours = np.asarray(render(states[t, k, 0]), dtype=int)
        theirs = np.asarray(Image.open(lab_root / str(t) / f"{k}.png").convert("RGB"), dtype=int)
        worst = max(worst, int(np.abs(ours - theirs).max()))
    if worst != 0:
        raise SystemExit(f"self-test FAILED: renderer differs from lab frames by up to {worst}")
    # sensitivity: the test must be able to fail (a 2-column shift must change pixels)
    shifted = np.asarray(render(states[1, 30, 0] + 2 / 250), dtype=int)
    theirs = np.asarray(Image.open(lab_root / "1" / "30.png").convert("RGB"), dtype=int)
    if np.abs(shifted - theirs).max() == 0:
        raise SystemExit("self-test is insensitive: a 2-column shift was not detected")
    print(f"self-test passed: renderer reproduces {len(cases)} lab frames pixel-exactly")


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
    preprocess_spring_image()
    self_test()
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f"{OUT} already exists and is not empty; refusing to overwrite")
    OUT.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    states = np.stack([engine(rng, N_FRM) for _ in range(N_SEQ)])
    np.save(OUT / "states.npy", states)
    energy_radius = np.sqrt(states[..., 0] ** 2 + (states[..., 1] / OMEGA) ** 2)
    print(f"states {states.shape}; max |x| = {np.abs(states[..., 0]).max():.4f}; "
          f"amplitude drift within clips <= {np.abs(energy_radius - energy_radius[:, :1]).max():.2e}")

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
