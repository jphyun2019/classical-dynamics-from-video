"""Shared data loading for the three video datasets.

Every dataset has the same on-disk layout (verified in Phase 0, see
results/phase0/{name}_inspection.json):

    <root>/<traj>/<k>.png        traj = 0..n_traj-1, k = 0..n_frames-1 (no zero padding)
    <root>/states.npy            ground-truth states, shape (n_traj, n_frames, state_dim)
    <root>/datainfo/data_split_dict_<seed>.json   train/val/test trajectory ids

Frames are 128x128 RGB uint8 PNGs. Ground-truth states are only present where
noted in the registry below. Physical constants come from the lab's generation
scripts (external/lab_repo/utils/data_collect/<name>/make_data.py) and were
confirmed in Phase 0 by re-integrating the ODE and matching states.npy.
"""
from __future__ import annotations

import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
from numpy._core import multiarray as np_multiarray
from PIL import Image

from .paths import GENERATED, PROCESSED, RAW


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    root: Path                       # folder whose subfolders are trajectories
    n_traj: int
    n_frames: int
    fps: Optional[float]             # None if unknown
    image_shape: tuple               # (H, W, C) of the stored PNGs
    state_names: tuple = ()          # column names of states.npy (empty if no ground truth)
    angle_cols: tuple = ()           # indices of state columns that are angles (periodic)
    params: dict = field(default_factory=dict)  # physical constants used to generate the data

    @property
    def dt(self) -> Optional[float]:
        return None if self.fps is None else 1.0 / self.fps

    @property
    def has_states(self) -> bool:
        return (self.root / "states.npy").exists()


# --- registry ---------------------------------------------------------------
_G = 9.81
_REGISTRY = {
    "spring_mass": DatasetInfo(
        name="spring_mass",
        root=RAW / "spring_mass" / "spring_mass",
        n_traj=1200, n_frames=60, fps=60.0, image_shape=(128, 128, 3),
        state_names=("x", "v"), angle_cols=(),
        # x'' = -k x with unit mass; x0 ~ U(-1, 1), v0 = 0 for every trajectory
        params={"k_over_m": 80.0, "omega": float(np.sqrt(80.0))},
    ),
    "spring_mass_randphase": DatasetInfo(
        name="spring_mass_randphase",
        root=GENERATED / "spring_mass_randphase",
        # OUR replacement for the lab's spring set (scripts/generate_spring_random_phase.py): the lab's
        # exact ODE and renderer, only the initial conditions changed from "start at rest" to a
        # random phase, amplitude A = sqrt(U(0,1)) (uniform on the unit disk of (x, v/omega)).
        # The main spring dataset from Phase 2 on.
        n_traj=1200, n_frames=60, fps=60.0, image_shape=(128, 128, 3),
        state_names=("x", "v"), angle_cols=(),
        params={"k_over_m": 80.0, "omega": float(np.sqrt(80.0))},
    ),
    "single_pendulum": DatasetInfo(
        name="single_pendulum",
        root=RAW / "single_pendulum" / "single_pendulum",
        n_traj=1200, n_frames=60, fps=60.0, image_shape=(128, 128, 3),
        state_names=("theta", "omega"), angle_cols=(0,),
        # rigid rod (compound) pendulum: theta'' = -(3g / 2l) sin(theta)
        # theta0 ~ U(0, 2pi), omega0 ~ U(-10, 10); theta is NOT wrapped in states.npy
        params={"l": 0.5, "g": _G, "omega0_small_angle": float(np.sqrt(3 * _G / (2 * 0.5)))},
    ),
    "single_pendulum_small": DatasetInfo(
        name="single_pendulum_small",
        root=GENERATED / "single_pendulum_small",
        # OUR supplementary set (scripts/generate_small_angle_pendulum.py): the lab's exact ODE and
        # renderer, only the initial conditions changed to amplitude <= 20 deg (random phase).
        # Used for the Phase 3 test of the small-angle frequency sqrt(3g / 2l).
        n_traj=1200, n_frames=60, fps=60.0, image_shape=(128, 128, 3),
        state_names=("theta", "omega"), angle_cols=(0,),
        params={"l": 0.5, "g": _G, "omega0_small_angle": float(np.sqrt(3 * _G / (2 * 0.5))),
                "max_amplitude_deg": 20.0},   # linearised bound; true max 20.1 deg
    ),
    "double_pendulum": DatasetInfo(
        name="double_pendulum",
        root=RAW / "double_pendulum" / "double_pendulum",
        # REAL camera footage (iPhone, background colour-filtered to a constant), not a simulation.
        # fps = 60 is stated in the lab repo (physics_estimator.py:10, double_pendulum_analysis.py:10
        # and :85). The PNGs carry no timestamps, but a physics check supports it: the dominant
        # arm-1 frequency in low-energy windows is 0.0181 cycles/frame = 1.08 Hz at 60 fps, vs. a
        # 1.02 Hz lowest normal mode for the lab's rod model (rules out 30 fps).
        n_traj=1100, n_frames=60, fps=60.0, image_shape=(128, 128, 3),
        # No simulator ground truth. load_states() returns the lab's IMAGE-ESTIMATED reference values
        # from phys_vars.npy (see load_reference_states), NaN on rejected frames; user decision
        # (Phase 0): use them as reference angles, never call them ground truth. theta2 is absolute
        # (angle of arm 2 from the downward vertical), not relative to arm 1.
        state_names=("theta1", "theta2", "omega1", "omega2"), angle_cols=(0, 1),
        params={},
    ),
}

# Double pendulum: consecutive clip ids 11r, ..., 11r+10 are contiguous 1-second pieces of one
# 11-second recording r (100 recordings x 11 clips = 1100 clips). INFERRED from the frames, not
# documented by the lab. Evidence (Phase 0 + review): extrapolating the arm positions across a
# clip boundary fails at 0 of 1000 within-group boundaries and at 98 of 99 group ends (n % 11 == 10);
# the one exception (1011 -> 1012) still shows a reset in motion level, i.e. a new recording.
DOUBLE_PENDULUM_CLIPS_PER_RECORDING = 11


def get_info(name: str) -> DatasetInfo:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown or not-yet-registered dataset {name!r}; known: {list(_REGISTRY)}")
    return _REGISTRY[name]


# --- frames -----------------------------------------------------------------
def frame_path(name: str, traj: int, k: int) -> Path:
    return get_info(name).root / str(traj) / f"{k}.png"


def load_frame(name: str, traj: int, k: int) -> np.ndarray:
    """One frame as uint8 array (H, W, 3)."""
    with Image.open(frame_path(name, traj, k)) as im:
        return np.asarray(im.convert("RGB"))


def load_frames(
    name: str,
    trajs: Optional[Sequence[int]] = None,
    frames: Optional[Sequence[int]] = None,
    transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    n_workers: int = 8,
) -> np.ndarray:
    """Load a block of frames, shape (len(trajs), len(frames), *frame_shape).

    `transform` is applied to each uint8 RGB frame as it is read (e.g. grayscale +
    downsample in Phase 1), so the full-resolution stack never has to sit in memory.
    """
    info = get_info(name)
    trajs = list(range(info.n_traj)) if trajs is None else list(trajs)
    frames = list(range(info.n_frames)) if frames is None else list(frames)
    transform = transform or (lambda x: x)

    def _read(tk):
        return transform(load_frame(name, *tk))

    jobs = [(t, k) for t in trajs for k in frames]
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        out = list(pool.map(_read, jobs))
    arr = np.stack(out)
    return arr.reshape(len(trajs), len(frames), *arr.shape[1:])


# --- ground truth -----------------------------------------------------------
def load_states(name: str) -> Optional[np.ndarray]:
    """Ground-truth states (n_traj, n_frames, state_dim), or None if not saved.

    double_pendulum: the lab's image-estimated REFERENCE values (theta1, theta2, omega1, omega2),
    float64, NaN where the lab rejected the frame (10.5 %) or could not compute a velocity
    (another ~4 %). Callers must mask NaNs (evaluate.r2_scores does this per target).
    """
    info = get_info(name)
    if name == "double_pendulum":
        ref = load_reference_states(name)
        return np.stack([ref["theta_1"], ref["theta_2"], ref["vel_theta_1"], ref["vel_theta_2"]],
                        axis=-1).astype(np.float64)
    if not info.has_states:
        return None
    states = np.load(info.root / "states.npy", allow_pickle=False)
    expected = (info.n_traj, info.n_frames, len(info.state_names))
    if states.shape != expected:
        raise ValueError(f"{name}: states.npy has shape {states.shape}, expected {expected}")
    return states


class _NoDirectConstruction(np.ndarray):
    """Stands in for numpy.ndarray inside the restricted unpickler.

    Legitimate array pickles only pass the class to _reconstruct (which allocates the array
    itself, without calling __new__) and then fill it from the pickled state. Calling
    ndarray(shape, dtype, buffer=...) directly is refused: with dtype=object that call wraps
    attacker-chosen bytes as raw object pointers, and touching an element then crashes the
    interpreter (found by the Phase 1 review).
    """
    def __new__(cls, *args, **kwargs):
        raise pickle.UnpicklingError("direct numpy.ndarray(...) construction is not allowed")


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """Unpickler that can only rebuild numpy arrays.

    A normal pickle can name any Python function and make the unpickler call it,
    which is how a malicious pickle runs code. The lab's phys_vars.npy only refers
    to these three numpy names (checked with pickletools, which parses without
    executing). Any other name raises instead of being imported, and numpy.ndarray
    itself cannot be called directly (see _NoDirectConstruction).
    """
    _ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"): np_multiarray._reconstruct,
        ("numpy._core.multiarray", "_reconstruct"): np_multiarray._reconstruct,
        ("numpy", "ndarray"): _NoDirectConstruction,
        ("numpy", "dtype"): np.dtype,
    }

    def find_class(self, module, name):
        try:
            return self._ALLOWED[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}") from None


def _read_object_npy(path: Path):
    """Read a .npy whose payload is a pickled object, using the restricted unpickler."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        read_header = {(1, 0): np.lib.format.read_array_header_1_0,
                       (2, 0): np.lib.format.read_array_header_2_0}[version]
        shape, _, dtype = read_header(f)
        if dtype != np.dtype("O"):
            raise ValueError(f"{path} is not an object array")
        obj = _NumpyOnlyUnpickler(f).load()
    if not (isinstance(obj, np.ndarray) and obj.shape == () and obj.dtype == np.dtype("O")
            and obj.base is None and obj.flags.owndata):
        # Only a 0-d object array that owns its memory (filled from a pickled list) is safe to
        # dereference with .item(); anything else is not what the lab's file contains.
        raise ValueError(f"{path}: unexpected payload {type(obj).__name__}")
    return obj.item()


def load_reference_states(name: str = "double_pendulum") -> dict:
    """The lab's image-estimated physical variables for the double pendulum.

    These are NOT simulator ground truth: the lab measured them from the frames
    (colour segmentation + rectangle fitting, spline velocities). Keys, each (1100, 60):
      theta_1, theta_2         angles in [0, 2pi); 0 = arm pointing down; theta_2 is absolute
      vel_theta_1, vel_theta_2 angular velocities [rad/s]
      reject                   True where the lab's estimator rejected the frame (use as mask)
      kinetic/potential/total energy
    Decoded once from the pickle with a numpy-only unpickler, then cached as a plain .npz.

    Validation (scripts/phase0b_check_double_pendulum_reference.py): on 600 random accepted
    frames an independent PCA-axis measurement agrees to median 0.7 deg (theta_1) / 0.5 deg
    (theta_2), max 7 deg. 10.5% of frames are rejected, and NOT at random: mostly folded poses
    where arm 2 is hidden behind / aligned with arm 1, and concentrated in some recordings.
    Velocities are finite on 85.6% of frames (they need a contiguous run of accepted frames).
    """
    if name != "double_pendulum":
        raise ValueError("reference states are only needed for double_pendulum; use load_states()")
    cache = PROCESSED / "double_pendulum_phys_vars.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            return {k.replace("_", " ") if k.endswith("_energy") else k: z[k] for k in z.files}
    raw = _read_object_npy(get_info(name).root / "phys_vars.npy")
    out = {str(k): np.asarray(v) for k, v in raw.items()}
    for k, v in out.items():
        if v.dtype == object:
            raise ValueError(f"phys_vars[{k!r}] is still an object array")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **{k.replace(" ", "_"): v for k, v in out.items()})
    return out


def wrap_angle(theta: np.ndarray) -> np.ndarray:
    """Wrap angles to (-pi, pi]."""
    return np.pi - np.mod(np.pi - np.asarray(theta), 2 * np.pi)


def recording_clips(name: str) -> list[list[int]]:
    """Group clip ids into contiguous recordings.

    spring_mass / single_pendulum: every clip is its own independent trajectory.
    double_pendulum: clips 11r..11r+10 form recording r (inferred, see note above).
    Use this to (a) build longer trajectories for DMD and (b) make train/test splits
    by recording so that test clips are not continuations of training clips.
    """
    info = get_info(name)
    if name == "double_pendulum":
        c = DOUBLE_PENDULUM_CLIPS_PER_RECORDING
        return [list(range(r * c, (r + 1) * c)) for r in range(info.n_traj // c)]
    return [[t] for t in range(info.n_traj)]


# --- splits -----------------------------------------------------------------
def load_split(name: str, seed: int) -> dict:
    """The lab's train/val/test trajectory-id split for a given seed."""
    path = get_info(name).root / "datainfo" / f"data_split_dict_{seed}.json"
    with open(path) as f:
        return {k: [int(i) for i in v] for k, v in json.load(f).items()}


RECORDING_SPLIT_COUNTS = (80, 10, 10)    # double pendulum: train / val / test RECORDINGS (of 100)


def recording_split(name: str = "double_pendulum", seed: int = 1,
                    counts: tuple = RECORDING_SPLIT_COUNTS) -> dict:
    """Train/val/test split by RECORDING (all 11 clips of a recording go to the same subset).

    The lab's own double-pendulum split is by clip, so a test clip can be the next second of a
    training clip; splitting by recording avoids that (user decision, Phase 0). Returns clip-id
    lists under "train"/"val"/"test" (same format as load_split) plus the recording ids under
    "train_recordings"/... . Deterministic for a given seed.
    """
    recs = recording_clips(name)
    if sum(counts) != len(recs):
        raise ValueError(f"counts {counts} do not add up to {len(recs)} recordings")
    perm = np.random.default_rng(seed).permutation(len(recs))
    bounds = np.cumsum((0,) + tuple(counts))
    out = {}
    for sub, a, b in zip(("train", "val", "test"), bounds[:-1], bounds[1:]):
        r = sorted(int(i) for i in perm[a:b])
        out[f"{sub}_recordings"] = r
        out[sub] = sorted(c for i in r for c in recs[i])
    return out


def get_split(name: str, seed: int) -> dict:
    """The split every experiment should use: by recording for the double pendulum, else the lab's."""
    if name == "double_pendulum":
        return recording_split(name, seed)
    return load_split(name, seed)


def verify_on_disk(name: str) -> dict:
    """Quick consistency check of the registry against the files on disk."""
    info = get_info(name)
    traj_dirs = sorted(int(p.name) for p in info.root.iterdir() if p.is_dir() and p.name.lstrip("-").isdigit())
    counts = {len(list((info.root / str(t)).glob("*.png"))) for t in traj_dirs}
    first = load_frame(name, traj_dirs[0], 0)
    report = {
        "n_traj_on_disk": len(traj_dirs),
        "frames_per_traj": sorted(counts),
        "frame_shape": first.shape,
        "has_states": info.has_states,
    }
    report["ok"] = (len(traj_dirs) == info.n_traj and counts == {info.n_frames}
                    and first.shape == info.image_shape)
    return report
