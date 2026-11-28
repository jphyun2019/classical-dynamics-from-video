"""Preprocessing: video frames -> data points.

Pipeline for one frame:   RGB uint8 128x128  ->  grayscale float in [0, 1]  ->  block-average
                          down to res x res (exact area averaging, kept in float so sub-pixel
                          motion is not rounded away).

A data point is a PAIR of frames (k, k + lag) from the same clip, flattened and concatenated:
    x = [ frame_k.ravel(), frame_{k+lag}.ravel() ]      (dimension 2 * res^2)
One frame shows position only; the pair also encodes velocity. A larger lag makes the velocity
signal stronger (Phase 1 compares lag = 1, 4, 8). Labels: Phase 1 used the state at frame k;
from Phase 2 on the state at the pair's midpoint k + lag/2 is used (see states_mid).

Sampling: points are random (clip, k) pairs from the TRAINING clips of the lab's split. k is drawn
from 0 .. n_frames - 1 - MAX_LAG for every lag, so the same (clip, k) points are compared across lags.
"""
from __future__ import annotations

import numpy as np

from . import data
from .paths import PROCESSED

GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114])   # ITU-R BT.601 luma (same weights as PIL "L")
# "redgray" = (4R - B) / 3: a one-channel image for the double pendulum (Phase 4, user asked for gray
# with more contrast). A plain contrast stretch would change nothing (every distance scales by the same
# factor), but the channel MIX matters: in standard luma the grey arm (79) and the blue arm (94) are
# nearly the same shade. Measured on ~140k arm pixels from 300 random frames
# (gap between the two arms' mean shades / their within-arm spread): luma 0.67, red channel 1.87,
# (4R - B)/3 3.11, while both arms stay >= 4.5 spreads away from the background. The
# Fisher-optimal arm-vs-arm mix (5.5) was rejected: it makes the grey arm match the background.
GRAY_RED_WEIGHTS = np.array([4.0, 0.0, -1.0]) / 3.0
MAX_LAG = 8
DEFAULT_SPLIT_SEED = 1


# --- single frames ----------------------------------------------------------
def to_gray(img: np.ndarray, weights: np.ndarray = GRAY_WEIGHTS) -> np.ndarray:
    """uint8 (H, W, 3) -> float32 (H, W); in [0, 1] for luma. redgray spans about [-0.33, 0.87]:
    saturated blue pixels go negative (min -0.29 in the cached 32 x 32 double-pendulum frames)."""
    return (img.astype(np.float32) @ np.asarray(weights, dtype=np.float32)) / 255.0


def downsample(img: np.ndarray, res: int) -> np.ndarray:
    """Average non-overlapping f x f blocks (f = H / res). Works for (H, W) or (H, W, C)."""
    h, w = img.shape[:2]
    if h % res or w % res:
        raise ValueError(f"{h}x{w} is not divisible by {res}")
    f = h // res
    return img.reshape(res, f, res, f, *img.shape[2:]).mean(axis=(1, 3))


def make_transform(res: int = 32, color: str = "gray"):
    """Per-frame transform for data.load_frames. color: 'gray', 'redgray' (see GRAY_RED_WEIGHTS) or 'rgb'."""
    if color == "gray":
        return lambda img: downsample(to_gray(img), res).astype(np.float32)
    if color == "redgray":
        return lambda img: downsample(to_gray(img, GRAY_RED_WEIGHTS), res).astype(np.float32)
    if color == "rgb":
        return lambda img: downsample(img.astype(np.float32) / 255.0, res).astype(np.float32)
    raise ValueError(color)


def load_processed_frames(name: str, res: int = 32, color: str = "gray") -> np.ndarray:
    """All frames of a dataset, preprocessed: (n_traj, n_frames, res, res[, 3]) float32.

    Built once and cached in data/processed/; later calls memory-map the cache.
    """
    path = PROCESSED / f"{name}_frames_{color}{res}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        frames = data.load_frames(name, transform=make_transform(res, color))
        np.save(path, frames.astype(np.float32))
    frames = np.load(path, mmap_mode="r")
    # Guard against a stale cache (built by an older version of the transform): recompute two
    # frames from the PNGs and compare. Costs two PNG reads.
    transform = make_transform(res, color)
    for traj, k in ((0, 0), (frames.shape[0] - 1, frames.shape[1] - 1)):
        fresh = transform(data.load_frame(name, traj, k))
        if np.abs(fresh - frames[traj, k]).max() > 1e-5:
            raise RuntimeError(f"{path} does not match the current preprocessing; delete it to rebuild")
    return frames


# --- frame-pair data points --------------------------------------------------
def sample_pair_index(name: str, n: int, subset: str = "train", split_seed: int = DEFAULT_SPLIT_SEED,
                      seed: int = 0, max_lag: int = MAX_LAG) -> np.ndarray:
    """Random (clip, k) pairs, shape (n, 2), from the given split subset, without replacement.

    Uses data.get_split: the lab's split, except by RECORDING for the double pendulum.
    """
    info = data.get_info(name)
    clips = np.array(sorted(data.get_split(name, split_seed)[subset]))
    ks = np.arange(info.n_frames - max_lag)
    grid = np.stack(np.meshgrid(clips, ks, indexing="ij"), -1).reshape(-1, 2)
    if n > len(grid):
        raise ValueError(f"asked for {n} points but only {len(grid)} (clip, k) pairs exist")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(grid), size=n, replace=False)
    return grid[np.sort(pick)]


def build_pairs(frames: np.ndarray, index: np.ndarray, lag: int) -> np.ndarray:
    """Data matrix (n, 2 * pixels): frame k and frame k + lag of each (clip, k) in `index`."""
    clip, k = index[:, 0], index[:, 1]
    a = np.asarray(frames[clip, k]).reshape(len(index), -1)
    b = np.asarray(frames[clip, k + lag]).reshape(len(index), -1)
    return np.concatenate([a, b], axis=1)


def clip_pairs(frames: np.ndarray, clip: int, lag: int) -> np.ndarray:
    """All pairs of one whole clip, in time order: (n_frames - lag, 2 * pixels). Used for DMD."""
    f = np.asarray(frames[clip]).reshape(frames.shape[1], -1)
    return np.concatenate([f[:-lag], f[lag:]], axis=1)


def recording_frames(frames: np.ndarray, clips) -> np.ndarray:
    """Concatenate consecutive clips of one recording in time: (len(clips) * n_frames, res, res[, 3]).

    Only meaningful for the double pendulum, whose clips 11r..11r+10 are contiguous 1-s pieces of one
    recording (data.recording_clips); there, frame 59 of a clip and frame 0 of the next are one step apart.
    """
    return np.concatenate([np.asarray(frames[int(c)]) for c in clips], axis=0)


def recording_pairs(frames: np.ndarray, clips, lag: int) -> np.ndarray:
    """All frame pairs (t, t + lag) along a whole recording, in time order: (T - lag, 2 * pixels).

    Pairs may straddle a clip boundary (that is the point: 11-s trajectories for DMD).
    """
    f = recording_frames(frames, clips)
    f = f.reshape(len(f), -1)
    return np.concatenate([f[:-lag], f[lag:]], axis=1)


def recording_states_mid(name: str, clips, lag: int) -> np.ndarray:
    """Reference state at the midpoint t + lag/2 of every pair of recording_pairs: (T - lag, state_dim).

    Same convention as states_mid (even lag: exact frame; odd lag: short-arc average). NaN where the
    reference is missing.
    """
    states = data.load_states(name)
    S = np.concatenate([states[int(c)] for c in clips], axis=0)
    T = len(S)
    if lag % 2 == 0:
        return S[lag // 2: T - lag + lag // 2]
    a, b = S[lag // 2: T - lag + lag // 2], S[lag // 2 + 1: T - lag + lag // 2 + 1]
    mid = 0.5 * (a + b)
    for j in data.get_info(name).angle_cols:
        mid[:, j] = a[:, j] + 0.5 * data.wrap_angle(b[:, j] - a[:, j])
    return mid


def states_at(name: str, index: np.ndarray) -> np.ndarray | None:
    """Ground-truth state at frame k for each (clip, k); None if the dataset has no states."""
    states = data.load_states(name)
    return None if states is None else states[index[:, 0], index[:, 1]]


def states_mid(name: str, index: np.ndarray, lag: int) -> np.ndarray | None:
    """Ground-truth state at the pair's MIDPOINT in time, k + lag/2.

    A pair shows two frames symmetrically, and its leading PCs encode the average of the two
    poses, so the midpoint state is the fair label (the Phase 1 review showed frame-k labels
    understate theta-recovery at lag 8: R^2 0.82 -> 0.99). Even lag: the exact state at frame
    k + lag/2. Odd lag: the average of the two frames around the midpoint (angles averaged
    along the short arc), which is accurate to second order in the time step.
    """
    states = data.load_states(name)
    if states is None:
        return None
    clip, k = index[:, 0], index[:, 1]
    if lag % 2 == 0:
        return states[clip, k + lag // 2]
    a, b = states[clip, k + lag // 2], states[clip, k + lag // 2 + 1]
    mid = 0.5 * (a + b)
    for j in data.get_info(name).angle_cols:
        mid[:, j] = a[:, j] + 0.5 * data.wrap_angle(b[:, j] - a[:, j])
    return mid


def make_point_set(name: str, lag: int, res: int = 32, n: int = 4000, seed: int = 0,
                   color: str = "gray") -> dict:
    """Convenience: everything a Phase 1/2 experiment needs for one (dataset, lag, res)."""
    frames = load_processed_frames(name, res, color)
    index = sample_pair_index(name, n, seed=seed)
    return {
        "name": name, "lag": lag, "res": res, "color": color, "seed": seed,
        "X": build_pairs(frames, index, lag),
        "index": index,                       # (clip, k) of each point
        "states": states_at(name, index),     # state at frame k, or None (Phase 1 convention)
        "states_mid": states_mid(name, index, lag),   # state at time k + lag/2 (use from Phase 2)
    }


# --- duplicates ---------------------------------------------------------------
def dedupe(X: np.ndarray):
    """Drop exact duplicate rows. Returns (X_unique, kept_row_indices, n_removed).

    Needed before nearest-neighbour dimension estimators: a duplicate has distance 0 to its
    twin, which makes TwoNN's ratio r2/r1 and the MLE's log(T_k / T_j) undefined.
    """
    _, keep = np.unique(X, axis=0, return_index=True)
    keep = np.sort(keep)
    return X[keep], keep, len(X) - len(keep)
