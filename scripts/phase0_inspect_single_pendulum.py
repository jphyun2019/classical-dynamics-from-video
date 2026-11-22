"""Phase 0 inspection of the single_pendulum video dataset.

Checks the downloaded/extracted data (layout, image format, trajectory lengths),
verifies the ground-truth states against (a) a re-integration of the lab's ODE
engine and (b) a re-render of a few frames with the lab's render() logic, plus a
whole-dataset image-vs-state alignment check, summarizes the physics, and writes
a sample-frame figure and an inspection JSON.

No neural-network code from the lab repo is imported or run. The lab's
make_data.py is NOT executed (its mkdir() rmtree's its target); the engine and
render logic are re-implemented here verbatim.

Run from anywhere, with an isolated interpreter (data are untrusted):
    python -I scripts/phase0_inspect_single_pendulum.py \
        --extracted-root data/raw/single_pendulum/single_pendulum \
        --archive data/raw/single_pendulum/single_pendulum.tar.gz
"""
from __future__ import annotations

import argparse
import json
import os
import pickletools
import re
import sys
import time
from pathlib import Path

import numpy as np

# Project root is two levels up from this file; append (not prepend) so it can
# never shadow stdlib modules, then use the shared path definitions.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.append(str(_ROOT))
from src.paths import FIGURES, LAB_REPO, RAW, RESULTS  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.special import ellipk  # noqa: E402

# ---------------------------------------------------------------------------
# Constants copied from external/lab_repo/utils/data_collect/single_pendulum/make_data.py
# ---------------------------------------------------------------------------
L_ROD = 0.5
G = 9.81
FPS = 60
DT = 1.0 / FPS
N_SEQ = 1200
N_FRM = 60
SEED = 0
BG_COLOR = (215, 205, 192)
OMEGA0_SQ = 3 * G / (2 * L_ROD)  # rigid rod pivoted at one end: theta'' = -(3g/2l) sin(theta)
OMEGA0 = float(np.sqrt(OMEGA0_SQ))
E_SEP = OMEGA0_SQ  # separatrix energy for E = 0.5 w^2 - OMEGA0_SQ cos(theta)

# Light-surface chart tokens (dataviz reference palette).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
C_LIB = "#2a78d6"  # categorical slot 1 (blue)  -> librating
C_ROT = "#eb6834"  # categorical slot 2 (orange) -> rotating


# ---------------------------------------------------------------------------
# Re-implementation of the lab's engine() and render()
# ---------------------------------------------------------------------------
def engine(rng, num_frm, fps=FPS):
    """Verbatim logic of make_data.engine (same rng call order, rtol=1e-6)."""
    l, g = L_ROD, G
    dt = 1.0 / fps
    t_eval = np.arange(num_frm) * dt
    f = lambda t, y: [y[1], -3 * g / (2 * l) * np.sin(y[0])]  # noqa: E731
    initial_state = [rng.uniform(0, 2 * np.pi), rng.uniform(-10, 10)]
    sol = solve_ivp(f, [t_eval[0], t_eval[-1]], initial_state, t_eval=t_eval, rtol=1e-6)
    return sol.y.T


def render(theta, pendulum_png_path):
    """Verbatim logic of make_data.render, with the asset path passed explicitly."""
    im = Image.new("RGB", (800, 800), BG_COLOR)
    pendulum_im = Image.open(pendulum_png_path)
    im.paste(pendulum_im, (363, 400))
    im = im.rotate(theta * 180 / np.pi, fillcolor=BG_COLOR)
    im = im.resize((128, 128))
    return im


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def wrap_2pi(x):
    return np.mod(x, 2 * np.pi)


def wrap_pi(x):
    return np.arctan2(np.sin(x), np.cos(x))


def energy(theta, omega):
    return 0.5 * omega**2 - OMEGA0_SQ * np.cos(theta)


def exact_period(E):
    """Exact period of the pendulum for energy E (libration: full swing; rotation: one revolution)."""
    k2 = (E + OMEGA0_SQ) / (2 * OMEGA0_SQ)
    T = np.full_like(E, np.nan, dtype=float)
    lib = k2 < 1
    T[lib] = 4 * ellipk(k2[lib]) / OMEGA0
    rot = k2 > 1
    T[rot] = 2 * ellipk(1 / k2[rot]) / (OMEGA0 * np.sqrt(k2[rot]))
    return T


def dir_sizes(path: Path):
    apparent = 0
    on_disk = 0
    for dp, _, fns in os.walk(path):
        for fn in fns:
            st = os.lstat(os.path.join(dp, fn))
            apparent += st.st_size
            on_disk += st.st_blocks * 512
    return apparent, on_disk


def describe_pickle_npy(path: Path):
    """Describe an object-dtype .npy WITHOUT unpickling (pickletools only parses opcodes)."""
    with open(path, "rb") as fh:
        version = np.lib.format.read_magic(fh)
        if version == (1, 0):
            header = np.lib.format.read_array_header_1_0(fh)
        else:
            header = np.lib.format.read_array_header_2_0(fh)
        payload = fh.read()
    globals_seen, strings = [], []
    for op, arg, _ in pickletools.genops(payload):
        if op.name in ("GLOBAL",):
            globals_seen.append(str(arg))
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE") and isinstance(arg, str):
            strings.append(arg)
    # STACK_GLOBAL takes module/name from the two preceding strings
    stack_globals = []
    ops = list(pickletools.genops(payload))
    for i, (op, _, _) in enumerate(ops):
        if op.name == "STACK_GLOBAL":
            prev = [a for o, a, _ in ops[max(0, i - 4):i] if isinstance(a, str)]
            stack_globals.append(".".join(prev[-2:]))
    return {
        "npy_header": {"shape": list(header[0]), "fortran_order": bool(header[1]), "dtype": str(header[2])},
        "pickle_globals_referenced": sorted(set(globals_seen + stack_globals)),
        "short_strings_in_pickle": [s for s in dict.fromkeys(strings) if len(s) < 40][:20],
    }


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted-root", type=Path,
                    default=RAW / "single_pendulum" / "single_pendulum",
                    help="folder whose numeric subfolders are trajectories")
    ap.add_argument("--archive", type=Path, default=RAW / "single_pendulum" / "single_pendulum.tar.gz")
    ap.add_argument("--pendulum-png", type=Path,
                    default=LAB_REPO / "utils" / "data_collect" / "single_pendulum" / "pendulum.png")
    ap.add_argument("--fig", type=Path, default=FIGURES / "phase0" / "single_pendulum_sample_frames.png")
    ap.add_argument("--json", type=Path, default=RESULTS / "phase0" / "single_pendulum_inspection.json")
    ap.add_argument("--source", choices=["download", "generated"], default="download")
    args = ap.parse_args()

    root = args.extracted_root.resolve()
    anomalies: list[str] = []
    t_start = time.time()

    # ------------------------------------------------------------------ layout
    entries = sorted(os.listdir(root))
    seq_dirs, other_dirs, top_files = [], [], []
    for e in entries:
        p = root / e
        if p.is_dir() and re.fullmatch(r"-?\d+", e):
            seq_dirs.append(int(e))
        elif p.is_dir():
            other_dirs.append(e)
        else:
            top_files.append(e)
    seq_dirs.sort()
    has_stationary = -1 in seq_dirs
    traj_ids = [s for s in seq_dirs if s >= 0]
    n_traj = len(traj_ids)
    if traj_ids != list(range(n_traj)):
        anomalies.append(f"trajectory folder ids are not contiguous 0..{n_traj - 1}")
    if not has_stationary:
        anomalies.append("no '-1' stationary-sequence folder in the download (make_stationary_data output absent; "
                         "not needed for our analysis)")

    frame_counts, bad_names, noncontig = [], [], []
    for s in traj_ids:
        names = os.listdir(root / str(s))
        pngs = [n for n in names if n.endswith(".png")]
        others = [n for n in names if not n.endswith(".png")]
        if others:
            bad_names.append((s, others[:5]))
        idx = sorted(int(n[:-4]) for n in pngs if re.fullmatch(r"\d+\.png", n))
        if len(idx) != len(pngs):
            bad_names.append((s, [n for n in pngs if not re.fullmatch(r"\d+\.png", n)][:5]))
        if idx != list(range(len(idx))):
            noncontig.append(s)
        frame_counts.append(len(pngs))
    frame_counts = np.array(frame_counts)
    if bad_names:
        anomalies.append(f"unexpected files in trajectory folders: {bad_names[:5]}")
    if noncontig:
        anomalies.append(f"non-contiguous frame indices in {len(noncontig)} folders: {noncontig[:10]}")
    print(f"[layout] {n_traj} trajectory folders, frames/traj min={frame_counts.min()} max={frame_counts.max()}, "
          f"other dirs={other_dirs}, top files={top_files}")

    # ------------------------------------------------------------- ground truth
    n_frm = int(frame_counts.max())
    states_path = root / "states.npy"
    gt_present = states_path.exists()
    if not gt_present:
        raise SystemExit("states.npy missing; stopping (do not modify make_data.py).")
    states = np.load(states_path, allow_pickle=False)
    print(f"[states] shape={states.shape} dtype={states.dtype}")
    if states.shape != (n_traj, n_frm, 2):
        anomalies.append(f"states.npy shape {states.shape} != (n_traj, n_frm, 2)")
    if not np.all(np.isfinite(states)):
        anomalies.append("non-finite values in states.npy")
    theta, omega = states[..., 0], states[..., 1]

    # (a) re-integrate with the exact engine
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    states_re = np.zeros((N_SEQ, N_FRM, 2))
    for n in range(N_SEQ):
        states_re[n] = engine(rng, N_FRM)
    ode_diff = np.abs(states_re - states)
    ode_max = float(ode_diff.max())
    ode_max_init = float(np.abs(states_re[:, 0] - states[:, 0]).max())
    print(f"[ode recheck] max|diff|={ode_max:.3e} (initial states {ode_max_init:.3e}) in {time.time() - t0:.1f}s")
    if ode_max > 1e-6:
        anomalies.append(f"ODE re-integration differs from states.npy by up to {ode_max:.3e}")

    # energies / classification (needed to pick figure trajectories)
    E = energy(theta, omega)
    E0 = E[:, 0]
    librating = E0 < E_SEP
    T_exact = exact_period(E0)
    duration = (N_FRM - 1) * DT
    theta_span = theta.max(1) - theta.min(1)
    rot_full_rev = (~librating) & (theta_span >= 2 * np.pi)
    lib_full_period = librating & (T_exact <= duration)
    lib_amp_all = np.degrees(np.arccos(np.clip(-E0 / OMEGA0_SQ, -1, 1)))
    cand_a = np.where(librating & (lib_amp_all > 50) & (lib_amp_all < 80))[0]
    cand_b = np.where(librating & (lib_amp_all > 140) & (lib_amp_all < 170) & (T_exact < 3))[0]
    cand_c = np.where(rot_full_rev & (E0 > 1.6 * E_SEP))[0]
    picks = [("A", int(cand_a[0]), "librating,\nmoderate amplitude"),
             ("B", int(cand_b[0]), "librating,\nlarge amplitude"),
             ("C", int(cand_c[0]), "rotating\n(over the top)")]

    # ------------------------------------------------- stream all images once
    render_seqs = [0, 1, 417, 873, 1199]
    render_frames = [0, 29, 59]
    keep_seqs = sorted(set(render_seqs) | {s for _, s, _ in picks})
    kept = {}
    t0 = time.time()
    modes, sizes, formats = set(), set(), set()
    pix_min, pix_max = 255, 0
    pix_sum = np.zeros(3)
    n_identical_consecutive = 0
    corners_ok = True
    first_frames = np.empty((n_traj, 128 * 128 * 3), dtype=np.uint8)
    phi_img = np.empty((n_traj, n_frm))
    msum = np.empty((n_traj, n_frm))
    centroid_radius_px = np.empty((n_traj, n_frm))
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float64)
    bg = np.array(BG_COLOR, np.int16)
    img_dtype = None
    for s in traj_ids:
        seq = np.empty((n_frm, 128, 128, 3), dtype=np.uint8)
        for k in range(n_frm):
            with Image.open(root / str(s) / f"{k}.png") as im:
                modes.add(im.mode); sizes.add(im.size); formats.add(im.format)
                a = np.asarray(im)
            if a.shape != (128, 128, 3):
                raise RuntimeError(f"unexpected image shape {a.shape} at {s}/{k}")
            img_dtype = str(a.dtype)
            seq[k] = a
        pix_min = min(pix_min, int(seq.min())); pix_max = max(pix_max, int(seq.max()))
        pix_sum += seq.reshape(-1, 3).sum(0, dtype=np.float64)
        n_identical_consecutive += int((np.abs(np.diff(seq.astype(np.int16), axis=0))
                                        .reshape(n_frm - 1, -1).max(-1) == 0).sum())
        corners_ok &= bool(np.all(seq[:, :4, :4] == bg.astype(np.uint8)))
        first_frames[s] = seq[0].ravel()
        # rod angle from the centroid of non-background pixels.  theta = 0 hangs straight down and PIL
        # rotate() is counter-clockwise on screen, so with y pointing down the angle is atan2(dx, dy).
        m = (np.abs(seq.astype(np.int16) - bg).sum(-1) > 30).astype(np.float64)
        ms = m.sum((-1, -2))
        cx = (m * xx).sum((-1, -2)) / ms - 63.5
        cy = (m * yy).sum((-1, -2)) / ms - 63.5
        phi_img[s] = np.arctan2(cx, cy)
        msum[s] = ms
        centroid_radius_px[s] = np.hypot(cx, cy)
        if s in keep_seqs:
            kept[s] = seq
    print(f"[images] streamed {n_traj * n_frm} frames in {time.time() - t0:.1f}s; modes={modes} sizes={sizes} "
          f"formats={formats}")
    if len(modes) != 1 or len(sizes) != 1:
        anomalies.append(f"mixed image modes/sizes: {modes} {sizes}")
    _, uniq_first, inv_first, cnt_first = np.unique(first_frames, axis=0, return_index=True,
                                                    return_inverse=True, return_counts=True)
    for g in np.where(cnt_first > 1)[0]:
        ids = np.where(np.ravel(inv_first) == g)[0]
        anomalies.append(
            f"trajectories {ids.tolist()} have pixel-identical first frames although theta0 differs "
            f"({', '.join(f'{v:.5f}' for v in states[ids, 0, 0])} rad; omega0 "
            f"{', '.join(f'{v:+.3f}' for v in states[ids, 0, 1])}): rendering quantization makes the "
            "image->angle map many-to-one below ~0.05 deg (benign; single frames carry no velocity)")
    pixel_stats = {
        "min": pix_min, "max": pix_max,
        "mean_per_channel": [round(float(v), 2) for v in pix_sum / (n_traj * n_frm * 128 * 128)],
        "background_rgb": list(BG_COLOR), "corners_all_background": corners_ok,
        "n_consecutive_identical_frame_pairs": n_identical_consecutive,
        "n_duplicate_first_frames": int(n_traj - len(uniq_first)),
    }

    # (b) re-render a handful of frames with the lab's render() logic
    render_diffs = []
    for s in render_seqs:
        for k in render_frames:
            r = np.asarray(render(states[s, k, 0], args.pendulum_png))
            d = np.abs(r.astype(np.int16) - kept[s][k].astype(np.int16))
            render_diffs.append({"seq": s, "frame": k, "max_abs": int(d.max()),
                                 "n_pixels_differing": int((d.max(-1) > 0).sum())})
    render_max = max(d["max_abs"] for d in render_diffs)
    print(f"[render recheck] max pixel diff over {len(render_diffs)} frames = {render_max}")
    if render_max > 0:
        anomalies.append(f"re-rendered frames differ from PNGs (max abs pixel diff {render_max}); "
                         "possibly Pillow-version resampling differences")

    # (c) whole-dataset alignment: image centroid angle vs theta
    def circ_err(a, b):
        return np.abs(wrap_pi(a - b))

    align_err = circ_err(phi_img, theta)
    align = {
        "method": "angle of non-background-pixel centroid about image centre (63.5,63.5), CCW on screen from "
                  "straight down; circular difference to theta, all 72000 frames",
        "median_abs_err_deg": round(float(np.degrees(np.median(align_err))), 3),
        "p99_abs_err_deg": round(float(np.degrees(np.percentile(align_err, 99))), 3),
        "max_abs_err_deg": round(float(np.degrees(align_err.max())), 3),
        "median_err_if_sign_flipped_deg": round(float(np.degrees(np.median(circ_err(phi_img, -theta)))), 2),
        "median_err_frame_shift_minus1_deg": round(float(np.degrees(np.median(
            circ_err(phi_img[:, 1:], theta[:, :-1])))), 3),
        "median_err_frame_shift_plus1_deg": round(float(np.degrees(np.median(
            circ_err(phi_img[:, :-1], theta[:, 1:])))), 3),
        "rod_pixel_count_min_max": [int(msum.min()), int(msum.max())],
        "centroid_radius_px_min_max": [round(float(centroid_radius_px.min()), 2),
                                       round(float(centroid_radius_px.max()), 2)],
    }
    print(f"[alignment] {align}")
    if align["max_abs_err_deg"] > 5:
        anomalies.append(f"image/state alignment error up to {align['max_abs_err_deg']} deg")

    # ------------------------------------------------------------- dt checks
    # 4th-order central difference in frame-index units: D f_k ~ (-f_{k+2} + 8 f_{k+1} - 8 f_{k-1} + f_{k-2}) / 12
    def d5(f):
        return (-f[:, 4:] + 8 * f[:, 3:-1] - 8 * f[:, 1:-3] + f[:, :-4]) / 12.0

    dth_c = d5(theta)  # = dt * dtheta/dt
    w_mid = omega[:, 2:-2]
    sel = np.abs(w_mid) > 1.0
    dt_est = float(np.median(dth_c[sel] / w_mid[sel]))
    acc = d5(omega) / DT
    s_mid = np.sin(theta[:, 2:-2])
    c_fit = float(-(acc * s_mid).sum() / (s_mid**2).sum())
    print(f"[dt] dt_est from dtheta/omega = {dt_est:.6f} (1/60 = {DT:.6f}); fitted 3g/2l = {c_fit:.4f} "
          f"(expected {OMEGA0_SQ:.4f})")
    if abs(dt_est - DT) / DT > 0.01:
        anomalies.append(f"states imply dt={dt_est:.5f}, not 1/60")

    # ------------------------------------------------------------- physics
    E_drift = np.abs(E - E[:, :1]).max(1)
    frac_lib = float(librating.mean())
    near_sep = np.abs(E0 - E_SEP) / E_SEP < 0.01
    crosses_sep = (E.min(1) < E_SEP) & (E.max(1) > E_SEP)
    T_small = 2 * np.pi / OMEGA0
    amp_lib = np.degrees(np.arccos(np.clip(-E0[librating] / OMEGA0_SQ, -1, 1)))
    physics = {
        "omega0_small_angle": OMEGA0,
        "period_small_angle": T_small,
        "frac_librating": frac_lib,
        "frac_rotating": 1 - frac_lib,
        "n_librating": int(librating.sum()),
        "n_rotating": int((~librating).sum()),
        "energy_definition": "E = 0.5*omega^2 - (3g/(2l))*cos(theta); separatrix E_s = 3g/(2l)",
        "separatrix_energy": E_SEP,
        "trajectory_duration_s": duration,
        "trajectory_duration_frames_inclusive": N_FRM,
        "small_angle_periods_per_trajectory": duration / T_small,
        "full_small_angle_periods_per_trajectory": int(np.floor(duration / T_small)),
        "exact_period_s_librating_min_median_max": [float(np.nanmin(T_exact[librating])),
                                                    float(np.nanmedian(T_exact[librating])),
                                                    float(np.nanmax(T_exact[librating]))],
        "exact_revolution_time_s_rotating_min_median_max": [float(np.nanmin(T_exact[~librating])),
                                                           float(np.nanmedian(T_exact[~librating])),
                                                           float(np.nanmax(T_exact[~librating]))],
        "n_librating_completing_full_period_in_window": int(lib_full_period.sum()),
        "n_rotating_completing_full_revolution_in_window": int(rot_full_rev.sum()),
        "libration_amplitude_deg_min_median_max": [float(amp_lib.min()), float(np.median(amp_lib)),
                                                   float(amp_lib.max())],
        "n_within_1pct_of_separatrix": int(near_sep.sum()),
        "n_energy_crossing_separatrix_within_trajectory": int(crosses_sep.sum()),
        "max_energy_drift_abs": float(E_drift.max()),
        "max_energy_drift_rel_to_Es": float(E_drift.max() / E_SEP),
        "fitted_3g_over_2l_from_states_finite_diff": c_fit,
    }
    if crosses_sep.any():
        anomalies.append(f"{int(crosses_sep.sum())} trajectories' numerical energy crosses the separatrix "
                         "(classification ambiguous for them)")

    state_ranges = {
        "theta_min": float(theta.min()), "theta_max": float(theta.max()),
        "omega_min": float(omega.min()), "omega_max": float(omega.max()),
        "theta0_min": float(theta[:, 0].min()), "theta0_max": float(theta[:, 0].max()),
        "omega0_min": float(omega[:, 0].min()), "omega0_max": float(omega[:, 0].max()),
        "theta_wrapped_into_0_2pi": bool(theta.min() >= 0 and theta.max() < 2 * np.pi),
        "n_trajectories_leaving_0_2pi": int(((theta < 0) | (theta >= 2 * np.pi)).any(1).sum()),
        "max_theta_span_within_trajectory": float(theta_span.max()),
    }
    if not state_ranges["theta_wrapped_into_0_2pi"]:
        anomalies.append(f"theta is NOT wrapped: range [{theta.min():.3f}, {theta.max():.3f}] rad, "
                         f"{state_ranges['n_trajectories_leaving_0_2pi']} trajectories leave [0, 2pi); "
                         "wrap with mod 2pi before comparing with image angles")
    anomalies.append(f"each trajectory spans only {duration:.4f} s = {duration / T_small:.3f} small-angle periods; "
                     f"only {int(lib_full_period.sum())}/{int(librating.sum())} librating trajectories complete a "
                     "full swing in the 60-frame window (longer for large amplitude)")

    # --------------------------------------------------------------- extra files
    extra_files = []
    split_info = {}
    for d in other_dirs:
        for fn in sorted(os.listdir(root / d)):
            p = root / d / fn
            info = {"path": f"{d}/{fn}", "size_bytes": p.stat().st_size}
            if fn.endswith(".json"):
                with open(p) as fh:
                    js = json.load(fh)
                sets = {k: set(v) for k, v in js.items()}
                allids = set().union(*sets.values())
                info["keys"] = {k: len(v) for k, v in js.items()}
                info["disjoint"] = sum(len(v) for v in sets.values()) == len(allids)
                info["covers_0_to_n_minus_1"] = allids == set(range(n_traj))
                split_info[fn] = {k: sorted(v) for k, v in sets.items()}
            extra_files.append(info)
    for fn in top_files:
        p = root / fn
        info = {"path": fn, "size_bytes": p.stat().st_size}
        if fn == "states.npy":
            info["description"] = "ground truth [theta, omega] per frame"
        elif fn.endswith(".npy"):
            try:
                np.load(p, allow_pickle=False, mmap_mode="r")
                info["description"] = "plain numeric npy"
            except ValueError:
                info.update(describe_pickle_npy(p))
                info["description"] = (
                    "object-dtype (pickled) npy, NOT loaded (would require allow_pickle=True). "
                    "Per the lab repo (utils/analysis/eval_physics_single_pendulum) it is a dict of IMAGE-ESTIMATED "
                    "variables (reject, theta, vel_theta, kinetic/potential/total energy) from a cv2 rectangle-fit "
                    "angle estimator -- not ground truth")
                anomalies.append(f"{fn} is a pickled object array (image-estimated physics from the lab's cv2 "
                                 "estimator); left unloaded")
        extra_files.append(info)
    if split_info:
        names = sorted(split_info)
        same = all(split_info[n] == split_info[names[0]] for n in names[1:])
        if same and len(names) > 1:
            anomalies.append("all data_split_dict_*.json files are identical")

    # --------------------------------------------------------------- sizes
    apparent, on_disk = dir_sizes(root)
    archive_size = args.archive.stat().st_size if args.archive.exists() else None

    # --------------------------------------------------------------- figure
    make_figure(args.fig, kept, theta, omega, librating, E0, picks)
    print(f"[figure] wrote {args.fig}")

    # --------------------------------------------------------------- json
    out = {
        "dataset": "single_pendulum",
        "source": args.source,
        "archive_name": args.archive.name,
        "archive_size_mb": round(archive_size / 1e6, 3) if archive_size else None,
        "extracted_root": str(root),
        "layout_description": (
            f"{root.name}/<seq>/<k>.png for seq in 0..{n_traj - 1} and k in 0..{n_frm - 1} (no zero padding: sort "
            f"frames numerically, not lexicographically); {root.name}/states.npy (ground truth); "
            f"{root.name}/phys_vars.npy (pickled, image-estimated variables); "
            f"{root.name}/datainfo/data_split_dict_{{1,2,3}}.json (train/val/test id lists). "
            f"No '-1' stationary folder."),
        "file_format": "PNG (lossless), one file per frame",
        "image_shape": [128, 128, 3],
        "image_mode": sorted(modes)[0],
        "image_dtype": img_dtype,
        "image_pixel_stats": pixel_stats,
        "n_trajectories": n_traj,
        "frames_per_trajectory": {"min": int(frame_counts.min()), "max": int(frame_counts.max())},
        "n_frames_total": int(frame_counts.sum()),
        "frame_filename_pattern": "{seq}/{k}.png  (seq, k plain decimal integers, k = 0..59)",
        "fps": FPS,
        "dt": DT,
        "dt_checks": {
            "script": "make_data.engine(fps=60): t_eval = arange(60)/60, solve_ivp span [0, 59/60]",
            "dt_estimated_from_states_dtheta_over_omega": dt_est,
            "contradiction_found": bool(abs(dt_est - DT) / DT > 0.01),
        },
        "ground_truth": {
            "present": gt_present,
            "file": str(states_path),
            "shape": list(states.shape),
            "dtype": str(states.dtype),
            "columns": ["theta (rad, unwrapped, theta=0 hanging straight down, positive = counter-clockwise on "
                        "screen)", "omega = dtheta/dt (rad/s)"],
            "ode_recheck_max_abs_diff": ode_max,
            "ode_recheck_max_abs_diff_initial_states": ode_max_init,
            "ode_recheck_note": "re-integrated all 1200 sequences with default_rng(0), same call order, "
                                "solve_ivp(RK45, rtol=1e-6), l=0.5, g=9.81, fps=60",
            "render_recheck_max_pixel_diff": render_max,
            "render_recheck_frames": render_diffs,
            "image_state_alignment_all_frames": align,
        },
        "physics": physics,
        "extra_files": extra_files,
        "data_splits": {fn: {k: len(v) for k, v in d.items()} for fn, d in split_info.items()},
        "state_ranges": state_ranges,
        "figure_trajectories": [{"label": a, "seq": s, "kind": k.replace("\n", " "), "E_over_Es": float(E0[s] / E_SEP)}
                                for a, s, k in picks],
        "anomalies": anomalies,
        "disk_size_mb": round(apparent / 1e6, 3),
        "disk_size_on_disk_blocks_mb": round(on_disk / 1e6, 3),
        "software": {"numpy": np.__version__, "scipy": __import__("scipy").__version__,
                     "pillow": Image.__version__ if hasattr(Image, "__version__") else __import__("PIL").__version__},
        "runtime_s": round(time.time() - t_start, 1),
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.json, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[json] wrote {args.json}")
    print("[anomalies]")
    for a in anomalies:
        print("  -", a)


def make_figure(path, kept, theta, omega, librating, E0, picks):
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": INK_2, "font.size": 10,
    })
    n_frm = theta.shape[1]
    t = np.arange(n_frm) * DT
    frame_idx = np.round(np.linspace(0, n_frm - 1, 8)).astype(int)
    fig = plt.figure(figsize=(17, 13.6))
    gs = GridSpec(4, 1, height_ratios=[1, 1, 1, 1.75], hspace=0.36, figure=fig,
                  left=0.105, right=0.985, top=0.935, bottom=0.095)
    fig.suptitle("single_pendulum: sample frames (128x128 RGB, 60 fps) with ground-truth states", fontsize=15,
                 color=INK)
    styles = {"A": "-", "B": "--", "C": "-"}
    for r, (lab, s, kind) in enumerate(picks):
        sub = GridSpecFromSubplotSpec(1, 8, subplot_spec=gs[r], wspace=0.08)
        col = C_LIB if librating[s] else C_ROT
        for j, k in enumerate(frame_idx):
            ax = fig.add_subplot(sub[j])
            ax.imshow(kept[s][k], interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(col); sp.set_linewidth(1.5)
            ax.set_title(f"k={k}\nθ mod 2π={wrap_2pi(theta[s, k]):.2f}\nω={omega[s, k]:+.2f}", fontsize=8.5,
                         color=INK, linespacing=1.15)
            if j == 0:
                ax.set_ylabel(f"{lab}: seq {s}\n{kind}\nE/E_s={E0[s] / E_SEP:.2f}", fontsize=9.5, color=INK,
                              rotation=0, ha="right", va="center", labelpad=8)

    bottom = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[3], wspace=0.28, width_ratios=[1, 1, 1.15])
    ax_th = fig.add_subplot(bottom[0])
    ax_w = fig.add_subplot(bottom[1])
    ax_ph = fig.add_subplot(bottom[2])
    for ax in (ax_th, ax_w, ax_ph):
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    for lab, s, kind in picks:
        col = C_LIB if librating[s] else C_ROT
        th_w = wrap_pi(theta[s]).copy()
        jumps = np.where(np.abs(np.diff(th_w)) > np.pi)[0]
        th_plot = np.insert(th_w, jumps + 1, np.nan)
        t_plot = np.insert(t, jumps + 1, np.nan)
        ax_th.plot(t_plot, th_plot, color=col, lw=2, ls=styles[lab])
        ax_th.annotate(lab, (t[-1], th_w[-1]), xytext=(5, 0), textcoords="offset points", color=INK, fontsize=10,
                       va="center", fontweight="bold")
        ax_w.plot(t, omega[s], color=col, lw=2, ls=styles[lab])
        ax_w.annotate(lab, (t[-1], omega[s, -1]), xytext=(5, 0), textcoords="offset points", color=INK,
                      fontsize=10, va="center", fontweight="bold")
    ax_th.set_xlabel("t [s]")
    ax_th.set_ylabel("θ wrapped to (−π, π]  [rad]   (0 = hanging down)")
    ax_th.set_yticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], ["−π", "−π/2", "0", "π/2", "π"])
    ax_th.set_title("θ(t) for trajectories A, B, C", fontsize=11)
    ax_th.set_xlim(0, t[-1] * 1.07)
    ax_w.set_xlabel("t [s]")
    ax_w.set_ylabel("ω [rad/s]")
    ax_w.set_title("ω(t) for trajectories A, B, C", fontsize=11)
    ax_w.set_xlim(0, t[-1] * 1.07)

    # phase-space coverage: every 3rd frame of every trajectory
    th_all = wrap_2pi(theta[:, ::3]).ravel()
    w_all = omega[:, ::3].ravel()
    lib_all = np.repeat(librating, theta[:, ::3].shape[1])
    ax_ph.scatter(th_all[lib_all], w_all[lib_all], s=2, color=C_LIB, alpha=0.35, linewidths=0, rasterized=True)
    ax_ph.scatter(th_all[~lib_all], w_all[~lib_all], s=2, color=C_ROT, alpha=0.35, linewidths=0, rasterized=True)
    thg = np.linspace(0, 2 * np.pi, 400)
    sep = 2 * OMEGA0 * np.abs(np.cos(thg / 2))
    ax_ph.plot(thg, sep, color=INK, lw=1.2, ls=":")
    ax_ph.plot(thg, -sep, color=INK, lw=1.2, ls=":")
    for lab, s, kind in picks:
        tw = wrap_2pi(theta[s])
        jumps = np.where(np.abs(np.diff(tw)) > np.pi)[0]
        ax_ph.plot(np.insert(tw, jumps + 1, np.nan), np.insert(omega[s], jumps + 1, np.nan), color=INK, lw=1.4)
        ax_ph.annotate(lab, (tw[0], omega[s, 0]), xytext=(-4, 6), textcoords="offset points", color=INK,
                       fontsize=10, fontweight="bold")
    ax_ph.set_xlim(0, 2 * np.pi)
    ax_ph.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi], ["0", "π/2", "π", "3π/2", "2π"])
    ax_ph.set_xlabel("θ mod 2π  [rad]   (stable eq. at 0 ≡ 2π, unstable at π)")
    ax_ph.set_ylabel("ω [rad/s]")
    n_lib, n_rot = int(librating.sum()), int((~librating).sum())
    ax_ph.set_title(f"Phase-space coverage, all {len(librating)} trajectories (every 3rd frame)", fontsize=11)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=C_LIB, ms=6, label=f"librating ({n_lib})"),
               Line2D([], [], marker="o", ls="", color=C_ROT, ms=6, label=f"rotating ({n_rot})"),
               Line2D([], [], color=INK, ls=":", lw=1.2, label="separatrix  E = E_s"),
               Line2D([], [], color=INK, lw=1.4, label="trajectories A, B, C")]
    ax_ph.legend(handles=handles, loc="upper center", fontsize=8.5, frameon=True, facecolor=SURFACE,
                 edgecolor=GRID, ncol=2, bbox_to_anchor=(0.5, -0.12))
    lh = [Line2D([], [], color=C_LIB, lw=2, label="librating"), Line2D([], [], color=C_ROT, lw=2, label="rotating")]
    ax_th.legend(handles=lh, loc="lower left", fontsize=8.5, frameon=True, facecolor=SURFACE, edgecolor=GRID)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
