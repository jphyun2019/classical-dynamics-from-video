"""Phase 0 inspection of the spring_mass dataset (data only; no neural-network code).

What it does
------------
1. Describes the extracted folder: layout, file names, image format, frame counts.
2. Loads every frame once (shape / mode / dtype checks, plus a cheap image-derived
   mass position that is compared against the ground-truth x for ALL frames).
3. Loads states.npy (allow_pickle=False) and checks it two independent ways:
   (a) re-integrates the ODE for all 1200 sequences with the exact engine() of the
       lab's make_data.py (same rng, same call order, solve_ivp rtol=1e-6);
   (b) re-renders a handful of frames with the lab's preprocess_spring_image() /
       render() logic, using a scratch copy of the spring.png asset.
4. Checks the time step (dt = 1/60 s) against the data itself.
5. Writes the sample-frames figure and the inspection JSON.

The downloaded data are untrusted: run with `python -I` and pass paths as
arguments. Pickled .npy files in the archive are only parsed with pickletools
(never unpickled).

Example
-------
python -I scripts/phase0_inspect_spring_mass.py \
    --extracted-root data/raw/spring_mass/spring_mass \
    --archive data/raw/spring_mass/spring_mass.tar.gz \
    --scratch /some/scratch/dir --download-seconds 9
"""
import argparse
import json
import os
import pickletools
import random
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))
from src import paths  # noqa: E402

# ---------------------------------------------------------------------------
# Constants copied from external/lab_repo/utils/data_collect/spring_mass/make_data.py
# ---------------------------------------------------------------------------
K = 80            # spring constant; no mass in the script => k/m = 80
FPS = 60
DT = 1.0 / FPS
N_SEQ = 1200
N_FRM = 60
SEED = 0
BG_COLOR = (215, 205, 192)
MASS_COLOR = (63, 66, 85)
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]  # validated categorical slots 1-3


# ---------------------------------------------------------------------------
# Re-implementations of the lab script (logic unchanged; only file paths differ)
# ---------------------------------------------------------------------------
def engine(rng, num_frm, fps=60):
    k = 80
    dt = 1.0 / fps
    t_eval = np.arange(num_frm) * dt
    f = lambda t, y: [y[1], -k * y[0]]  # noqa: E731  (y = [x, v])
    initial_state = [rng.uniform(-1, 1), 0]
    sol = solve_ivp(f, [t_eval[0], t_eval[-1]], initial_state, t_eval=t_eval, rtol=1e-6)
    return sol.y.T


def preprocess_spring_image(src_png, dst_png):
    bg_color = (215, 205, 192)
    im = Image.open(src_png)
    px = im.load()
    for i in range(im.size[0]):
        for j in range(im.size[1]):
            if (px[i, j][0] > 128) and (px[i, j][1] > 128):
                px[i, j] = bg_color
    im.save(dst_png)


def render(x, processed_png):
    bg_color = (215, 205, 192)
    mass_color = (63, 66, 85)
    im = Image.new("RGB", (800, 800), bg_color)
    spring_im = Image.open(processed_png)
    pos = int(400 + x * 250)
    spring_im = spring_im.resize((pos - 100, 200))
    im.paste(spring_im, (0, 300))
    draw = ImageDraw.Draw(im)
    draw.rectangle((pos - 100, 300, pos + 100, 500), fill=mass_color)
    im = im.resize((128, 128))
    return im


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def npy_header(path):
    with open(path, "rb") as f:
        ver = np.lib.format.read_magic(f)
        reader = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = reader(f)
        offset = f.tell()
    return {"version": list(ver), "shape": list(shape), "fortran_order": bool(fortran),
            "dtype": str(dtype), "data_offset": offset}


def pickle_strings(path, offset, max_len=40):
    """List short strings / global refs in a pickled .npy WITHOUT unpickling it."""
    with open(path, "rb") as f:
        f.seek(offset)
        payload = f.read()
    strings, globals_ = [], []
    for op, arg, _ in pickletools.genops(payload):
        if op.name in ("GLOBAL", "INST"):
            globals_.append(str(arg))
        elif isinstance(arg, str) and len(arg) <= max_len and op.name.endswith("UNICODE"):
            strings.append(arg)
    # STACK_GLOBAL takes module + name from the two preceding strings; just report unique strings
    seen, uniq = set(), []
    for s in strings:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return {"global_refs": sorted(set(globals_)), "short_strings": uniq}


def dir_sizes(path):
    apparent, blocks, n_files = 0, 0, 0
    for dirpath, _, files in os.walk(path):
        for fn in files:
            st = os.lstat(os.path.join(dirpath, fn))
            apparent += st.st_size
            blocks += getattr(st, "st_blocks", 0) * 512
            n_files += 1
    return apparent, blocks, n_files


def mass_right_edge(arr):
    """Sub-pixel right edge (in 128-px columns) of the dark mass, from rows inside the mass."""
    g = arr[52:76].astype(np.float64).mean(axis=2).mean(axis=0)  # mean gray per column
    bg, ms = np.mean(BG_COLOR), np.mean(MASS_COLOR)
    p = np.clip((bg - g) / (bg - ms), 0.0, 1.0)  # 1 = mass, 0 = background
    inside = np.nonzero(p > 0.9)[0]
    if inside.size == 0:
        return np.nan
    c_in = inside.max()
    return c_in + 1 + p[c_in + 1:].sum()


def to_builtin(o):
    if isinstance(o, dict):
        return {str(k): to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_builtin(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return to_builtin(o.tolist())
    return o


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extracted-root", type=Path, default=paths.RAW / "spring_mass" / "spring_mass",
                    help="folder whose numeric subfolders are trajectories")
    ap.add_argument("--archive", type=Path, default=paths.RAW / "spring_mass" / "spring_mass.tar.gz")
    ap.add_argument("--asset", type=Path,
                    default=paths.LAB_REPO / "utils" / "data_collect" / "spring_mass" / "spring.png")
    ap.add_argument("--scratch", type=Path, required=True,
                    help="scratch dir for the copied/processed spring asset")
    ap.add_argument("--fig", type=Path, default=paths.FIGURES / "phase0" / "spring_mass_sample_frames.png")
    ap.add_argument("--json", type=Path, default=paths.RESULTS / "phase0" / "spring_mass_inspection.json")
    ap.add_argument("--source", default="download", choices=["download", "generated"])
    ap.add_argument("--download-seconds", type=float, default=None)
    ap.add_argument("--extract-seconds", type=float, default=None)
    ap.add_argument("--render-seqs", type=int, nargs="+", default=[0, 1, 400, 777, 1199])
    ap.add_argument("--render-frames", type=int, nargs="+", default=[0, 29, 59])
    args = ap.parse_args()

    root = args.extracted_root.resolve()
    anomalies = []
    t_start = time.time()

    # ---------------- 1. layout ----------------
    entries = sorted(os.listdir(root))
    traj_dirs = sorted([e for e in entries if e.isdigit() and (root / e).is_dir()], key=int)
    other_entries = [e for e in entries if e not in traj_dirs]
    extra_files = {}
    for e in other_entries:
        p = root / e
        if p.is_dir():
            for dp, _, fs in os.walk(p):
                for fn in fs:
                    rel = os.path.relpath(os.path.join(dp, fn), root)
                    extra_files[rel] = os.path.getsize(os.path.join(dp, fn))
        else:
            extra_files[e] = p.stat().st_size
    parent_extras = sorted(e for e in os.listdir(root.parent)
                           if e not in (root.name, args.archive.name))
    traj_ids = np.array([int(d) for d in traj_dirs])
    if not np.array_equal(traj_ids, np.arange(len(traj_ids))):
        anomalies.append(f"trajectory folder ids are not exactly 0..{len(traj_ids) - 1}")
    print(f"[layout] {len(traj_dirs)} trajectory dirs; other entries: {other_entries}; parent extras: {parent_extras}")

    # ---------------- 2. frames + images ----------------
    pat = re.compile(r"^(\d+)\.png$")
    n_frames, bad_names, gaps = [], [], []
    shapes, modes, dtypes = {}, {}, {}
    pix_min, pix_max = 255, 0
    edges = np.full((len(traj_dirs), N_FRM), np.nan)
    static_trajs = []
    t0 = time.time()
    for ti, d in enumerate(traj_dirs):
        names = os.listdir(root / d)
        idx = []
        for nm in names:
            m = pat.match(nm)
            if m:
                idx.append(int(m.group(1)))
            else:
                bad_names.append(f"{d}/{nm}")
        idx.sort()
        n_frames.append(len(idx))
        if idx != list(range(len(idx))):
            gaps.append(d)
        first = None
        max_change = 0
        for k in idx:
            with Image.open(root / d / f"{k}.png") as im:
                modes[im.mode] = modes.get(im.mode, 0) + 1
                arr = np.asarray(im)
            shapes[str(arr.shape)] = shapes.get(str(arr.shape), 0) + 1
            dtypes[str(arr.dtype)] = dtypes.get(str(arr.dtype), 0) + 1
            pix_min, pix_max = min(pix_min, int(arr.min())), max(pix_max, int(arr.max()))
            if k < N_FRM:
                edges[ti, k] = mass_right_edge(arr)
            if first is None:
                first = arr.astype(np.int16)
            else:
                max_change = max(max_change, int(np.abs(arr.astype(np.int16) - first).max()))
        if max_change == 0:
            static_trajs.append(int(d))
    t_img = time.time() - t0
    n_frames = np.array(n_frames)
    print(f"[frames] per-traj min/max = {n_frames.min()}/{n_frames.max()}; bad names {len(bad_names)}; "
          f"gaps {len(gaps)}; shapes {shapes}; modes {modes}; dtypes {dtypes}; pixel range [{pix_min},{pix_max}]; "
          f"read all frames in {t_img:.1f}s")
    if bad_names:
        anomalies.append(f"{len(bad_names)} non-'<int>.png' files inside trajectory folders, e.g. {bad_names[:5]}")
    if gaps:
        anomalies.append(f"{len(gaps)} trajectories with non-contiguous frame indices, e.g. {gaps[:5]}")
    if len(shapes) != 1 or len(modes) != 1:
        anomalies.append(f"inconsistent image shapes/modes: {shapes} {modes}")
    if static_trajs:
        anomalies.append(f"{len(static_trajs)} trajectories whose 60 frames are pixel-identical "
                         f"(|x0| too small to move the mass by one 800-px step): {static_trajs}")

    # ---------------- 3. ground truth ----------------
    states_path = root / "states.npy"
    gt = {"present": states_path.exists()}
    if not gt["present"]:
        anomalies.append("states.npy missing: no ground truth")
        raise SystemExit("states.npy missing; stopping (would need to regenerate with make_data.py logic)")
    hdr = npy_header(states_path)
    states = np.load(states_path, allow_pickle=False)
    x_all, v_all = states[..., 0], states[..., 1]
    print(f"[states] header {hdr}; shape {states.shape}; NaN {np.isnan(states).sum()}")
    if not np.all(np.isfinite(states)):
        anomalies.append("states.npy contains non-finite values")
    x0 = x_all[:, 0]
    v0_maxabs = float(np.abs(v_all[:, 0]).max())

    # (a) ODE re-integration with the script's exact engine
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    re_states = np.zeros((N_SEQ, N_FRM, 2))
    for n in range(N_SEQ):
        re_states[n] = engine(rng, N_FRM)
    t_ode = time.time() - t0
    same_shape = re_states.shape == states.shape
    ode_diff = np.abs(re_states - states) if same_shape else None
    ode_max = float(ode_diff.max()) if same_shape else None
    ode_x_max = float(ode_diff[..., 0].max()) if same_shape else None
    ode_v_max = float(ode_diff[..., 1].max()) if same_shape else None
    x0_bitwise = bool(np.array_equal(re_states[:, 0, 0], x0)) if same_shape else False
    n_bitwise = int(np.sum(np.all(re_states == states, axis=(1, 2)))) if same_shape else 0
    print(f"[ode] re-integrated {N_SEQ} seqs in {t_ode:.1f}s; max|diff| = {ode_max:.3e} "
          f"(x {ode_x_max:.3e}, v {ode_v_max:.3e}); x0 bitwise equal: {x0_bitwise}; "
          f"seqs bitwise identical: {n_bitwise}/{N_SEQ}")

    # analytic solution x0 cos(w t), v = -x0 w sin(w t), w = sqrt(k/m) = sqrt(80)
    w = np.sqrt(K)
    t = np.arange(N_FRM) * DT
    x_an = x0[:, None] * np.cos(w * t)[None]
    v_an = -x0[:, None] * w * np.sin(w * t)[None]
    an_x_max = float(np.abs(x_an - x_all).max())
    an_v_max = float(np.abs(v_an - v_all).max())
    print(f"[analytic] max|x - x0 cos(wt)| = {an_x_max:.3e}; max|v - analytic| = {an_v_max:.3e}")

    # data-internal dt check: w from energy (needs no dt), theta = w*dt from the x sequence alone
    w_energy = float(np.sqrt(np.sum(v_all ** 2) / np.sum(x0[:, None] ** 2 - x_all ** 2)))
    sel = np.abs(x0) > 0.1
    kk = np.arange(N_FRM)
    loss = lambda th: np.sum((x_all[sel] - x0[sel, None] * np.cos(th * kk)[None]) ** 2)  # noqa: E731
    theta = float(minimize_scalar(loss, bounds=(0.05, 0.3), method="bounded",
                                  options={"xatol": 1e-12}).x)
    dt_est = theta / w_energy
    # finite-difference velocity using dt = 1/60 vs stored v (central differences)
    v_fd = (x_all[:, 2:] - x_all[:, :-2]) / (2 * DT)
    fd_rel = float(np.abs(v_fd - v_all[:, 1:-1]).max() / np.abs(v_all).max())
    print(f"[dt] w_energy = {w_energy:.6f} (sqrt(80) = {w:.6f}); theta/frame = {theta:.6f}; "
          f"dt_est = {dt_est:.8f} (1/60 = {DT:.8f}); central-diff v rel. err = {fd_rel:.3e}")

    # (b) re-render a handful of frames
    args.scratch.mkdir(parents=True, exist_ok=True)
    asset_copy = args.scratch / "spring.png"
    processed = args.scratch / "spring_processed.png"
    shutil.copyfile(args.asset, asset_copy)
    preprocess_spring_image(asset_copy, processed)
    render_rows = []
    for n in args.render_seqs:
        for k in args.render_frames:
            ref = np.asarray(Image.open(root / str(n) / f"{k}.png")).astype(np.int16)
            ours = np.asarray(render(states[n, k, 0], processed)).astype(np.int16)
            dif = np.abs(ref - ours)
            render_rows.append({"seq": n, "frame": k, "x": float(states[n, k, 0]),
                                "max_abs_diff": int(dif.max()), "mean_abs_diff": float(dif.mean()),
                                "n_pixels_differing": int(np.any(dif > 0, axis=2).sum())})
    render_max = max(r["max_abs_diff"] for r in render_rows)
    print(f"[render] {len(render_rows)} frames re-rendered; max pixel diff = {render_max}; "
          f"per-frame max = {[r['max_abs_diff'] for r in render_rows]}")
    if render_max > 0:
        anomalies.append(f"re-rendered frames differ from downloaded PNGs (max abs diff {render_max}); "
                         "likely Pillow resampling differences between versions")

    # image-derived position vs ground-truth x, all frames
    ok = np.isfinite(edges)
    A = np.stack([edges[ok], np.ones(ok.sum())], axis=1)
    coef, *_ = np.linalg.lstsq(A, x_all[ok], rcond=None)
    resid = x_all[ok] - A @ coef
    r2 = 1 - resid.var() / x_all[ok].var()
    img_check = {"method": "sub-pixel right edge of the dark mass (rows 52-75) in every frame, "
                           "linear fit x_states ~ a*edge_px + b over all frames",
                 "n_frames_used": int(ok.sum()), "slope_x_per_px": float(coef[0]),
                 "expected_slope_x_per_px": 1 / (0.16 * 250), "intercept": float(coef[1]),
                 "r2": float(r2), "max_abs_residual_x": float(np.abs(resid).max()),
                 "rms_residual_x": float(np.sqrt(np.mean(resid ** 2)))}
    res_full = np.full(edges.shape, np.nan)
    res_full[ok] = resid
    per_traj_maxres = np.nanmax(np.abs(res_full), axis=1)
    img_check["worst_trajectory"] = int(np.nanargmax(per_traj_maxres))
    print(f"[img-vs-states] {img_check}")
    if r2 < 0.999:
        anomalies.append(f"image-derived mass position correlates poorly with states x (R^2={r2:.4f})")

    # ---------------- datainfo splits ----------------
    datainfo = {}
    di_dir = root / "datainfo"
    if di_dir.is_dir():
        for fn in sorted(os.listdir(di_dir)):
            m = re.match(r"data_split_dict_(\d+)\.json$", fn)
            if not m:
                continue
            with open(di_dir / fn) as f:
                sp = json.load(f)
            seed = int(m.group(1))
            allids = sorted(sp.get("train", []) + sp.get("val", []) + sp.get("test", []))
            # regenerate with the lab's create_seed.py logic
            random.seed(seed)
            ids = list(range(N_SEQ))
            random.shuffle(ids)
            regen = {"test": ids[int(N_SEQ * 0.9):], "val": ids[int(N_SEQ * 0.8):int(N_SEQ * 0.9)],
                     "train": ids[:int(N_SEQ * 0.8)]}
            datainfo[fn] = {"sizes": {k: len(v) for k, v in sp.items()},
                            "partition_of_0_to_1199": allids == list(range(N_SEQ)),
                            "matches_create_seed_py": all(sp.get(k) == regen[k] for k in regen)}
    print(f"[datainfo] {datainfo}")

    # ---------------- pickled npy files (not loaded) ----------------
    pickled = {}
    for fn in ("phys_vars.npy", "gt_phys_vars.npy"):
        p = root / fn
        if p.exists():
            h = npy_header(p)
            info = {"header": h, "loadable_with_allow_pickle_False": False}
            try:
                np.load(p, allow_pickle=False)
                info["loadable_with_allow_pickle_False"] = True
            except ValueError as e:
                info["load_error"] = str(e)
            info.update(pickle_strings(p, h["data_offset"]))
            pickled[fn] = info
    print(f"[pickled] {json.dumps(pickled, default=str)[:800]}")
    if pickled:
        anomalies.append("phys_vars.npy and gt_phys_vars.npy are pickled 0-d object arrays (dicts); not loaded "
                         "(allow_pickle=False). From key names they are the lab's OpenCV-based image estimates "
                         "(reject, x, vel_x, energies) - not needed: states.npy is the ground truth.")

    # misc anomalies / notes
    junk = [e for e in list(extra_files) + parent_extras if os.path.basename(e).startswith("._")
            or os.path.basename(e) == ".DS_Store"]
    if junk:
        anomalies.append(f"macOS metadata files in archive (harmless, ignore): {junk}")
    if v0_maxabs != 0.0:
        anomalies.append(f"initial velocities not all zero (max |v0| = {v0_maxabs})")
    anomalies.append("make_data.py comment says x in [-1,1] -> pos in [100,600], but the code computes "
                     "pos = int(400 + 250 x) in [150,650] (800-px canvas); mass position is truncated to an "
                     "integer 800-px column, i.e. x quantised to 0.004 before the 128-px resize "
                     "(1 px at 128 = 0.025 in x).")
    anomalies.append(f"60 frames at 60 fps = 1 s = {N_FRM * DT * w / (2 * np.pi):.2f} periods "
                     f"(period 2*pi/sqrt(80) = {2 * np.pi / w:.4f} s = {2 * np.pi / (w * DT):.2f} frames); "
                     "all trajectories start at rest (v0 = 0), so phase at t=0 is the same for all.")
    anomalies.append("Because every trajectory starts at rest (v0 = 0), all trajectories share the same phase "
                     "sqrt(80)*k/60 at frame k: the (x, v) cloud is 60 rays through the origin, not a filled "
                     "disk, so phase and frame index are perfectly confounded across trajectories; the only "
                     f"per-trajectory parameter is x0 (min |x0| = {np.abs(x0).min():.4g}).")
    small = np.nonzero(np.abs(x0) < 0.025)[0]
    anomalies.append(f"{small.size} trajectories have |x0| < 0.025, i.e. oscillation amplitude below one 128-px "
                     f"pixel: their videos are nearly static (only antialiasing / 1-column flips change): "
                     f"{small.tolist()}")
    anomalies.append(f"states are RK45 numerical solutions (rtol=1e-6, default atol=1e-6), not exact cosines: "
                     f"max deviation from analytic x0 cos(sqrt(80) t) is {an_x_max:.2e} in x and {an_v_max:.2e} in v.")
    datainfo_seeds = sorted(int(re.search(r"(\d+)", k).group(1)) for k in datainfo)
    if datainfo_seeds:
        anomalies.append(f"datainfo has split seeds {datainfo_seeds}; the lab code uses seeds [1,3,4] for spring_mass.")

    # ---------------- 5. figure ----------------
    targets = [0.9, 0.4, -0.7]
    chosen = []
    for tg in targets:
        order = np.argsort(np.abs(x0 - tg))
        chosen.append(int(next(i for i in order if i not in chosen)))
    cols = np.round(np.linspace(0, N_FRM - 1, 8)).astype(int)

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#888888", "axes.labelcolor": "#222222",
                         "xtick.color": "#444444", "ytick.color": "#444444"})
    fig = plt.figure(figsize=(16, 11.5), dpi=150, facecolor="white")
    outer = GridSpec(2, 1, height_ratios=[3.0, 1.55], hspace=0.22, figure=fig,
                     left=0.06, right=0.985, top=0.92, bottom=0.06)
    top = GridSpecFromSubplotSpec(3, 8, subplot_spec=outer[0], wspace=0.06, hspace=0.42)
    for r, n in enumerate(chosen):
        for c, k in enumerate(cols):
            ax = fig.add_subplot(top[r, c])
            img = np.asarray(Image.open(root / str(n) / f"{k}.png"))
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor(SERIES_COLORS[r])
                s.set_linewidth(2)
            ax.set_title(f"frame {k}  (t={k * DT:.2f} s)\nx={states[n, k, 0]:+.3f}   v={states[n, k, 1]:+.2f}",
                         fontsize=8, color="#222222")
            if c == 0:
                ax.set_ylabel(f"traj {n}\nx0 = {x0[n]:+.3f}", fontsize=10, color="#222222")
    bot = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.22, width_ratios=[1.25, 1.25, 1])
    ax_x = fig.add_subplot(bot[0])
    ax_v = fig.add_subplot(bot[1])
    ax_p = fig.add_subplot(bot[2])
    ax_p.scatter(x_all.ravel(), v_all.ravel(), s=0.6, c="#9a9a9a", alpha=0.35, linewidths=0,
                 rasterized=True, label=f"all {N_SEQ}x{N_FRM} states")
    for r, n in enumerate(chosen):
        col = SERIES_COLORS[r]
        lab = f"traj {n} (x0={x0[n]:+.2f})"
        ax_x.plot(t, x_all[n], color=col, lw=2, label=lab)
        ax_x.plot(t[cols], x_all[n, cols], "o", color=col, ms=5, mec="white", mew=1)
        ax_v.plot(t, v_all[n], color=col, lw=2, label=lab)
        ax_v.plot(t[cols], v_all[n, cols], "o", color=col, ms=5, mec="white", mew=1)
        ax_p.plot(x_all[n], v_all[n], color=col, lw=2, label=lab)
        ax_p.plot(x_all[n, 0], v_all[n, 0], "o", color=col, ms=6, mec="white", mew=1)
    for ax, yl, ttl in ((ax_x, "x  (states[..., 0])", "Position x(t); dots = frames shown above"),
                        (ax_v, "v  (states[..., 1])", "Velocity v(t); dots = frames shown above")):
        ax.set_xlabel("t [s]   (dt = 1/60 s, frame k at t = k/60)")
        ax.set_ylabel(yl)
        ax.set_title(ttl, fontsize=10)
        ax.grid(True, color="#e6e6e6", lw=0.8)
        ax.set_xlim(0, t[-1])
    ax_x.set_ylim(-1.3, 1.05)
    ax_x.legend(loc="lower center", ncol=3, fontsize=7.5, columnspacing=0.9, handlelength=1.4,
                frameon=True, framealpha=0.9)
    ax_p.set_xlabel("x")
    ax_p.set_ylabel("v")
    ax_p.set_title(f"Phase space: all {N_SEQ * N_FRM:,} (x, v) states (gray)", fontsize=10)
    ax_p.grid(True, color="#e6e6e6", lw=0.8)
    ax_p.legend(loc="upper right", fontsize=7, markerscale=1, frameon=True, framealpha=0.9)
    fig.suptitle(f"spring_mass (downloaded): {len(traj_dirs)} trajectories x {N_FRM} frames, "
                 f"128x128 RGB uint8 PNG, dt = 1/60 s, k/m = 80 (period {2 * np.pi / w:.3f} s)",
                 fontsize=13, color="#111111")
    args.fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"[figure] wrote {args.fig}")

    # ---------------- 6. JSON ----------------
    apparent, blocks, n_files = dir_sizes(root)
    arc_size = args.archive.stat().st_size if args.archive.exists() else None
    out = {
        "dataset": "spring_mass",
        "source": args.source,
        "archive_name": args.archive.name,
        "archive_size_mb": arc_size / 1e6 if arc_size else None,
        "download_seconds": args.download_seconds,
        "extract_seconds": args.extract_seconds,
        "extracted_root": str(root),
        "layout_description": (f"{root}/<seq>/<frame>.png with <seq> = 0..{len(traj_dirs) - 1} and "
                               f"<frame> = 0..{n_frames.max() - 1} (no zero padding); plus states.npy, "
                               "phys_vars.npy, gt_phys_vars.npy and datainfo/data_split_dict_{1,2,3,4}.json "
                               "at the top level; macOS ._/.DS_Store metadata files."),
        "file_format": "PNG (8-bit RGB, lossless) per frame; ground truth as .npy",
        "image_shape": [int(s) for s in re.findall(r"\d+", next(iter(shapes)))],
        "image_mode": next(iter(modes)),
        "image_dtype": next(iter(dtypes)),
        "image_pixel_range": [pix_min, pix_max],
        "n_trajectories": len(traj_dirs),
        "frames_per_trajectory": {"min": int(n_frames.min()), "max": int(n_frames.max())},
        "frame_filename_pattern": "{seq}/{frame}.png  (e.g. 17/0.png ... 17/59.png; integers, no padding)",
        "fps": FPS,
        "dt": DT,
        "dt_check": {"source": "make_data.py: engine(fps=60), t_eval = arange(60)/60",
                     "omega_from_energy": w_energy, "omega_expected_sqrt80": float(w),
                     "theta_per_frame_fit": theta, "dt_estimated_from_data": dt_est,
                     "central_diff_v_rel_err_with_dt_1_60": fd_rel,
                     "contradiction_found": bool(abs(dt_est - DT) / DT > 1e-3)},
        "physics": {"equation": "x'' = -k x with k = 80 (no mass in script => k/m = 80)",
                    "omega_rad_per_s": float(w), "period_s": float(2 * np.pi / w),
                    "period_frames": float(2 * np.pi / (w * DT)),
                    "x0_distribution": "U(-1, 1) from np.random.default_rng(0), one draw per sequence",
                    "v0": 0.0, "integrator": "scipy solve_ivp RK45, rtol=1e-6, atol=1e-6 (default)"},
        "ground_truth": {
            "present": True,
            "file": str(states_path),
            "shape": list(states.shape),
            "dtype": str(states.dtype),
            "columns": ["x (position; rendered mass center column = int(400 + 250 x) on 800-px canvas)",
                        "v (velocity dx/dt)"],
            "ode_recheck_max_abs_diff": ode_max,
            "ode_recheck_max_abs_diff_x": ode_x_max,
            "ode_recheck_max_abs_diff_v": ode_v_max,
            "ode_recheck_x0_bitwise_equal": x0_bitwise,
            "ode_recheck_n_seqs_bitwise_identical": n_bitwise,
            "analytic_max_abs_diff": {"x": an_x_max, "v": an_v_max},
            "render_recheck_max_pixel_diff": render_max,
            "render_recheck_frames": render_rows,
            "image_vs_states_check": img_check,
        },
        "extra_files": {**extra_files, **{f"../{e}": os.path.getsize(root.parent / e) for e in parent_extras}},
        "datainfo_splits": datainfo,
        "pickled_files_not_loaded": pickled,
        "state_ranges": {"x": {"min": float(x_all.min()), "max": float(x_all.max())},
                         "v": {"min": float(v_all.min()), "max": float(v_all.max())},
                         "x0": {"min": float(x0.min()), "max": float(x0.max())}},
        "static_trajectories": static_trajs,
        "anomalies": anomalies,
        "disk_size_mb": blocks / 1e6,
        "apparent_size_mb": apparent / 1e6,
        "n_files_extracted": n_files,
        "sample_figure": str(args.fig),
        "sample_figure_trajectories": chosen,
        "sample_figure_frames": cols,
        "software": {"numpy": np.__version__, "scipy": __import__("scipy").__version__,
                     "pillow": Image.__version__, "python": sys.version.split()[0]},
        "inspection_seconds": time.time() - t_start,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.json, "w") as f:
        json.dump(to_builtin(out), f, indent=2)
    print(f"[json] wrote {args.json}")


if __name__ == "__main__":
    main()
