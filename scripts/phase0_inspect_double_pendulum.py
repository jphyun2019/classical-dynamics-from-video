#!/usr/bin/env python
"""Phase 0 inspection of the double_pendulum video dataset (data only; no neural-network code).

Reads the already-downloaded + extracted archive under data/raw/double_pendulum/, and writes
  figures/phase0/double_pendulum_sample_frames.png
  results/phase0/double_pendulum_inspection.json

Safety: downloaded files are treated as untrusted. Nothing is unpickled. The only .npy file
(phys_vars.npy) is a pickled object array, so np.load(..., allow_pickle=False) is attempted and
expected to fail; its structure is then described by walking the pickle opcodes with
pickletools.genops, which parses opcodes only and never constructs objects or imports modules.

Run with the isolated interpreter and explicit paths, e.g.
  python -I scripts/phase0_inspect_double_pendulum.py --raw-dir data/raw/double_pendulum
"""
import argparse
import collections
import io
import json
import os
import pickletools
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import paths  # noqa: E402  (project-local, trusted)

DATASET = "double_pendulum"
GDRIVE_ID = "1zC-XsMLocUIQvG9O9Q0PUUvlU8fwavoT"
FRAME_RE = re.compile(r"^(\d+)\.png$")
BG_RGB = (215, 205, 192)  # documented in lab repo angle_estimator.py:28 and confirmed below from the data


def mb(nbytes):
    return round(nbytes / 1e6, 2)


def dir_sizes(root):
    """(apparent bytes, allocated bytes, n_files) for everything below root (no symlink following)."""
    apparent = allocated = n = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            st = os.lstat(os.path.join(dirpath, fn))
            apparent += st.st_size
            allocated += st.st_blocks * 512
            n += 1
    return apparent, allocated, n


def check_archive(archive, target):
    """List tar members and verify none escape target (absolute paths, '..', links, devices)."""
    target = os.path.realpath(target)
    bad, kinds, n = [], collections.Counter(), 0
    with tarfile.open(archive, "r:*") as t:
        for m in t:
            n += 1
            kinds["file" if m.isfile() else "dir" if m.isdir() else "other"] += 1
            if not (m.isfile() or m.isdir()):
                bad.append(f"non-regular member: {m.name}")
            if os.path.isabs(m.name) or ".." in Path(m.name).parts:
                bad.append(f"unsafe path: {m.name}")
            dest = os.path.realpath(os.path.join(target, m.name))
            if not (dest == target or dest.startswith(target + os.sep)):
                bad.append(f"escapes target: {m.name}")
    return {"n_members": n, "member_kinds": dict(kinds), "unsafe_members": bad}


def describe_object_npy(path):
    """Describe a pickled object .npy WITHOUT unpickling: header + opcode walk."""
    out = {}
    try:
        np.load(path, allow_pickle=False)
        out["loads_without_pickle"] = True
        return out
    except ValueError as e:
        out["loads_without_pickle"] = False
        out["np_load_error"] = str(e)

    raw = Path(path).read_bytes()
    assert raw[:6] == b"\x93NUMPY", "not an npy file"
    major = raw[6]
    hlen_size = 2 if major == 1 else 4
    hlen = int.from_bytes(raw[8:8 + hlen_size], "little")
    off = 8 + hlen_size + hlen
    out["npy_header"] = raw[8 + hlen_size:off].decode("latin1").strip()

    globals_, strings, shapes, payloads = [], [], [], []
    pending_ints = []
    for op, arg, _pos in pickletools.genops(io.BytesIO(raw[off:])):
        name = op.name
        if name in ("GLOBAL", "STACK_GLOBAL"):
            globals_.append(arg if arg is not None else "<STACK_GLOBAL>")
        elif name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE"):
            strings.append(arg)
        elif name in ("BININT", "BININT1", "BININT2"):
            pending_ints.append(arg)
            continue
        elif name == "TUPLE2":
            shapes.append(tuple(pending_ints[-2:]))
        elif name in ("SHORT_BINBYTES", "BINBYTES", "BINBYTES8"):
            payloads.append(len(arg))
        pending_ints = [] if name not in ("BININT", "BININT1", "BININT2") else pending_ints

    dtype_tokens = {"O8", "|", "<", ">", "=", "f8", "b1", "f4", "i8", "i4", "u1"}
    keys = [s for s in strings if s not in dtype_tokens]
    array_payloads = payloads[1:]  # first payload is the outer 0-d object array's 1-byte placeholder
    arrays = {}
    for k, shp, nb in zip(keys, shapes, array_payloads):
        n_el = int(np.prod(shp))
        itemsize = nb // n_el if n_el else None
        arrays[k] = {"shape": list(shp), "payload_bytes": nb, "itemsize": itemsize,
                     "dtype_inferred": {8: "float64 (<f8 declared)", 1: "bool (b1 declared)"}.get(itemsize, "?")}
    out["pickle_globals_referenced"] = globals_
    out["dtype_strings_declared"] = [s for s in strings if s in dtype_tokens]
    out["dict_keys_in_file_order"] = keys
    out["arrays"] = arrays
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=paths.RAW / DATASET)
    ap.add_argument("--fig", type=Path, default=paths.FIGURES / "phase0" / f"{DATASET}_sample_frames.png")
    ap.add_argument("--json", type=Path, default=paths.RESULTS / "phase0" / f"{DATASET}_inspection.json")
    ap.add_argument("--download-seconds", type=float, default=None, help="wall time of the gdown call, if known")
    ap.add_argument("--skip-archive-check", action="store_true")
    args = ap.parse_args()

    raw_dir = args.raw_dir.resolve()
    archives = sorted(p for p in raw_dir.iterdir() if p.is_file() and p.name.endswith((".tar.gz", ".tgz", ".zip", ".tar")))
    assert len(archives) == 1, f"expected exactly one archive in {raw_dir}, found {archives}"
    archive = archives[0]
    root = raw_dir / DATASET
    assert root.is_dir(), f"missing extracted folder {root}"
    anomalies = []

    # ---------------- archive ----------------
    archive_info = {"name": archive.name, "size_mb": mb(archive.stat().st_size)}
    if not args.skip_archive_check:
        archive_info.update(check_archive(archive, raw_dir))
        if archive_info["unsafe_members"]:
            anomalies.append(f"archive has unsafe members: {archive_info['unsafe_members'][:5]}")

    # ---------------- layout ----------------
    entries = sorted(os.listdir(root))
    traj_dirs = sorted((e for e in entries if e.isdigit() and (root / e).is_dir()), key=int)
    other_entries = [e for e in entries if e not in traj_dirs]
    traj_ids = [int(e) for e in traj_dirs]
    missing_ids = sorted(set(range(min(traj_ids), max(traj_ids) + 1)) - set(traj_ids))

    # ---------------- frames: read every PNG ----------------
    frame_counts, bad_names, noncontig = {}, {}, []
    shapes, modes, dtypes = collections.Counter(), collections.Counter(), collections.Counter()
    ch_min = np.full(3, 255)
    ch_max = np.zeros(3, dtype=int)
    bg_frac, fg_px, n_colors = [], [], []
    within_diff_median, dup_consecutive = [], 0
    first_frames, last_frames = {}, {}
    corner_not_bg = 0
    # radial distance of every pixel from the pivot (image centre, cf. angle_estimator.py:134)
    yy, xx = np.mgrid[0:128, 0:128]
    rad = np.hypot(yy - 64, xx - 64)
    max_fg_radius, stray_frames, blue_px = [], [], []
    STRAY_R = 70  # px; beyond the pendulum's reach (checked: 99.9th pct of per-frame max fg radius is reported)
    for tid in traj_dirs:
        d = root / tid
        names = os.listdir(d)
        frames_idx = []
        for nm in names:
            m = FRAME_RE.match(nm)
            if m:
                frames_idx.append(int(m.group(1)))
            else:
                bad_names.setdefault(tid, []).append(nm)
        frames_idx.sort()
        frame_counts[int(tid)] = len(frames_idx)
        if frames_idx != list(range(len(frames_idx))):
            noncontig.append(int(tid))
        stack = []
        for k in frames_idx:
            with Image.open(d / f"{k}.png") as im:
                modes[im.mode] += 1
                a = np.asarray(im)
            shapes[a.shape] += 1
            dtypes[str(a.dtype)] += 1
            if a.ndim == 3 and a.shape[2] >= 3:
                rgb = a[..., :3]
                ch_min = np.minimum(ch_min, rgb.reshape(-1, 3).min(0))
                ch_max = np.maximum(ch_max, rgb.reshape(-1, 3).max(0))
                is_bg = np.all(rgb == BG_RGB, axis=-1)
                bg_frac.append(is_bg.mean())
                fg_px.append(int((~is_bg).sum()))
                if not (is_bg[0, 0] and is_bg[0, -1] and is_bg[-1, 0] and is_bg[-1, -1]):
                    corner_not_bg += 1
                fgr = rad[~is_bg]
                max_fg_radius.append(float(np.percentile(fgr, 99)) if fgr.size else 0.0)
                n_stray = int((fgr > STRAY_R).sum())
                if n_stray:
                    stray_frames.append((int(tid), k, n_stray))
                r_, g_, b_ = (rgb[..., c].astype(int) for c in range(3))
                blue_px.append(int(((b_ > r_ + 60) & (b_ > g_ + 30)).sum()))
                if k % 20 == 0:  # unique colours on a subsample (slow-ish op)
                    n_colors.append(len(np.unique(rgb.reshape(-1, 3), axis=0)))
            stack.append(a.astype(np.int16))
        stack = np.stack(stack)
        diffs = np.abs(np.diff(stack, axis=0)).mean(axis=(1, 2, 3))
        dup_consecutive += int((diffs == 0).sum())
        within_diff_median.append(float(np.median(diffs)))
        first_frames[int(tid)] = stack[0]
        last_frames[int(tid)] = stack[-1]

    counts = np.array(list(frame_counts.values()))
    fc_dist = dict(sorted(collections.Counter(counts.tolist()).items()))
    if len(fc_dist) > 1:
        anomalies.append(f"frame counts differ between trajectories: {fc_dist}")
    if noncontig:
        anomalies.append(f"non-contiguous frame indices in trajectories {noncontig[:10]}")
    if bad_names:
        anomalies.append(f"unexpected files inside trajectory folders: {dict(list(bad_names.items())[:5])}")
    if missing_ids:
        anomalies.append(f"missing trajectory ids: {missing_ids[:20]}")
    if dup_consecutive:
        anomalies.append(f"{dup_consecutive} consecutive frame pairs are pixel-identical (frozen frames)")
    if corner_not_bg:
        anomalies.append(f"{corner_not_bg} frames have a non-background image corner")
    fg_px = np.array(fg_px)
    bg_frac = np.array(bg_frac)
    blue_px = np.array(blue_px)
    max_fg_radius = np.array(max_fg_radius)
    stray_clips = sorted({t for t, _, _ in stray_frames})
    if stray_frames:
        anomalies.append(
            f"{len(stray_frames)} frames in {len(stray_clips)} clips contain non-background pixels farther than "
            f"{STRAY_R}px from the pivot (outside the pendulum's reach) = residual background-filtering speckle "
            f"(e.g. brown wall specks along the top edge); clips: {stray_clips[:30]}"
            + (" ..." if len(stray_clips) > 30 else ""))
    n_no_blue = int((blue_px < 20).sum())
    if n_no_blue:
        anomalies.append(f"{n_no_blue} frames have < 20 strongly-blue pixels: arm 2 hidden behind arm 1 "
                         "(a random sample of 8 was checked by eye: arm 2 folded fully back behind the grey arm, "
                         "i.e. theta_2 ~ theta_1 + pi). Real occlusion; colour-based angle extraction cannot see "
                         "arm 2 there (the lab's estimator rejects such frames)")
    artifacts = {
        "stray_pixel_radius_px": STRAY_R,
        "per_frame_99pct_foreground_radius_px_quantiles_50_99_999_max":
            [round(float(q), 1) for q in np.quantile(max_fg_radius, [0.5, 0.99, 0.999, 1.0])],
        "n_frames_with_stray_pixels": len(stray_frames),
        "clips_with_stray_pixels": stray_clips,
        "worst_stray_frames_(clip,frame,n_px)": sorted(stray_frames, key=lambda x: -x[2])[:10],
        "blue_pixels_per_frame_min_5pct_median": [int(blue_px.min()), int(np.percentile(blue_px, 5)),
                                                  int(np.median(blue_px))],
        "n_frames_blue_lt_20px": n_no_blue,
    }

    # ---------------- clip-boundary continuity test ----------------
    # Is the first frame of clip n+1 the frame right after the last frame of clip n?
    wd = np.array(within_diff_median)
    ratios = []
    for n in traj_ids[:-1]:
        if n + 1 in first_frames:
            dbound = float(np.abs(last_frames[n] - first_frames[n + 1]).mean())
            ratios.append((n, dbound / max(wd[traj_ids.index(n)], 1e-9)))
    r = np.array([x[1] for x in ratios])
    bn = np.array([x[0] for x in ratios])
    continuous = r < 2.0  # boundary jump no bigger than ~2x a typical within-clip step
    disc_ids = [n for (n, rr) in ratios if rr >= 2.0]
    disc_gaps = np.diff([-1] + disc_ids).tolist()
    grp_end = (bn % 11) == 10  # hypothesis: 100 recordings x 11 one-second clips, ids 11k..11k+10
    q = [0.0, 0.05, 0.5, 0.95, 1.0]
    boundary = {
        "description": ("ratio = mean|last(clip n) - first(clip n+1)| / median within-clip consecutive-frame "
                        "mean-abs-diff of clip n. ratio ~1 means clip n+1 starts one frame-step after clip n "
                        "ends. ratio < 2 counted as 'continuous'."),
        "n_boundaries": int(len(r)),
        "n_continuous": int(continuous.sum()),
        "ratio_quantiles_5_50_95": [round(float(x), 2) for x in np.quantile(r, [0.05, 0.5, 0.95])],
        "discontinuity_after_clip_ids_first_20": disc_ids[:20],
        "gap_between_discontinuities_counts": dict(sorted(collections.Counter(disc_gaps).items())),
        "hypothesis_11_clips_per_recording": {
            "ratio_quantiles_0_5_50_95_100_at_n_mod_11_eq_10": [round(float(x), 2) for x in np.quantile(r[grp_end], q)],
            "ratio_quantiles_0_5_50_95_100_elsewhere": [round(float(x), 2) for x in np.quantile(r[~grp_end], q)],
            "elsewhere_ratio_ge_2": [(int(n), round(float(x), 2)) for n, x in zip(bn[~grp_end], r[~grp_end]) if x >= 2],
            "at_group_end_ratio_lt_2": [(int(n), round(float(x), 2)) for n, x in zip(bn[grp_end], r[grp_end]) if x < 2],
        },
    }
    if np.median(r[grp_end]) > 2.5 * np.median(r[~grp_end]):
        anomalies.append(
            "Clips are NOT independent: consecutive ids within each block 11k..11k+10 are temporally contiguous "
            f"(boundary ratio median {np.median(r[~grp_end]):.2f} vs {np.median(r[grp_end]):.2f} at block ends), "
            "i.e. 100 recordings x 11 s x 60 fps chopped into 1100 one-second clips. The lab's random "
            "train/val/test splits therefore mix clips of the same recording (leakage), and 660-frame "
            "trajectories can be rebuilt by concatenating each block.")

    # ---------------- splits ----------------
    splits = {}
    datainfo = root / "datainfo"
    if datainfo.is_dir():
        for f in sorted(datainfo.glob("*.json")):
            with open(f) as fh:
                sd = json.load(fh)
            allids = sorted(set().union(*[set(v) for v in sd.values()]))
            sizes = {k: len(v) for k, v in sd.items()}
            pair_overlap = {f"{a}&{b}": len(set(sd[a]) & set(sd[b]))
                            for i, a in enumerate(sd) for b in list(sd)[i + 1:]}
            splits[f.name] = {"sizes": sizes, "n_unique_ids": len(allids), "min_id": allids[0], "max_id": allids[-1],
                              "ids_on_disk_not_in_split": sorted(set(traj_ids) - set(allids)),
                              "pairwise_overlap": pair_overlap}
        never = set(traj_ids)
        for f in sorted(datainfo.glob("*.json")):
            never &= set(splits[f.name]["ids_on_disk_not_in_split"])
        if never:
            anomalies.append(f"trajectory ids on disk but in no train/val/test split (any seed): {sorted(never)}; "
                             "lab create_seed.py:40 uses num_vids=1099 for double_pendulum")

    # ---------------- phys_vars.npy (no unpickling) ----------------
    npy_files = sorted(root.rglob("*.npy"))
    phys = {str(p.relative_to(root)): describe_object_npy(p) for p in npy_files}

    # ---------------- extra files ----------------
    extra_files = []
    for e in other_entries:
        p = root / e
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    extra_files.append({"path": str(f.relative_to(root)), "size_bytes": f.stat().st_size})
        else:
            extra_files.append({"path": e, "size_bytes": p.stat().st_size})

    # ---------------- figure ----------------
    rows = [traj_ids[0], traj_ids[len(traj_ids) // 2], traj_ids[-1]]
    cols = np.linspace(0, int(counts.min()) - 1, 8).round().astype(int)
    last_k = int(counts.min()) - 1
    # extra row: frames across the boundary between clip 0 and clip 1 (continuity demo)
    boundary_row = [(0, last_k - 3), (0, last_k - 2), (0, last_k - 1), (0, last_k), (1, 0), (1, 1), (1, 2), (1, 3)]
    plt.rcParams.update({"font.size": 10, "figure.facecolor": "white", "axes.facecolor": "white"})
    n_rows = len(rows) + 1
    fig, axes = plt.subplots(n_rows, len(cols), figsize=(1.6 * len(cols) + 0.6, 1.8 * n_rows + 0.9))
    panels = [[(tid, int(k)) for k in cols] for tid in rows] + [boundary_row]
    for i, row in enumerate(panels):
        for j, (tid, k) in enumerate(row):
            ax = axes[i, j]
            with Image.open(root / str(tid) / f"{k}.png") as im:
                ax.imshow(np.asarray(im.convert("RGB")), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i < len(rows):
                ax.set_title(f"frame {k}", fontsize=9)
            else:
                ax.set_title(f"clip {tid}, frame {k}", fontsize=8.5, color="#b03030" if tid == 1 else "black")
            if j == 0:
                ax.set_ylabel(f"trajectory {tid}" if i < len(rows) else "clip 0 -> 1\nboundary", fontsize=10)
    fig.suptitle("double_pendulum: sample frames (128x128 RGB, 60 frames per clip; real footage with background "
                 "colour-filtered to a constant).\nBottom row: last 4 frames of clip 0 then first 4 of clip 1 - "
                 "consecutive clip ids are contiguous in time. No ground truth plotted (phys_vars.npy is a pickle; "
                 "not loaded).", fontsize=9.5)
    fig.tight_layout()
    args.fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig, dpi=150, facecolor="white")
    plt.close(fig)

    # ---------------- assemble JSON ----------------
    raw_app, raw_alloc, raw_n = dir_sizes(raw_dir)
    ex_app, ex_alloc, ex_n = dir_sizes(root)
    lab = "external/lab_repo/"
    result = {
        "dataset": DATASET,
        "source": f"Google Drive file id {GDRIVE_ID} (link in {lab}README.md 'Downloading Data'), downloaded with gdown",
        "archive_name": archive.name,
        "archive_size_mb": archive_info["size_mb"],
        "archive_check": archive_info,
        "download_time_s": args.download_seconds,
        "extracted_root": str(root),
        "layout_description": (f"{root.name}/<traj_id>/<frame>.png with traj_id = {traj_ids[0]}..{traj_ids[-1]} "
                               f"({len(traj_ids)} folders, each one 60-frame clip; ids 11k..11k+10 are consecutive "
                               "1-s pieces of one continuous recording, see clip_boundary_continuity); plus "
                               f"{root.name}/datainfo/"
                               "data_split_dict_{1,2,3}.json (lab train/val/test splits) and "
                               f"{root.name}/phys_vars.npy (lab's image-derived physical variables, pickled)"),
        "file_format": "PNG (8-bit RGB, no alpha, no embedded metadata)",
        "image_shape": list(shapes.most_common(1)[0][0]),
        "image_shapes_all": {str(k): v for k, v in shapes.items()},
        "image_modes_all": dict(modes),
        "image_dtype": dtypes.most_common(1)[0][0],
        "pixel_channel_min_rgb": ch_min.tolist(),
        "pixel_channel_max_rgb": ch_max.tolist(),
        "n_trajectories": len(traj_ids),
        "n_frames_total": int(counts.sum()),
        "frames_per_trajectory": {"min": int(counts.min()), "max": int(counts.max()), "distribution": fc_dist},
        "frame_filename_pattern": "<k>.png, k = 0..59, no zero padding (sort numerically, not lexicographically)",
        "background": {
            "rgb": list(BG_RGB),
            "fraction_of_pixels_exactly_bg_min_median_max": [round(float(x), 4) for x in
                                                              (bg_frac.min(), np.median(bg_frac), bg_frac.max())],
            "foreground_pixels_per_frame_min_median_max": [int(fg_px.min()), int(np.median(fg_px)), int(fg_px.max())],
            "unique_colours_per_frame_median_subsample": int(np.median(n_colors)),
        },
        "within_clip_motion": {
            "median_consecutive_frame_mean_abs_diff_quantiles_5_50_95":
                [round(float(q), 3) for q in np.quantile(wd, [0.05, 0.5, 0.95])],
            "pixel_identical_consecutive_pairs": dup_consecutive,
        },
        "clip_boundary_continuity": boundary,
        "frame_artifacts": artifacts,
        "fps": 60,
        "dt": 1 / 60,
        "fps_confidence": ("stated (not measurable from the PNGs, which carry no timestamps): lab code hard-codes "
                           "fps=60 for this dataset in double-pendulum-specific files, and the paper says the "
                           "recordings were sub-sampled to 60 fps. Camera capture rate was 240 fps per the paper."),
        "fps_evidence": [
            f"{lab}utils/analysis/eval_physics_double_pendulum/physics_estimator.py:10: fps = 60 # frames per second",
            f"{lab}utils/double_pendulum_analysis.py:10: fps = 60 # frames per second",
            f"{lab}utils/double_pendulum_analysis.py:85: t_grid = np.arange(fps) / fps   (60 frames per clip = 1 s)",
            f"{lab}summarize.py:25: dt = 1/60 if args.dataset != 'cylindrical_flow' else .02",
            f"{lab}utils/pred.py:72: dt = 1/60 if dataset != 'cylindrical_flow' else .02",
            f"{lab}downstream.py:791: dt = 1/60   (inside the chaos task, double-pendulum only)",
            f"{lab}utils/analysis/__init__.py:76: eval_phys_data_double_pendulum(data_filepath, 1100, 60, save_path)",
            ("arXiv 2410.11894 (paper for the lab repo), as relayed by a web-fetch summary - verify in the PDF: "
             "'We used an iPhone7 to record videos at 720p and 240fps'; dataset section: 'we collected a total of "
             "100 videos, with an approximate length of 15 seconds for each video', 'we trimmed each video to 11s', "
             "'we sub-sampled the video to construct a video dataset with 60 fps', 'the images are resized to "
             "128 x 128'. 100 x 11 s x 60 fps = 66000 = 1100 clips x 60 frames."),
        ],
        "real_or_simulated": "real camera footage (background colour-filtered to a uniform colour)",
        "real_or_simulated_evidence": [
            f"No generator: {lab}utils/data_collect/ has only cylindrical_flow, single_pendulum, spring_mass.",
            (f"{lab}utils/analysis/eval_physics_double_pendulum/angle_estimator.py:1-7: angles are *estimated from "
             "images* by HSV segmentation + rectangle fitting, and frames are rejected if 'any pendulum does not "
             "exist, is hidden, or has a wrong shape' - unnecessary for a simulation with known state."),
            (f"{lab}utils/analysis/eval_physics_double_pendulum/angle_estimator.py:28: "
             "'# background color in HSV (RGB: [215, 205, 192])' - matches the constant background found here."),
            (f"{lab}utils/analysis/eval_physics_double_pendulum/physics_estimator.py:11-13: measured hardware "
             "parameters L1, L2 = 0.205, 0.179 m; w = 0.038 m; m1, m2 = 0.262, 0.110 kg."),
            ("Frames: arms show photographic texture (mottled grey first arm, shaded blue second arm, visible "
             "screw heads at pivot and joint, ragged edges); unique colours per frame ~ hundreds. Background is "
             "exactly RGB (215,205,192) on ~97% of pixels with zero variance and no shadows -> real footage whose "
             "background was replaced by colour filtering."),
            ("arXiv 2410.11894 (via web-fetch summary, verify): double pendulum data 'was collected from real "
             "experiments' using 'a two colored chaotic pendulum from 3D scientific'; 'we further equalized the "
             "background of the pendulum system with a simple color filtering ... only to the double pendulum, for "
             "the sake of evaluation alone'."),
        ],
        "ground_truth": {
            "present": "partial - image-derived estimates only, stored as a pickle (not loaded)",
            "file": str(root / "phys_vars.npy") if npy_files else None,
            "shape": "dict of 8 arrays, each (1100, 60) = (trajectory, frame)",
            "columns": (phys.get("phys_vars.npy", {}).get("dict_keys_in_file_order")),
            "static_description": phys,
            "notes": [
                "Not simulator ground truth: there is no simulator. Key names exactly match phys_vars_list in "
                f"{lab}utils/analysis/eval_physics_double_pendulum/__init__.py:11-12 and :56-57, and "
                f"{lab}utils/analysis/__init__.py:67,76 writes data/<dataset>/phys_vars.npy with 1100 videos x 60 "
                "frames -> almost certainly produced by that code: theta_1/theta_2 from HSV segmentation + "
                "minAreaRect (angle_estimator.py), velocities by cubic spline at fps=60 "
                "(physics_estimator.py:44-78), NaN where frame rejected, plus velocities >= 98th percentile set "
                "to NaN (__init__.py:82-92).",
                "Angle convention per angle_estimator.py:101-104 (angle = arctan2(-v_y, v_x) + pi/2, wrapped to "
                "[0, 2pi)): 0 = arm pointing straight down, pi/2 = pointing to the image's right, i.e. "
                "counter-clockwise as seen in the image; pivot assumed at pixel (64,64) (line 134). theta_2 is the "
                "absolute direction of arm 2 (direction from the end of arm 1), not relative to arm 1. Read from "
                "code only; not verified against the stored values.",
                "Key order in the file (total energy, kinetic energy, theta_2, ...) differs from the code's "
                "insertion order (reject, theta_1, ...), so the file may come from a different code version.",
                "File is a 0-d object array (npy header descr '|O'); np.load(allow_pickle=False) refuses it. "
                "Opcode walk shows it references only numpy.core.multiarray._reconstruct, numpy.ndarray and "
                "numpy.dtype, and holds raw little-endian array payloads. Values were NOT decoded.",
            ],
            "options_if_needed": [
                "(a) decode phys_vars.npy safely without executing pickle code: either a restricted Unpickler that "
                "whitelists only the 3 numpy globals above, or read the raw float64/bool payloads directly from the "
                "opcode stream (shapes/dtypes already known). Requires the user's OK since it is a pickle.",
                "(b) recompute angles ourselves from frames: arm 1 is dark grey/near-black (low HSV value), arm 2 "
                "is saturated blue, background is a single constant colour, pivot fixed at image centre (64,64) "
                "-> simple colour thresholding + line/PCA fit per arm would give theta_1, theta_2 (the lab's "
                "angle_estimator.py does exactly this with OpenCV). Velocities would come from finite differences "
                "at 60 fps.",
                "(c) proceed without ground truth (intrinsic-dimension/diffusion-map/DMD analysis only).",
            ],
        },
        "data_splits": splits,
        "extra_files": extra_files,
        "anomalies": anomalies,
        "disk_size_mb": mb(raw_alloc),
        "disk_size_detail": {
            "raw_dir_allocated_mb_including_archive": mb(raw_alloc),
            "raw_dir_apparent_mb_including_archive": mb(raw_app),
            "extracted_allocated_mb": mb(ex_alloc),
            "extracted_apparent_mb": mb(ex_app),
            "extracted_n_files": ex_n,
            "note": "allocated >> apparent because 66k small PNGs (~2.2 KB each) each occupy >= one 4 KB block",
        },
        "figure": str(args.fig),
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.json, "w") as fh:
        json.dump(result, fh, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps({k: result[k] for k in ("n_trajectories", "frames_per_trajectory", "image_shape",
                                             "image_dtype", "anomalies", "clip_boundary_continuity",
                                             "data_splits")}, indent=1, default=str))


if __name__ == "__main__":
    main()
