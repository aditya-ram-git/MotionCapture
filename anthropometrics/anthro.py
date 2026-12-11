"""
Participant anthropometric calibration for triangulated MediaPipe landmarks.

Input is the 3D landmark CSV the pipeline already produces (one row per frame,
x/y/z columns per landmark). Nothing here touches cameras or video.

What it does
1. Reads the tape or caliper measurements for one participant (cm).
2. Finds a still window in a static reference trial (or uses the one you give).
3. Computes each segment length from the landmarks and compares it with the
   measured value, per side. Reports difference, stability (SD) and flags.
4. Checks the overall metric scale of the camera calibration against the body.
5. Checks entered values for plausibility against total height.
6. Saves a body model JSON with a length prior per segment for this person.
7. On any trial: per-frame length QC, and optional length-constrained cleanup.
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

SIDES = ("L", "R")

# measure -> (point A, point B, group). "{s}" is replaced by L or R.
# Arm segments use the pose model; hand segments use the hand model wrist.
SEGMENT_DEFS = {
    "acromion_width":  ("L_shoulder", "R_shoulder", "shoulder"),
    "shoulder_elbow":  ("{s}_shoulder", "{s}_elbow", "arm"),
    "elbow_wrist":     ("{s}_elbow", "{s}_wrist", "arm"),
    "wrist_index_mcp": ("{s}_hand_wrist", "{s}_index_mcp", "hand"),
    "wrist_pinky_mcp": ("{s}_hand_wrist", "{s}_pinky_mcp", "hand"),
    "wrist_thumb_tip": ("{s}_hand_wrist", "{s}_thumb_tip", "hand"),
    "index_mcp_pip":   ("{s}_index_mcp", "{s}_index_pip", "hand"),
    "pinky_mcp_pip":   ("{s}_pinky_mcp", "{s}_pinky_pip", "hand"),
    "palm_width":      ("{s}_index_mcp", "{s}_pinky_mcp", "hand"),
}
BILATERAL_ONE_VALUE = {"acromion_width"}

# Adult segment-to-height ratios (Drillis and Contini, as tabulated by Winter).
# Used only to catch entry errors. Children's proportions differ, hence the wide tolerance.
HEIGHT_RATIO = {"acromion_width": 0.259, "shoulder_elbow": 0.186, "elbow_wrist": 0.146}

# Segments used for the global scale check (landmark matches anatomy well, long enough).
SCALE_SEGMENTS = {"shoulder_elbow", "elbow_wrist", "wrist_index_mcp", "wrist_pinky_mcp"}


def segment_list():
    """[(measure, side, point_a, point_b, group)] in a fixed order."""
    out = []
    for m, (a, b, g) in SEGMENT_DEFS.items():
        if m in BILATERAL_ONE_VALUE:
            out.append((m, "B", a, b, g))
        else:
            for s in SIDES:
                out.append((m, s, a.format(s=s), b.format(s=s), g))
    return out


def point_names():
    names = []
    for _, _, a, b, _ in segment_list():
        for p in (a, b):
            if p not in names:
                names.append(p)
    return names


# ----------------------------------------------------------------- input

def load_measurements(path, participant=None):
    """CSV columns: participant_id, measure, side, value_cm. Returns dict and height (cm)."""
    df = pd.read_csv(path, dtype={"participant_id": str})
    df.columns = [c.strip().lower() for c in df.columns]
    if participant is not None:
        df = df[df["participant_id"].astype(str) == str(participant)]
    df = df.dropna(subset=["value_cm"])
    meas, height = {}, None
    for _, r in df.iterrows():
        m = str(r["measure"]).strip().lower()
        s = str(r["side"]).strip().upper()[:1]
        v = float(r["value_cm"])
        if m == "height":
            height = v
            continue
        if m not in SEGMENT_DEFS:
            raise ValueError(f"unknown measure '{m}' in {path}")
        if m in BILATERAL_ONE_VALUE:
            s = "B"
        meas[(m, s)] = v
    return meas, height


def load_landmarks(csv_path, lmap, names=None):
    """
    Returns (points: {name: (F,3) meters, NaN if missing}, time_s: (F,)).
    lmap keys: points {name: base column}, xyz_pattern, units, frame_column, fps.
    xyz_pattern may use {axis} (x, y, z) or {AXIS} (X, Y, Z); the pipeline's 3D CSV
    from pipeline/05_triangulate.py uses "{name}_{AXIS}", e.g. pose_left_elbow_X.
    """
    df = pd.read_csv(csv_path)
    pat = lmap.get("xyz_pattern", "{name}_{axis}")
    scale = {"m": 1.0, "cm": 0.01, "mm": 0.001}[lmap.get("units", "m")]
    pts, missing = {}, []
    for p in (names or point_names()):
        base = lmap["points"].get(p)
        cols = [pat.format(name=base, axis=a, AXIS=a.upper()) for a in "xyz"] if base else []
        if not cols or not all(c in df.columns for c in cols):
            missing.append(f"{p} -> {cols[0] if cols else '(not mapped)'}")
            pts[p] = np.full((len(df), 3), np.nan)
        else:
            pts[p] = df[cols].to_numpy(float) * scale
    if missing:
        print("  note: these points were not found and their segments will be skipped:")
        for m in missing:
            print("    " + m)
    tcol = lmap.get("time_column")
    if tcol and tcol in df.columns:
        t = df[tcol].to_numpy(float)
    else:
        fcol = lmap.get("frame_column", "frame")
        f = df[fcol].to_numpy(float) if fcol in df.columns else np.arange(len(df), dtype=float)
        t = f / float(lmap.get("fps", 60))
    return pts, t


def list_point_columns(csv_path, pattern="{name}_{axis}"):
    cols = pd.read_csv(csv_path, nrows=1).columns
    suffix = pattern.format(name="", axis="x", AXIS="X")
    return sorted(c[: -len(suffix)] if suffix else c for c in cols if c.endswith(suffix))


# ----------------------------------------------------------------- lengths

def segment_lengths(pts):
    """{(measure, side): (F,) meters} for every defined segment."""
    return {(m, s): np.linalg.norm(pts[a] - pts[b], axis=1) for m, s, a, b, _ in segment_list()}


def find_static_window(pts, t, win_s=2.0, min_valid=0.8):
    """Stillest window: lowest median speed of arm and hand points, enough valid frames."""
    keys = [p for p in point_names() if np.isfinite(pts[p]).any()]
    X = np.stack([pts[k] for k in keys], 1)                        # (F,P,3)
    dt = np.median(np.diff(t)) if len(t) > 1 else 1 / 60
    sp = np.linalg.norm(np.diff(X, axis=0), axis=2) / dt           # (F-1,P)
    sp = np.vstack([sp[:1], sp])
    n = max(3, int(round(win_s / dt)))
    best, bi = np.inf, None
    for i in range(0, len(t) - n + 1, max(1, n // 4)):
        w = sp[i:i + n]
        valid = np.isfinite(w).mean()
        if valid < min_valid:
            continue
        score = np.nanmedian(w)
        if score < best:
            best, bi = score, i
    if bi is None:
        raise RuntimeError("no window with enough valid landmarks; check the static trial")
    return bi, bi + n, float(best)


def _stats(x):
    """median (m), CV (%), SD (cm), n"""
    x = x[np.isfinite(x)]
    if x.size < 5:
        return np.nan, np.nan, np.nan, int(x.size)
    return float(np.median(x)), float(np.std(x) / np.mean(x) * 100), float(np.std(x) * 100), int(x.size)


# ----------------------------------------------------------------- calibration

def calibrate(meas, height_cm, static_pts, static_t, cfg, window=None, movement_pts=None):
    ac = cfg["anthro"]
    if window is None:
        i0, i1, speed = find_static_window(static_pts, static_t, ac["static_window_s"])
        window_info = {"start_s": float(static_t[i0]), "end_s": float(static_t[i1 - 1]),
                       "auto": True, "median_speed_mm_s": speed * 1000}
    else:
        i0 = int(np.searchsorted(static_t, window[0]))
        i1 = int(np.searchsorted(static_t, window[1]))
        window_info = {"start_s": window[0], "end_s": window[1], "auto": False}
    L_static = {k: v[i0:i1] for k, v in segment_lengths(static_pts).items()}
    L_move = segment_lengths(movement_pts) if movement_pts is not None else None

    rows = []
    for m, s, a, b, g in segment_list():
        meas_cm = meas.get((m, s))
        vid, cv, sd, n = _stats(L_static[(m, s)])
        vid_cm = vid * 100 if np.isfinite(vid) else np.nan
        cv_move, sd_move = _stats(L_move[(m, s)])[1:3] if L_move is not None else (np.nan, np.nan)
        diff = vid_cm - meas_cm if meas_cm is not None and np.isfinite(vid_cm) else np.nan
        pred = height_cm * HEIGHT_RATIO[m] if (height_cm and m in HEIGHT_RATIO) else np.nan
        flags = []
        if meas_cm is None:
            flags.append("NO MEASUREMENT")
        if not np.isfinite(vid_cm):
            flags.append("NOT TRACKED")
        if np.isfinite(diff) and abs(diff) > ac["tolerance_cm"][g]:
            flags.append("LARGE DIFF")
        if np.isfinite(sd) and sd > ac["max_sd_cm"][g]:
            flags.append("UNSTABLE STATIC")
        if np.isfinite(sd_move) and sd_move > 2 * ac["max_sd_cm"][g]:
            flags.append("UNSTABLE MOVEMENT")
        if meas_cm is not None and np.isfinite(pred) and \
                abs(meas_cm / pred - 1) * 100 > ac["height_ratio_tolerance_pct"]:
            flags.append("CHECK ENTRY vs HEIGHT")

        # Prior used downstream: the video length when it agrees with the tape
        # (it carries the landmark's own offset from bony landmarks), else the tape.
        # If tape and video disagree, the prior is never guessed: a tape value that fails the
        # height check is treated as an entry error; anything else is left unresolved.
        good_video = np.isfinite(vid_cm) and "UNSTABLE STATIC" not in flags
        if good_video and (meas_cm is None or abs(diff) <= ac["tolerance_cm"][g]):
            prior, src = vid_cm, "video_static"
        elif good_video and "CHECK ENTRY vs HEIGHT" in flags:
            prior, src = vid_cm, "video_static (tape entry suspect)"
        elif not good_video and meas_cm is not None:
            prior, src = meas_cm, "measured (video not usable)"
        else:
            prior, src = np.nan, "none: re-measure or check tracking"
        rows.append({"measure": m, "side": s, "group": g, "point_a": a, "point_b": b,
                     "measured_cm": meas_cm if meas_cm is not None else np.nan,
                     "video_static_cm": vid_cm, "diff_cm": diff,
                     "diff_pct": diff / meas_cm * 100 if np.isfinite(diff) else np.nan,
                     "sd_static_cm": sd, "cv_static_pct": cv, "sd_movement_cm": sd_move,
                     "cv_movement_pct": cv_move, "n_frames": n,
                     "height_pred_cm": pred, "prior_cm": prior, "prior_source": src,
                     "prior_sigma_cm": ac["prior_sigma_cm"][g], "flags": "; ".join(flags)})

    ratios = [r["measured_cm"] / r["video_static_cm"] for r in rows
              if r["measure"] in SCALE_SEGMENTS and np.isfinite(r["measured_cm"])
              and np.isfinite(r["video_static_cm"]) and "UNSTABLE STATIC" not in r["flags"]
              and "CHECK ENTRY" not in r["flags"]]
    ratios = [x for x in ratios if abs(x - 1) < 0.15]   # gross mismatches are entry or tracking errors
    scale = {"n_segments": len(ratios),
             "median_measured_over_video": float(np.median(ratios)) if ratios else np.nan}
    if ratios:
        scale["ok_within_3pct"] = bool(abs(scale["median_measured_over_video"] - 1) < 0.03)
    return rows, scale, window_info


def save_outputs(rows, scale, window_info, participant, height_cm, out_prefix, sources):
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(out_prefix + "_anthro_report.csv", index=False, float_format="%.2f")
    model = {
        "participant_id": participant, "height_cm": height_cm, "units": "m",
        "static_window": window_info, "scale_check": scale, "sources": sources,
        "segments": [{"measure": r["measure"], "side": r["side"], "group": r["group"],
                      "point_a": r["point_a"], "point_b": r["point_b"],
                      "prior_m": None if not np.isfinite(r["prior_cm"]) else r["prior_cm"] / 100,
                      "sigma_m": r["prior_sigma_cm"] / 100, "prior_source": r["prior_source"],
                      "measured_m": None if not np.isfinite(r["measured_cm"]) else r["measured_cm"] / 100,
                      "video_static_m": None if not np.isfinite(r["video_static_cm"]) else r["video_static_cm"] / 100,
                      "flags": r["flags"]} for r in rows]}
    with open(out_prefix + "_body_model.json", "w") as f:
        json.dump(model, f, indent=2)
    return out_prefix + "_anthro_report.csv", out_prefix + "_body_model.json"


def print_report(rows, scale, window_info):
    w = window_info
    print(f"\nstatic window {w['start_s']:.2f} to {w['end_s']:.2f} s"
          + (" (auto)" if w.get("auto") else ""))
    print(f"{'measure':16s}{'side':>5s}{'tape':>8s}{'video':>8s}{'diff':>7s}{'SD':>6s}{'CV%':>6s}  flags")
    for r in rows:
        f = lambda v, d=1: f"{v:.{d}f}" if np.isfinite(v) else "-"
        print(f"{r['measure']:16s}{r['side']:>5s}{f(r['measured_cm']):>8s}{f(r['video_static_cm']):>8s}"
              f"{f(r['diff_cm']):>7s}{f(r['sd_static_cm'], 2):>6s}{f(r['cv_static_pct']):>6s}  {r['flags']}")
    s = scale.get("median_measured_over_video", np.nan)
    if np.isfinite(s):
        verdict = "OK" if scale["ok_within_3pct"] else "CHECK CAMERA CALIBRATION (square size, sync)"
        print(f"\nscale check: tape / video = {s:.3f} over {scale['n_segments']} segments -> {verdict}")


# ----------------------------------------------------------------- trials: QC and cleanup

def load_body_model(path):
    with open(path) as f:
        return json.load(f)


def usable_segments(model, include_shoulder=False):
    return [s for s in model["segments"] if s["prior_m"] is not None
            and (include_shoulder or s["group"] != "shoulder")]


def length_qc(pts, model, k_sigma=3.0, include_shoulder=True):
    """Per-frame deviation (cm) of each segment from its prior, plus a frame flag count."""
    out = {}
    nflag = None
    for s in usable_segments(model, include_shoulder):
        L = np.linalg.norm(pts[s["point_a"]] - pts[s["point_b"]], axis=1)
        dev = (L - s["prior_m"]) * 100
        key = f"{s['measure']}_{s['side']}"
        out[key + "_dev_cm"] = dev
        bad = np.abs(dev) > k_sigma * s["sigma_m"] * 100
        nflag = bad.astype(int) if nflag is None else nflag + bad
    out["n_segments_flagged"] = nflag
    return pd.DataFrame(out)


def constrain_frames(pts, model, sigma_pos_m=None, include_shoulder=False):
    """
    Move each frame's points as little as possible so segment lengths match the priors
    (soft constraint). Missing points stay missing. Returns a new points dict.
    """
    sigma_pos_m = sigma_pos_m or {"arm": 0.010, "hand": 0.004, "shoulder": 0.010}
    segs = usable_segments(model, include_shoulder)
    names = sorted({p for s in segs for p in (s["point_a"], s["point_b"])})
    grp = {}
    for s in segs:
        for p in (s["point_a"], s["point_b"]):
            grp[p] = min(grp.get(p, 1.0), sigma_pos_m[s["group"]])
    out = {k: v.copy() for k, v in pts.items()}
    F = len(next(iter(pts.values())))
    for f in range(F):
        X0 = {p: pts[p][f] for p in names if np.isfinite(pts[p][f]).all()}
        active = [s for s in segs if s["point_a"] in X0 and s["point_b"] in X0]
        if not active:
            continue
        keys = sorted({p for s in active for p in (s["point_a"], s["point_b"])})
        idx = {p: i for i, p in enumerate(keys)}
        x0 = np.concatenate([X0[p] for p in keys])
        sp = np.repeat([grp[p] for p in keys], 3)

        def r(x):
            X = x.reshape(-1, 3)
            rl = [(np.linalg.norm(X[idx[s["point_a"]]] - X[idx[s["point_b"]]]) - s["prior_m"]) / s["sigma_m"]
                  for s in active]
            return np.concatenate([(x - x0) / sp, rl])

        X = least_squares(r, x0, method="lm").x.reshape(-1, 3)
        for p in keys:
            out[p][f] = X[idx[p]]
    return out


def write_points(csv_in, pts_new, lmap, csv_out):
    """Copy the input CSV, replacing the mapped columns with the cleaned values."""
    df = pd.read_csv(csv_in)
    pat = lmap.get("xyz_pattern", "{name}_{axis}")
    scale = {"m": 1.0, "cm": 0.01, "mm": 0.001}[lmap.get("units", "m")]
    for p, X in pts_new.items():
        base = lmap["points"].get(p)
        cols = [pat.format(name=base, axis=a, AXIS=a.upper()) for a in "xyz"] if base else []
        if cols and all(c in df.columns for c in cols):
            df[cols] = X / scale
    df.to_csv(csv_out, index=False)


def write_template(path, participant="P01"):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["participant_id", "measure", "side", "value_cm", "notes"])
        w.writerow([participant, "height", "B", "", "standing height; leave blank if not measurable"])
        w.writerow([participant, "acromion_width", "B", "", ""])
        for m in SEGMENT_DEFS:
            if m in BILATERAL_ONE_VALUE:
                continue
            for s in SIDES:
                w.writerow([participant, m, s, "", ""])
