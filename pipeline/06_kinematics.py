"""
06_kinematics.py
From a triangulated 3D CSV to reaching and hand-manipulation outcome measures.

Steps:
  1. Gap fill (linear, gaps <= 200 ms) and 4th-order zero-lag Butterworth low-pass (default 6 Hz).
  2. Speed of the end effector (hand-model wrist if available, else pose wrist), derivative via
     Savitzky-Golay.
  3. Reach segmentation: onset = last frame before peak speed where speed < 5% of peak (or an
     absolute floor); offset = first frame after the peak where speed stays < threshold >= 50 ms.
     Optionally restrict with --window start:stop (reference frames).
  4. Reach metrics: movement time, peak speed, time-to-peak (% MT), path length, straightness
     index, movement units, trunk displacement, elbow extension range, shoulder elevation.
  5. Hand metrics: thumb-index aperture, max aperture and its timing, index MCP and PIP flexion,
     thumb-index opposition angle, palm orientation.

Usage:
  python 06_kinematics.py --in session01/3d/T03.csv --fps 59.94 --side right \
        --window 400:900 --out session01/kin/T03
Writes T03_signals.csv (per frame) and T03_metrics.json (per reach).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, savgol_filter, find_peaks


# ---------------------------------------------------------------------------
# 1. Cleaning and filtering
# ---------------------------------------------------------------------------
def fill_and_filter(df, fps, cutoff=6.0, max_gap_ms=200, order=4):
    """Interpolate short gaps, low-pass filter every _X/_Y/_Z column, re-mask long gaps."""
    coord_cols = [c for c in df.columns if c[-2:] in ("_X", "_Y", "_Z")]
    out = df.copy()
    max_gap = int(round(max_gap_ms / 1000 * fps))
    b, a = butter(order, cutoff / (fps / 2), btype="low")
    for c in coord_cols:
        s = df[c]
        long_gap = s.isna() & (s.isna().groupby((~s.isna()).cumsum()).transform("size") > max_gap)
        filled = s.interpolate(limit_direction="both")
        if filled.notna().sum() > 3 * order + 1:
            filtered = filtfilt(b, a, filled.values)
            filtered[long_gap.values] = np.nan
            out[c] = filtered
        else:
            out[c] = np.nan
    return out


def xyz(df, key):
    return df[[f"{key}_X", f"{key}_Y", f"{key}_Z"]].values


def speed(P, fps, win=9):
    """Tangential speed (m/s) from position (N,3) using Savitzky-Golay first derivative."""
    V = np.column_stack([savgol_filter(P[:, i], win, 3, deriv=1, delta=1 / fps, mode="interp")
                         for i in range(3)])
    return np.linalg.norm(V, axis=1), V


def angle(a, b, c):
    """Angle at b (deg) formed by a-b-c, row-wise for (N,3) arrays."""
    u, v = a - b, c - b
    cosang = np.sum(u * v, axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cosang, -1, 1)))


# ---------------------------------------------------------------------------
# 2. Reach segmentation
# ---------------------------------------------------------------------------
def segment_reach(spd, fps, rel_thresh=0.05, abs_floor=0.03, min_still_ms=50):
    """Return (onset, peak, offset) frame indices or None."""
    if np.all(np.isnan(spd)):
        return None
    s = np.nan_to_num(spd, nan=0.0)
    peak = int(np.argmax(s))
    thr = max(rel_thresh * s[peak], abs_floor)
    onset = peak
    while onset > 0 and s[onset - 1] >= thr:
        onset -= 1
    n_still = int(round(min_still_ms / 1000 * fps))
    offset = peak
    while offset < len(s) - 1:
        offset += 1
        if np.all(s[offset:offset + n_still] < thr):
            break
    return onset, peak, offset


# ---------------------------------------------------------------------------
# 3. Reach metrics
# ---------------------------------------------------------------------------
def reach_metrics(df, fps, side, onset, peak, offset):
    end_key = f"hand{side[0].upper()}_wrist" if f"hand{side[0].upper()}_wrist_X" in df else f"pose_{side}_wrist"
    P = xyz(df, end_key)
    spd, _ = speed(P, fps)
    seg = slice(onset, offset + 1)
    path = np.nansum(np.linalg.norm(np.diff(P[seg], axis=0), axis=1))
    straight = np.linalg.norm(P[offset] - P[onset])
    mt = (offset - onset) / fps

    # movement units: speed peaks with prominence >= 10% of max speed (fewer = smoother)
    peaks, _ = find_peaks(np.nan_to_num(spd[seg]), prominence=0.10 * np.nanmax(spd[seg]))

    # trunk compensation: displacement of the shoulder midpoint projected on the reach direction
    sh_mid = 0.5 * (xyz(df, "pose_left_shoulder") + xyz(df, "pose_right_shoulder"))
    reach_dir = (P[offset] - P[onset]) / (straight + 1e-9)
    trunk_disp = float(np.dot(sh_mid[offset] - sh_mid[onset], reach_dir))
    trunk_disp_total = float(np.linalg.norm(sh_mid[offset] - sh_mid[onset]))

    # joint angles from the pose model
    sh, el, wr = (xyz(df, f"pose_{side}_{j}") for j in ("shoulder", "elbow", "wrist"))
    hip = xyz(df, f"pose_{side}_hip")
    elbow_ang = angle(sh, el, wr)                       # 180 = full extension
    shoulder_elev = angle(el, sh, hip)                  # angle between upper arm and trunk line

    return {
        "end_effector": end_key,
        "onset_frame": int(onset), "peak_frame": int(peak), "offset_frame": int(offset),
        "movement_time_s": round(mt, 3),
        "peak_speed_m_s": round(float(np.nanmax(spd[seg])), 3),
        "time_to_peak_pct": round(100 * (peak - onset) / max(offset - onset, 1), 1),
        "path_length_m": round(float(path), 4),
        "straight_line_m": round(float(straight), 4),
        "straightness_index": round(float(path / (straight + 1e-9)), 3),
        "movement_units": int(len(peaks)),
        "trunk_displacement_along_reach_m": round(trunk_disp, 4),
        "trunk_displacement_total_m": round(trunk_disp_total, 4),
        "elbow_angle_onset_deg": round(float(elbow_ang[onset]), 1),
        "elbow_angle_offset_deg": round(float(elbow_ang[offset]), 1),
        "elbow_extension_range_deg": round(float(elbow_ang[offset] - elbow_ang[onset]), 1),
        "shoulder_elevation_offset_deg": round(float(shoulder_elev[offset]), 1),
    }


# ---------------------------------------------------------------------------
# 4. Hand manipulation metrics
# ---------------------------------------------------------------------------
def hand_signals(df, side):
    h = f"hand{side[0].upper()}"
    if f"{h}_wrist_X" not in df:
        return None
    g = lambda n: xyz(df, f"{h}_{n}")
    aperture = np.linalg.norm(g("thumb_tip") - g("index_tip"), axis=1)
    index_mcp_flex = 180 - angle(g("wrist"), g("index_mcp"), g("index_pip"))     # 0 = straight
    index_pip_flex = 180 - angle(g("index_mcp"), g("index_pip"), g("index_dip"))
    middle_mcp_flex = 180 - angle(g("wrist"), g("middle_mcp"), g("middle_pip"))
    thumb_opp = angle(g("thumb_tip"), g("wrist"), g("index_tip"))               # thumb-index divergence at wrist
    # palm normal: (index_mcp - wrist) x (pinky_mcp - wrist); Z component tells palm up/down in world
    n = np.cross(g("index_mcp") - g("wrist"), g("pinky_mcp") - g("wrist"))
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
    return pd.DataFrame({
        f"{h}_aperture_m": aperture,
        f"{h}_index_mcp_flex_deg": index_mcp_flex,
        f"{h}_index_pip_flex_deg": index_pip_flex,
        f"{h}_middle_mcp_flex_deg": middle_mcp_flex,
        f"{h}_thumb_index_angle_deg": thumb_opp,
        f"{h}_palm_normal_Z": n[:, 2],
    })


def hand_metrics(sig, side, onset, peak, offset, fps):
    h = f"hand{side[0].upper()}"
    if sig is None:
        return {}
    seg = slice(onset, offset + 1)
    ap = sig[f"{h}_aperture_m"].values
    if np.all(np.isnan(ap[seg])):
        return {"hand_valid": False}
    i_max = onset + int(np.nanargmax(ap[seg]))
    mt = max(offset - onset, 1)
    return {
        "hand_valid": True,
        "max_aperture_m": round(float(ap[i_max]), 4),
        "time_of_max_aperture_pct_mt": round(100 * (i_max - onset) / mt, 1),
        "aperture_at_offset_m": round(float(ap[offset]), 4),
        "closure_time_s": round((offset - i_max) / fps, 3),  # from max aperture to reach offset
        "index_mcp_flex_offset_deg": round(float(sig[f"{h}_index_mcp_flex_deg"].values[offset]), 1),
        "index_pip_flex_offset_deg": round(float(sig[f"{h}_index_pip_flex_deg"].values[offset]), 1),
        "index_mcp_flex_range_deg": round(float(np.nanmax(sig[f"{h}_index_mcp_flex_deg"].values[seg])
                                                - np.nanmin(sig[f"{h}_index_mcp_flex_deg"].values[seg])), 1),
        "palm_normal_Z_offset": round(float(sig[f"{h}_palm_normal_Z"].values[offset]), 3),
    }


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--side", choices=["left", "right"], required=True, help="reaching arm")
    ap.add_argument("--window", default=None, help="start:stop reference frames containing ONE reach")
    ap.add_argument("--cutoff", type=float, default=6.0)
    ap.add_argument("--out", required=True, help="output prefix, e.g. session01/kin/T03")
    args = ap.parse_args()

    df = pd.read_csv(args.inp)
    if args.window:
        lo, hi = (int(v) for v in args.window.split(":"))
        df = df[(df["frame"] >= lo) & (df["frame"] < hi)].reset_index(drop=True)
    df = fill_and_filter(df, args.fps, cutoff=args.cutoff)

    side = args.side
    end_key = f"hand{side[0].upper()}_wrist" if f"hand{side[0].upper()}_wrist_X" in df else f"pose_{side}_wrist"
    spd, V = speed(xyz(df, end_key), args.fps)
    seg = segment_reach(spd, args.fps)
    if seg is None:
        raise SystemExit("No valid end-effector trajectory in this window.")
    onset, peak, offset = seg

    hsig = hand_signals(df, side)
    signals = pd.DataFrame({"frame": df["frame"], "speed_m_s": spd,
                            "vx": V[:, 0], "vy": V[:, 1], "vz": V[:, 2]})
    if hsig is not None:
        signals = pd.concat([signals, hsig], axis=1)

    metrics = {"trial": Path(args.inp).stem, "side": side, "fps": args.fps,
               "window": args.window, "filter_cutoff_hz": args.cutoff}
    metrics.update(reach_metrics(df, args.fps, side, onset, peak, offset))
    metrics.update(hand_metrics(hsig, side, onset, peak, offset, args.fps))
    metrics = {k: v for k, v in metrics.items() if v is not None}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    signals.to_csv(f"{args.out}_signals.csv", index=False)
    with open(f"{args.out}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
