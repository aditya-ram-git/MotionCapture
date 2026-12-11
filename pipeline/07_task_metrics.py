"""
07_task_metrics.py
Task-specific outcome measures for one session, driven by the events file you annotate
after recording (see events.csv format in the procedure document).

events.csv columns:
  trial, task, hand, target, start_frame, stop_frame
    task   : reach | dyn | inhand | jar
    hand   : left | right | both
    target : reach target ID (R1..R7) for reach; object ID for inhand; blank otherwise
    frames : reference-camera frames (from the preview video of the reference camera)

Usage:
  python 07_task_metrics.py --session session01 --events session01/events.csv \
        --targets targets.csv --fps 59.94 --jar-xyz 0.0 0.30 0.05
Reads session01/3d/<trial>.csv, writes session01/kin/<trial>_<task>_metrics.json and a
session-level summary table session01/kin/summary.csv.

Procedures:
  reach  : 06_kinematics reach + hand metrics, plus endpoint error against the measured
           target position, reach direction angle, and per-target aggregation
  inhand : fingertip activity (sum of fingertip speeds relative to the wrist), thumb-index
           rotation angle range, number of rotation cycles, wrist stability
  jar    : per-hand activity, role assignment (stabilizer vs manipulator), lid-turn count
           from the manipulating hand's rotation about the jar axis, phase durations
  dyn    : posture check only (elbow angle, forearm orientation) at the moment of the
           dynamometer reading, so posture can be a covariate for grip strength
"""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

kin = importlib.import_module("06_kinematics")
xyz, angle, speed = kin.xyz, kin.angle, kin.speed

FINGERTIPS = ["thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"]


def hand_prefix(hand):
    return "handL" if hand == "left" else "handR"


# ---------------------------------------------------------------------------
# Reaching
# ---------------------------------------------------------------------------
def reach_task(df, fps, hand, target_xyz):
    spd, _ = speed(xyz(df, f"{hand_prefix(hand)}_wrist" if f"{hand_prefix(hand)}_wrist_X" in df
                       else f"pose_{hand}_wrist"), fps)
    seg = kin.segment_reach(spd, fps)
    if seg is None:
        return {"valid": False}
    onset, peak, offset = seg
    m = kin.reach_metrics(df, fps, hand, onset, peak, offset)
    hs = kin.hand_signals(df, hand)
    m.update(kin.hand_metrics(hs, hand, onset, peak, offset, fps))
    # endpoint accuracy against the measured target position
    tip_key = f"{hand_prefix(hand)}_index_tip"
    if target_xyz is not None and f"{tip_key}_X" in df:
        tip = xyz(df, tip_key)[offset]
        if np.all(np.isfinite(tip)):
            m["endpoint_error_m"] = round(float(np.linalg.norm(tip - target_xyz)), 4)
            m["endpoint_error_xy_m"] = round(float(np.linalg.norm((tip - target_xyz)[:2])), 4)
    # reach direction in the table plane (deg, 0 = +X i.e. toward the child's right, 90 = +Y forward)
    P = xyz(df, m["end_effector"])
    d = P[offset] - P[onset]
    m["reach_direction_deg"] = round(float(np.degrees(np.arctan2(d[1], d[0]))), 1)
    m["reach_elevation_m"] = round(float(d[2]), 4)
    m["valid"] = True
    return m


# ---------------------------------------------------------------------------
# In-hand manipulation
# ---------------------------------------------------------------------------
def inhand_task(df, fps, hand):
    h = hand_prefix(hand)
    if f"{h}_wrist_X" not in df:
        return {"valid": False}
    wrist = xyz(df, f"{h}_wrist")
    n = len(df)
    # fingertip speed relative to the wrist: how much the fingers move, independent of arm motion
    rel_speed = np.zeros(n)
    for tip in FINGERTIPS:
        s, _ = speed(xyz(df, f"{h}_{tip}") - wrist, fps)
        rel_speed += np.nan_to_num(s)
    # thumb-index vector angle in the hand plane: rotation of a held object shows up here
    g = lambda nm: xyz(df, f"{h}_{nm}")
    palm_x = g("index_mcp") - g("wrist")
    palm_x /= (np.linalg.norm(palm_x, axis=1, keepdims=True) + 1e-9)
    nrm = np.cross(palm_x, g("pinky_mcp") - g("wrist"))
    nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9)
    palm_y = np.cross(nrm, palm_x)
    v = g("index_tip") - g("thumb_tip")
    rot = np.degrees(np.arctan2(np.sum(v * palm_y, axis=1), np.sum(v * palm_x, axis=1)))
    rot = np.unwrap(np.radians(rot))
    rot = np.degrees(rot - np.nanmean(rot))
    # rotation cycles: peaks of the rotation signal with at least 20 deg prominence
    peaks, _ = find_peaks(np.nan_to_num(rot), prominence=20)
    wrist_spd, _ = speed(wrist, fps)
    aperture = np.linalg.norm(g("thumb_tip") - g("index_tip"), axis=1)
    valid = np.isfinite(aperture).mean()
    return {
        "valid": bool(valid > 0.5),
        "hand_valid_fraction": round(float(valid), 3),
        "duration_s": round(n / fps, 3),
        "fingertip_activity_m": round(float(np.nansum(rel_speed) / fps), 4),   # total fingertip path rel. to wrist
        "fingertip_activity_mean_m_s": round(float(np.nanmean(rel_speed)), 4),
        "thumb_index_rotation_range_deg": round(float(np.nanmax(rot) - np.nanmin(rot)), 1),
        "rotation_cycles": int(len(peaks)),
        "rotation_rate_hz": round(len(peaks) / (n / fps), 3),
        "wrist_mean_speed_m_s": round(float(np.nanmean(wrist_spd)), 4),        # low = stable wrist
        "aperture_mean_m": round(float(np.nanmean(aperture)), 4),
        "aperture_sd_m": round(float(np.nanstd(aperture)), 4),
    }


# ---------------------------------------------------------------------------
# Bilateral jar task
# ---------------------------------------------------------------------------
def jar_task(df, fps, jar_xyz, r_hand=0.12, active_thr=0.05):
    out = {}
    jar = np.asarray(jar_xyz, float)
    hand_stats = {}
    for hand in ("left", "right"):
        h = hand_prefix(hand)
        key = f"{h}_wrist" if f"{h}_wrist_X" in df else f"pose_{hand}_wrist"
        P = xyz(df, key)
        spd, _ = speed(P, fps)
        dist = np.linalg.norm(P - jar, axis=1)
        near = dist < r_hand + 0.10
        active = (spd > active_thr) & near
        # rotation of the hand about the jar's vertical axis: angle of (wrist - jar) in the table plane
        rel = P - jar
        ang = np.unwrap(np.arctan2(rel[:, 1], rel[:, 0]))
        ang_rate = np.gradient(ang) * fps  # rad/s
        turning = near & (np.abs(ang_rate) > np.radians(60))
        hand_stats[hand] = {
            "time_near_jar_s": round(float(near.sum() / fps), 3),
            "time_active_near_jar_s": round(float(active.sum() / fps), 3),
            "mean_speed_near_jar_m_s": round(float(np.nanmean(spd[near])) if near.any() else 0.0, 4),
            "turning_time_s": round(float(turning.sum() / fps), 3),
            "cumulative_rotation_deg": round(float(np.degrees(np.nansum(np.abs(ang_rate[turning])) / fps)), 1),
        }
        out[f"{hand}"] = hand_stats[hand]
        out[f"_{hand}_active"] = active
        out[f"_{hand}_turning"] = turning
    # role assignment: the hand that rotates more is the manipulator, the other the stabilizer
    l, r = hand_stats["left"], hand_stats["right"]
    manip = "right" if r["cumulative_rotation_deg"] >= l["cumulative_rotation_deg"] else "left"
    stab = "left" if manip == "right" else "right"
    out["manipulating_hand"] = manip
    out["stabilizing_hand"] = stab
    out["lid_turns"] = round(hand_stats[manip]["cumulative_rotation_deg"] / 360.0, 2)
    both = out["_left_active"] & out["_right_active"]
    either = out["_left_active"] | out["_right_active"]
    out["simultaneous_use_fraction"] = round(float(both.sum() / max(either.sum(), 1)), 3)
    out["asymmetry_index"] = round(float((r["time_active_near_jar_s"] - l["time_active_near_jar_s"]) /
                                         max(r["time_active_near_jar_s"] + l["time_active_near_jar_s"], 1e-6)), 3)
    out["total_duration_s"] = round(len(df) / fps, 3)
    for k in list(out):
        if k.startswith("_"):
            del out[k]
    return out


# ---------------------------------------------------------------------------
# Dynamometer posture
# ---------------------------------------------------------------------------
def dyn_task(df, fps, hand):
    sh, el, wr = (xyz(df, f"pose_{hand}_{j}") for j in ("shoulder", "elbow", "wrist"))
    hip = xyz(df, f"pose_{hand}_hip")
    elbow = angle(sh, el, wr)
    shoulder = angle(el, sh, hip)
    forearm = wr - el
    forearm_pitch = np.degrees(np.arctan2(forearm[:, 2], np.linalg.norm(forearm[:, :2], axis=1)))
    mid = len(df) // 2
    w = slice(max(0, mid - int(fps)), mid + int(fps))
    return {
        "elbow_angle_deg": round(float(np.nanmedian(elbow[w])), 1),
        "shoulder_adduction_deg": round(float(np.nanmedian(shoulder[w])), 1),
        "forearm_pitch_deg": round(float(np.nanmedian(forearm_pitch[w])), 1),   # 0 = horizontal
        "posture_ok": bool(80 <= np.nanmedian(elbow[w]) <= 100 and np.nanmedian(shoulder[w]) <= 20),
    }


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--targets", default=None, help="csv: target,X,Y,Z (m, table frame)")
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--jar-xyz", nargs=3, type=float, default=None, help="jar center in table frame (m)")
    ap.add_argument("--cutoff", type=float, default=6.0)
    args = ap.parse_args()

    events = pd.read_csv(args.events)
    targets = {}
    if args.targets:
        t = pd.read_csv(args.targets)
        targets = {r["target"]: np.array([r["X"], r["Y"], r["Z"]]) for _, r in t.iterrows()}

    kin_dir = Path(args.session) / "kin"
    kin_dir.mkdir(exist_ok=True)
    cache = {}
    summary = []
    for _, ev in events.iterrows():
        trial = str(ev["trial"])
        if trial not in cache:
            cache[trial] = pd.read_csv(Path(args.session) / "3d" / f"{trial}.csv")
        df = cache[trial]
        df = df[(df["frame"] >= ev["start_frame"]) & (df["frame"] < ev["stop_frame"])].reset_index(drop=True)
        cutoff = args.cutoff if ev["task"] in ("reach", "dyn", "jar") else max(args.cutoff, 10.0)
        df = kin.fill_and_filter(df, args.fps, cutoff=cutoff)
        task, hand = ev["task"], str(ev.get("hand", "right"))
        tgt = str(ev.get("target", "")) if pd.notna(ev.get("target", np.nan)) else ""
        if task == "reach":
            m = reach_task(df, args.fps, hand, targets.get(tgt))
        elif task == "inhand":
            m = inhand_task(df, args.fps, hand)
        elif task == "jar":
            if args.jar_xyz is None:
                raise SystemExit("--jar-xyz required for jar events")
            m = jar_task(df, args.fps, args.jar_xyz)
        elif task == "dyn":
            m = dyn_task(df, args.fps, hand)
        else:
            continue
        m = {"trial": trial, "task": task, "hand": hand, "target": tgt,
             "start_frame": int(ev["start_frame"]), "stop_frame": int(ev["stop_frame"]), **m}
        with open(kin_dir / f"{trial}_{task}_{tgt or hand}_metrics.json", "w") as f:
            json.dump(m, f, indent=2, default=str)
        flat = {k: v for k, v in m.items() if not isinstance(v, dict)}
        for k, v in m.items():
            if isinstance(v, dict):
                flat.update({f"{k}_{kk}": vv for kk, vv in v.items()})
        summary.append(flat)
        print(trial, task, hand, tgt, "done")
    pd.DataFrame(summary).to_csv(kin_dir / "summary.csv", index=False)
    print("wrote", kin_dir / "summary.csv")


if __name__ == "__main__":
    main()
