"""
Step 2. Correct MediaPipe left/right labels in the side and overhead cameras.

For each frame and each body group (face, arms, legs, hands), the left and right
3D points triangulated by the trusted cameras are projected into the camera, and
each detection takes the side it actually sits on. When geometry cannot decide
(sides overlap in the image or detections are far off), the previous frames
decide; if that fails the group is dropped for that frame (or kept, see config),
so a wrong side never reaches triangulation. Duplicate hands are removed.

Run on the corrected calibration from check_calibration.py. Writes a full set of
six CSVs (trusted cameras copied unchanged) in the same format, ready for your
triangulation step, plus a log.

    python fix_labels.py --config config.json --calib cameras_fixed.json \
        --dir session01/2d --trials P01_T01 P01_T02 --out-dir session01/2d_fixed
    add --check-trusted to also check each trusted camera against the other two
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import handed as H
from cams import load_calibration
from landmarks2d import load_2d, save_2d


def summarize(log, role):
    df = pd.DataFrame(log, columns=["frame_idx", "group", "decision", "ratio"])
    df["base"] = df["decision"].str.split("+").str[0]
    out = []
    for g, d in df.groupby("group", sort=False):
        n = (d.base != "no_detection").sum()
        pct = lambda m: 100 * m.sum() / n if n else 0.0
        out.append({"camera_role": role, "group": g, "frames_with_detections": int(n),
                    "kept_pct": pct(d.base.isin(["kept", "kept_temporal", "overlap_kept"])),
                    "swapped_pct": pct(d.base.str.startswith("swapped")),
                    "uncertain_pct": pct(d.base == "uncertain"),
                    "duplicates_removed": int(d.decision.str.contains("duplicate").sum()),
                    "ghost_hands_dropped": int(d.decision.str.contains("dropped").sum())})
    return df, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--trials", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-trusted", action="store_true")
    a = ap.parse_args()

    cfg = json.load(open(a.config))
    cams, _, _ = load_calibration(a.calib, cfg["calibration"]["pose_convention"])
    rc = H.role_cams(cfg, cams)
    rows, notes, _ = H.layout_report(cfg, rc)
    bad = [r["role"] for r in rows if r["flags"]]
    if bad:
        print(f"WARNING: calibration flags on {bad}; run check_calibration.py first.")
    os.makedirs(a.out_dir, exist_ok=True)
    pat = cfg["landmarks_2d"]["file_pattern"]
    size = tuple(cfg["calibration"].get("image_size") or (1, 1))
    tr = cfg["trusted"]
    all_summary = []

    for trial in a.trials:
        datas = {role: load_2d(os.path.join(a.dir, pat.format(trial=trial, cam=cam.name)), cfg, cam.size or size)
                 for role, cam in rc.items()}
        frames, rws = H.align(datas)
        print(f"\n{trial}: {len(frames)} common frames")
        jobs = [(role, tr) for role in cfg["fix"]]
        if a.check_trusted:
            jobs += [(role, [r for r in tr if r != role]) for role in tr]
        logs = []
        ref_cache = {}
        for role, refs in jobs:
            key = tuple(refs)
            if key not in ref_cache:
                ref_cache[key] = H.reference_3d([rc[r] for r in refs], [datas[r] for r in refs],
                                                [rws[r] for r in refs], cfg)
            Xp, Xh = ref_cache[key]
            pose, hands, log = H.fix_camera(rc[role], datas[role], rws[role], Xp, Xh, cfg["labels"])
            datas[role] = dict(datas[role], pose=pose, hands=hands)
            df, summ = summarize(log, role)
            df.insert(0, "camera_role", role)
            df["frame"] = frames[df["frame_idx"].to_numpy()]
            logs.append(df.drop(columns=["base", "frame_idx"]))
            for s in summ:
                s["trial"] = trial
                all_summary.append(s)
                print(f"  {role:9s} {s['group']:6s} kept {s['kept_pct']:5.1f}%  swapped {s['swapped_pct']:5.1f}%  "
                      f"uncertain {s['uncertain_pct']:5.1f}%  dup {s['duplicates_removed']:3d}  "
                      f"ghost {s['ghost_hands_dropped']:3d}")
        for role, cam in rc.items():
            save_2d(datas[role], os.path.join(a.out_dir, pat.format(trial=trial, cam=cam.name)),
                    cfg, cam.size or size)
        pd.concat(logs).to_csv(os.path.join(a.out_dir, f"{trial}_label_log.csv"), index=False,
                               float_format="%.3f")
    pd.DataFrame(all_summary).to_csv(os.path.join(a.out_dir, "label_summary.csv"), index=False,
                                     float_format="%.1f")
    print(f"\nsaved corrected CSVs, per-trial logs and label_summary.csv in {a.out_dir}")


if __name__ == "__main__":
    main()
