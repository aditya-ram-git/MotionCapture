"""
Step 1. Check the six-camera calibration for coordinate handedness problems,
and re-estimate the side and overhead cameras if needed.

Without a trial: checks each camera's rotation (mirror) and position against the
expected layout (front 0, 45 and 90 degrees each side, overhead looking down).

With a trial: also re-estimates each camera in "fix" from MediaPipe landmarks
triangulated by the trusted cameras (front, 45s). This is done with the labels as
given, all swapped, and both, so a camera whose own left/right labels are wrong
still gets the right position. Record the check trial with ONE ARM AT A TIME
reaching to different places: a symmetric pose looks the same mirrored.

    python check_calibration.py --config config.json --calib cameras.json
    python check_calibration.py --config config.json --calib cameras.json \
        --dir session01/2d --trial P01_check --fix --out cameras_fixed.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

import handed as H
from cams import load_calibration, save_calibration
from landmarks2d import load_2d, nanmedian


def print_layout(rows, notes):
    print(f"\n{'role':10s}{'camera':12s}{'det':>6s}{'expected':>10s}{'measured':>30s}{'aim off':>9s}  flags")
    for r in rows:
        print(f"{r['role']:10s}{r['camera']:12s}{r['det']:6.2f}{r['expected']:>10s}{r['measured']:>30s}"
              f"{r['look_off_deg']:8.0f}d  {'; '.join(r['flags']) or 'OK'}")
    for n in notes:
        print("  NOTE: " + n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--dir", help="folder with the 2D landmark CSVs")
    ap.add_argument("--trial", help="trial name used in file_pattern")
    ap.add_argument("--fix", action="store_true", help="write re-estimated cameras that were flagged")
    ap.add_argument("--force", default="", help="comma list of roles to replace even if not flagged")
    ap.add_argument("--out", help="output calibration file (with --fix)")
    a = ap.parse_args()

    cfg = json.load(open(a.config))
    conv = cfg["calibration"]["pose_convention"]
    cams, raw, info = load_calibration(a.calib, conv)
    rc = H.role_cams(cfg, cams)
    rows, notes, _ = H.layout_report(cfg, rc)
    print(f"calibration {a.calib}: {len(cams)} cameras")
    print_layout(rows, notes)
    flagged = {r["role"] for r in rows if r["flags"]}
    bad_trusted = flagged & set(cfg["trusted"])
    if bad_trusted:
        print(f"\nWARNING: trusted camera(s) {sorted(bad_trusted)} are flagged. Re-estimation relies on "
              "them, so fix those first (or change 'trusted').")
    if not a.trial:
        return

    size = tuple(cfg["calibration"].get("image_size") or (1, 1))
    datas = {}
    for role, cam in rc.items():
        path = os.path.join(a.dir, cfg["landmarks_2d"]["file_pattern"].format(trial=a.trial, cam=cam.name))
        datas[role] = load_2d(path, cfg, cam.size or size)
        if datas[role]["n_cols_found"] == 0:
            raise SystemExit(f"no landmark columns recognized in {path}; check 'landmarks_2d' in config")
    frames, rws = H.align(datas)
    tr = cfg["trusted"]
    Xp, Xh = H.reference_3d([rc[r] for r in tr], [datas[r] for r in tr], [rws[r] for r in tr], cfg)
    print(f"\ntrial {a.trial}: {len(frames)} common frames; 3D from {', '.join(tr)}: "
          f"{np.isfinite(Xp[..., 0]).mean() * 100:.0f}% of pose and "
          f"{np.isfinite(Xh[..., 0]).mean() * 100:.0f}% of hand points")

    pc = cfg["pnp"]
    upm = cfg["calibration"].get("units_per_meter", 1.0)
    force = {s.strip() for s in a.force.split(",") if s.strip()}
    replaced = []
    for role in cfg["fix"]:
        cam = rc[role]
        # how well the file's pose explains the detections, labels as given
        P = cam.project(Xp)
        d = datas[role]["pose"][rws[role]]
        e_now = nanmedian(np.linalg.norm(P - np.where(d[..., 2:] >= pc["min_conf"], d[..., :2], np.nan), axis=-1))
        res = {}
        for hyp in ("as_labeled", "swapped", "both"):
            obj, img = H.pnp_correspondences(datas[role], rws[role], Xp, Xh, hyp, pc["min_conf"], pc["max_frames"])
            res[hyp] = H.estimate_camera(cam, obj, img, pc)
        good = {k: v for k, v in res.items() if v}
        print(f"\n[{role} / {cam.name}] file pose: median pose reprojection {e_now:.1f} px")
        if not good:
            print("  could not re-estimate (too few matched landmarks)")
            continue
        for k, v in good.items():
            ang, dist = H.compare_pose(cam, v["R"], v["t"])
            print(f"  labels {k:10s}: {v['n_inliers']:5d}/{v['n_pairs']:<5d} inliers, "
                  f"median {v['median_err_px']:.1f} px; differs from file by {ang:.1f} deg, {dist / upm * 100:.1f} cm")
        best_k = max(good, key=lambda k: good[k]["n_inliers"])
        best = good[best_k]
        bc = -best["R"].T @ best["t"]
        rivals = [k for k, v in good.items() if k != best_k and v["n_inliers"] >= pc["ambiguity_ratio"] * best["n_inliers"]
                  and np.linalg.norm(-v["R"].T @ v["t"] - bc) > pc["ambiguity_distance_m"] * upm]
        # layout of the re-estimated camera
        old = (cam.R.copy(), cam.t.copy())
        cam.R, cam.t = best["R"], best["t"]
        new_row = [r for r in H.layout_report(cfg, rc)[0] if r["role"] == role][0]
        if rivals:
            print(f"  AMBIGUOUS: '{best_k}' and {rivals} fit almost equally well from different positions. "
                  "Record a check trial with one arm at a time.")
            if new_row["flags"]:
                alt = good[rivals[0]]
                cam.R, cam.t = alt["R"], alt["t"]
                alt_row = [r for r in H.layout_report(cfg, rc)[0] if r["role"] == role][0]
                if not alt_row["flags"]:
                    print(f"  using '{rivals[0]}', the solution that matches the expected layout")
                    best_k, best, new_row = rivals[0], alt, alt_row
                else:
                    cam.R, cam.t = best["R"], best["t"]
        print(f"  re-estimated ({best_k}): measured {new_row['measured']}, "
              f"{'; '.join(new_row['flags']) or 'layout OK'}")
        if best_k == "swapped":
            print("  note: this camera's MediaPipe labels are mostly swapped; run fix_labels.py")
        do_replace = (role in flagged or role in force) and not new_row["flags"]
        if a.fix and do_replace:
            replaced.append(cam.name)
            print("  -> will be replaced in the output file")
        else:
            cam.R, cam.t = old
            if role in flagged and not do_replace:
                print("  -> not replaced: the re-estimate does not pass the layout check either")

    if a.fix:
        if not a.out:
            raise SystemExit("--fix needs --out")
        save_calibration(raw, info, cams, a.out, conv, replaced)
        print(f"\nsaved {a.out} (replaced: {', '.join(replaced) or 'none'})")
        print_layout(*H.layout_report(cfg, H.role_cams(cfg, cams))[:2])


if __name__ == "__main__":
    main()
