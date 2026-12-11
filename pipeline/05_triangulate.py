"""
05_triangulate.py
Combine the per-camera 2D landmark CSVs of a trial into one 3D CSV (meters, world frame).

Usage:
  python 05_triangulate.py --cameras calib/cameras.json --sync session01/sync.json \
        --landmarks cam1=session01/landmarks/T03_cam1.csv cam2=session01/landmarks/T03_cam2.csv \
                    cam3=session01/landmarks/T03_cam3.csv \
        --out session01/3d/T03.csv

For every reference-timeline frame and every landmark:
  - keep cameras whose 2D confidence >= --min-conf
  - undistort to normalized coordinates, weighted DLT triangulation
  - compute reprojection error; if it exceeds --max-reproj and >= 3 cameras contributed,
    drop the worst camera and retry once
Output columns per landmark: <name>_X, _Y, _Z (m), _ncam, _err (px). NaN when < 2 cameras.
"""
import argparse
import json

import numpy as np
import pandas as pd

from common import load_camera_set, landmark_keys, triangulate_point, reprojection_error


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--sync", required=True)
    ap.add_argument("--landmarks", nargs="+", required=True, help="name=csv ...")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--max-reproj", type=float, default=12.0, help="pixels")
    args = ap.parse_args()

    cams = {c.name: c for c in load_camera_set(args.cameras)}
    with open(args.sync) as f:
        sync = json.load(f)
    offsets = sync["offset_frames"]

    # Load per-camera CSVs and re-index them onto the reference timeline
    dfs = {}
    for it in args.landmarks:
        name, path = it.split("=", 1)
        df = pd.read_csv(path)
        df = df.assign(ref_frame=df["frame"] + offsets[name])
        dfs[name] = df.set_index("ref_frame")
    names = list(dfs)
    common = sorted(set.intersection(*[set(d.index) for d in dfs.values()]))
    print(f"{len(common)} frames common to {names}")

    keys = landmark_keys()
    out_cols = ["frame"]
    for k in keys:
        out_cols += [f"{k}_X", f"{k}_Y", f"{k}_Z", f"{k}_ncam", f"{k}_err"]

    rows = []
    for f in common:
        row = [f]
        for k in keys:
            obs_cams, pts_px, conf = [], [], []
            for n in names:
                r = dfs[n].loc[f]
                c = r[f"{k}_c"]
                x, y = r[f"{k}_x"], r[f"{k}_y"]
                if c >= args.min_conf and np.isfinite(x) and np.isfinite(y):
                    obs_cams.append(cams[n])
                    pts_px.append(np.array([x, y]))
                    conf.append(c)
            if len(obs_cams) < 2:
                row += [np.nan, np.nan, np.nan, len(obs_cams), np.nan]
                continue
            pts_norm = np.array([cam.undistort_normalized(p.reshape(1, 2))[0] for cam, p in zip(obs_cams, pts_px)])
            X = triangulate_point(obs_cams, pts_norm, np.array(conf))
            err, per_cam = reprojection_error(obs_cams, pts_px, X)
            if err > args.max_reproj and len(obs_cams) >= 3:
                worst = int(np.argmax(per_cam))
                keep = [i for i in range(len(obs_cams)) if i != worst]
                obs_cams = [obs_cams[i] for i in keep]
                pts_px = [pts_px[i] for i in keep]
                pts_norm = pts_norm[keep]
                conf = [conf[i] for i in keep]
                X = triangulate_point(obs_cams, pts_norm, np.array(conf))
                err, _ = reprojection_error(obs_cams, pts_px, X)
            if err > args.max_reproj:
                row += [np.nan, np.nan, np.nan, len(obs_cams), err]
            else:
                row += [X[0], X[1], X[2], len(obs_cams), err]
        rows.append(row)

    out = pd.DataFrame(rows, columns=out_cols)
    out.to_csv(args.out, index=False)

    # Summary QC
    for k in ["pose_left_wrist", "pose_right_wrist", "handL_index_tip", "handR_index_tip"]:
        valid = out[f"{k}_X"].notna().mean() * 100
        err = out[f"{k}_err"].median()
        print(f"{k:22s} valid {valid:5.1f}%   median reproj {err:.2f} px")
    print("saved", args.out)


if __name__ == "__main__":
    main()
