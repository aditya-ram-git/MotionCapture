"""
charuco_cube.py
Camera-only accuracy check with a small and a large ChArUco cube.

Each cube face carries a small ChArUco board (make_targets.py prints them). The
corners are detected automatically in every camera, triangulated with the
calibration in cameras.json, and compared with their known positions:

  face scale       similarity fit of each face's triangulated corners to the printed
                   face board. 1.000 = the calibration's metric scale is right.
                   Depends only on the print, not on how carefully it was glued.
  face residual    how far the triangulated corners sit from a perfect face board
                   after that fit (mm): local 3D accuracy.
  cube scale       the same fit over all faces seen together, against the whole cube
                   model. Longer distances (up to the cube edge) make it more precise,
                   but it also absorbs gluing errors, so it is reported separately.

Two cube sizes test the scale at two lengths; both should give 1.00. This check
involves no hand and no MediaPipe, so it separates camera error from landmark
error. Compare with anthropometrics/cube_check.py (pinch method, whole chain).

Recording (all cameras, sync clap first): hold or set each cube at 5 to 8 places
across the task space for 2 to 3 s, turning it so different faces face different
cameras. The small cube is usually seen only by the close-up cameras.

    python charuco_cube.py --config calib_config.json --cameras calib/S01/cameras.json \
        --videos cam1=cubes_cam1.MP4 ... cam6=cubes_cam6.MP4 --sync calib/S01/cubes_sync.json \
        --out calib/S01/cube_check

Outputs <out>_faces.csv (one row per face per frame), <out>_cubes.csv (whole-cube fits)
and <out>_summary.json.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from calib_common import (Cube, iter_frames, load_cameras, load_config, load_sync, parse_pairs, triangulate,
                          video_info)


def similarity_fit(model, data):
    """Umeyama: data ~ s R model + t. Returns s, R, t, residuals (data units)."""
    mu_m, mu_d = model.mean(0), data.mean(0)
    M, Dd = model - mu_m, data - mu_d
    U, S, Vt = np.linalg.svd(Dd.T @ M / len(model))
    E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ E @ Vt
    s = np.trace(np.diag(S) @ E) / (np.sum(M ** 2) / len(model))
    t = mu_d - s * R @ mu_m
    res = np.linalg.norm(data - (s * model @ R.T + t), axis=1)
    return s, R, t, res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="calib_config.json")
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--videos", nargs="+", required=True, help="cam=video ...")
    ap.add_argument("--sync", default=None)
    ap.add_argument("--cubes", nargs="*", default=None, help="cube names to check (default: all in the config)")
    ap.add_argument("--step", type=int, default=3, help="sample every Nth reference frame")
    ap.add_argument("--frames", default=None, help="optional start:stop on the reference timeline")
    ap.add_argument("--max-reproj-px", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = load_config(a.config)
    cubes = [Cube(c) for c in cfg["cubes"] if a.cubes is None or c["name"] in a.cubes]
    cams, _, _ = load_cameras(a.cameras)
    videos = parse_pairs(a.videos)
    names = [n for n in videos if n in cams]
    offsets = load_sync(a.sync, names)
    n_ref = max(video_info(videos[n])["n_frames"] + offsets[n] for n in names)
    lo, hi = (int(v) for v in a.frames.split(":")) if a.frames else (0, n_ref)
    sample = set(range(lo, hi, a.step))

    # detection: one marker pass per dictionary, then every face of every cube
    detectors = {}
    for cube in cubes:
        key = id(cube.dict)
        detectors.setdefault(key, (cv2.aruco.ArucoDetector(cube.dict), []))[1].append(cube)
    obs = {}   # (cube, frame, face, corner_id) -> [(cam, uv)]
    n_det = {(c.name, n): 0 for c in cubes for n in names}
    print("detecting cube faces:")
    for n in names:
        info = video_info(videos[n])
        wanted = {r - offsets[n] for r in sample if 0 <= r - offsets[n] < info["n_frames"]}
        for idx, frame in iter_frames(videos[n], wanted=wanted):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            f = idx + offsets[n]
            for ad, cube_list in detectors.values():
                mc, mi, _ = ad.detectMarkers(gray)
                if mi is None:
                    continue
                for cube in cube_list:
                    for face, (ids, uv) in cube.detect(gray, mc, mi).items():
                        n_det[(cube.name, n)] += 1
                        for cid, p in zip(ids, uv):
                            obs.setdefault((cube.name, f, face, int(cid)), []).append((n, p))
        print(f"  {n}: " + ", ".join(f"{c.name} faces {n_det[(c.name, n)]}" for c in cubes))

    face_rows, cube_rows = [], []
    for cube in cubes:
        frames = sorted({k[1] for k in obs if k[0] == cube.name})
        for f in frames:
            all_model, all_data = [], []
            for face in cube.faces:
                P_face, P_cube = cube.corner_model(face)
                model, data, ncam = [], [], []
                for cid in range(cube.n_corners):
                    o = obs.get((cube.name, f, face, cid), [])
                    if len(o) < 2:
                        continue
                    cl = [cams[n] for n, _ in o]
                    X = triangulate(cl, [p for _, p in o])
                    # reject corners whose reprojection is poor in any camera
                    rep = [np.linalg.norm(cv2.projectPoints(X.reshape(1, 1, 3), cv2.Rodrigues(c["R"])[0],
                                                            c["t"], c["K"], c["dist"])[0].ravel() - p)
                           for c, (_, p) in zip(cl, o)]
                    if max(rep) > a.max_reproj_px:
                        continue
                    model.append(P_face[cid])
                    data.append(X)
                    ncam.append(len(o))
                    all_model.append(P_cube[cid])
                    all_data.append(X)
                if len(model) < 3:
                    continue
                s, _, _, res = similarity_fit(np.array(model), np.array(data))
                c = np.mean(data, axis=0)
                face_rows.append({"cube": cube.name, "frame": f, "face": face, "n_corners": len(model),
                                  "mean_cameras": float(np.mean(ncam)), "scale": s,
                                  "residual_mm": float(np.sqrt(np.mean(res ** 2)) * 1000),
                                  "x_m": c[0], "y_m": c[1], "z_m": c[2]})
            faces_seen = {r["face"] for r in face_rows if r["cube"] == cube.name and r["frame"] == f}
            if len(faces_seen) >= 2 and len(all_model) >= 6:
                s, _, t, res = similarity_fit(np.array(all_model), np.array(all_data))
                cube_rows.append({"cube": cube.name, "frame": f, "faces": "+".join(sorted(faces_seen)),
                                  "n_corners": len(all_model), "scale": s,
                                  "residual_mm": float(np.sqrt(np.mean(res ** 2)) * 1000),
                                  "x_m": t[0], "y_m": t[1], "z_m": t[2]})

    fdf, cdf = pd.DataFrame(face_rows), pd.DataFrame(cube_rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fdf.to_csv(a.out + "_faces.csv", index=False, float_format="%.5f")
    cdf.to_csv(a.out + "_cubes.csv", index=False, float_format="%.5f")

    acc = cfg.get("acceptance", {})
    tol, rlim = acc.get("cube_scale_tolerance_pct", 1.0), acc.get("cube_face_residual_mm", 1.0)
    summary, ok = {}, True
    print(f"\n{'cube':7s}{'level':6s}{'n':>6s}{'scale median':>14s}{'IQR':>16s}{'resid mm':>10s}")
    for cube in cubes:
        summary[cube.name] = {"edge_m": cube.edge}
        for level, df in (("face", fdf), ("cube", cdf)):
            d = df[df["cube"] == cube.name] if len(df) else df
            if not len(d):
                print(f"{cube.name:7s}{level:6s}{0:6d}   not enough views (need 2+ cameras on the same face)")
                if level == "face":
                    ok = False
                continue
            q1, med, q3 = np.percentile(d["scale"], [25, 50, 75])
            r = float(np.median(d["residual_mm"]))
            summary[cube.name][level] = {"n": int(len(d)), "scale_median": float(med), "scale_q1": float(q1),
                                         "scale_q3": float(q3), "residual_mm_median": r,
                                         "scale_error_pct": float((med - 1) * 100)}
            print(f"{cube.name:7s}{level:6s}{len(d):6d}{med:14.4f}{q1:8.4f}-{q3:.4f}{r:10.2f}")
            if level == "face":
                ok &= abs(med - 1) * 100 <= tol and r <= rlim
    summary["pass"] = bool(ok)
    json.dump(summary, open(a.out + "_summary.json", "w"), indent=2)
    print(f"\nRESULT: {'PASS' if ok else 'CHECK'} (every cube: face scale within {tol}% of 1.00, "
          f"face residual under {rlim} mm)")
    print("A scale off by the same amount for both cubes points to the board square size in the calibration.")
    print(f"saved {a.out}_faces.csv, {a.out}_cubes.csv, {a.out}_summary.json")


if __name__ == "__main__":
    main()
