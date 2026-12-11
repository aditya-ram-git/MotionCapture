"""
calibrate_intrinsic.py
Per-camera intrinsic calibration (focal length, principal point, lens distortion)
from a video of the ChArUco board. Once per camera, and again only if resolution,
lens mode, frame rate or firmware changes.

    python calibrate_intrinsic.py --config calib_config.json \
        --video calib/intrinsic/cam1.MP4 --name cam1 --out calib/cam1_intrinsics.json

Recording: one camera at a time, at the study settings (1080p, 60 fps, Linear lens,
HyperSmooth off). Move the board slowly through the center, the four corners and
the edges of the image, tilted about 30 degrees in several directions, near and
far; pause about 1 s at each position. 60 to 90 s. ChArUco is detected even when
part of the board is outside the image, so push it into the corners.

Accept when: RMS below 0.5 px at 1080p, at least 30 views, no empty cell in the
printed 4x4 coverage grid. An empty cell means the board never reached that part
of the image: re-record.

Output JSON: name, K (3x3), dist (k1 k2 p1 p2 k3), image_size, rms, n_views.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from calib_common import detect_board, iter_frames, load_config, make_board, make_detector, video_info


def coverage(img_list, size, grid=4):
    w, h = size
    counts = np.zeros((grid, grid), int)
    for img in img_list:
        gx = np.clip((img[:, 0] / w * grid).astype(int), 0, grid - 1)
        gy = np.clip((img[:, 1] / h * grid).astype(int), 0, grid - 1)
        np.add.at(counts, (gy, gx), 1)
    return counts


def solve(obj_list, img_list, size):
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        [o.reshape(-1, 1, 3).astype(np.float32) for o in obj_list],
        [i.reshape(-1, 1, 2).astype(np.float32) for i in img_list], size, None, None)
    per_view = []
    for o, i, rv, tv in zip(obj_list, img_list, rvecs, tvecs):
        p, _ = cv2.projectPoints(o, rv, tv, K, dist)
        per_view.append(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - i) ** 2, axis=1))))
    return rms, K, dist, np.array(per_view)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="calib_config.json")
    ap.add_argument("--video", required=True)
    ap.add_argument("--name", required=True, help="camera name, e.g. cam1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=10, help="use every Nth frame")
    ap.add_argument("--max-views", type=int, default=80)
    ap.add_argument("--min-corners", type=int, default=12)
    a = ap.parse_args()

    cfg = load_config(a.config)
    board = make_board(cfg["board"])
    det = make_detector(board)
    info = video_info(a.video)
    size = (info["width"], info["height"])

    obj_list, img_list = [], []
    for idx, frame in iter_frames(a.video, step=a.step):
        res = detect_board(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), det, board, a.min_corners)
        if res is not None:
            obj_list.append(res[0])
            img_list.append(res[1])
    print(f"[{a.name}] board found in {len(obj_list)} sampled frames")
    if len(obj_list) < 20:
        raise SystemExit("Fewer than 20 usable views. Check the board sizes in the config, lighting and "
                         "focus, or record a longer video.")
    if len(obj_list) > a.max_views:
        keep = np.linspace(0, len(obj_list) - 1, a.max_views).astype(int)
        obj_list = [obj_list[i] for i in keep]
        img_list = [img_list[i] for i in keep]

    rms, K, dist, per_view = solve(obj_list, img_list, size)
    print(f"pass 1: RMS {rms:.3f} px over {len(obj_list)} views")
    keep = per_view < max(1.0, 2.0 * np.median(per_view))
    if 20 <= keep.sum() < len(keep):
        obj_list = [o for o, k in zip(obj_list, keep) if k]
        img_list = [i for i, k in zip(img_list, keep) if k]
        rms, K, dist, per_view = solve(obj_list, img_list, size)
        print(f"pass 2: RMS {rms:.3f} px over {len(obj_list)} views (dropped {(~keep).sum()} blurred or poor views)")

    cov = coverage(img_list, size)
    print("corner coverage, 4x4 grid (rows = image top to bottom):")
    print(cov)
    lim = cfg.get("acceptance", {}).get("intrinsic_rms_px", 0.5)
    ok = rms <= lim and (cov > 0).all() and len(obj_list) >= 30
    if (cov == 0).any():
        print("WARNING: parts of the image have no corners; distortion there is a guess. Re-record.")
    if rms > lim:
        print(f"WARNING: RMS above {lim} px. Check board flatness, focus, motion blur and the measured sizes.")
    print("RESULT:", "PASS" if ok else "CHECK")

    out = {"name": a.name, "K": K.tolist(), "dist": dist.ravel().tolist(), "image_size": list(size),
           "rms": float(rms), "n_views": len(obj_list), "coverage": cov.tolist(), "video": str(a.video)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"saved {a.out}")
    print("K =\n", np.round(K, 1))
    print("dist =", np.round(dist.ravel(), 5))


if __name__ == "__main__":
    main()
