"""
Self-test of the six-camera calibration and the ChArUco cube check on rendered video.

Six cameras in the lab layout (front, two at 45 degrees, two at 90 degrees, overhead)
look at a table. A ChArUco board is rendered waving through the volume, then lying
flat on the table; two ChArUco cubes are rendered at several places. Cameras start
recording at different times (sync offsets). Then:

  1. calibrate_intrinsic.py on one camera   -> focal length and principal point recovered
  2. calibrate_extrinsic.py, all six        -> every camera within 3 mm and 0.2 deg of the truth
  3. calibrate_extrinsic.py --keep --solve  -> two moved cameras re-estimated, others kept
  4. charuco_cube.py with the calibration   -> face scale 1.00 for both cubes
  5. charuco_cube.py with a 3 % scale error -> flagged

    python tools/simulate_calibration_test.py
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from calib_common import Cube, make_board  # noqa: E402

OUT = os.path.join(ROOT, "sim_out")
W, H = 1280, 720
F = 1000.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])

CFG = {
    "board": {"squares_x": 7, "squares_y": 5, "square_len_m": 0.06, "marker_len_m": 0.045,
              "dictionary": "DICT_5X5_250", "legacy_pattern": False},
    "cubes": [
        {"name": "small", "edge_m": 0.080, "squares": 3, "margin_m": 0.003, "marker_ratio": 0.75,
         "dictionary": "DICT_4X4_250", "first_marker_id": 0},
        {"name": "large", "edge_m": 0.120, "squares": 4, "margin_m": 0.004, "marker_ratio": 0.75,
         "dictionary": "DICT_4X4_250", "first_marker_id": 24}],
    "acceptance": {"intrinsic_rms_px": 0.5, "extrinsic_rms_px": 1.0, "board_corner_error_mm": 3.0,
                   "cube_scale_tolerance_pct": 1.0, "cube_face_residual_mm": 1.0},
}
BW = CFG["board"]["squares_x"] * CFG["board"]["square_len_m"]
BH = CFG["board"]["squares_y"] * CFG["board"]["square_len_m"]
TARGET = np.array([BW / 2, BH / 2, 0.12])     # middle of the capture volume


def look_at(pos, target):
    z = target - pos
    z /= np.linalg.norm(z)
    up = np.array([0, 0, 1.0]) if abs(z[2]) < 0.95 else np.array([0, 1.0, 0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ pos


def lab_cameras():
    """Participant sits at -Y facing +Y. Participant's left = -X."""
    cams = {}
    r, h = 1.1, 0.55
    for name, az in (("cam1", 0), ("cam2", 45), ("cam3", -45), ("cam4", 90), ("cam5", -90)):
        a = np.radians(az)
        pos = TARGET + np.array([-r * np.sin(a), r * np.cos(a), h])
        cams[name] = look_at(pos, TARGET)
    cams["cam6"] = look_at(TARGET + np.array([0.0, 0.15, 1.1]), TARGET)
    return cams


def warp_plane(canvas, tex, Hm):
    warped = cv2.warpPerspective(tex, Hm, (W, H), flags=cv2.INTER_AREA, borderValue=0)
    mask = cv2.warpPerspective(np.full(tex.shape, 255, np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST)
    canvas[mask > 0] = warped[mask > 0]


def render_board(R, t, R_wb, t_wb, tex, s_px):
    """Board plane (u,v in m, board frame) -> image. Returns gray frame."""
    img = np.full((H, W), 110, np.uint8)
    corners = np.array([[0, 0, 0], [BW, 0, 0], [BW, BH, 0], [0, BH, 0]])
    Xc = (R @ (R_wb @ corners.T + t_wb[:, None])).T + t
    nrm = R @ R_wb[:, 2]
    if (Xc[:, 2] < 0.15).any() or nrm @ (Xc.mean(0)) < 0:   # behind, or seen from the back
        return img
    A = R @ np.column_stack([R_wb[:, 0], R_wb[:, 1], t_wb]) + np.column_stack([np.zeros(3), np.zeros(3), t])
    Sinv = np.array([[1 / s_px, 0, 0], [0, 1 / s_px, 0], [0, 0, 1]])
    warp_plane(img, tex, K @ A @ Sinv)
    return img


def render_cube(img, R, t, cube, R_cw, t_cw, textures):
    """Draw the visible faces of a cube (cube frame -> world: X = R_cw Xc + t_cw)."""
    cam_c = -R.T @ t
    faces = []
    for face in cube.faces:
        Rf, of = cube.face_frame(face)
        n_w = R_cw @ (-Rf[:, 2])
        c_w = R_cw @ (-Rf[:, 2] * cube.edge / 2) + t_cw
        if n_w @ (cam_c - c_w) <= 0:
            continue
        faces.append((np.linalg.norm(cam_c - c_w), face, Rf, of))
    for _, face, Rf, of in sorted(faces, reverse=True):
        tex, s_px, off = textures[face]
        # face plane coordinates (u, v) in the board frame, texture includes the white margin
        A = R @ R_cw @ np.column_stack([Rf[:, 0], Rf[:, 1], of]) + np.column_stack([np.zeros(3), np.zeros(3),
                                                                                    R @ t_cw + t])
        Sinv = np.array([[1 / s_px, 0, -off / s_px], [0, 1 / s_px, -off / s_px], [0, 0, 1]])
        warp_plane(img, tex, K @ A @ Sinv)


def rand_rot(rng, deg):
    v = rng.normal(size=3)
    v /= np.linalg.norm(v)
    return cv2.Rodrigues(v * np.radians(rng.uniform(0, deg)))[0]


def write_videos(frames_by_cam, offsets, tag):
    paths = {}
    for n, frames in frames_by_cam.items():
        p = os.path.join(OUT, f"{tag}_{n}.avi")
        vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 30, (W, H))
        for fr in frames[offsets[n]:]:                 # camera started offsets[n] frames late
            vw.write(cv2.cvtColor(fr, cv2.COLOR_GRAY2BGR))
        vw.release()
        paths[n] = p
    json.dump({"ref": "cam1", "fps": 30, "offset_frames": offsets}, open(os.path.join(OUT, f"{tag}_sync.json"), "w"))
    return paths


def board_sequence(cams, rng, n_wave, n_static, names=None):
    names = names or list(cams)
    board = make_board(CFG["board"])
    s_px = 1500 / BW
    tex = board.generateImage((1500, int(round(BH * s_px))), marginSize=0)
    centers = {n: -R.T @ t for n, (R, t) in cams.items()}
    poses = []
    pairs = [("cam1", "cam2"), ("cam1", "cam3"), ("cam2", "cam4"), ("cam3", "cam5"), ("cam1", "cam6"),
             ("cam4", "cam6"), ("cam5", "cam6"), ("cam2", "cam6"), ("cam3", "cam6")]
    pairs = [p for p in pairs if p[0] in names and p[1] in names] or [(names[0], names[-1])]
    for k in range(n_wave):
        a, b = pairs[k % len(pairs)]
        c = TARGET + rng.uniform([-0.12, -0.10, -0.05], [0.12, 0.10, 0.10])
        nrm = (centers[a] - c) / np.linalg.norm(centers[a] - c) + (centers[b] - c) / np.linalg.norm(centers[b] - c)
        nrm /= np.linalg.norm(nrm)
        zb = -nrm
        xb = np.cross([0, 0, 1.0], zb) if abs(zb[2]) < 0.9 else np.array([1.0, 0, 0])
        xb /= np.linalg.norm(xb)
        R_wb = np.column_stack([xb, np.cross(zb, xb), zb]) @ rand_rot(rng, 12)
        poses.append((R_wb, c - R_wb @ np.array([BW / 2, BH / 2, 0])))
    for _ in range(n_static):     # flat on the table, printed side up: X_w = D X_b + (0, BH, 0)
        poses.append((np.diag([1.0, -1.0, -1.0]), np.array([0.0, BH, 0.0])))
    frames = {n: [] for n in cams}
    for R_wb, t_wb in poses:
        for n, (R, t) in cams.items():
            img = render_board(R, t, R_wb, t_wb, tex, s_px)
            frames[n].append(cv2.GaussianBlur(img, (3, 3), 0.6))
    return frames


def cube_sequence(cams, rng, n_places=8, hold=6):
    cubes = [Cube(c) for c in CFG["cubes"]]
    tex = {}
    for cube in cubes:
        s_px = 600 / cube.edge
        blen = int(round(cube.board_len * s_px))
        off = (600 - blen) // 2
        tex[cube.name] = {}
        for face in cube.faces:
            t = np.full((600, 600), 255, np.uint8)
            t[off:off + blen, off:off + blen] = cube.boards[face].generateImage((blen, blen), marginSize=0)
            tex[cube.name][face] = (t, s_px, off)
    frames = {n: [] for n in cams}
    for k in range(n_places):
        R_cw = rand_rot(rng, 60)
        pos = {"small": TARGET + rng.uniform([-0.15, -0.1, -0.05], [0.0, 0.1, 0.1]),
               "large": TARGET + rng.uniform([0.05, -0.1, -0.05], [0.2, 0.1, 0.1])}
        for _ in range(hold):
            for n, (R, t) in cams.items():
                img = np.full((H, W), 110, np.uint8)
                for cube in cubes:
                    render_cube(img, R, t, cube, R_cw, pos[cube.name], tex[cube.name])
                frames[n].append(cv2.GaussianBlur(img, (3, 3), 0.5))
    return frames


def run(script, *args):
    cmd = [sys.executable, os.path.join(ROOT, script), *args]
    print("\n$ python " + script + " " + " ".join(os.path.basename(x) if os.sep in x else x for x in args))
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    print(r.stdout[-3500:], r.stderr[-2500:])
    if r.returncode:
        raise SystemExit(f"{script} failed")
    return r.stdout


def pose_error(Rt, tt, Rf, tf):
    ang = np.degrees(np.arccos(np.clip((np.trace(Rt.T @ Rf) - 1) / 2, -1, 1)))
    return ang, np.linalg.norm(-Rt.T @ tt + Rf.T @ tf) * 1000


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg_path = os.path.join(OUT, "test_config.json")
    json.dump(CFG, open(cfg_path, "w"), indent=2)
    rng = np.random.default_rng(5)
    cams = lab_cameras()
    names = list(cams)
    offsets = {"cam1": 0, "cam2": 3, "cam3": 7, "cam4": 1, "cam5": 11, "cam6": 5}

    # intrinsics (ideal lens) for every camera, and a check of calibrate_intrinsic on one camera
    for n in names:
        json.dump({"name": n, "K": K.tolist(), "dist": [0, 0, 0, 0, 0], "image_size": [W, H], "rms": 0.0},
                  open(os.path.join(OUT, f"{n}_intrinsics.json"), "w"))
    intr_frames = []
    board = make_board(CFG["board"])
    s_px = 1500 / BW
    tex = board.generateImage((1500, int(round(BH * s_px))), marginSize=0)
    R, t = cams["cam1"]
    ctr = -R.T @ t
    for k in range(70):
        # board 0.5 to 0.9 m from the camera, spread across the image, tilted
        d = rng.uniform(0.5, 0.9)
        ray = R.T @ np.array([rng.uniform(-0.45, 0.45), rng.uniform(-0.25, 0.25), 1.0])
        c = ctr + d * ray / np.linalg.norm(ray)
        zb = R.T @ np.array([0, 0, 1.0])
        R_wb = np.column_stack([R.T @ [1.0, 0, 0], R.T @ [0, 1.0, 0], zb]) @ rand_rot(rng, 35)
        intr_frames.append(cv2.GaussianBlur(render_board(R, t, R_wb, c - R_wb @ [BW / 2, BH / 2, 0], tex, s_px),
                                            (3, 3), 0.6))
    p = write_videos({"cam1": intr_frames}, {"cam1": 0}, "intrinsic")["cam1"]
    run("calibrate_intrinsic.py", "--config", cfg_path, "--video", p, "--name", "cam1", "--step", "1",
        "--out", os.path.join(OUT, "cam1_intrinsics_estimated.json"))
    Ke = np.array(json.load(open(os.path.join(OUT, "cam1_intrinsics_estimated.json")))["K"])
    err_k = np.abs(Ke - K)[[0, 1, 0, 1], [0, 1, 2, 2]] / F * 100
    print(f"intrinsic check: fx, fy, cx, cy errors (% of f): {np.round(err_k, 2)}")
    assert err_k.max() < 1.0

    # full six-camera extrinsic calibration
    frames = board_sequence(cams, rng, n_wave=180, n_static=30)
    vids = write_videos(frames, offsets, "extr")
    lo, hi = 180 + 5, 180 + 25
    run("calibrate_extrinsic.py", "--config", cfg_path,
        "--intrinsics", *[f"{n}={OUT}/{n}_intrinsics.json" for n in names],
        "--videos", *[f"{n}={vids[n]}" for n in names], "--sync", f"{OUT}/extr_sync.json",
        "--ref", "cam1", "--world-frames", f"{lo}:{hi}", "--step", "2", "--out", f"{OUT}/cameras.json")
    est = json.load(open(f"{OUT}/cameras.json"))["cameras"]
    print("\ncamera   rotation error   position error")
    for n in names:
        a, d = pose_error(*cams[n], np.array(est[n]["R"]), np.array(est[n]["t"]))
        print(f"{n:8s}{a:12.3f} deg{d:12.2f} mm")
        assert a < 0.2 and d < 3.0, n

    # move the two side cameras, recalibrate only those
    moved = dict(cams)
    for n, dz in (("cam4", 0.08), ("cam5", -0.06)):
        R, t = cams[n]
        c = -R.T @ t + np.array([0.0, 0.10, dz])
        moved[n] = look_at(c, TARGET + np.array([0.0, 0.05, 0.0]))
    frames = board_sequence(moved, rng, n_wave=120, n_static=0)
    vids2 = write_videos(frames, offsets, "moved")
    run("calibrate_extrinsic.py", "--config", cfg_path, "--keep", f"{OUT}/cameras.json", "--solve", "cam4", "cam5",
        "--videos", *[f"{n}={vids2[n]}" for n in names], "--sync", f"{OUT}/moved_sync.json",
        "--step", "2", "--out", f"{OUT}/cameras_moved.json")
    est2 = json.load(open(f"{OUT}/cameras_moved.json"))["cameras"]
    for n in names:
        a, d = pose_error(*moved[n], np.array(est2[n]["R"]), np.array(est2[n]["t"]))
        print(f"after move {n:6s}{a:8.3f} deg{d:8.2f} mm")
        assert a < 0.2 and d < 3.0, n
        if n not in ("cam4", "cam5"):
            assert est2[n]["R"] == est[n]["R"], "kept camera changed"

    # cube check with the correct calibration, then with a 3 % scale error
    frames = cube_sequence(cams, rng)
    vids3 = write_videos(frames, offsets, "cubes")
    run("charuco_cube.py", "--config", cfg_path, "--cameras", f"{OUT}/cameras.json",
        "--videos", *[f"{n}={vids3[n]}" for n in names], "--sync", f"{OUT}/cubes_sync.json", "--step", "1",
        "--out", f"{OUT}/cube_ok")
    s = json.load(open(f"{OUT}/cube_ok_summary.json"))
    for c in ("small", "large"):
        print(f"{c}: face scale {s[c]['face']['scale_median']:.4f}, residual {s[c]['face']['residual_mm_median']:.2f} mm")
        assert abs(s[c]["face"]["scale_median"] - 1) < 0.01
    assert s["pass"]

    bad = json.load(open(f"{OUT}/cameras.json"))
    for c in bad["cameras"].values():
        c["t"] = (np.array(c["t"]) * 1.03).tolist()      # as if the board squares were entered 3 % too large
    json.dump(bad, open(f"{OUT}/cameras_scale3pct.json", "w"))
    run("charuco_cube.py", "--config", cfg_path, "--cameras", f"{OUT}/cameras_scale3pct.json",
        "--videos", *[f"{n}={vids3[n]}" for n in names], "--sync", f"{OUT}/cubes_sync.json", "--step", "1",
        "--out", f"{OUT}/cube_bad")
    b = json.load(open(f"{OUT}/cube_bad_summary.json"))
    for c in ("small", "large"):
        assert abs(b[c]["face"]["scale_median"] - 1.03) < 0.01, b[c]
    assert not b["pass"]
    print("\nALL CALIBRATION CHECKS PASSED")


if __name__ == "__main__":
    main()
