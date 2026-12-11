"""
calibrate_extrinsic.py
Six-camera extrinsic calibration with bundle adjustment: where every camera sits,
in one world frame defined by the ChArUco board lying flat on the table.

All cameras are solved together. The board is waved through the capture volume;
every frame in which two or more cameras see it ties those cameras together, and a
bundle adjustment refines all camera poses and all board poses at once, minimizing
reprojection error in every camera. This avoids the error build-up of calibrating
cameras in pairs, and the side and overhead cameras do not need to share views
with camera 1, only with some other camera.

Full calibration (every session):
    python calibrate_extrinsic.py --config calib_config.json \
        --intrinsics cam1=calib/cam1_intrinsics.json ... cam6=calib/cam6_intrinsics.json \
        --videos cam1=calib/S01/cam1.MP4 ... cam6=calib/S01/cam6.MP4 \
        --sync calib/S01/sync.json --ref cam1 \
        --world-frames 4500:4800 --out calib/S01/cameras.json

Recalibrating moved cameras only (e.g. the two close-up cameras after repositioning):
    python calibrate_extrinsic.py --config calib_config.json \
        --keep calib/S01/cameras.json --solve cam5 cam6 \
        --videos cam1=... cam2=... cam5=... cam6=... --sync calib/S01/closeup_sync.json \
        --out calib/S01/cameras_geometryB.json
  The kept cameras stay exactly where they were (same world frame). Wave the board
  where the moved cameras AND at least one kept camera see it.

--world-frames: frames (reference camera timeline) when the board lay still and flat
on the table, printed side up. World frame: origin at the board corner labeled ORIGIN
(bottom-left of the print), X along the long bottom edge, Y along the short edge
(toward the top of the print), Z up out of the table. Place that corner and edge where
you want them on the table, e.g. ORIGIN at the participant's midline on the table edge,
X toward the participant's right; mark the spot with tape so every session matches.

Accept when: reprojection RMS below 1 px for every camera; board geometry error
(triangulated corners vs the known board) below 3 mm; axes overlays correct.
Writes cameras.json and axes_check_<cam>.png next to it.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from calib_common import (detect_board, iter_frames, load_cameras, load_config, load_intrinsics,
                          load_sync, make_board, make_detector, parse_pairs, save_cameras, triangulate,
                          video_info)

# Board frame (OpenCV): origin at the TOP-left corner of the print, x right, y down the print,
# z into the board. World frame: origin at the BOTTOM-left corner of the print (labeled ORIGIN),
# X right along the long edge, Y up the print along the short edge, Z up out of the table:
#   X_world = D_FLIP @ X_board + (0, board_height, 0)
D_FLIP = np.diag([1.0, -1.0, -1.0])
H_OFF = np.zeros(3)   # set from the config in main()


# ----------------------------------------------------------------------------- helpers
def rot_mean(Rs):
    """Chordal L2 mean of rotation matrices, after dropping the worst third."""
    Rs = np.asarray(Rs)
    M = Rs.mean(axis=0)
    U, _, Vt = np.linalg.svd(M)
    R0 = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    ang = np.array([np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1)) for R in Rs])
    keep = ang <= np.percentile(ang, 67) if len(Rs) > 3 else np.ones(len(Rs), bool)
    M = Rs[keep].mean(axis=0)
    U, _, Vt = np.linalg.svd(M)
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def board_pnp(cam, obj, img, max_err_px=3.0):
    """Board pose in the camera (R_cb, t_cb): X_cam = R_cb X_board + t_cb, or None."""
    ok, rv, tv = cv2.solvePnP(obj.reshape(-1, 1, 3), img.reshape(-1, 1, 2), cam["K"], cam["dist"],
                              flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rv, tv = cv2.solvePnPRefineLM(obj.reshape(-1, 1, 3), img.reshape(-1, 1, 2), cam["K"], cam["dist"], rv, tv)
    p, _ = cv2.projectPoints(obj, rv, tv, cam["K"], cam["dist"])
    if np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - img) ** 2, 1))) > max_err_px:
        return None
    return cv2.Rodrigues(rv)[0], tv.ravel()


def collect(videos, offsets, sample_ref, board, det, min_corners, grab_ref=None):
    """Detect the board in the sampled reference-timeline frames of every camera.
    Returns det[cam][ref_frame] = (obj, img, ids), and one full frame per camera at grab_ref."""
    dets, grabbed = {}, {}
    for n, path in videos.items():
        info = video_info(path)
        off = offsets[n]
        wanted = {r - off for r in sample_ref if 0 <= r - off < info["n_frames"]}
        if grab_ref is not None and 0 <= grab_ref - off < info["n_frames"]:
            wanted.add(grab_ref - off)
        dets[n] = {}
        for idx, frame in iter_frames(path, wanted=wanted):
            if grab_ref is not None and idx + off == grab_ref:
                grabbed[n] = frame.copy()
            res = detect_board(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), det, board, min_corners)
            if res is not None:
                dets[n][idx + off] = res
        print(f"  {n}: board found in {len(dets[n])} of {len(wanted)} sampled frames")
    return dets, grabbed


# ----------------------------------------------------------------------------- initialization
def initialize(cams, fixed, pnp, frames):
    """Camera poses for the cameras not in `fixed`, and a board pose per frame, by chaining
    PnP results through frames seen by already-known cameras."""
    pose = {n: (cams[n]["R"], cams[n]["t"]) for n in fixed}
    B = {}

    def add_boards(n):
        Rc, tc = pose[n]
        for f in frames:
            if f not in B and (n, f) in pnp:
                Rcb, tcb = pnp[(n, f)]
                B[f] = (Rc.T @ Rcb, Rc.T @ (tcb - tc))

    for n in fixed:
        add_boards(n)
    todo = [n for n in cams if n not in fixed]
    while todo:
        counts = {n: sum((n, f) in pnp for f in B) for n in todo}
        n = max(counts, key=counts.get)
        if counts[n] < 3:
            raise SystemExit(f"Camera {n} shares fewer than 3 board views with the cameras already placed "
                             f"({sorted(pose)}). Wave the board where {n} and a neighboring camera both see it.")
        Rs, ts = [], []
        for f in B:
            if (n, f) in pnp:
                Rb, tb = B[f]
                Rcb, tcb = pnp[(n, f)]
                Rc = Rcb @ Rb.T
                Rs.append(Rc)
                ts.append(tcb - Rc @ tb)
        Rc = rot_mean(Rs)
        tc = np.median(np.array(ts), axis=0)
        pose[n] = (Rc, tc)
        print(f"  initialized {n} from {counts[n]} shared board views")
        add_boards(n)
        todo.remove(n)
    return pose, B


# ----------------------------------------------------------------------------- bundle adjustment
def bundle_adjust(cams, pose, B, dets, fixed, frames_ba):
    names = list(cams)
    solve = [n for n in names if n not in fixed]
    sidx = {n: i for i, n in enumerate(solve)}
    fidx = {f: i for i, f in enumerate(frames_ba)}
    nc, nf = len(solve), len(frames_ba)

    # observations: undistorted pixels (ideal pinhole with the same K)
    oc, of, oX, ouv, oK = [], [], [], [], []
    for n in names:
        c = cams[n]
        for f in frames_ba:
            if f in dets[n]:
                obj, img, _ = dets[n][f]
                u = cv2.undistortPoints(img.reshape(-1, 1, 2), c["K"], c["dist"], P=c["K"]).reshape(-1, 2)
                oc += [n] * len(obj)
                of += [fidx[f]] * len(obj)
                oX.append(obj)
                ouv.append(u)
    oX, ouv = np.vstack(oX), np.vstack(ouv)
    of = np.array(of)
    cam_ids = np.array([names.index(n) for n in oc])
    Kall = np.stack([cams[n]["K"] for n in names])
    is_solved = np.array([n in sidx for n in oc])
    sol_idx = np.array([sidx.get(n, -1) for n in oc])
    fixedR = np.stack([pose[n][0] for n in names])
    fixedt = np.stack([pose[n][1] for n in names])

    def pack():
        x = []
        for n in solve:
            x += list(Rotation.from_matrix(pose[n][0]).as_rotvec()) + list(pose[n][1])
        for f in frames_ba:
            x += list(Rotation.from_matrix(B[f][0]).as_rotvec()) + list(B[f][1])
        return np.array(x)

    def unpack(x):
        cp = x[:6 * nc].reshape(nc, 6)
        bp = x[6 * nc:].reshape(nf, 6)
        Rc = fixedR.copy()
        tc = fixedt.copy()
        for n, i in sidx.items():
            Rc[names.index(n)] = Rotation.from_rotvec(cp[i, :3]).as_matrix()
            tc[names.index(n)] = cp[i, 3:]
        Rb = Rotation.from_rotvec(bp[:, :3]).as_matrix()
        return Rc, tc, Rb, bp[:, 3:]

    def residuals(x):
        Rc, tc, Rb, tb = unpack(x)
        Xw = np.einsum("nij,nj->ni", Rb[of], oX) + tb[of]
        Xc = np.einsum("nij,nj->ni", Rc[cam_ids], Xw) + tc[cam_ids]
        K = Kall[cam_ids]
        u = K[:, 0, 0] * Xc[:, 0] / Xc[:, 2] + K[:, 0, 2]
        v = K[:, 1, 1] * Xc[:, 1] / Xc[:, 2] + K[:, 1, 2]
        return np.column_stack([u - ouv[:, 0], v - ouv[:, 1]]).ravel()

    m = 2 * len(oX)
    A = lil_matrix((m, 6 * (nc + nf)), dtype=int)
    rows = np.arange(len(oX))
    for k in range(6):
        for r in (0, 1):
            A[2 * rows + r, 6 * nc + 6 * of + k] = 1
            A[2 * rows[is_solved] + r, 6 * sol_idx[is_solved] + k] = 1

    x0 = pack()
    r0 = residuals(x0)
    res = least_squares(residuals, x0, jac_sparsity=A, loss="huber", f_scale=1.0, x_scale="jac",
                        method="trf", max_nfev=200, verbose=0)
    r1 = res.fun.reshape(-1, 2)
    Rc, tc, Rb, tb = unpack(res.x)
    print(f"  bundle adjustment: {len(oX)} corner observations, {nc} cameras + {nf} board poses; "
          f"RMS {np.sqrt(np.mean(r0 ** 2)) * np.sqrt(2):.2f} -> {np.sqrt(np.mean(np.sum(r1 ** 2, 1))):.2f} px")
    new_pose = {n: (Rc[i], tc[i]) for i, n in enumerate(names)}
    new_B = {f: (Rb[i], tb[i]) for f, i in fidx.items()}
    stats = {}
    err = np.linalg.norm(r1, axis=1)
    for i, n in enumerate(names):
        e = err[cam_ids == i]
        stats[n] = {"qc_reproj_rms_px": float(np.sqrt(np.mean(e ** 2))) if len(e) else None,
                    "qc_reproj_p95_px": float(np.percentile(e, 95)) if len(e) else None,
                    "qc_board_views": int(len({f for f in frames_ba if f in dets[n]}))}
    return new_pose, new_B, stats


def select_frames(dets, names, max_frames):
    """Frames seen by >= 2 cameras, spread over time and over every camera."""
    multi = {}
    for n in names:
        for f in dets[n]:
            multi[f] = multi.get(f, 0) + 1
    multi = sorted(f for f, k in multi.items() if k >= 2)
    if len(multi) <= max_frames:
        return multi
    per_cam = max(5, max_frames // len(names))
    chosen = set()
    for n in names:
        fs = [f for f in multi if f in dets[n]]
        if fs:
            chosen.update(fs[i] for i in np.linspace(0, len(fs) - 1, min(per_cam, len(fs))).astype(int))
    return sorted(chosen)


def board_geometry_error(cams, dets, frames, board_obj_by_id=None):
    """Triangulate board corners seen by >= 2 cameras in each frame; rigid-fit them to the
    board model and return the residuals (m). Independent of the world frame."""
    errs = []
    for f in frames:
        seen = [n for n in cams if f in dets[n]]
        if len(seen) < 2:
            continue
        ids = set.intersection(*[set(dets[n][f][2].tolist()) for n in seen]) if len(seen) else set()
        per_id = {}
        for cid in ids:
            obs = [(cams[n], dets[n][f][1][list(dets[n][f][2]).index(cid)]) for n in seen]
            obj = dets[seen[0]][f][0][list(dets[seen[0]][f][2]).index(cid)]
            per_id[cid] = (triangulate([o[0] for o in obs], [o[1] for o in obs]), obj)
        if len(per_id) < 4:
            continue
        X = np.array([v[0] for v in per_id.values()])
        M = np.array([v[1] for v in per_id.values()])
        Xc, Mc = X - X.mean(0), M - M.mean(0)
        U, _, Vt = np.linalg.svd(Mc.T @ Xc)
        R = (U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt).T
        errs.extend(np.linalg.norm(Xc - Mc @ R.T, axis=1))
    return np.array(errs)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="calib_config.json")
    ap.add_argument("--intrinsics", nargs="*", default=[], help="cam=intrinsics.json ...")
    ap.add_argument("--videos", nargs="+", required=True, help="cam=video ...")
    ap.add_argument("--sync", default=None, help="sync.json from pipeline/02_sync_cameras.py")
    ap.add_argument("--ref", default=None, help="reference camera (default: first video)")
    ap.add_argument("--world-frames", default=None, help="start:stop, board flat and still on the table")
    ap.add_argument("--keep", default=None, help="existing cameras.json: keep these cameras fixed")
    ap.add_argument("--solve", nargs="*", default=None, help="with --keep: the cameras to re-estimate")
    ap.add_argument("--step", type=int, default=5, help="sample every Nth reference frame")
    ap.add_argument("--max-frames", type=int, default=300, help="board poses in the bundle adjustment")
    ap.add_argument("--min-corners", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = load_config(a.config)
    board = make_board(cfg["board"])
    global H_OFF
    H_OFF = np.array([0.0, cfg["board"]["squares_y"] * cfg["board"]["square_len_m"], 0.0])
    det = make_detector(board)
    videos = parse_pairs(a.videos)
    intr = parse_pairs(a.intrinsics)
    names = list(videos)
    acc = cfg.get("acceptance", {})

    if a.keep:
        kept, ref, raw = load_cameras(a.keep)
        if not a.solve:
            raise SystemExit("--keep needs --solve with the cameras to re-estimate")
        cams = {}
        for n in names:
            if n in intr:
                cams[n] = load_intrinsics(intr[n])
            elif n in kept:
                cams[n] = dict(kept[n])
            else:
                raise SystemExit(f"no intrinsics for {n}: give --intrinsics {n}=...")
            if n not in a.solve:
                if n not in kept:
                    raise SystemExit(f"{n} is not in {a.keep}; add it to --solve")
                cams[n]["R"], cams[n]["t"] = kept[n]["R"], kept[n]["t"]
        fixed = [n for n in names if n not in a.solve]
        world_info = raw.get("world", {})
        print(f"keeping {fixed} fixed (world frame of {a.keep}); solving {a.solve}")
    else:
        if not a.world_frames:
            raise SystemExit("--world-frames is required for a full calibration")
        missing = [n for n in names if n not in intr]
        if missing:
            raise SystemExit(f"no intrinsics given for {missing}")
        cams = {n: load_intrinsics(intr[n]) for n in names}
        ref = a.ref or names[0]
        fixed = [ref]
        world_info = {}

    offsets = load_sync(a.sync, names)
    n_ref = max(video_info(videos[n])["n_frames"] + offsets[n] for n in names)
    sample = set(range(0, n_ref, a.step))
    lo = hi = None
    if a.world_frames:
        lo, hi = (int(v) for v in a.world_frames.split(":"))
        sample |= set(range(lo, hi, max(1, a.step // 2)))
    grab = (lo + hi) // 2 if lo is not None else min(sample)
    print("detecting the board:")
    dets, grabbed = collect(videos, offsets, sorted(sample), board, det, a.min_corners, grab)

    # board pose in every camera and frame
    pnp = {}
    for n in names:
        for f, (obj, img, _) in dets[n].items():
            p = board_pnp(cams[n], obj, img)
            if p is not None:
                pnp[(n, f)] = p
    static = set(range(lo, hi)) if lo is not None else set()
    frames_ba = select_frames({n: {f: v for f, v in dets[n].items() if f not in static} for n in names},
                              names, a.max_frames)
    print(f"{len(frames_ba)} board poses seen by 2 or more cameras go into the bundle adjustment")
    if len(frames_ba) < 10:
        raise SystemExit("Too few board views shared between cameras. Wave the board more slowly, "
                         "facing pairs of cameras in turn.")

    print("initializing camera poses:")
    pose, B = initialize(cams, fixed, pnp, frames_ba)
    frames_ba = [f for f in frames_ba if f in B]
    pose, B, stats = bundle_adjust(cams, pose, B, dets, fixed, frames_ba)
    for n in names:
        cams[n]["R"], cams[n]["t"] = pose[n]
        cams[n].update(stats[n])

    # world frame from the static board (full calibration only)
    if not a.keep:
        Rs, ts = [], []
        for n in names:
            Rc, tc = pose[n]
            for f in range(lo, hi):
                if (n, f) in pnp:
                    Rcb, tcb = pnp[(n, f)]
                    Rs.append(Rc.T @ Rcb)
                    ts.append(Rc.T @ (tcb - tc))
        if not Rs:
            raise SystemExit("The board was not detected in --world-frames by any camera.")
        R_rb, t_rb = rot_mean(Rs), np.median(np.array(ts), axis=0)
        # X_ref = R_rb X_board + t_rb and X_board = D_FLIP (X_world - H_OFF)
        R_rw = R_rb @ D_FLIP
        t_rw = t_rb - R_rw @ H_OFF
        for n in names:
            Rc, tc = pose[n]
            cams[n]["R"] = Rc @ R_rw
            cams[n]["t"] = Rc @ t_rw + tc
        print(f"world frame from {len(Rs)} static board views")
        heights = [(-cams[n]["R"].T @ cams[n]["t"])[2] for n in names]
        if np.median(heights) < 0:
            print("WARNING: most cameras are below the world XY plane. Was the board lying face down, "
                  "or upside down? Check the axes images.")
        world_info = {"origin": "board corner labeled ORIGIN (bottom-left of the print), board flat on the table",
                      "axes": "X along the long bottom edge, Y along the short edge toward the top of the print, Z up",
                      "world_frames": a.world_frames, "units": "m"}

        # accuracy on the static board in world coordinates
        werr = []
        for f in range(lo, hi):
            seen = [n for n in names if f in dets[n]]
            if len(seen) < 2:
                continue
            ids = set.intersection(*[set(dets[n][f][2].tolist()) for n in seen])
            for cid in ids:
                obs = [(cams[n], dets[n][f][1][list(dets[n][f][2]).index(cid)]) for n in seen]
                X = triangulate([o[0] for o in obs], [o[1] for o in obs])
                obj = dets[seen[0]][f][0][list(dets[seen[0]][f][2]).index(cid)]
                werr.append(np.linalg.norm(X - (D_FLIP @ obj + H_OFF)))
        if werr:
            werr = np.array(werr) * 1000
            world_info["qc_static_corner_error_mm"] = {"mean": float(werr.mean()), "p95": float(np.percentile(werr, 95))}
            print(f"static board in world coordinates: corner error mean {werr.mean():.2f} mm, "
                  f"95th pct {np.percentile(werr, 95):.2f} mm")

    # geometry error on the waved board (independent of the world frame)
    gerr = board_geometry_error(cams, dets, frames_ba) * 1000
    lim_px, lim_mm = acc.get("extrinsic_rms_px", 1.0), acc.get("board_corner_error_mm", 3.0)
    print(f"\n{'camera':8s}{'views':>7s}{'RMS px':>8s}{'p95 px':>8s}   position in world (m)")
    ok = True
    for n in names:
        s = stats[n]
        center = -cams[n]["R"].T @ cams[n]["t"]
        flag = "" if (s["qc_reproj_rms_px"] or 99) <= lim_px else "  CHECK"
        ok &= flag == ""
        print(f"{n:8s}{s['qc_board_views']:7d}{s['qc_reproj_rms_px']:8.2f}{s['qc_reproj_p95_px']:8.2f}   "
              f"{np.round(center, 3)}{'  (kept)' if a.keep and n in fixed else ''}{flag}")
    if len(gerr):
        print(f"board geometry error (triangulated corners vs known board): mean {gerr.mean():.2f} mm, "
              f"95th pct {np.percentile(gerr, 95):.2f} mm over {len(gerr)} corners")
        world_info["qc_board_geometry_error_mm"] = {"mean": float(gerr.mean()), "p95": float(np.percentile(gerr, 95))}
        ok &= gerr.mean() <= lim_mm
    print("RESULT:", "PASS" if ok else "CHECK (see the values flagged above)")

    out_dir = Path(a.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    for n, frame in grabbed.items():
        rv, _ = cv2.Rodrigues(cams[n]["R"])
        img = frame.copy()
        cv2.drawFrameAxes(img, cams[n]["K"], cams[n]["dist"], rv, cams[n]["t"].reshape(3, 1), 0.15, 3)
        cv2.imwrite(str(out_dir / f"axes_check_{n}.png"), img)
    print(f"axes overlays: {out_dir}/axes_check_<cam>.png (origin on the ORIGIN corner, red X along the "
          f"long edge, green Y along the short edge, blue Z up)")

    if a.keep:
        cams = {**{n: c for n, c in kept.items() if n not in cams}, **cams}
    save_cameras(a.out, cams, ref, {"world": world_info, "sync": a.sync,
                                    "solved": a.solve if a.keep else names})
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
