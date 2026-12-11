"""
Core logic for left/right handedness in a six-camera MediaPipe setup.

Two kinds of handedness:
1. Coordinate handedness of a camera's calibration: a mirrored rotation
   (determinant -1) or a pose flipped 180 degrees (typical when the board's corner
   order flips), which puts the camera on the wrong side of the participant.
2. Landmark handedness: MediaPipe swapping left and right hand, arm, leg or face
   points, which is common in the 90-degree side views and the overhead view.

Both are solved with the cameras that are reliable (front and the two 45-degree
cameras): their 3D landmarks are projected into the other views, and geometry,
not MediaPipe's label, decides which side a detection belongs to.
"""
from __future__ import annotations

import cv2
import numpy as np

from cams import triangulate_batch
from landmarks2d import MIRROR, POSE_PAIRS, nanmean, nanmedian


# ----------------------------------------------------------------- roles and alignment

def role_cams(cfg, cams):
    out = {}
    for role, name in cfg["cameras"].items():
        if name not in cams:
            raise SystemExit(f"camera '{name}' (role {role}) is not in the calibration file; "
                             f"found {sorted(cams)}")
        out[role] = cams[name]
    return out


def align(datas):
    """Keep only frames present in every camera. datas: {role: data}. Returns frames and per-role rows."""
    common = None
    for d in datas.values():
        common = set(d["frame"]) if common is None else common & set(d["frame"])
    frames = np.array(sorted(common))
    rows = {r: np.searchsorted(d["frame"], frames) if np.all(np.diff(d["frame"]) > 0)
            else np.array([np.where(d["frame"] == f)[0][0] for f in frames]) for r, d in datas.items()}
    return frames, rows


def reference_3d(ref_cams, ref_data, ref_rows, cfg):
    """Triangulate pose (F,33,3) and both hands (F,2,21,3) from the reference cameras, labels as given."""
    tc = cfg["triangulation"]
    F = len(ref_rows[0])
    V = len(ref_cams)
    uvp = np.stack([ref_data[k]["pose"][ref_rows[k], :, :2] for k in range(V)], 2)      # (F,33,V,2)
    cp = np.stack([ref_data[k]["pose"][ref_rows[k], :, 2] for k in range(V)], 2)
    Xp, _, _ = triangulate_batch(ref_cams, uvp.reshape(-1, V, 2), cp.reshape(-1, V),
                                 tc["max_reproj_px"], 2, tc["min_conf"])
    uvh = np.stack([ref_data[k]["hands"][ref_rows[k], :, :, :2] for k in range(V)], 3)  # (F,2,21,V,2)
    ch = np.stack([ref_data[k]["hands"][ref_rows[k], :, :, 2] for k in range(V)], 3)
    Xh, _, _ = triangulate_batch(ref_cams, uvh.reshape(-1, V, 2), ch.reshape(-1, V),
                                 tc["max_reproj_px"], 2, tc["min_conf"])
    return Xp.reshape(F, 33, 3), Xh.reshape(F, 2, 21, 3)


# ----------------------------------------------------------------- layout check

def _unit(v):
    return v / np.linalg.norm(v)


def axes_meeting_point(cams):
    """Point closest to all optical axes (where the cameras are aimed)."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c in cams:
        d = c.view_dir
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ c.center
    return np.linalg.solve(A, b)


def layout_report(cfg, rc):
    """Per-camera geometry against the expected layout. rc: {role: Cam}."""
    up = _unit(np.asarray(cfg["world_up"], float))
    p = axes_meeting_point([rc[r] for r in cfg["trusted"]])
    vf = rc["front"].center - p
    vf = _unit(vf - up * (vf @ up))
    sign = -1.0 if cfg.get("left_is", "participant") == "front_camera_view" else 1.0
    tol = cfg["layout_tolerance_deg"]
    rows = []
    for role, cam in rc.items():
        exp = cfg["layout"][role]
        to_p = _unit(p - cam.center)
        look = float(np.degrees(np.arccos(np.clip(cam.view_dir @ to_p, -1, 1))))
        r = {"role": role, "camera": cam.name, "det": cam.det, "look_off_deg": look, "flags": []}
        if cam.det < 0:
            r["flags"].append("MIRRORED ROTATION (det -1)")
        if look > 25:
            r["flags"].append("NOT AIMED AT PARTICIPANT")
        v = cam.center - p
        if exp == "overhead":
            elev = float(np.degrees(np.arcsin(np.clip(cam.view_dir @ up, -1, 1))))
            r.update({"expected": "overhead", "measured": f"looks {elev:+.0f} deg from horizontal"})
            if elev > -60:
                r["flags"].append("OVERHEAD NOT LOOKING DOWN")
            if v @ up <= 0:
                r["flags"].append("OVERHEAD BELOW PARTICIPANT")
        else:
            h = v - up * (v @ up)
            az = float(np.degrees(np.arctan2(up @ np.cross(vf, h), vf @ h))) * sign
            r.update({"expected": f"{exp:+.0f}", "measured": f"{az:+.0f}"})
            if abs(exp) >= 30 and np.sign(az) != np.sign(exp) and abs(az) > 10:
                r["flags"].append("WRONG SIDE")
            elif abs((az - exp + 180) % 360 - 180) > tol:
                r["flags"].append("AZIMUTH OFF")
        rows.append(r)
    notes = []
    if all(r["det"] < 0 for r in rows):
        notes.append("every camera is mirrored: the world frame itself is left-handed")
    if all("WRONG SIDE" in r["flags"] for r in rows if r["expected"] not in ("overhead", "+0")):
        notes.append("every side camera is on the opposite side: your left/right camera names may "
                     "follow the front camera's view; set \"left_is\": \"front_camera_view\"")
    oh = [r for r in rows if r["expected"] == "overhead"]
    if oh and "OVERHEAD NOT LOOKING DOWN" in oh[0]["flags"] and not oh[0]["det"] < 0:
        vd = rc[oh[0]["role"]].view_dir
        axes = {"+x": [1, 0, 0], "-x": [-1, 0, 0], "+y": [0, 1, 0], "-y": [0, -1, 0], "+z": [0, 0, 1], "-z": [0, 0, -1]}
        best = min(axes, key=lambda k: np.dot(vd, axes[k]))
        notes.append(f"if the overhead camera is correct, world up is {best}; check \"world_up\"")
    return rows, notes, p


# ----------------------------------------------------------------- re-estimating a camera

def pnp_correspondences(d2, rows, Xp, Xh, hyp, min_conf, max_frames):
    """2D-3D pairs for one camera. hyp: 'as_labeled', 'swapped' or 'both'."""
    F = len(rows)
    fs = np.linspace(0, F - 1, min(F, max_frames)).astype(int)
    obj, img = [], []
    pose, hands = d2["pose"][rows[fs]], d2["hands"][rows[fs]]
    maps = {"as_labeled": [np.arange(33)], "swapped": [MIRROR], "both": [np.arange(33), MIRROR]}[hyp]
    hmaps = {"as_labeled": [(0, 1)], "swapped": [(1, 0)], "both": [(0, 1), (1, 0)]}[hyp]
    for k, f in enumerate(fs):
        ok = pose[k, :, 2] >= min_conf
        seen = set()
        for m in maps:
            for i in np.where(ok)[0]:
                j = m[i]
                if (i, j) in seen or not np.isfinite(Xp[f, j]).all():
                    continue
                seen.add((i, j))
                obj.append(Xp[f, j])
                img.append(pose[k, i, :2])
        for hm in hmaps:
            for s in (0, 1):
                okh = hands[k, s, :, 2] >= min_conf
                X = Xh[f, hm[s]]
                for i in np.where(okh & np.isfinite(X).all(1))[0]:
                    obj.append(X[i])
                    img.append(hands[k, s, i, :2])
    return np.array(obj, float).reshape(-1, 3), np.array(img, float).reshape(-1, 2)


def estimate_camera(cam, obj, img, pc):
    if len(obj) < 12:
        return None
    ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, cam.K, cam.dist, iterationsCount=pc["iterations"],
                                        reprojectionError=pc["ransac_px"], confidence=0.999,
                                        flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 12:
        return None
    inl = inl.ravel()
    rv, tv = cv2.solvePnPRefineLM(obj[inl], img[inl], cam.K, cam.dist, rv, tv)
    R = cv2.Rodrigues(rv)[0]
    t = tv.ravel()
    proj = cv2.projectPoints(obj[inl], rv, tv, cam.K, cam.dist)[0].reshape(-1, 2)
    return {"R": R, "t": t, "n_inliers": int(len(inl)), "n_pairs": int(len(obj)),
            "median_err_px": float(np.median(np.linalg.norm(proj - img[inl], axis=1)))}


def compare_pose(old, R, t):
    """Rotation (deg) and position (calibration units) change from the file's pose."""
    Rd = old.R if old.det > 0 else old.R @ np.diag([1, 1, -1])   # nearest proper frame for a mirror
    ang = float(np.degrees(np.arccos(np.clip((np.trace(Rd.T @ R) - 1) / 2, -1, 1))))
    return ang, float(np.linalg.norm(old.center - (-R.T @ t)))


# ----------------------------------------------------------------- left/right labels

def _d(a, b):
    return np.linalg.norm(a - b, axis=-1)


def group_costs(detL, detR, projL, projR, min_sep):
    """
    Mean pixel distance of detections to the projections, as labeled and swapped.
    Inputs (F,P,2) with NaN for missing. Only pairs with both projections are used,
    and the same detections enter both costs. Also returns the projection separation.
    """
    both = np.isfinite(projL).all(-1) & np.isfinite(projR).all(-1)
    pl = np.where(both[..., None], projL, np.nan)
    pr = np.where(both[..., None], projR, np.nan)
    s = np.concatenate([_d(detL, pl), _d(detR, pr)], 1)
    w = np.concatenate([_d(detL, pr), _d(detR, pl)], 1)
    sep = nanmedian(_d(pl, pr), axis=1)
    return nanmean(s, 1), nanmean(w, 1), sep


def fix_camera(cam, d2, rows, Xp, Xh, lc):
    """
    Correct left/right labels of one camera. Returns corrected copies of pose and
    hands (aligned frames only, written back into the full arrays) and a log.
    Decision per frame and body group: geometry -> temporal continuity -> uncertain.
    """
    pose = d2["pose"].copy()
    hands = d2["hands"].copy()
    Pp = cam.project(Xp)                         # (F,33,2)
    Ph = cam.project(Xh)                         # (F,2,21,2)
    F = len(rows)
    thr, max_px, gap, min_sep = lc["ratio"], lc["max_px"], lc["temporal_gap"], lc["min_sep_px"]

    def masked(a):
        out = a[..., :2].copy()
        out[a[..., 2] < lc["min_conf"]] = np.nan
        return out

    log = []
    groups = list(POSE_PAIRS.items()) + [("hands", None)]
    for gname, pairs in groups:
        dup_frames = {}
        if pairs is not None:
            li = [l for l, _ in pairs]
            ri = [r for _, r in pairs]
            get = lambda P: (P[:, li], P[:, ri])
            dL, dR = get(masked(pose[rows]))
            pL, pR = Pp[:, li], Pp[:, ri]
        else:
            H = masked(hands[rows])
            pL0 = np.concatenate([Ph[:, 0], Pp[:, 15:16]], 1)
            pR0 = np.concatenate([Ph[:, 1], Pp[:, 16:17]], 1)
            # duplicate pass: both detections sit on the same hand -> keep the closer one there
            a = [[nanmean(_d(np.concatenate([H[:, s], H[:, s, :1]], 1), p), 1) for p in (pL0, pR0)]
                 for s in (0, 1)]
            for f in range(F):
                v = np.array([[a[0][0][f], a[0][1][f]], [a[1][0][f], a[1][1][f]]])
                if not np.isfinite(v).all():
                    continue
                side0, side1 = int(v[0, 1] < v[0, 0]), int(v[1, 1] < v[1, 0])
                if side0 == side1 and min(v[0, side0], v[1, side1]) < max_px:
                    keep = 0 if v[0, side0] <= v[1, side1] else 1
                    r = rows[f]
                    src = hands[r, keep].copy()
                    hands[r, :, :, :2] = np.nan
                    hands[r, :, :, 2] = 0.0
                    hands[r, side0] = src
                    H[f] = np.nan
                    H[f, side0] = masked(src[None])[0]
                    dup_frames[f] = "LR"[side0]
            dL = np.concatenate([H[:, 0], H[:, 0, :1]], 1)          # 21 points + wrist vs pose wrist
            dR = np.concatenate([H[:, 1], H[:, 1, :1]], 1)
            pL = np.concatenate([Ph[:, 0], Pp[:, 15:16]], 1)
            pR = np.concatenate([Ph[:, 1], Pp[:, 16:17]], 1)
        cs, cw, sep = group_costs(dL, dR, pL, pR, min_sep)
        last_f, last_L, last_R = -10 ** 9, None, None
        for f in range(F):
            has_det = np.isfinite(dL[f]).any() or np.isfinite(dR[f]).any()
            if not has_det:
                log.append((f, gname, "no_detection", np.nan))
                continue
            dec, ratio = None, np.nan
            if np.isfinite(cs[f]) and np.isfinite(cw[f]):
                if np.isfinite(sep[f]) and sep[f] < min_sep:
                    dec = "overlap_kept"                              # sides project on top of each other
                else:
                    lo, hi = min(cs[f], cw[f]), max(cs[f], cw[f])
                    ratio = lo / hi if hi > 0 else 1.0
                    if ratio < thr and lo < max_px:
                        dec = "kept" if cs[f] <= cw[f] else "swapped"
            if dec is None and last_L is not None and f - last_f <= gap:
                ts = nanmean(np.concatenate([_d(dL[f], last_L), _d(dR[f], last_R)]), 0)
                tw = nanmean(np.concatenate([_d(dL[f], last_R), _d(dR[f], last_L)]), 0)
                if np.isfinite(ts) and np.isfinite(tw):
                    lo, hi = min(ts, tw), max(ts, tw)
                    ratio = lo / hi if hi > 0 else 1.0
                    if ratio < thr:
                        dec = "kept_temporal" if ts <= tw else "swapped_temporal"
            if dec is None:
                dec = "uncertain"
            swap = dec.startswith("swapped")
            r = rows[f]
            if swap:
                if pairs is not None:
                    pose[r, li + ri] = pose[r, ri + li]
                else:
                    hands[r] = hands[r, ::-1].copy()
            if dec == "uncertain" and lc["uncertain_action"] == "drop":
                if pairs is not None:
                    pose[r, li + ri, :2] = np.nan
                    pose[r, li + ri, 2] = 0.0
                else:
                    hands[r, :, :, :2] = np.nan
                    hands[r, :, :, 2] = 0.0
            elif dec != "uncertain":
                cur_L, cur_R = (dR[f], dL[f]) if swap else (dL[f], dR[f])
                last_f, last_L, last_R = f, cur_L, cur_R
                if pairs is None:                                      # ghost or duplicate hand
                    for s, (dd, pp) in enumerate(((cur_L, pL[f]), (cur_R, pR[f]))):
                        e = nanmean(_d(dd, pp), 0)
                        if np.isfinite(e) and e > 2 * max_px:
                            hands[r, s, :, :2] = np.nan
                            hands[r, s, :, 2] = 0.0
                            dec += "+dropped_" + "LR"[s]
            if f in dup_frames:
                dec += "+duplicate_removed"
            log.append((f, gname, dec, ratio))
    return pose, hands, log
