"""
Camera calibration loading, projection and batched robust triangulation.

The loader accepts the common JSON layouts:
  {"cameras": {name: {...}}}  or  {name: {...}}
and per camera:
  intrinsics:  K | camera_matrix | matrix | intrinsic      (3x3)
  distortion:  dist | distortion | dist_coeffs | distortions (4, 5, 8 or more values)
  rotation:    R | rotation_matrix (3x3)  or  rvec | rotation (3 values)
  translation: tvec | t | translation (3 values)
  image size:  size | image_size | resolution (optional)
Pose convention is set in config.json: "world_to_camera" (Xc = R Xw + t, OpenCV)
or "camera_to_world". A 3x3 rotation with determinant -1 (a mirror) is kept as is
so it can be detected; projection here does not require a proper rotation.
"""
from __future__ import annotations

import copy
import json
import warnings

import cv2
import numpy as np

K_KEYS = ("K", "camera_matrix", "matrix", "intrinsic", "intrinsics")
D_KEYS = ("dist", "distortion", "dist_coeffs", "distortions")
RM_KEYS = ("R", "rotation_matrix")
RV_KEYS = ("rvec", "rotation", "r")
T_KEYS = ("tvec", "t", "translation")
S_KEYS = ("size", "image_size", "resolution")


def _find(d, keys):
    for k in keys:
        if k in d:
            return k
    return None


class Cam:
    def __init__(self, name, K, dist, R, t, size=None):
        self.name = name
        self.K = np.asarray(K, float).reshape(3, 3)
        d = np.zeros(8)
        dd = np.asarray(dist, float).ravel()[:8]
        d[:len(dd)] = dd
        self.dist = d
        self.R = np.asarray(R, float).reshape(3, 3)
        self.t = np.asarray(t, float).ravel()
        self.size = None if size is None else tuple(int(s) for s in size)

    @property
    def det(self):
        return float(np.linalg.det(self.R))

    @property
    def center(self):
        return -np.linalg.solve(self.R, self.t)

    @property
    def view_dir(self):
        """Optical axis in world coordinates (camera +Z)."""
        v = np.linalg.solve(self.R, np.array([0.0, 0.0, 1.0]))
        return v / np.linalg.norm(v)

    def project(self, X):
        """World points (..., 3) -> pixels (..., 2); NaN in, NaN out; behind camera -> NaN."""
        X = np.asarray(X, float)
        shp = X.shape[:-1]
        Xc = X.reshape(-1, 3) @ self.R.T + self.t
        z = Xc[:, 2]
        with np.errstate(invalid="ignore", divide="ignore"):
            x, y = Xc[:, 0] / z, Xc[:, 1] / z
        k1, k2, p1, p2, k3, k4, k5, k6 = self.dist
        r2 = x * x + y * y
        rad = (1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3) / (1 + k4 * r2 + k5 * r2 ** 2 + k6 * r2 ** 3)
        xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        uv = np.stack([self.K[0, 0] * xd + self.K[0, 1] * yd + self.K[0, 2],
                       self.K[1, 1] * yd + self.K[1, 2]], 1)
        uv[~(z > 0)] = np.nan
        return uv.reshape(*shp, 2)

    def normalize(self, uv):
        uv = np.asarray(uv, float).reshape(-1, 1, 2)
        return cv2.undistortPoints(uv, self.K, self.dist).reshape(-1, 2)


def load_calibration(path, convention="world_to_camera"):
    raw = json.load(open(path))
    root = raw["cameras"] if "cameras" in raw and isinstance(raw["cameras"], dict) else raw
    cams, info = {}, {}
    for name, c in root.items():
        if not isinstance(c, dict):
            continue
        kk, dk, tk = _find(c, K_KEYS), _find(c, D_KEYS), _find(c, T_KEYS)
        rk = _find(c, RM_KEYS) or _find(c, RV_KEYS)
        if not (kk and rk and tk):
            continue
        rot = np.asarray(c[rk], float)
        is_matrix = rot.size == 9
        R = rot.reshape(3, 3) if is_matrix else cv2.Rodrigues(rot.reshape(3, 1))[0]
        t = np.asarray(c[tk], float).ravel()
        if convention == "camera_to_world":          # stored pose is camera -> world
            R, t = R.T, -R.T @ t
        sk = _find(c, S_KEYS)
        cams[name] = Cam(name, c[kk], c[dk] if dk else np.zeros(5), R, t, c[sk] if sk else None)
        info[name] = {"rot_key": rk, "is_matrix": is_matrix, "t_key": tk}
    if not cams:
        raise ValueError(f"no cameras recognized in {path}")
    return cams, raw, info


def save_calibration(raw, info, cams, path, convention="world_to_camera", changed=()):
    """Write a copy of the original file with only the changed cameras' pose replaced."""
    out = copy.deepcopy(raw)
    root = out["cameras"] if "cameras" in out and isinstance(out["cameras"], dict) else out
    for name in changed:
        c, i = cams[name], info[name]
        R, t = c.R, c.t
        if convention == "camera_to_world":
            R, t = R.T, -R.T @ t
        root[name][i["rot_key"]] = (R.tolist() if i["is_matrix"]
                                    else cv2.Rodrigues(R)[0].ravel().tolist())
        root[name][i["t_key"]] = t.tolist()
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


def triangulate_batch(cams, uv, conf, max_err_px, min_views=2, min_conf=0.0):
    """
    Robust weighted DLT for many points at once.
    cams: list of V Cam; uv: (N, V, 2) pixels with NaN for missing; conf: (N, V).
    Repeatedly drops the worst view of any point whose reprojection error exceeds
    max_err_px while more than min_views remain. Returns X (N,3) with NaN where it
    fails, mean reprojection error (N,), views used (N, V).
    """
    N, V = uv.shape[:2]
    ok = np.isfinite(uv).all(2) & (np.nan_to_num(conf) > min_conf)
    norm = np.zeros((N, V, 2))
    for v, c in enumerate(cams):
        if ok[:, v].any():
            norm[ok[:, v], v] = c.normalize(uv[ok[:, v], v])
    P = np.stack([np.hstack([c.R, c.t[:, None]]) for c in cams])          # (V,3,4)
    w = np.where(ok, np.maximum(np.nan_to_num(conf), 1e-3), 0.0)
    X = np.full((N, 3), np.nan)
    err = np.full((N, V), np.nan)
    for _ in range(V):
        A = np.concatenate([w[..., None] * (norm[..., :1] * P[None, :, 2] - P[None, :, 0]),
                            w[..., None] * (norm[..., 1:] * P[None, :, 2] - P[None, :, 1])], 1)
        n_ok = (w > 0).sum(1)
        sel = n_ok >= min_views
        X[:] = np.nan
        if sel.any():
            h = np.linalg.svd(A[sel])[2][:, -1]
            with np.errstate(invalid="ignore", divide="ignore"):
                X[sel] = h[:, :3] / h[:, 3:]
        err[:] = np.nan
        for v, c in enumerate(cams):
            m = w[:, v] > 0
            if m.any():
                err[m, v] = np.linalg.norm(c.project(X[m]) - uv[m, v], axis=1)
        e = np.where(w > 0, np.nan_to_num(err, nan=1e9), -1.0)
        worst = e.argmax(1)
        bad = (e.max(1) > max_err_px) & (n_ok > min_views)
        if not bad.any():
            break
        w[np.where(bad)[0], worst[bad]] = 0.0
    fail = ((w > 0).sum(1) < min_views) | (np.where(w > 0, np.nan_to_num(err, nan=1e9), 0).max(1) > max_err_px)
    X[fail] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        merr = np.nanmean(np.where(w > 0, err, np.nan), 1) if N else np.zeros(0)
    return X, merr, w > 0
