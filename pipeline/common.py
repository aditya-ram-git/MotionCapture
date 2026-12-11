"""
common.py
Shared utilities for the MediaPipe markerless pipeline:
  - CameraModel: intrinsics (K, dist) + extrinsics (R, t) with JSON save/load
  - iter_frames: memory-safe video iterator that yields (frame_idx, timestamp_ms, frame_bgr),
    reading frames in order (no seeking), so results repeat exactly between runs
  - triangulate_point / reprojection_error: confidence-weighted multi-camera DLT
  - POSE_NAMES / HAND_NAMES: landmark index -> anatomical name
"""
import json
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Landmark naming (index order is fixed by MediaPipe)
# ---------------------------------------------------------------------------
POSE_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
    "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left",
    "mouth_right", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index",
    "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
]
HAND_NAMES = [
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]
POSE = {n: i for i, n in enumerate(POSE_NAMES)}
HAND = {n: i for i, n in enumerate(HAND_NAMES)}


def landmark_columns():
    """Column names used in the 2D landmark CSVs (one CSV per camera per trial)."""
    cols = ["frame", "ts_ms"]
    for n in POSE_NAMES:
        cols += [f"pose_{n}_x", f"pose_{n}_y", f"pose_{n}_c"]
    for side in ("L", "R"):
        for n in HAND_NAMES:
            cols += [f"hand{side}_{n}_x", f"hand{side}_{n}_y", f"hand{side}_{n}_c"]
    return cols


def landmark_keys():
    """Base names of every 2D/3D landmark, e.g. 'pose_left_wrist', 'handR_index_tip'."""
    keys = [f"pose_{n}" for n in POSE_NAMES]
    for side in ("L", "R"):
        keys += [f"hand{side}_{n}" for n in HAND_NAMES]
    return keys


# ---------------------------------------------------------------------------
# Camera model
# ---------------------------------------------------------------------------
class CameraModel:
    def __init__(self, name, K, dist, image_size, R=None, t=None, rms=None):
        self.name = name
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.dist = np.asarray(dist, dtype=np.float64).reshape(-1)
        self.image_size = tuple(int(v) for v in image_size)  # (width, height)
        self.R = np.eye(3) if R is None else np.asarray(R, dtype=np.float64).reshape(3, 3)
        self.t = np.zeros(3) if t is None else np.asarray(t, dtype=np.float64).reshape(3)
        self.rms = rms

    # ---- persistence -------------------------------------------------------
    def to_dict(self):
        return {
            "name": self.name,
            "K": self.K.tolist(),
            "dist": self.dist.tolist(),
            "image_size": list(self.image_size),
            "R": self.R.tolist(),
            "t": self.t.tolist(),
            "rms": self.rms,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(d["name"], d["K"], d["dist"], d["image_size"],
                   d.get("R"), d.get("t"), d.get("rms"))

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))

    # ---- geometry ----------------------------------------------------------
    @property
    def extrinsic(self):
        """3x4 matrix [R | t] mapping world coords to camera coords."""
        return np.hstack([self.R, self.t.reshape(3, 1)])

    @property
    def projection(self):
        """3x4 matrix K [R | t] mapping world coords to pixel coords."""
        return self.K @ self.extrinsic

    def undistort_normalized(self, pts_px):
        """Pixel coordinates (N,2) -> undistorted normalized image coordinates (N,2)."""
        pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 1, 2)
        out = cv2.undistortPoints(pts, self.K, self.dist)  # no P -> normalized coords
        return out.reshape(-1, 2)

    def project(self, X_world):
        """World points (N,3) -> distorted pixel coordinates (N,2)."""
        X = np.asarray(X_world, dtype=np.float64).reshape(-1, 1, 3)
        rvec, _ = cv2.Rodrigues(self.R)
        px, _ = cv2.projectPoints(X, rvec, self.t.reshape(3, 1), self.K, self.dist)
        return px.reshape(-1, 2)

    @property
    def center(self):
        """Camera optical center in world coordinates."""
        return -self.R.T @ self.t


def load_camera_set(path):
    """Load a list of CameraModel from cameras.json (calibration/calibrate_extrinsic.py).
    Accepts the camera block as a dict keyed by name or as a list."""
    with open(path) as f:
        cams = json.load(f)["cameras"]
    if isinstance(cams, dict):
        cams = [dict(d, name=n) for n, d in cams.items()]
    return [CameraModel.from_dict(d) for d in cams]


# ---------------------------------------------------------------------------
# Video iteration
# ---------------------------------------------------------------------------
def video_info(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video {path}")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def iter_frames(path, start=0, stop=None, step=1):
    """Yield (frame_idx, timestamp_ms, frame_bgr). timestamp_ms is derived from frame index
    and fps so it is strictly increasing, which MediaPipe VIDEO mode requires."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    # Read in order from the first frame: seeking with CAP_PROP_POS_FRAMES is not
    # frame-exact on GoPro MP4 files, which would shift frames between runs and cameras.
    idx = 0
    while idx < start:
        if not cap.grab():
            cap.release()
            return
        idx += 1
    while True:
        if stop is not None and idx >= stop:
            break
        if (idx - start) % step == 0:
            ok, frame = cap.read()
            if not ok:
                break
            yield idx, int(round(idx * 1000.0 / fps)), frame
        elif not cap.grab():
            break
        idx += 1
    cap.release()


# ---------------------------------------------------------------------------
# Triangulation
# ---------------------------------------------------------------------------
def triangulate_point(cams, pts_norm, weights=None):
    """
    Confidence-weighted linear triangulation (DLT).
    cams      : list of CameraModel (only those that observed the point)
    pts_norm  : (n_cams, 2) undistorted normalized image coordinates
    weights   : (n_cams,) confidence per camera, or None
    Returns X (3,) in world coordinates.
    """
    n = len(cams)
    if n < 2:
        return np.full(3, np.nan)
    if weights is None:
        weights = np.ones(n)
    A = []
    for cam, (x, y), w in zip(cams, pts_norm, weights):
        P = cam.extrinsic  # normalized coords, so no K
        A.append(w * (x * P[2] - P[0]))
        A.append(w * (y * P[2] - P[1]))
    A = np.asarray(A)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    return X[:3] / X[3]


def reprojection_error(cams, pts_px, X):
    """Mean pixel distance between observed 2D points and the projection of X."""
    errs = [np.linalg.norm(cam.project(X)[0] - p) for cam, p in zip(cams, pts_px)]
    return float(np.mean(errs)), errs
