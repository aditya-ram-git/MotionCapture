"""
calib_common.py
Shared code for the six-camera ChArUco calibration and the ChArUco cube check.

  - board and cube definitions from calib_config.json
  - ChArUco detection (board, and each cube face from one marker pass)
  - camera files: read and write cameras.json
  - video reading in frame order (no seeking: seeking is not exact on GoPro files)
  - multi-camera triangulation

cameras.json format (also read by pipeline/common.py and handedness/):
  {"ref": "cam1",
   "world": {"origin": "...", "axes": "..."},
   "cameras": {"cam1": {"name": "cam1", "K": 3x3, "dist": [k1 k2 p1 p2 k3],
                        "image_size": [w, h], "R": 3x3, "t": [3], "rms": ...}, ...}}
  R and t map world to camera coordinates: X_cam = R X_world + t (OpenCV convention).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

DICTS = {n: getattr(cv2.aruco, n) for n in dir(cv2.aruco) if n.startswith("DICT_")}

# Cube faces: outward normal and the printed image's x axis (left to right), in the
# cube frame (X right, Y away from the participant, Z up). The printed image's y axis
# (top to bottom) is then  y = (-normal) x x : on the four side faces the top of the
# print points up; on the top face the top of the print points to +Y (the "back" face);
# on the bottom face the top of the print points to -Y (the "front" face).
CUBE_FACES = {
    "top":    ((0, 0, 1),  (1, 0, 0)),
    "bottom": ((0, 0, -1), (1, 0, 0)),
    "right":  ((1, 0, 0),  (0, 1, 0)),
    "left":   ((-1, 0, 0), (0, -1, 0)),
    "back":   ((0, 1, 0),  (-1, 0, 0)),
    "front":  ((0, -1, 0), (1, 0, 0)),
}


# --------------------------------------------------------------------------- config
def load_config(path):
    with open(path) as f:
        return json.load(f)


def make_board(bcfg):
    """The large calibration board (ChArUco) from the 'board' block of the config."""
    d = cv2.aruco.getPredefinedDictionary(DICTS[bcfg["dictionary"]])
    board = cv2.aruco.CharucoBoard((bcfg["squares_x"], bcfg["squares_y"]),
                                   bcfg["square_len_m"], bcfg["marker_len_m"], d)
    board.setLegacyPattern(bool(bcfg.get("legacy_pattern", False)))
    return board


def make_detector(board):
    params = cv2.aruco.CharucoParameters()
    params.tryRefineMarkers = True
    det_params = cv2.aruco.DetectorParameters()
    det_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.CharucoDetector(board, params, det_params)


def detect_board(gray, detector, board, min_corners=6):
    """ChArUco corners of one board. Returns (obj (N,3), img (N,2), ids (N,)) or None."""
    ch_corners, ch_ids, _, _ = detector.detectBoard(gray)
    if ch_ids is None or len(ch_ids) < min_corners:
        return None
    obj, img = board.matchImagePoints(ch_corners, ch_ids)
    if obj is None or len(obj) < min_corners:
        return None
    return obj.reshape(-1, 3).astype(np.float64), img.reshape(-1, 2).astype(np.float64), ch_ids.ravel()


# --------------------------------------------------------------------------- cubes
class Cube:
    """A cube with one small ChArUco board centered on each face.

    edge_m      : caliper-measured cube edge
    squares     : squares per side of each face board (3 gives 4 corners and 4 markers per face)
    board_m     : printed width of each face board, measured (default edge - 2 * margin)
    """

    def __init__(self, c):
        self.name = c["name"]
        self.edge = float(c["edge_m"])
        self.squares = int(c.get("squares", 3))
        self.board_len = float(c.get("board_m", self.edge - 2 * c.get("margin_m", 0.002)))
        self.square_len = self.board_len / self.squares
        self.marker_len = self.square_len * float(c.get("marker_ratio", 0.75))
        self.dict = cv2.aruco.getPredefinedDictionary(DICTS[c["dictionary"]])
        n_markers = (self.squares * self.squares) // 2
        first = int(c["first_marker_id"])
        self.faces, self.boards, self.detectors, self.marker_ids = [], {}, {}, {}
        for k, face in enumerate(CUBE_FACES):
            ids = np.arange(first + k * n_markers, first + (k + 1) * n_markers, dtype=np.int32)
            b = cv2.aruco.CharucoBoard((self.squares, self.squares), self.square_len, self.marker_len,
                                       self.dict, ids)
            self.faces.append(face)
            self.boards[face] = b
            self.detectors[face] = make_detector(b)
            self.marker_ids[face] = set(ids.tolist())
        self.n_corners = (self.squares - 1) ** 2
        self.last_marker_id = first + 6 * n_markers - 1

    def face_frame(self, face):
        """Rotation (columns = print x, print y, into-the-cube) and origin of a face board in the cube frame."""
        n, x = (np.array(v, float) for v in CUBE_FACES[face])
        y = np.cross(-n, x)
        R = np.stack([x, y, -n], axis=1)
        # board origin (print top-left) sits at face center - half board along x and y
        o = n * self.edge / 2 - (x + y) * self.board_len / 2
        return R, o

    def corner_model(self, face):
        """Face corner positions: in the face board frame (N,3) and in the cube frame (N,3)."""
        P = self.boards[face].getChessboardCorners().reshape(-1, 3).astype(np.float64)
        R, o = self.face_frame(face)
        return P, P @ R.T + o

    def detect(self, gray, marker_corners, marker_ids):
        """Corners of every face seen in this image, from one marker detection pass.
        Returns {face: (corner_ids (N,), img (N,2))}."""
        out = {}
        if marker_ids is None:
            return out
        ids = marker_ids.ravel()
        for face in self.faces:
            keep = [i for i, m in enumerate(ids) if int(m) in self.marker_ids[face]]
            if not keep:
                continue
            mc = tuple(marker_corners[i] for i in keep)
            mi = marker_ids[keep]
            cc, ci, _, _ = self.detectors[face].detectBoard(gray, markerCorners=mc, markerIds=mi)
            if ci is not None and len(ci) >= 2:
                out[face] = (ci.ravel(), cc.reshape(-1, 2).astype(np.float64))
        return out


# --------------------------------------------------------------------------- cameras
def load_cameras(path):
    """Read cameras.json (dict or list form). Returns (cams {name: dict}, ref, raw)."""
    with open(path) as f:
        raw = json.load(f)
    cams = raw["cameras"]
    if isinstance(cams, list):
        cams = {c["name"]: c for c in cams}
    out = {}
    for n, c in cams.items():
        out[n] = {"name": n, "K": np.array(c["K"], float), "dist": np.array(c["dist"], float).ravel(),
                  "image_size": tuple(c["image_size"]),
                  "R": np.array(c.get("R", np.eye(3)), float), "t": np.array(c.get("t", np.zeros(3)), float).ravel(),
                  "rms": c.get("rms")}
    return out, raw.get("ref", next(iter(out))), raw


def load_intrinsics(path):
    """One camera's intrinsics JSON from calibrate_intrinsic.py."""
    with open(path) as f:
        c = json.load(f)
    return {"name": c["name"], "K": np.array(c["K"], float), "dist": np.array(c["dist"], float).ravel(),
            "image_size": tuple(c["image_size"]), "R": np.eye(3), "t": np.zeros(3), "rms": c.get("rms")}


def save_cameras(path, cams, ref, extra=None):
    out = {"ref": ref}
    out.update(extra or {})
    out["cameras"] = {n: {"name": n, "K": c["K"].tolist(), "dist": np.asarray(c["dist"]).ravel().tolist(),
                          "image_size": list(c["image_size"]), "R": np.asarray(c["R"]).tolist(),
                          "t": np.asarray(c["t"]).ravel().tolist(), "rms": c.get("rms"),
                          **{k: v for k, v in c.items() if k.startswith("qc_")}}
                      for n, c in cams.items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


def camera_center(c):
    return -c["R"].T @ c["t"]


def undistort_px(c, pts):
    """Distorted pixels (N,2) -> undistorted pixels (N,2) of an ideal camera with the same K."""
    p = np.asarray(pts, float).reshape(-1, 1, 2)
    return cv2.undistortPoints(p, c["K"], c["dist"], P=c["K"]).reshape(-1, 2)


def project(c, X):
    """World points (N,3) -> distorted pixels (N,2)."""
    rv, _ = cv2.Rodrigues(c["R"])
    px, _ = cv2.projectPoints(np.asarray(X, float).reshape(-1, 1, 3), rv, c["t"].reshape(3, 1), c["K"], c["dist"])
    return px.reshape(-1, 2)


def triangulate(cams, pts_px):
    """DLT triangulation of one point from >= 2 cameras (lists of camera dicts and (2,) pixels)."""
    A = []
    for c, p in zip(cams, pts_px):
        x, y = cv2.undistortPoints(np.asarray(p, float).reshape(1, 1, 2), c["K"], c["dist"]).ravel()
        P = np.hstack([c["R"], c["t"].reshape(3, 1)])
        A.append(x * P[2] - P[0])
        A.append(y * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    X = Vt[-1]
    return X[:3] / X[3]


# --------------------------------------------------------------------------- video
def video_info(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video {path}")
    info = {"fps": cap.get(cv2.CAP_PROP_FPS), "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    return info


def iter_frames(path, wanted=None, step=1):
    """Yield (frame_index, frame_bgr) reading in order from the start of the file.
    wanted: optional set of frame indices to decode (others are skipped with grab())."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video {path}")
    last = max(wanted) if wanted else None
    idx = 0
    while True:
        take = (idx in wanted) if wanted is not None else (idx % step == 0)
        if take:
            ok, frame = cap.read()
            if not ok:
                break
            yield idx, frame
        else:
            if not cap.grab():
                break
        idx += 1
        if last is not None and idx > last:
            break
    cap.release()


def load_sync(path, names):
    """sync.json from pipeline/02_sync_cameras.py. k_ref = k_cam + offset_frames[cam]."""
    if path is None:
        return {n: 0 for n in names}
    with open(path) as f:
        s = json.load(f)
    return {n: int(s["offset_frames"].get(n, 0)) for n in names}


def parse_pairs(items):
    return dict(it.split("=", 1) for it in items)
