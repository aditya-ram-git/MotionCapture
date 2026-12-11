"""
Reading and writing the per-camera 2D MediaPipe landmark CSVs, and the left/right
structure of the MediaPipe models.

Column names come from config.json ("landmarks_2d"):
  pose_column: e.g. "pose_{name}_{f}"      name = landmark name (or {i} = index 0..32)
  hand_column: e.g. "{hand}_{name}_{f}"    hand = token for left/right slot
  hand_tokens: {"L": "lhand", "R": "rhand"}
  fields:      {"x": "x", "y": "y", "c": "vis"}   pose confidence column (may be missing)
  hand_fields: {"x": "x", "y": "y", "c": "score"} hand confidence column (may be missing)
  coords:      "pixels" or "normalized" (0..1, multiplied by image width and height)
In memory: pose (F,33,3) and hands (F,2,21,3) as [u, v, conf] in pixels,
hand slot 0 = labeled left, slot 1 = labeled right.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

# (left index, right index) pairs of the 33-point pose model, grouped by body part
POSE_PAIRS = {
    "face": [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)],
    "arms": [(11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22)],
    "legs": [(23, 24), (25, 26), (27, 28), (29, 30), (31, 32)],
}
MIRROR = np.arange(33)
for _pairs in POSE_PAIRS.values():
    for _l, _r in _pairs:
        MIRROR[_l], MIRROR[_r] = _r, _l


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


def _cols(cfg):
    """Column names. Patterns may use {i} (landmark index) or {name} (landmark name)."""
    c = cfg["landmarks_2d"]
    f, hf = c["fields"], c.get("hand_fields", c["fields"])
    pose = {(i, k): c["pose_column"].format(i=i, name=POSE_NAMES[i], f=f[k])
            for i in range(33) for k in ("x", "y", "c")}
    hand = {(s, i, k): c["hand_column"].format(hand=c["hand_tokens"]["LR"[s]], i=i, name=HAND_NAMES[i], f=hf[k])
            for s in (0, 1) for i in range(21) for k in ("x", "y", "c")}
    return pose, hand


def load_2d(path, cfg, size=None):
    df = pd.read_csv(path)
    lc = cfg["landmarks_2d"]
    pcol, hcol = _cols(cfg)
    F = len(df)
    sx, sy = (size if lc.get("coords", "pixels") == "normalized" else (1.0, 1.0))
    if lc.get("coords", "pixels") == "normalized" and size is None:
        raise ValueError("normalized coordinates need the image size in the calibration file "
                         "or 'image_size' in config.json")

    def get(col, scale=1.0, default=np.nan):
        return df[col].to_numpy(float) * scale if col in df.columns else np.full(F, default)

    pose = np.full((F, 33, 3), np.nan)
    for i in range(33):
        pose[:, i, 0] = get(pcol[(i, "x")], sx)
        pose[:, i, 1] = get(pcol[(i, "y")], sy)
        pose[:, i, 2] = get(pcol[(i, "c")], default=1.0)
    hands = np.full((F, 2, 21, 3), np.nan)
    for s in (0, 1):
        for i in range(21):
            hands[:, s, i, 0] = get(hcol[(s, i, "x")], sx)
            hands[:, s, i, 1] = get(hcol[(s, i, "y")], sy)
            hands[:, s, i, 2] = get(hcol[(s, i, "c")], default=1.0)
    for a in (pose, hands):                       # a missing point has no confidence
        miss = ~np.isfinite(a[..., :2]).all(-1)
        a[..., 2][miss] = 0.0
    fcol = lc.get("frame_column", "frame")
    frames = df[fcol].to_numpy(int) if fcol in df.columns else np.arange(F)
    found = sum(c in df.columns for c in list(pcol.values()) + list(hcol.values()))
    return {"frame": frames, "pose": pose, "hands": hands, "df": df, "n_cols_found": found}


def save_2d(data, path_out, cfg, size=None):
    df = data["df"].copy()
    lc = cfg["landmarks_2d"]
    pcol, hcol = _cols(cfg)
    sx, sy = (size if lc.get("coords", "pixels") == "normalized" else (1.0, 1.0))
    for i in range(33):
        for k, j, s in (("x", 0, sx), ("y", 1, sy), ("c", 2, 1.0)):
            if pcol[(i, k)] in df.columns:
                df[pcol[(i, k)]] = data["pose"][:, i, j] / s
    for h in (0, 1):
        for i in range(21):
            for k, j, s in (("x", 0, sx), ("y", 1, sy), ("c", 2, 1.0)):
                if hcol[(h, i, k)] in df.columns:
                    df[hcol[(h, i, k)]] = data["hands"][:, h, i, j] / s
    df.to_csv(path_out, index=False)


def nanmean(a, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def nanmedian(a, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=axis)
