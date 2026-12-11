"""
Grasp measures from MediaPipe Hands landmarks: lateral pinch, tripod and
cylindrical grasp.

Works with isb_hand.py (same folder). Distances are between landmark points,
which MediaPipe places at joint centers and fingertip ends, not on the skin.
Two fingers touching therefore still show a gap of roughly one finger
thickness. Distances are reported in mm and divided by hand length (wrist to
middle MCP) so that children and adults can be compared.

Landmarks: 0 wrist; 1-4 thumb CMC, MCP, IP, tip; 5-8 index MCP, PIP, DIP, tip;
9-12 middle; 13-16 ring; 17-20 little.

Measures per frame (suffix _r or _l)
  Lateral pinch (thumb pad to the radial side of the index middle phalanx)
    latpinch_dist_mm / _norm   thumb tip to the index PIP-DIP segment
    latpinch_pos               where along that segment the thumb is (0 = PIP, 1 = DIP)
    latpinch_radial_mm         thumb tip offset along the hand's radial axis
                               (+ = thumb on the radial side of the index, as expected)
  Tripod (thumb, index and middle fingertips together)
    tripod_th_ix_mm, tripod_th_mi_mm, tripod_ix_mi_mm   pairwise tip distances
    tripod_max_norm            largest of the three, divided by hand length
    tripod_perimeter_mm        perimeter of the thumb-index-middle tip triangle
  Cylindrical grasp (fingers wrapped around an object, thumb opposed)
    cyl_wrap_radius_mm / _norm median radius of the circle through MCP, PIP,
                               DIP and tip of the four fingers (about the
                               radius of the object for a full wrap)
    cyl_flex_composite         mean ISB MCP + PIP flexion of the four fingers
    cyl_thumb_mi_mm            thumb tip to middle fingertip (closure)
  grasp_label                  rule-based label: lateral_pinch, tripod,
                               cylindrical or other

The labelling thresholds in THRESHOLDS are starting values, not validated
cut-offs. Calibrate them against video-coded frames from your own data before
using the labels as outcomes.
"""

import numpy as np
import pandas as pd

from isb_hand import isb_hand_kinematics, _frame, _unit

FINGERS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
           "ring": (13, 14, 15, 16), "little": (17, 18, 19, 20)}

# Starting thresholds (distances divided by hand length; angles in deg)
THRESHOLDS = {
    "latpinch_max_norm": 0.25,     # thumb tip within this of the index middle phalanx
    "latpinch_min_radial_mm": 0.0, # thumb tip on the radial side of the index
    "latpinch_min_index_pip": 30,  # index PIP flexed (finger curled under the thumb)
    "tripod_max_norm": 0.30,       # all three tip-to-tip distances below this
    "tripod_min_ring_little": 20,  # ring and little PIP flexed, out of the way
    "cyl_min_flex": 60,            # mean MCP + PIP flexion across the four fingers
    "cyl_radius_norm": (0.10, 0.60),
    "cyl_max_thumb_mi_norm": 0.90,  # thumb closed toward the fingers
}


def _seg_point_distance(P, A, B):
    """Distance from points P to segments A-B, and position along the segment (0-1)."""
    AB = B - A
    L2 = np.sum(AB * AB, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.clip(np.sum((P - A) * AB, axis=-1) / L2, 0, 1)
    C = A + s[..., None] * AB
    return np.linalg.norm(P - C, axis=-1), s


def _circle_radius(pts):
    """Least-squares circle radius through 3-D points (frames x k x 3), fitted in their best plane."""
    n = pts.shape[0]
    r = np.full(n, np.nan)
    for i in range(n):
        p = pts[i]
        if not np.all(np.isfinite(p)):
            continue
        c = p.mean(axis=0)
        q = p - c
        _, _, vt = np.linalg.svd(q)
        uv = q @ vt[:2].T                           # coordinates in the best-fit plane
        A = np.column_stack([2 * uv, np.ones(len(uv))])
        b = np.sum(uv ** 2, axis=1)
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        rr = sol[2] + sol[0] ** 2 + sol[1] ** 2
        if rr > 0:
            r[i] = np.sqrt(rr)
    return r


def grasp_metrics(t, H, side, isb=None, thresholds=None):
    """Lateral pinch, tripod and cylindrical grasp measures for one hand.

    t, H, side as in isb_hand_kinematics. Pass a precomputed isb table to save time.
    """
    th = dict(THRESHOLDS, **(thresholds or {}))
    H = np.asarray(H, dtype=float)
    if isb is None:
        isb = isb_hand_kinematics(t, H, side)
    s = side
    W = H[:, 0]
    hand_len = np.nanmedian(np.linalg.norm(H[:, 9] - W, axis=-1))

    # Hand frame (third metacarpal) for the radial direction; mirror the left hand
    Hm = H.copy()
    if side == "l":
        Hm[..., 0] *= -1.0
    volar = _unit(np.cross(Hm[:, 5] - Hm[:, 0], Hm[:, 17] - Hm[:, 0]))
    radial = _frame(Hm[:, 0] - Hm[:, 9], volar)[..., 2]

    out = {"time": np.asarray(t)}

    # Lateral pinch
    d, pos = _seg_point_distance(H[:, 4], H[:, 6], H[:, 7])
    out[f"latpinch_dist_mm_{s}"] = d * 1000
    out[f"latpinch_dist_norm_{s}"] = d / hand_len
    out[f"latpinch_pos_{s}"] = pos
    out[f"latpinch_radial_mm_{s}"] = np.sum((Hm[:, 4] - (Hm[:, 6] + pos[:, None] * (Hm[:, 7] - Hm[:, 6]))) * radial, axis=-1) * 1000

    # Tripod
    d_ti = np.linalg.norm(H[:, 4] - H[:, 8], axis=-1)
    d_tm = np.linalg.norm(H[:, 4] - H[:, 12], axis=-1)
    d_im = np.linalg.norm(H[:, 8] - H[:, 12], axis=-1)
    out[f"tripod_th_ix_mm_{s}"] = d_ti * 1000
    out[f"tripod_th_mi_mm_{s}"] = d_tm * 1000
    out[f"tripod_ix_mi_mm_{s}"] = d_im * 1000
    out[f"tripod_max_norm_{s}"] = np.max(np.stack([d_ti, d_tm, d_im]), axis=0) / hand_len
    out[f"tripod_perimeter_mm_{s}"] = (d_ti + d_tm + d_im) * 1000

    # Cylindrical grasp
    radii = np.stack([_circle_radius(H[:, list(idx)]) for idx in FINGERS.values()], axis=1)
    wrap = np.nanmedian(radii, axis=1) if np.isfinite(radii).any() else np.full(len(H), np.nan)
    out[f"cyl_wrap_radius_mm_{s}"] = wrap * 1000
    out[f"cyl_wrap_radius_norm_{s}"] = wrap / hand_len
    flex = np.mean([isb[f"isb_{f}_mcp_flex_{s}"].values + isb[f"isb_{f}_pip_flex_{s}"].values
                    for f in FINGERS], axis=0) / 2.0
    out[f"cyl_flex_composite_{s}"] = flex
    out[f"cyl_thumb_mi_mm_{s}"] = d_tm * 1000

    # Rule-based label (calibrate thresholds before use)
    df = pd.DataFrame(out)
    ix_pip = isb[f"isb_index_pip_flex_{s}"].values
    rl_pip = np.minimum(isb[f"isb_ring_pip_flex_{s}"].values, isb[f"isb_little_pip_flex_{s}"].values)
    lat = ((df[f"latpinch_dist_norm_{s}"] < th["latpinch_max_norm"])
           & (df[f"latpinch_radial_mm_{s}"] > th["latpinch_min_radial_mm"])
           & (ix_pip > th["latpinch_min_index_pip"])
           & (df[f"tripod_th_ix_mm_{s}"] / 1000 / hand_len > th["latpinch_max_norm"]))
    tri = ((df[f"tripod_max_norm_{s}"] < th["tripod_max_norm"])
           & (rl_pip > th["tripod_min_ring_little"]))
    lo, hi = th["cyl_radius_norm"]
    cyl = ((flex > th["cyl_min_flex"])
           & (df[f"cyl_wrap_radius_norm_{s}"].between(lo, hi))
           & (d_tm / hand_len < th["cyl_max_thumb_mi_norm"])
           & ~tri & ~lat)
    label = np.where(lat, "lateral_pinch", np.where(tri, "tripod", np.where(cyl, "cylindrical", "other")))
    label = np.where(np.isfinite(H).all(axis=(1, 2)), label, "missing")
    df[f"grasp_label_{s}"] = label
    return df
