"""
ISB joint coordinate systems for the fingers and thumb from MediaPipe Hands.

Reference
    Wu G, van der Helm FCT, Veeger HEJ, et al. (2005). ISB recommendation on
    definitions of joint coordinate systems of various joints for the reporting
    of human joint motion. Part II: shoulder, elbow, wrist and hand.
    J Biomech 38(5):981-992. https://doi.org/10.1016/j.jbiomech.2004.05.042

Conventions (ISB, right hand; the left hand is mirrored so signs match)
    Segment axes:  Y along the bone, pointing proximally (distal head -> base)
                   X volar
                   Z radial  (Z = X x Y)
    Joint angles (Grood and Suntay JCS, equal to an intrinsic Z-X-Y sequence):
        e1 = Z of the proximal segment     -> flexion (+) / extension (-)
        e2 = floating axis (e3 x e1)       -> ulnar deviation (+) / radial deviation (-)
        e3 = Y of the distal segment       -> axial rotation, pronation (+)
    Neutral (0 deg): proximal and distal frames aligned. For MCP 2-5 the
    proximal frame is the third metacarpal (the ISB default), so 0 deg means
    the proximal phalanx lies parallel to the third metacarpal.

What MediaPipe allows, and what it does not
    * MediaPipe gives one point per joint and no metacarpal bases, so the
      metacarpal and phalanx Y axes come from landmark pairs, and the wrist
      landmark stands in for the metacarpal bases.
    * Rotation of a phalanx about its own long axis cannot be seen with one
      point per joint. Each phalanx's Z axis is therefore taken from its
      parent segment (projected onto the plane perpendicular to the bone).
      Axial rotation is zero by construction and is not reported.
    * PIP, DIP and thumb IP deviation are close to zero by anatomy and mostly
      noise here, so only flexion is reported for those joints.
    * Thumb CMC: ISB uses a trapezium frame (Cooney et al. 1981). MediaPipe has
      no trapezium point, so a pseudo-trapezium frame is built from the hand:
      Z = hand volar axis, Y = hand proximal axis, X = hand ulnar axis. CMC
      flexion (+) moves the thumb ulnarly across the palm; CMC e2 (+) moves it
      dorsally (adduction), so palmar abduction is negative. The MediaPipe CMC
      landmark is estimated, not tracked, so treat thumb CMC angles as
      approximate. Referencing them to a static posture (static_offsets) is
      recommended.

Landmarks (MediaPipe Hands): 0 wrist; 1-4 thumb CMC, MCP, IP, tip;
5-8 index MCP, PIP, DIP, tip; 9-12 middle; 13-16 ring; 17-20 little.

Usage
    from isb_hand import isb_hand_kinematics, static_offsets, apply_offsets
    df = isb_hand_kinematics(t, H, "r")      # H: frames x 21 x 3, meters
    off = static_offsets(df, t0=2.0, t1=5.0) # optional: neutral = static posture
    df_ref = apply_offsets(df, off)
"""

import numpy as np
import pandas as pd

FINGERS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
           "ring": (13, 14, 15, 16), "little": (17, 18, 19, 20)}

# Proximal frame for the MCP 2-5 joints:
#   "third_metacarpal": ISB default (neutral = parallel to the third metacarpal)
#   "own_metacarpal":   each finger's own metacarpal, base approximated by the wrist
MCP_REFERENCE = "third_metacarpal"


# ------------------------------ vector helpers ------------------------------
def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 1e-12, v / n, np.nan)


def _frame(y, x_hint):
    """Right-handed frame (columns X, Y, Z) with Y exact and X closest to x_hint."""
    y = _unit(y)
    x = _unit(x_hint - np.sum(x_hint * y, axis=-1, keepdims=True) * y)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=-1)            # frames x 3 x 3


def _frame_from_z(y, z_hint):
    """Right-handed frame with Y exact and Z closest to z_hint (child segments)."""
    y = _unit(y)
    z = _unit(z_hint - np.sum(z_hint * y, axis=-1, keepdims=True) * y)
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=-1)


def jcs_angles(R_prox, R_dist):
    """Grood-Suntay / ISB angles (deg): flexion, ulnar deviation, axial rotation.

    R = R_prox^T R_dist = Rz(a) Rx(b) Ry(c)
    """
    R = np.einsum("nji,njk->nik", R_prox, R_dist)
    b = np.arcsin(np.clip(R[:, 2, 1], -1, 1))
    a = np.arctan2(-R[:, 0, 1], R[:, 1, 1])
    c = np.arctan2(-R[:, 2, 0], R[:, 2, 2])
    return np.degrees(a), np.degrees(b), np.degrees(c)


# ------------------------------- main function -------------------------------
def isb_hand_kinematics(t, H, side, mcp_reference=None):
    """ISB finger and thumb joint angles (deg) for one hand.

    t     : (n,) time in s
    H     : (n, 21, 3) triangulated MediaPipe Hands landmarks
    side  : "r" or "l"
    Returns a DataFrame with a time column and isb_* angle columns.
    """
    mcp_reference = mcp_reference or MCP_REFERENCE
    H = np.asarray(H, dtype=float).copy()
    if side == "l":
        H[..., 0] *= -1.0          # mirror: left hand becomes a right hand, ISB signs kept
    W = H[:, 0]

    # Palm normal (volar) from the wrist and the index and little MCPs
    volar = _unit(np.cross(H[:, 5] - W, H[:, 17] - W))

    # Third metacarpal = hand segment (also the ISB reference for MCP 2-5)
    R_hand = _frame(W - H[:, 9], volar)

    out = {"time": np.asarray(t)}
    for name, (mcp, pip, dip, tip) in FINGERS.items():
        if mcp_reference == "own_metacarpal":
            R_mc = _frame(W - H[:, mcp], volar)
        else:
            R_mc = R_hand
        R_pp = _frame_from_z(H[:, mcp] - H[:, pip], R_mc[..., 2])
        R_mp = _frame_from_z(H[:, pip] - H[:, dip], R_pp[..., 2])
        R_dp = _frame_from_z(H[:, dip] - H[:, tip], R_mp[..., 2])

        f, d, _ = jcs_angles(R_mc, R_pp)
        out[f"isb_{name}_mcp_flex_{side}"] = f
        out[f"isb_{name}_mcp_uldev_{side}"] = d     # + ulnar, - radial
        out[f"isb_{name}_pip_flex_{side}"] = jcs_angles(R_pp, R_mp)[0]
        out[f"isb_{name}_dip_flex_{side}"] = jcs_angles(R_mp, R_dp)[0]

    # Thumb: pseudo-trapezium frame from the hand (Z volar, Y proximal, X ulnar)
    R_trap = np.stack([-R_hand[..., 2], R_hand[..., 1], R_hand[..., 0]], axis=-1)
    R_tmc = _frame_from_z(H[:, 1] - H[:, 2], R_trap[..., 2])   # first metacarpal
    R_tpp = _frame_from_z(H[:, 2] - H[:, 3], R_tmc[..., 2])    # proximal phalanx
    R_tdp = _frame_from_z(H[:, 3] - H[:, 4], R_tpp[..., 2])    # distal phalanx

    f, d, _ = jcs_angles(R_trap, R_tmc)
    out[f"isb_thumb_cmc_flex_{side}"] = f           # + ulnar across the palm
    out[f"isb_thumb_cmc_add_{side}"] = d            # + adduction, - palmar abduction
    f, d, _ = jcs_angles(R_tmc, R_tpp)
    out[f"isb_thumb_mcp_flex_{side}"] = f
    out[f"isb_thumb_mcp_dev_{side}"] = d
    out[f"isb_thumb_ip_flex_{side}"] = jcs_angles(R_tpp, R_tdp)[0]
    return pd.DataFrame(out)


# ------------------------- static-posture referencing -------------------------
def static_offsets(df, t0, t1):
    """Median of every isb_* angle between t0 and t1 s (a still, neutral posture)."""
    win = df[(df["time"] >= t0) & (df["time"] <= t1)]
    cols = [c for c in df.columns if c.startswith("isb_")]
    return win[cols].median()


def apply_offsets(df, offsets):
    """Subtract static offsets so that 0 deg = the static posture."""
    out = df.copy()
    for c, v in offsets.items():
        if c in out:
            out[c] = out[c] - v
    return out
