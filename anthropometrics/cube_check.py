"""
Accuracy check of the six-camera MediaPipe setup with a small and a large cube,
measured through the hand (pinch method).

MediaPipe does not detect the cube, so each cube is measured through the hand:
the cube is pinched between the thumb pad and the index pad on opposite faces,
and the 3D distance from thumb tip to index tip (MediaPipe landmarks 4 and 8)
should equal the cube edge plus the thickness of the two finger pads.

With two cube sizes the two unknowns separate:
    aperture = slope * edge + offset
    slope  -> metric scale of the system (1.00 is perfect)
    offset -> finger pad thickness for this person (about 1 to 2 cm)
The spread of the holds around the fitted line is the accuracy across the volume.

For a camera-only check with ChArUco cubes (no hand involved), use
calibration/charuco_cube.py instead. Doing both separates camera error from
fingertip error.

Recording (all six cameras): pinch one cube and hold it still for about 3 s at
each of 5 to 8 places across the task space (center, left, right, near, far,
high), then repeat with the other cube. One file per cube, or one file for both
(the code separates them by aperture).

    python cube_check.py --config anthro_config.json --small-cm 2.5 --large-cm 5.0 \
        --small session01/3d/cube_small.csv --large session01/3d/cube_large.csv \
        --hand R --out session01/anthro/cube_check

    python cube_check.py --config anthro_config.json --small-cm 2.5 --large-cm 5.0 \
        --both session01/3d/cubes.csv --hand R --out session01/anthro/cube_check
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import anthro as A


def find_holds(thumb, index, t, cc):
    """Still pinch periods: both tips slow and aperture steady for at least min_hold_s."""
    ap = np.linalg.norm(thumb - index, axis=1) * 100                    # cm
    dt = np.median(np.diff(t))
    w = max(3, int(round(0.25 / dt)))
    k = np.ones(w) / w

    def smooth(x):
        x = pd.Series(x).interpolate(limit=3, limit_area="inside").to_numpy()
        return np.convolve(x, k, mode="same")

    # speed from smoothed positions, displacement over 0.5 s (frame differences are mostly jitter)
    h = max(1, int(round(0.25 / dt)))
    v = np.zeros(len(t))
    for P in (thumb, index):
        Ps = np.stack([smooth(P[:, i]) for i in range(3)], 1)
        sp = np.full(len(t), np.nan)
        sp[h:-h] = np.linalg.norm(Ps[2 * h:] - Ps[:-2 * h], axis=1) / (2 * h * dt) * 100
        v = np.fmax(v, sp)
    ap_s = smooth(ap)
    still = (v < cc["max_tip_speed_cm_s"]) & np.isfinite(ap)
    holds, i, n_min = [], 0, int(round(cc["min_hold_s"] / dt))
    while i < len(t):
        if not still[i]:
            i += 1
            continue
        j = i
        while j < len(t) and still[j]:
            j += 1
        if j - i >= n_min:
            seg = ap[i:j]
            fin = np.isfinite(seg)
            if fin.mean() >= cc["min_valid_frac"] and np.nanstd(ap_s[i:j]) <= cc["max_aperture_sd_cm"]:
                mid = (thumb[i:j] + index[i:j]) / 2
                # distance between median tip positions: averaging before the norm avoids
                # the upward bias that landmark jitter adds to a frame-by-frame distance
                d = np.linalg.norm(np.nanmedian(thumb[i:j], 0) - np.nanmedian(index[i:j], 0)) * 100
                holds.append({"start_s": float(t[i]), "end_s": float(t[j - 1]),
                              "aperture_cm": float(d),
                              "aperture_sd_cm": float(np.nanstd(seg)),
                              "x_m": float(np.nanmedian(mid[:, 0])), "y_m": float(np.nanmedian(mid[:, 1])),
                              "z_m": float(np.nanmedian(mid[:, 2]))})
        i = j
    return holds


def split_by_size(holds, small_cm, large_cm):
    """One recording with both cubes: split the holds at the largest gap in aperture."""
    if len(holds) < 2:
        return holds, []
    ap = np.array([h["aperture_cm"] for h in holds])
    order = np.sort(ap)
    gap = np.argmax(np.diff(order))
    if order[gap + 1] - order[gap] < 0.5 * (large_cm - small_cm):
        raise SystemExit("holds in this file do not separate into two sizes; use --small and --large files")
    thr = (order[gap] + order[gap + 1]) / 2
    return [h for h in holds if h["aperture_cm"] < thr], [h for h in holds if h["aperture_cm"] >= thr]


def fit(holds_s, holds_l, small_cm, large_cm):
    x = np.r_[[small_cm] * len(holds_s), [large_cm] * len(holds_l)]
    y = np.r_[[h["aperture_cm"] for h in holds_s], [h["aperture_cm"] for h in holds_l]]
    X = np.c_[x, np.ones_like(x)]
    (slope, offset), *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ [slope, offset]
    dof = max(1, len(y) - 2)
    cov = np.linalg.inv(X.T @ X) * (res @ res / dof)
    # each hold's cube size estimated with this person's pad offset, scale assumed 1
    est = y - offset
    return {"slope": float(slope), "slope_se": float(np.sqrt(cov[0, 0])),
            "offset_cm": float(offset), "offset_se_cm": float(np.sqrt(cov[1, 1])),
            "residual_sd_cm": float(np.std(res, ddof=2)) if len(y) > 2 else np.nan,
            "max_abs_residual_cm": float(np.abs(res).max()),
            "n_small": len(holds_s), "n_large": len(holds_l)}, res, est


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--small-cm", type=float, required=True, help="small cube edge, caliper-measured")
    ap.add_argument("--large-cm", type=float, required=True, help="large cube edge, caliper-measured")
    ap.add_argument("--small", help="3D CSV with the small cube holds")
    ap.add_argument("--large", help="3D CSV with the large cube holds")
    ap.add_argument("--both", help="one 3D CSV with holds of both cubes")
    ap.add_argument("--hand", choices=["L", "R"], default="R")
    ap.add_argument("--out", required=True, help="output prefix")
    a = ap.parse_args()

    cfg = json.load(open(a.config))
    lm, cc = cfg["landmarks"], cfg["cube"]
    names = [f"{a.hand}_thumb_tip", f"{a.hand}_index_tip"]

    def holds_from(path):
        pts, t = A.load_landmarks(path, lm, names)
        return find_holds(pts[names[0]], pts[names[1]], t, cc)

    if a.both:
        hs, hl = split_by_size(holds_from(a.both), a.small_cm, a.large_cm)
    elif a.small and a.large:
        hs, hl = holds_from(a.small), holds_from(a.large)
    else:
        raise SystemExit("give --small and --large, or --both")
    if len(hs) < 2 or len(hl) < 2:
        raise SystemExit(f"found {len(hs)} small and {len(hl)} large holds; need at least 2 of each. "
                         "Hold each pinch still for 2 to 3 s, or loosen 'cube' settings in the config.")

    r, res, est = fit(hs, hl, a.small_cm, a.large_cm)
    rows = []
    for k, (h, cube, edge) in enumerate([(h, "small", a.small_cm) for h in hs] +
                                         [(h, "large", a.large_cm) for h in hl]):
        rows.append({"cube": cube, "edge_cm": edge, **h, "residual_cm": res[k],
                     "edge_estimate_cm": est[k], "edge_error_cm": est[k] - edge})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    df.to_csv(a.out + "_holds.csv", index=False, float_format="%.3f")

    scale_ok = abs(r["slope"] - 1) * 100 <= cc["scale_tolerance_pct"]
    lo, hi = cc["expected_pad_offset_cm"]
    offset_ok = lo <= r["offset_cm"] <= hi
    r.update({"hand": a.hand, "small_cm": a.small_cm, "large_cm": a.large_cm,
              "scale_ok": bool(scale_ok), "offset_plausible": bool(offset_ok)})
    json.dump(r, open(a.out + "_summary.json", "w"), indent=2)

    print(f"\n{'cube':6s}{'start s':>9s}{'aperture':>10s}{'SD':>6s}{'edge est':>10s}{'error':>8s}   position (m)")
    for _, h in df.iterrows():
        print(f"{h.cube:6s}{h.start_s:9.1f}{h.aperture_cm:10.2f}{h.aperture_sd_cm:6.2f}"
              f"{h.edge_estimate_cm:10.2f}{h.edge_error_cm:8.2f}   ({h.x_m:.2f}, {h.y_m:.2f}, {h.z_m:.2f})")
    print(f"\nfit over {r['n_small']} small and {r['n_large']} large holds ({a.hand} hand):")
    print(f"  scale (slope)       {r['slope']:.3f} +/- {r['slope_se']:.3f}   "
          f"{'OK' if scale_ok else 'CHECK CAMERA CALIBRATION'} (target 1.00 +/- {cc['scale_tolerance_pct']:.0f}%)")
    print(f"  finger pad offset   {r['offset_cm']:.2f} +/- {r['offset_se_cm']:.2f} cm   "
          f"{'plausible' if offset_ok else 'CHECK pinch technique or landmarks'} (expected {lo} to {hi} cm)")
    print(f"  spread across holds {r['residual_sd_cm']:.2f} cm SD, worst {r['max_abs_residual_cm']:.2f} cm")
    print(f"\nsaved {a.out}_holds.csv\nsaved {a.out}_summary.json")


if __name__ == "__main__":
    main()
