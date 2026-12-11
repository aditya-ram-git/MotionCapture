"""
Self-test on simulated data (no video needed).

Builds a seated person with known landmark-to-landmark lengths, writes a static
trial (3 s moving, 3 s still, 3 s moving) and a reaching trial as 3D CSVs in the
format anthro_config.json expects, plus a tape-measure sheet with realistic
differences and one deliberate entry error. Then runs calibrate and qc.

    python tools/simulate_test.py
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import anthro as A  # noqa: E402

TRUE = {"acromion_width": 0.330, "shoulder_elbow": 0.300, "elbow_wrist": 0.250,
        "wrist_index_mcp": 0.095, "wrist_pinky_mcp": 0.085, "wrist_thumb_tip": 0.110,
        "index_mcp_pip": 0.045, "pinky_mcp_pip": 0.030, "palm_width": 0.075}


def unit(v):
    return v / np.linalg.norm(v)


def pose_frame(sh_ang, el_ang, side, rng_wob):
    """Landmarks for one side at given shoulder elevation and elbow flexion (rad)."""
    sx = -1 if side == "L" else 1
    sh = np.array([sx * TRUE["acromion_width"] / 2, 0.0, 1.10])
    u1 = unit(np.array([0.15 * sx, np.sin(sh_ang), -np.cos(sh_ang)]))
    el = sh + TRUE["shoulder_elbow"] * u1
    u2 = unit(np.array([0.05 * sx, np.sin(sh_ang + el_ang), -np.cos(sh_ang + el_ang)]))
    wr = el + TRUE["elbow_wrist"] * u2
    # hand plane: forward along forearm, lateral axis horizontal
    lat = unit(np.cross(u2, [0, 0, 1]))
    a, b, c = TRUE["wrist_index_mcp"], TRUE["wrist_pinky_mcp"], TRUE["palm_width"]
    cosg = (a * a + b * b - c * c) / (2 * a * b)
    g = np.arccos(cosg)
    th_i, th_p = g * 0.45, -g * 0.55
    rot = lambda th: np.cos(th) * u2 + np.sin(th) * lat * sx
    hw = wr + 0.004 * u2
    imcp = hw + a * rot(th_i)
    pmcp = hw + b * rot(th_p)
    thumb = hw + TRUE["wrist_thumb_tip"] * rot(g * 1.3)
    ipip = imcp + TRUE["index_mcp_pip"] * rot(th_i * 0.5)
    ppip = pmcp + TRUE["pinky_mcp_pip"] * rot(th_p * 0.5)
    return {f"{side}_shoulder": sh, f"{side}_elbow": el, f"{side}_wrist": wr,
            f"{side}_hand_wrist": hw, f"{side}_index_mcp": imcp, f"{side}_pinky_mcp": pmcp,
            f"{side}_thumb_tip": thumb, f"{side}_index_pip": ipip, f"{side}_pinky_pip": ppip}


def make_trial(path, sh, el, rng, lmap, scale=1.0, gap_frac=0.03):
    F = len(sh)
    rows = {"frame": np.arange(F)}
    pts = {}
    for f in range(F):
        for s in ("L", "R"):
            for k, v in pose_frame(sh[f], el[f], s, rng).items():
                pts.setdefault(k, np.zeros((F, 3)))[f] = v
    for k, X in pts.items():
        sd = 0.006 if not any(t in k for t in ("index", "pinky", "thumb", "hand_wrist")) else 0.0025
        Xn = (X + rng.normal(0, sd, X.shape)) * scale
        miss = rng.random(F) < gap_frac
        Xn[miss] = np.nan
        base = lmap["points"][k]
        for i, ax in enumerate("xyz"):
            rows[lmap["xyz_pattern"].format(name=base, axis=ax, AXIS=ax.upper())] = Xn[:, i]
    pd.DataFrame(rows).to_csv(path, index=False)


def run(*args):
    print("\n$ python anthro_calibrate.py " + " ".join(args))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "anthro_calibrate.py"), *args],
                       capture_output=True, text=True)
    print(r.stdout[-4000:], r.stderr[-2000:])
    if r.returncode:
        raise SystemExit("command failed")


def main():
    import json
    cfg_path = os.path.join(ROOT, "anthro_config.json")
    lmap = json.load(open(cfg_path))["landmarks"]
    out = os.path.join(ROOT, "sim_out")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(3)
    fps = lmap["fps"]

    # static trial: moving, still (arms resting, elbows ~90 deg), moving
    t = np.arange(9 * fps) / fps
    sh = np.where((t > 3) & (t < 6), 0.25, 0.25 + 0.5 * np.sin(2 * np.pi * 0.4 * t))
    el = np.where((t > 3) & (t < 6), 1.4, 1.4 - 0.5 * np.sin(2 * np.pi * 0.3 * t))
    make_trial(f"{out}/P01_static.csv", sh, el, rng, lmap)
    # movement and reaching trials
    t2 = np.arange(8 * fps) / fps
    make_trial(f"{out}/P01_rom.csv", 0.3 + 0.8 * (1 - np.cos(2 * np.pi * 0.25 * t2)) / 2,
               1.5 - 1.2 * (1 - np.cos(2 * np.pi * 0.25 * t2)) / 2, rng, lmap)
    make_trial(f"{out}/T01.csv", 0.3 + 0.6 * (1 - np.cos(2 * np.pi * 0.5 * t2)) / 2,
               1.4 - 1.0 * (1 - np.cos(2 * np.pi * 0.5 * t2)) / 2, rng, lmap, gap_frac=0.05)
    # same person, camera calibration 5% too large
    make_trial(f"{out}/P01_static_badscale.csv", sh, el, rng, lmap, scale=1.05)

    # tape sheet: true + small measurement noise; acromion measured on bone (wider);
    # right forearm typed as 52 instead of 25.2 (entry error)
    A.write_template(f"{out}/P01_anthro.csv", "P01")
    sheet = pd.read_csv(f"{out}/P01_anthro.csv")
    for i, r in sheet.iterrows():
        if r["measure"] == "height":
            v = 165.0
        else:
            v = TRUE[r["measure"]] * 100 + rng.normal(0, 0.3 if r["measure"] in
                                                         ("shoulder_elbow", "elbow_wrist") else 0.15)
            if r["measure"] == "acromion_width":
                v += 3.0
            if r["measure"] == "elbow_wrist" and r["side"] == "R":
                v = 52.0
        sheet.loc[i, "value_cm"] = round(v, 1)
    sheet.to_csv(f"{out}/P01_anthro.csv", index=False)

    run("columns", "--csv", f"{out}/P01_static.csv")
    run("calibrate", "--config", cfg_path, "--measurements", f"{out}/P01_anthro.csv",
        "--participant", "P01", "--static", f"{out}/P01_static.csv",
        "--movement", f"{out}/P01_rom.csv", "--out", f"{out}/P01")

    # checks
    rep = pd.read_csv(f"{out}/P01_anthro_report.csv")
    win = json.load(open(f"{out}/P01_body_model.json"))["static_window"]
    assert 2.9 <= win["start_s"] and win["end_s"] <= 6.1, win
    r_fa = rep[(rep.measure == "elbow_wrist") & (rep.side == "R")].iloc[0]
    r_fa = r_fa.fillna("")
    assert "CHECK ENTRY" in r_fa["flags"] and "LARGE DIFF" in r_fa["flags"]
    assert "suspect" in r_fa["prior_source"] and abs(r_fa["prior_cm"] - 25.0) < 0.5
    assert "LARGE DIFF" not in str(rep[rep.measure == "acromion_width"].iloc[0]["flags"])  # within 4 cm
    ok = rep[(rep.measure != "acromion_width") & ~((rep.measure == "elbow_wrist") & (rep.side == "R"))]
    err = (ok.video_static_cm - [TRUE[m] * 100 for m in ok.measure]).abs()
    print(f"video static vs true length: max error {err.max():.2f} cm, mean {err.mean():.2f} cm")
    assert err.max() < 0.5

    run("calibrate", "--config", cfg_path, "--measurements", f"{out}/P01_anthro.csv",
        "--participant", "P01", "--static", f"{out}/P01_static_badscale.csv",
        "--out", f"{out}/P01_badscale")
    bs = json.load(open(f"{out}/P01_badscale_body_model.json"))["scale_check"]
    assert not bs["ok_within_3pct"] and abs(bs["median_measured_over_video"] - 1 / 1.05) < 0.02

    run("qc", "--config", cfg_path, "--body", f"{out}/P01_body_model.json",
        "--trial", f"{out}/T01.csv", "--constrain", "--out", f"{out}/T01")
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
