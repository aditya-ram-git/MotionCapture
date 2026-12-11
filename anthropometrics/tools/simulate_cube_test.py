"""
Self-test for cube_check.py on simulated pinch holds (no video needed).

A hand pinches a 2.5 cm and a 5.0 cm cube at 6 places each, with 0.7 cm of finger
pad on each side (true offset 1.4 cm) and 2.5 mm landmark noise. Run once with a
correct calibration and once with a 4% scale error.

    python tools/simulate_cube_test.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAD = 0.007


def make(path, edges, lmap, rng, scale=1.0, fps=60):
    th, ix = [], []
    for e in edges:
        for k in range(6):
            c = np.array([rng.uniform(-0.3, 0.3), rng.uniform(0.1, 0.5), rng.uniform(0.0, 0.3)])
            u = rng.normal(size=3); u /= np.linalg.norm(u)
            half = e / 2 + PAD
            prev = c + np.array([0.15, -0.1, 0.1])
            for f in range(int(1.5 * fps)):                       # reach to the place, hand opening
                s = f / (1.5 * fps)
                m = prev + (c - prev) * s
                h = half + 0.02 * np.sin(np.pi * s)
                th.append(m - h * u); ix.append(m + h * u)
            for f in range(3 * fps):                              # still pinch
                th.append(c - half * u); ix.append(c + half * u)
    th, ix = np.array(th), np.array(ix)
    th = (th + rng.normal(0, 0.0025, th.shape)) * scale
    ix = (ix + rng.normal(0, 0.0025, ix.shape)) * scale
    df = {"frame": np.arange(len(th))}
    for name, X in (("R_thumb_tip", th), ("R_index_tip", ix)):
        for i, a in enumerate("xyz"):
            df[lmap["xyz_pattern"].format(name=lmap["points"][name], axis=a, AXIS=a.upper())] = X[:, i]
    pd.DataFrame(df).to_csv(path, index=False)


def run(args):
    print("\n$ python cube_check.py " + " ".join(os.path.basename(x) for x in args))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "cube_check.py"), *args], capture_output=True, text=True)
    print(r.stdout[-3500:], r.stderr[-1500:])
    if r.returncode:
        raise SystemExit("failed")


def main():
    cfg = os.path.join(ROOT, "anthro_config.json")
    lmap = json.load(open(cfg))["landmarks"]
    out = os.path.join(ROOT, "sim_out"); os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(7)
    make(f"{out}/cube_small.csv", [0.025], lmap, rng)
    make(f"{out}/cube_large.csv", [0.050], lmap, rng)
    make(f"{out}/cubes_both_badscale.csv", [0.025, 0.050], lmap, rng, scale=1.04)

    base = ["--config", cfg, "--small-cm", "2.5", "--large-cm", "5.0", "--hand", "R"]
    run(base + ["--small", f"{out}/cube_small.csv", "--large", f"{out}/cube_large.csv", "--out", f"{out}/cube_ok"])
    s = json.load(open(f"{out}/cube_ok_summary.json"))
    assert s["n_small"] == 6 and s["n_large"] == 6, s
    assert abs(s["slope"] - 1) < 0.02 and abs(s["offset_cm"] - 1.4) < 0.1 and s["scale_ok"], s

    run(base + ["--both", f"{out}/cubes_both_badscale.csv", "--out", f"{out}/cube_bad"])
    b = json.load(open(f"{out}/cube_bad_summary.json"))
    assert abs(b["slope"] - 1.04) < 0.02 and not b["scale_ok"], b
    print("ALL CUBE CHECKS PASSED")


if __name__ == "__main__":
    main()
