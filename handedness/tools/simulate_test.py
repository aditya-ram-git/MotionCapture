"""
Self-test on simulated data (no video needed).

Six cameras in the lab layout (front, 45 and 90 degrees each side, overhead) around
a seated person who reaches with one arm at a time. The calibration file given to
the tools has two planted faults: left90 flipped 180 degrees about the vertical
(what a reversed board corner order produces) and overhead mirrored (det -1).
In the side and overhead cameras, MediaPipe-style left/right swaps are planted in
about a quarter of frames for face, arms, legs and hands, plus duplicate hands.

    python tools/simulate_test.py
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
sys.path.insert(0, ROOT)
from landmarks2d import POSE_PAIRS  # noqa: E402

UP = np.array([0.0, 0.0, 1.0])
FPS, DUR = 30, 20.0
W, Hh = 1920, 1080


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def look_at(c, target):
    z = unit(target - c)
    hint = UP if abs(z @ UP) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = unit(np.cross(z, hint))
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ c


def cameras():
    p = np.array([0.0, 0.0, 0.95])
    out = {}
    for name, az in (("front", 0), ("left45", 45), ("right45", -45), ("left90", 90), ("right90", -90)):
        th = np.radians(az)
        c = p + 1.4 * np.array([np.sin(th), -np.cos(th), 0.0]) + np.array([0, 0, 0.25])
        out[name] = look_at(c, p - np.array([0, 0.1, 0.1]))
    out["overhead"] = look_at(np.array([0.0, -0.25, 2.25]), np.array([0.0, -0.15, 0.8]))
    K = np.array([[1000.0, 0, W / 2], [0, 1000.0, Hh / 2], [0, 0, 1]])
    dist = np.array([-0.05, 0.01, 0.0, 0.0, 0.0])
    return out, K, dist


def project(R, t, K, dist, X):
    Xc = X @ R.T + t
    x, y = Xc[..., 0] / Xc[..., 2], Xc[..., 1] / Xc[..., 2]
    r2 = x * x + y * y
    rad = 1 + dist[0] * r2 + dist[1] * r2 ** 2
    uv = np.stack([K[0, 0] * x * rad + K[0, 2], K[1, 1] * y * rad + K[1, 2]], -1)
    bad = (Xc[..., 2] <= 0) | (uv[..., 0] < 0) | (uv[..., 0] >= W) | (uv[..., 1] < 0) | (uv[..., 1] >= Hh)
    uv[bad] = np.nan
    return uv


def body(t):
    """33 pose points and 2x21 hand points (slot 0 = participant's left = +x)."""
    P = np.zeros((33, 3))
    sway = 0.01 * np.sin(2 * np.pi * 0.2 * t)
    head = np.array([sway, -0.06, 1.30])
    P[0] = head + [0, -0.03, -0.02]
    for k, (dx, dy, dz) in enumerate([(0.015, -0.02, 0.01), (0.03, -0.02, 0.01), (0.045, -0.015, 0.01)]):
        P[1 + k] = head + [dx, dy, dz]
        P[4 + k] = head + [-dx, dy, dz]
    P[7], P[8] = head + [0.075, 0.03, 0], head + [-0.075, 0.03, 0]
    P[9], P[10] = head + [0.025, -0.02, -0.06], head + [-0.025, -0.02, -0.06]
    hands = np.zeros((2, 21, 3))
    for s, side in ((0, 1.0), (1, -1.0)):
        sh = np.array([side * 0.18 + sway, 0.05, 1.05])
        P[11 + s] = sh                                                 # 11 left, 12 right
        rest = np.array([side * 0.20, -0.28, 0.80])
        # one arm at a time: left reaches 3-8 s, right 10-15 s, alternating after 16 s
        if s == 0:
            act = (3 < t < 8) or (16 < t < 18)
        else:
            act = (10 < t < 15) or (18 < t < 20)
        ph = 2 * np.pi * 0.35 * t
        target = np.array([side * (0.22 + 0.15 * np.sin(ph)), -0.52 - 0.05 * np.cos(ph), 0.88 + 0.12 * np.cos(ph)])
        a = 0.5 - 0.5 * np.cos(np.pi * min(1, max(0, (t % 5) / 1.0))) if act else 0.0
        wr = rest + (target - rest) * a
        d = wr - sh
        L = 0.29
        mid = sh + d / 2
        h = np.sqrt(max(0.0, L ** 2 - (np.linalg.norm(d) / 2) ** 2))
        bend = unit(-UP + np.array([side * 0.6, 0, 0]))
        bend = unit(bend - unit(d) * (bend @ unit(d)))
        el = mid + h * bend
        P[13 + s], P[15 + s] = el, wr
        f = unit(wr - el)
        lat = unit(np.cross(UP, f))
        thumb_dir = -side * lat
        hp = np.zeros((21, 3))
        hp[0] = wr
        for k, dd in enumerate([0.03, 0.06, 0.085, 0.105]):
            hp[1 + k] = wr + f * (0.02 + 0.5 * dd) + thumb_dir * (0.025 + 0.4 * dd)
        for fi, off in enumerate([0.03, 0.01, -0.01, -0.03]):
            base = wr + f * 0.09 + thumb_dir * off
            for k, dd in enumerate([0.0, 0.04, 0.065, 0.085]):
                hp[5 + 4 * fi + k] = base + f * dd * (1 - 0.15 * fi) - UP * 0.005 * k
        hands[s] = hp
        P[17 + s], P[19 + s], P[21 + s] = hp[17], hp[5], hp[2]
        P[23 + s] = [side * 0.12, 0.05, 0.55]
        P[25 + s] = [side * 0.13, -0.38, 0.52]
        P[27 + s] = [side * 0.13, -0.42, 0.08]
        P[29 + s] = [side * 0.13, -0.38, 0.03]
        P[31 + s] = [side * 0.13, -0.56, 0.03]
    return P, hands


def write_csv(path, pose2d, hands2d):
    F = len(pose2d)
    d = {"frame": np.arange(F)}
    for i in range(33):
        d[f"pose_{i}_x"], d[f"pose_{i}_y"], d[f"pose_{i}_vis"] = pose2d[:, i, 0], pose2d[:, i, 1], pose2d[:, i, 2]
    for s, tok in ((0, "lhand"), (1, "rhand")):
        for i in range(21):
            d[f"{tok}_{i}_x"], d[f"{tok}_{i}_y"], d[f"{tok}_{i}_score"] = (hands2d[:, s, i, 0],
                                                                         hands2d[:, s, i, 1], hands2d[:, s, i, 2])
    pd.DataFrame(d).to_csv(path, index=False)


def runs(F, rng, frac):
    """Swap indicator with runs of frames (MediaPipe swaps come in stretches)."""
    out = np.zeros(F, bool)
    state = False
    p_on, p_off = frac / (1 - frac) / 15, 1 / 15
    for f in range(F):
        state = (rng.random() < p_on) if not state else (rng.random() >= p_off)
        out[f] = state
    return out


def run(script, *args):
    print(f"\n$ python {script} " + " ".join(os.path.basename(x) if os.sep in x else x for x in args))
    r = subprocess.run([sys.executable, os.path.join(ROOT, script), *args], capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-3000:])
    if r.returncode:
        raise SystemExit("failed")
    return r.stdout


def main():
    out = os.path.join(ROOT, "sim_out")
    os.makedirs(f"{out}/2d", exist_ok=True)
    rng = np.random.default_rng(5)
    cams, K, dist = cameras()
    F = int(FPS * DUR)
    X = [body(f / FPS) for f in range(F)]
    Xp = np.stack([x[0] for x in X])
    Xh = np.stack([x[1] for x in X])
    fix = ["left90", "right90", "overhead"]
    truth = {}
    for trial in ("P01_check", "P01_T01"):
        for name, (R, t) in cams.items():
            pose = project(R, t, K, dist, Xp)
            hands = project(R, t, K, dist, Xh)
            pose += rng.normal(0, 2.0, pose.shape)
            hands += rng.normal(0, 1.5, hands.shape)
            pc = np.where(np.isfinite(pose[..., 0]), rng.uniform(0.6, 1.0, pose.shape[:2]), 0.0)
            hc = np.where(np.isfinite(hands[..., 0]), 0.9, 0.0)
            drop = rng.random(pose.shape[:2]) < 0.03
            pose[drop], pc[drop] = np.nan, 0.0
            pose2d = np.concatenate([pose, pc[..., None]], -1)
            hands2d = np.concatenate([hands, hc[..., None]], -1)
            clean = (pose2d.copy(), hands2d.copy())
            sw = {}
            if name in fix:
                for g, pairs in POSE_PAIRS.items():
                    sw[g] = runs(F, rng, 0.25)
                    li, ri = [l for l, _ in pairs], [r for _, r in pairs]
                    pose2d[sw[g]] = _swap(pose2d[sw[g]], li, ri)
                sw["hands"] = runs(F, rng, 0.25)
                hands2d[sw["hands"]] = hands2d[sw["hands"]][:, ::-1]
                dup = rng.random(F) < 0.03
                hands2d[dup, 1] = hands2d[dup, 0] + rng.normal(0, 1.0, hands2d[dup, 0].shape) * [1, 1, 0]
                sw["dup"] = dup
            write_csv(f"{out}/2d/{trial}_{name}.csv", pose2d, hands2d)
            truth[(trial, name)] = (clean, sw)

    # calibration files: truth and the faulty one the lab would have
    def cam_entry(R, t):
        return {"K": K.tolist(), "dist": dist.tolist(), "R": R.tolist(), "t": t.tolist(), "size": [W, Hh]}
    good = {"cameras": {n: cam_entry(R, t) for n, (R, t) in cams.items()}}
    bad = json.loads(json.dumps(good))
    R, t = cams["left90"]                                  # 180 deg about vertical through the table origin
    G = np.diag([-1.0, -1.0, 1.0])
    pb = np.array([0.0, -0.2, 0.75])
    g = pb - G @ pb
    bad["cameras"]["left90"]["R"] = (R @ G).tolist()
    bad["cameras"]["left90"]["t"] = (R @ g + t).tolist()
    R, t = cams["overhead"]
    bad["cameras"]["overhead"]["R"] = (R @ np.diag([1.0, -1.0, 1.0])).tolist()
    json.dump(bad, open(f"{out}/cameras_faulty.json", "w"), indent=2)

    # test config: the lab config with this simulation's camera names and CSV columns
    cfgd = json.load(open(os.path.join(ROOT, "config.json")))
    cfgd["cameras"] = {r: r for r in cfgd["cameras"]}
    cfgd["landmarks_2d"] = {"file_pattern": "{trial}_{cam}.csv", "frame_column": "frame",
                            "coords": "pixels", "pose_column": "pose_{i}_{f}", "hand_column": "{hand}_{i}_{f}",
                            "hand_tokens": {"L": "lhand", "R": "rhand"},
                            "fields": {"x": "x", "y": "y", "c": "vis"},
                            "hand_fields": {"x": "x", "y": "y", "c": "score"}}
    cfg = f"{out}/test_config.json"
    json.dump(cfgd, open(cfg, "w"), indent=2)
    run("check_calibration.py", "--config", cfg, "--calib", f"{out}/cameras_faulty.json",
        "--dir", f"{out}/2d", "--trial", "P01_check", "--fix", "--out", f"{out}/cameras_fixed.json")

    # calibration recovered?
    fixed = json.load(open(f"{out}/cameras_fixed.json"))["cameras"]
    for n in ("left90", "overhead"):
        Rt, tt = cams[n]
        Rf, tf = np.array(fixed[n]["R"]), np.array(fixed[n]["t"])
        ang = np.degrees(np.arccos(np.clip((np.trace(Rt.T @ Rf) - 1) / 2, -1, 1)))
        dc = np.linalg.norm(-Rt.T @ tt + Rf.T @ tf) * 100
        print(f"{n}: recovered within {ang:.2f} deg and {dc:.2f} cm of the true pose")
        assert ang < 1.0 and dc < 2.0 and np.linalg.det(Rf) > 0
    assert fixed["right90"]["R"] == bad["cameras"]["right90"]["R"]      # good camera left alone

    run("fix_labels.py", "--config", cfg, "--calib", f"{out}/cameras_fixed.json", "--dir", f"{out}/2d",
        "--trials", "P01_T01", "--out-dir", f"{out}/2d_fixed", "--check-trusted")

    # label accuracy against the clean detections
    sys.path.insert(0, ROOT)
    from landmarks2d import load_2d
    cfgj = json.load(open(cfg))
    print(f"\n{'camera':9s}{'group':7s}{'correct':>9s}{'wrong':>7s}{'dropped':>9s}{'overlap px':>11s}")
    worst_wrong = 0.0
    for n in fix:
        (cp, ch), sw = truth[("P01_T01", n)]
        o = load_2d(f"{out}/2d_fixed/P01_T01_{n}.csv", cfgj)
        for g, pairs in list(POSE_PAIRS.items()) + [("hands", None)]:
            if pairs:
                li, ri = [l for l, _ in pairs], [r for _, r in pairs]
                c, oo = cp[:, li + ri, :2], o["pose"][:, li + ri, :2]
                cs = cp[:, ri + li, :2]
            else:
                c, oo, cs = ch[..., :2], o["hands"][..., :2], ch[:, ::-1, :, :2]
            e_ok = np.nanmean(np.linalg.norm(oo - c, axis=-1).reshape(F, -1), 1)
            e_sw = np.nanmean(np.linalg.norm(oo - cs, axis=-1).reshape(F, -1), 1)
            has = np.isfinite(c[..., 0]).reshape(F, -1).any(1)
            dropped = has & ~np.isfinite(oo[..., 0]).reshape(F, -1).any(1)
            sep = np.nanmedian(np.linalg.norm(c - cs, axis=-1).reshape(F, -1), 1)
            judged = has & ~dropped & (sep > 12)
            wrong = judged & (e_sw < e_ok)
            ov = has & ~dropped & (sep <= 12)
            ovpx = np.nanmedian(e_ok[ov]) if ov.any() else 0.0
            n_h = has.sum()
            worst_wrong = max(worst_wrong, wrong.sum() / max(1, judged.sum()))
            print(f"{n:9s}{g:7s}{100 * (judged & ~wrong).sum() / n_h:8.1f}%{100 * wrong.sum() / n_h:6.1f}%"
                  f"{100 * dropped.sum() / n_h:8.1f}%{ovpx:10.1f}")
    print(f"\nworst wrong-label rate among decided, separable frames: {worst_wrong * 100:.2f}%")
    assert worst_wrong < 0.01
    print("ALL CHECKS PASSED")


def _swap(a, li, ri):
    b = a.copy()
    b[:, li + ri] = a[:, ri + li]
    return b


if __name__ == "__main__":
    main()
