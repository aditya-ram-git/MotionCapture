"""
Participant anthropometric calibration for six-camera MediaPipe data.

Commands
  template   write a blank measurement sheet for one participant
  columns    list the landmark names found in a 3D CSV (to fill anthro_config.json)
  calibrate  compare the static trial with the measurements; save report and body model
  qc         check a trial against the body model; optionally write a cleaned copy

Examples
  python anthro_calibrate.py template --participant P01 --out P01_anthro.csv
  python anthro_calibrate.py columns  --csv session01/3d/P01_static.csv
  python anthro_calibrate.py calibrate --config anthro_config.json \
      --measurements P01_anthro.csv --participant P01 \
      --static session01/3d/P01_static.csv --movement session01/3d/P01_rom.csv \
      --out session01/anthro/P01
  python anthro_calibrate.py qc --config anthro_config.json \
      --body session01/anthro/P01_body_model.json \
      --trial session01/3d/T03.csv --constrain --out session01/anthro/T03
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import anthro as A


def cmd_template(a):
    A.write_template(a.out, a.participant)
    print(f"wrote {a.out}")


def cmd_columns(a):
    pat = json.load(open(a.config))["landmarks"]["xyz_pattern"] if a.config else "{name}_{axis}"
    names = A.list_point_columns(a.csv, pat)
    print(f"{len(names)} landmarks with x/y/z columns:")
    for n in names:
        print("  " + n)


def cmd_calibrate(a):
    cfg = json.load(open(a.config))
    lm = cfg["landmarks"]
    meas, height = A.load_measurements(a.measurements, a.participant)
    print(f"{a.participant}: {len(meas)} segment measurements, height "
          f"{'%.1f cm' % height if height else 'not given'}")
    print(f"static trial: {a.static}")
    sp, st = A.load_landmarks(a.static, lm)
    mp = None
    if a.movement:
        print(f"movement trial: {a.movement}")
        mp, _ = A.load_landmarks(a.movement, lm)
    rows, scale, win = A.calibrate(meas, height, sp, st, cfg, a.window, mp)
    A.print_report(rows, scale, win)
    rep, model = A.save_outputs(rows, scale, win, a.participant, height, a.out,
                                {"measurements": a.measurements, "static": a.static,
                                 "movement": a.movement})
    print(f"\nsaved {rep}\nsaved {model}")


def cmd_qc(a):
    cfg = json.load(open(a.config))
    lm = cfg["landmarks"]
    model = A.load_body_model(a.body)
    pts, t = A.load_landmarks(a.trial, lm)
    qc = A.length_qc(pts, model, cfg["anthro"]["qc_k_sigma"])
    qc.insert(0, "time_s", t)
    qc.to_csv(a.out + "_lengthqc.csv", index=False, float_format="%.3f")
    dev_cols = [c for c in qc.columns if c.endswith("_dev_cm")]
    print(f"trial {a.trial}: {len(qc)} frames")
    print(f"{'segment':22s}{'median dev cm':>15s}{'% frames flagged':>18s}")
    k = cfg["anthro"]["qc_k_sigma"]
    sig = {f"{s['measure']}_{s['side']}": s["sigma_m"] * 100 for s in model["segments"]}
    for c in dev_cols:
        d = qc[c].to_numpy()
        key = c[:-7]
        fin = np.isfinite(d)
        pct = (np.abs(d[fin]) > k * sig[key]).mean() * 100 if fin.any() else np.nan
        print(f"{key:22s}{np.nanmedian(d) if fin.any() else np.nan:15.2f}{pct:18.1f}")
    print(f"saved {a.out}_lengthqc.csv")
    if a.constrain:
        new = A.constrain_frames(pts, model)
        A.write_points(a.trial, new, lm, a.out + "_constrained.csv")
        after = A.length_qc(new, model, k, include_shoulder=False)
        cols = [c for c in after.columns if c.endswith("_dev_cm")]
        print(f"after cleanup, median |deviation| {np.nanmedian(np.abs(after[cols].to_numpy())):.2f} cm "
              f"(before {np.nanmedian(np.abs(qc[cols].to_numpy())):.2f} cm)")
        print(f"saved {a.out}_constrained.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("template")
    p.add_argument("--participant", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_template)

    p = sub.add_parser("columns")
    p.add_argument("--csv", required=True)
    p.add_argument("--config", default=None)
    p.set_defaults(fn=cmd_columns)

    p = sub.add_parser("calibrate")
    p.add_argument("--config", required=True)
    p.add_argument("--measurements", required=True)
    p.add_argument("--participant", required=True)
    p.add_argument("--static", required=True, help="3D CSV of the still reference posture")
    p.add_argument("--movement", default=None, help="optional 3D CSV of slow arm and hand movement")
    p.add_argument("--window", nargs=2, type=float, default=None, metavar=("START_S", "END_S"))
    p.add_argument("--out", required=True, help="output prefix, e.g. anthro/P01")
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("qc")
    p.add_argument("--config", required=True)
    p.add_argument("--body", required=True)
    p.add_argument("--trial", required=True)
    p.add_argument("--constrain", action="store_true")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_qc)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
