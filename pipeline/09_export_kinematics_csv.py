"""
09_export_kinematics_csv.py
Convert a 3D CSV from 05_triangulate.py into the input format of
kinematics/ue_kinematics.py (OpenSim arm angles, ISB hand angles, grasp measures).

    python 09_export_kinematics_csv.py --in session01/3d/T03.csv --fps 59.94 \
        --out session01/kin_input/P01_T03.csv

Input columns  : frame, pose_<name>_X/_Y/_Z, handL_<name>_X/..., handR_<name>_X/... (meters)
Output columns : time, pose_<i>_x/_y/_z (i = 0..32), rhand_<i>_x/_y/_z and lhand_<i>_x/_y/_z
                 (i = 0..20), meters; NaN where a landmark was not triangulated.
Left and right are the participant's sides in both files (the pipeline takes the side
from the pose model, and the handedness step corrects swapped labels before triangulation).
"""
import argparse
import os

import numpy as np
import pandas as pd

from common import HAND_NAMES, POSE_NAMES


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    df = pd.read_csv(a.inp)
    out = {"time": (df["frame"] - df["frame"].iloc[0]).to_numpy(float) / a.fps}
    missing = 0

    def col(name, ax):
        nonlocal missing
        c = f"{name}_{ax.upper()}"
        if c in df:
            return df[c].to_numpy(float)
        missing += 1
        return np.full(len(df), np.nan)

    for i, n in enumerate(POSE_NAMES):
        for ax in "xyz":
            out[f"pose_{i}_{ax}"] = col(f"pose_{n}", ax)
    for tok, side in (("rhand", "handR"), ("lhand", "handL")):
        for i, n in enumerate(HAND_NAMES):
            for ax in "xyz":
                out[f"{tok}_{i}_{ax}"] = col(f"{side}_{n}", ax)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(out).to_csv(a.out, index=False)
    print(f"{len(df)} frames -> {a.out}" + (f" ({missing} columns not found, written as NaN)" if missing else ""))


if __name__ == "__main__":
    main()
