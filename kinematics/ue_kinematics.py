"""
ue_kinematics.py
================
Upper extremity kinematics, right and left, from triangulated MediaPipe
landmarks.

    PART A  Arm:   OpenSim (Rajagopal 2015 model) scaled to the participant,
                   inverse kinematics for the trunk, shoulder, elbow, forearm
                   and wrist of BOTH arms.
    PART B  Hand:  ISB joint coordinate systems for the fingers and thumb
                   (isb_hand.py) and lateral pinch, tripod and cylindrical
                   grasp measures (grasp_metrics.py) for EACH hand.
    PART C  Tasks: task segments (coded events or automatic movement bouts),
                   endpoint measures for EACH arm, and summary tables.

Files that must sit in the same folder
    ue_kinematics.py   this script
    isb_hand.py        ISB finger and thumb angles
    grasp_metrics.py   grasp measures and labels

Requires
    numpy, pandas, scipy; opensim (conda install -c opensim-org opensim) for Part A

Run
    python ue_kinematics.py              full pipeline (Parts A, B and C)
    python ue_kinematics.py --no-opensim Parts B and C only (no OpenSim needed)

Input: one CSV per recording, one row per frame
    time                          seconds (optional; FPS is used if absent)
    pose_<i>_x, _y, _z            MediaPipe Pose landmark i (11/12 shoulders,
                                  13/14 elbows, 15/16 wrists, 23/24 hips)
    rhand_<i>_x, _y, _z           MediaPipe Hands landmark i (0-20), right hand
    lhand_<i>_x, _y, _z           MediaPipe Hands landmark i (0-20), left hand
    Missing landmarks are NaN. "Right" and "left" mean the PERSON's sides.

Outputs per recording (in OUT_DIR)
    <rec>_angles.csv     every angle and grasp measure, frame by frame, both sides
    <rec>_segments.csv   one row per task segment or bout: endpoint measures per arm
    <rec>_summary.csv    min, max, range, mean, % valid frames for every variable
                         in every segment (long format, for mixed-effects models)
    <rec>.trc / .mot     OpenSim marker and motion files (Part A)
    scaled_model.osim    participant-scaled model (Part A)

Conventions
    * Arm angles use the Rajagopal model's coordinate definitions, not ISB.
      Shoulder angles are humerothoracic (no scapula is tracked).
    * Forearm rotation and wrist angles are reported relative to the static
      posture, so a standardized static pose matters (seated upright, elbows
      at 90 degrees, forearms neutral with thumbs up, wrists straight).
    * Finger and thumb angles follow ISB (Wu et al., 2005, J Biomech
      38:981-992); see isb_hand.py for what MediaPipe can and cannot provide.
    * Grasp labels use starting thresholds that must be calibrated against
      video-coded frames before they are used as outcomes.
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

from isb_hand import isb_hand_kinematics, static_offsets, apply_offsets
from grasp_metrics import grasp_metrics

# =============================================================================
# STEP 0. USER SETTINGS  (edit this block only)
# =============================================================================
MODEL_IN      = r"C:\OpenSimModels\Rajagopal2015.osim"  # generic OpenSim model
RECORDINGS    = [r"data\P01_session.csv"]               # recordings to process
STATIC_CSV    = r"data\P01_session.csv"                 # file holding the static posture
STATIC_WINDOW = (2.0, 5.0)    # seconds within STATIC_CSV when the person sits still;
                              # None = use the whole STATIC_CSV file
OUT_DIR       = r"output\P01"
SUBJECT_MASS  = 45.0          # kg, used by OpenSim scaling
INPUT_UNITS   = "m"           # units of the triangulated coordinates: "m" or "mm"
FPS           = 60.0          # used only when the CSV has no time column

# Cleaning
CUTOFF_HZ = 6.0               # low-pass cutoff, Butterworth, zero lag
MAX_GAP   = 10                # frames; gaps up to this are filled, longer gaps stay missing

# Seating and alignment
WHEELCHAIR = False            # True: pelvis fixed in the chair (pelvis rotations locked)
LAB_UP     = None             # lab vertical in camera coordinates, e.g. (0, -1, 0);
                              # None = trunk in the static posture defines vertical.
                              # Required when hip landmarks are not visible.

# Hand analysis
HAND_STATIC_REFERENCE = False # True: ISB hand angles set to 0 at the static posture
MCP_REFERENCE = "third_metacarpal"   # or "own_metacarpal" (see isb_hand.py)

# Task segments
EVENTS_CSV = None             # CSV with columns recording, task, start, end (s);
                              # None = automatic movement bouts from wrist speed
BOUT_SPEED     = 0.05         # m/s; wrist speed above this counts as moving
BOUT_MIN_PEAK  = 0.15         # m/s; a bout must reach this peak speed
BOUT_MIN_DUR   = 0.30         # s; shortest bout kept
BOUT_MERGE_GAP = 0.20         # s; pauses shorter than this are merged into one bout
MU_PROMINENCE  = 0.02         # m/s; speed-peak prominence for movement units

# Column prefixes in the CSV
POSE_PREFIX = "pose"
HAND_PREFIX = {"r": "rhand", "l": "lhand"}

# OpenSim marker name -> MediaPipe Pose landmark index (person's sides)
POSE_MARKERS = {
    "R_SHOULDER": 12, "L_SHOULDER": 11,
    "R_ELBOW":    14, "L_ELBOW":    13,
    "R_WRIST":    16, "L_WRIST":    15,
    "R_HIP":      24, "L_HIP":      23,
}
# OpenSim hand markers -> MediaPipe Hands landmark (5 = index MCP, 17 = little MCP)
HAND_MARKERS = {"R_INDEX_MCP": ("r", 5), "R_PINKY_MCP": ("r", 17),
                "L_INDEX_MCP": ("l", 5), "L_PINKY_MCP": ("l", 17)}
IK_WEIGHTS = {"SHOULDER": 1.0, "ELBOW": 1.0, "WRIST": 1.0, "HIP": 0.5, "MCP": 0.5}
# =============================================================================

# Fixed model information (Rajagopal 2015 joint and body names)
JOINT_MARKERS = {          # marker -> (joint whose center it marks, body it rides on)
    "R_SHOULDER": ("acromial_r", "humerus_r"), "L_SHOULDER": ("acromial_l", "humerus_l"),
    "R_ELBOW":    ("elbow_r", "ulna_r"),       "L_ELBOW":    ("elbow_l", "ulna_l"),
    "R_WRIST":    ("radius_hand_r", "hand_r"), "L_WRIST":    ("radius_hand_l", "hand_l"),
    "R_HIP":      ("hip_r", "pelvis"),         "L_HIP":      ("hip_l", "pelvis"),
}
HAND_BODY = {"R_INDEX_MCP": "hand_r", "R_PINKY_MCP": "hand_r",
             "L_INDEX_MCP": "hand_l", "L_PINKY_MCP": "hand_l"}

# OpenSim coordinate -> readable output name
TRUNK_ANGLES = {"lumbar_extension": "trunk_ext", "lumbar_bending": "trunk_bend",
                "lumbar_rotation": "trunk_rot"}
ARM_ANGLES = {"arm_flex": "shoulder_flex", "arm_add": "shoulder_add",
              "arm_rot": "shoulder_rot", "elbow_flex": "elbow_flex",
              "pro_sup": "forearm_pro_sup", "wrist_flex": "wrist_flex",
              "wrist_dev": "wrist_dev"}
RELATIVE_TO_STATIC = ("pro_sup", "wrist_flex", "wrist_dev")   # zeroed at the static posture
SIDES = ("r", "l")
SIDE_NAME = {"r": "R", "l": "L"}

osim = None   # OpenSim module, imported in main() only when Part A runs


# =============================================================================
# STEP 1. LOAD LANDMARKS
# =============================================================================
def load_recording(path):
    """Read one recording.

    Returns
        t      (N,) time in s
        pose   {marker name: (N, 3) array in m}  for the POSE_MARKERS
        hands  {"r": (N, 21, 3), "l": (N, 21, 3)} in m, only for hands present
    """
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    t = df["time"].to_numpy(float) if "time" in df.columns else np.arange(len(df)) / FPS
    k = 0.001 if INPUT_UNITS == "mm" else 1.0

    def xyz(prefix):
        cols = [f"{prefix}_{a}" for a in "xyz"]
        return df[cols].to_numpy(float) * k if all(c in df.columns for c in cols) else None

    pose = {}
    for name, idx in POSE_MARKERS.items():
        a = xyz(f"{POSE_PREFIX}_{idx}")
        if a is not None:
            pose[name] = a
    hands = {}
    for side, prefix in HAND_PREFIX.items():
        pts = [xyz(f"{prefix}_{i}") for i in range(21)]
        if all(p is not None for p in pts):
            hands[side] = np.stack(pts, axis=1)
    if not pose and not hands:
        sys.exit(f"No landmark columns found in {path}. Check POSE_PREFIX and HAND_PREFIX.")
    return t, pose, hands


# =============================================================================
# STEP 2. CLEAN: fill short gaps, low-pass filter each continuous stretch
# =============================================================================
def runs(mask):
    """(start, end) index pairs of consecutive True values (end exclusive)."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def clean_xyz(X, fs):
    """One landmark trajectory (N, 3): linear fill of gaps <= MAX_GAP frames,
    then a 2nd-order Butterworth applied forward and backward (4th order, zero lag)
    on each continuous stretch. Longer gaps stay NaN."""
    X = X.copy()
    missing = np.isnan(X).any(axis=1)
    X[missing] = np.nan
    n = len(X)
    for s, e in runs(missing):
        if s > 0 and e < n and (e - s) <= MAX_GAP:
            for k in range(3):
                X[s:e, k] = np.interp(np.arange(s, e), [s - 1, e], [X[s - 1, k], X[e, k]])
    b, a = butter(2, CUTOFF_HZ / (fs / 2))
    for s, e in runs(~np.isnan(X).any(axis=1)):
        if e - s > 3 * max(len(a), len(b)):
            X[s:e] = filtfilt(b, a, X[s:e], axis=0)
    return X


def clean_all(t, pose, hands):
    """Clean every pose marker and every hand landmark. Also returns, per pose
    marker, the frames that were missing in the raw data and NOT filled, so that
    angles depending on them can be blanked later."""
    fs = 1.0 / np.median(np.diff(t))
    pose_c = {m: clean_xyz(x, fs) for m, x in pose.items()}
    hands_c = {s: np.stack([clean_xyz(H[:, i], fs) for i in range(21)], axis=1)
               for s, H in hands.items()}
    lost = {m: np.isnan(x).any(axis=1) for m, x in pose_c.items()}
    return pose_c, hands_c, lost


def time_window(t, window):
    """Boolean mask for frames inside window = (t0, t1); all frames if None."""
    if window is None:
        return np.ones(len(t), bool)
    return (t >= window[0]) & (t <= window[1])


# =============================================================================
# STEP 3. ALIGN to OpenSim axes (X forward, Y up, Z right) using the static posture
# =============================================================================
def alignment(static_mean):
    """Rotation matrix R (rows = OpenSim X, Y, Z in camera coordinates) and an
    origin (mid-hip, or mid-shoulder when hips are not visible)."""
    for m in ("R_SHOULDER", "L_SHOULDER"):
        if m not in static_mean:
            sys.exit(f"The static posture must include {m} for alignment.")
    has_hips = "R_HIP" in static_mean and "L_HIP" in static_mean
    mid_sh = (static_mean["R_SHOULDER"] + static_mean["L_SHOULDER"]) / 2
    if has_hips:
        origin = (static_mean["R_HIP"] + static_mean["L_HIP"]) / 2
    else:
        if LAB_UP is None:
            sys.exit("Hips are not visible: set LAB_UP to the lab vertical.")
        origin = mid_sh
    y = np.asarray(LAB_UP, float) if LAB_UP is not None else mid_sh - origin
    y = y / np.linalg.norm(y)                                  # Y: up
    z = static_mean["R_SHOULDER"] - static_mean["L_SHOULDER"]  # Z: toward the right
    z = z - z.dot(y) * y
    z = z / np.linalg.norm(z)
    x = np.cross(y, z)                                         # X: forward
    return np.vstack([x, y, z]), origin, has_hips


# =============================================================================
# STEP 4. OPENSIM FILE HELPERS (.trc marker files, .mot motion files)
# =============================================================================
def write_trc(path, t, markers):
    """markers: {name: (N, 3) in m}. Written in mm, NaN written as blank."""
    names = list(markers)
    n = len(t)
    rate = 1.0 / np.median(np.diff(t)) if n > 1 else FPS
    lines = [
        f"PathFileType\t4\t(X/Y/Z)\t{os.path.basename(path)}",
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames",
        f"{rate:.2f}\t{rate:.2f}\t{n}\t{len(names)}\tmm\t{rate:.2f}\t1\t{n}",
        "Frame#\tTime\t" + "\t\t\t".join(names) + "\t\t",
        "\t\t" + "\t".join(f"X{i+1}\tY{i+1}\tZ{i+1}" for i in range(len(names))),
        "",
    ]
    for i in range(n):
        vals = []
        for m in names:
            vals += ["" if np.isnan(v) else f"{v:.4f}" for v in markers[m][i] * 1000.0]
        lines.append(f"{i+1}\t{t[i]:.5f}\t" + "\t".join(vals))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def read_mot(path):
    """Read an OpenSim .mot or .sto file into a DataFrame."""
    with open(path) as f:
        for i, line in enumerate(f):
            if line.strip().lower() == "endheader":
                break
    df = pd.read_csv(path, sep="\t", skiprows=i + 1)
    df.columns = [c.strip() for c in df.columns]
    return df


# =============================================================================
# STEP 5. OPENSIM MODEL: joint-center markers, scaling, hand markers
# =============================================================================
def vec(v):
    return np.array([v.get(0), v.get(1), v.get(2)])


def add_joint_center_markers(model, names):
    """Replace the model's marker set with markers at the joint centers that
    MediaPipe tracks (shoulders, elbows, wrists, hips)."""
    state = model.initSystem()
    ground = model.getGround()
    placed = []
    for m in names:
        jname, bname = JOINT_MARKERS[m]
        body = model.getBodySet().get(bname)
        pg = model.getJointSet().get(jname).getChildFrame().getPositionInGround(state)
        placed.append((m, bname, ground.findStationLocationInAnotherFrame(state, pg, body)))
    model.updMarkerSet().clearAndDestroy()
    for m, bname, loc in placed:
        model.addMarker(osim.Marker(m, model.getBodySet().get(bname), loc))
    model.finalizeConnections()
    return model.initSystem()


def model_marker_positions(model, state, names):
    return {m: vec(model.getMarkerSet().get(m).getLocationInGround(state)) for m in names}


def scale_model(model, state, P):
    """Scale each segment by measured / model distance between joint-center markers.

    P: static-posture marker means, already in OpenSim coordinates.
    Factors: humerus from shoulder-elbow, ulna/radius/hand from elbow-wrist,
    torso from shoulder width (Z) and hip-to-shoulder height (Y), pelvis from
    hip width. Factors outside 0.5-1.5 are flagged.
    """
    names = [m for m in JOINT_MARKERS if m in P]
    M = model_marker_positions(model, state, names)
    dist = lambda D, a, b: np.linalg.norm(D[a] - D[b])
    f = {}
    for s in SIDES:
        S = SIDE_NAME[s]
        sh, el, wr = f"{S}_SHOULDER", f"{S}_ELBOW", f"{S}_WRIST"
        if sh in P and el in P:
            f[f"humerus_{s}"] = dist(P, sh, el) / dist(M, sh, el)
        if el in P and wr in P:
            fa = dist(P, el, wr) / dist(M, el, wr)
            f[f"ulna_{s}"] = f[f"radius_{s}"] = f[f"hand_{s}"] = fa
    width = dist(P, "R_SHOULDER", "L_SHOULDER") / dist(M, "R_SHOULDER", "L_SHOULDER")
    if all(h in P for h in ("R_HIP", "L_HIP")):
        mid = lambda D, a, b: (D[a] + D[b]) / 2
        height = (np.linalg.norm(mid(P, "R_SHOULDER", "L_SHOULDER") - mid(P, "R_HIP", "L_HIP")) /
                  np.linalg.norm(mid(M, "R_SHOULDER", "L_SHOULDER") - mid(M, "R_HIP", "L_HIP")))
        f["pelvis"] = dist(P, "R_HIP", "L_HIP") / dist(M, "R_HIP", "L_HIP")
    else:
        height = width
    f["torso"] = (np.mean([height, width]), height, width)

    scale_set = osim.ScaleSet()
    print("Scale factors:")
    for seg, v in f.items():
        v3 = v if isinstance(v, tuple) else (v, v, v)
        flag = "  <-- check" if any(x < 0.5 or x > 1.5 for x in v3) else ""
        print(f"  {seg:10s} " + " ".join(f"{x:.3f}" for x in v3) + flag)
        sc = osim.Scale()
        sc.setSegmentName(seg)
        sc.setScaleFactors(osim.Vec3(*v3))
        sc.setApply(True)
        scale_set.cloneAndAppend(sc)
    model.scale(state, scale_set, True, SUBJECT_MASS)


def weight_for(marker):
    for key, w in IK_WEIGHTS.items():
        if key in marker:
            return w
    return 1.0


def run_ik(model_path, trc_path, mot_path, marker_names, t0, t1):
    """Write an IK setup file and run OpenSim inverse kinematics."""
    tasks = "\n".join(
        f'        <IKMarkerTask name="{m}"><apply>true</apply><weight>{weight_for(m)}</weight></IKMarkerTask>'
        for m in marker_names)
    setup = mot_path.replace(".mot", "_ik_setup.xml")
    xml = f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40000">
  <InverseKinematicsTool name="{os.path.splitext(os.path.basename(mot_path))[0]}">
    <results_directory>{os.path.dirname(mot_path)}</results_directory>
    <model_file>{model_path}</model_file>
    <constraint_weight>Inf</constraint_weight>
    <accuracy>1e-05</accuracy>
    <IKTaskSet>
      <objects>
{tasks}
      </objects>
    </IKTaskSet>
    <marker_file>{trc_path}</marker_file>
    <coordinate_file>Unassigned</coordinate_file>
    <time_range>{t0} {t1}</time_range>
    <report_errors>true</report_errors>
    <output_motion_file>{mot_path}</output_motion_file>
    <report_marker_locations>false</report_marker_locations>
  </InverseKinematicsTool>
</OpenSimDocument>
"""
    with open(setup, "w") as f:
        f.write(xml)
    osim.InverseKinematicsTool(setup).run()


def set_pose(model, state, coords):
    """Put the model in the pose given by coordinate values (deg, m for translations)."""
    cs = model.getCoordinateSet()
    for i in range(cs.getSize()):
        c = cs.get(i)
        name = c.getName()
        if name not in coords or c.getLocked(state):
            continue
        v = coords[name]
        if name not in ("pelvis_tx", "pelvis_ty", "pelvis_tz"):
            v = np.deg2rad(v)
        c.setValue(state, float(v), False)
    model.realizePosition(state)


def build_scaled_model(out):
    """STEP 5 in full: static posture -> alignment -> scaled model with hand markers.

    Returns the aligning transform, the scaled model path, the static-posture
    coordinate means (for RELATIVE_TO_STATIC) and the marker names used for IK.
    """
    # 5a. Static posture: load, clean, average over the static window
    t_s, pose_s, hands_s = load_recording(STATIC_CSV)
    pose_s, hands_s, _ = clean_all(t_s, pose_s, hands_s)
    win = time_window(t_s, STATIC_WINDOW)
    markers_s = dict(pose_s)
    for m, (side, idx) in HAND_MARKERS.items():
        if side in hands_s:
            markers_s[m] = hands_s[side][:, idx]
    raw_mean = {m: np.nanmean(x[win], axis=0) for m, x in markers_s.items()
                if np.isfinite(x[win]).any()}

    # 5b. Alignment: camera coordinates -> OpenSim coordinates
    R, origin, has_hips = alignment(raw_mean)
    model = osim.Model(os.path.abspath(MODEL_IN))
    cset = model.updCoordinateSet()
    cset.get("pelvis_tilt").set_locked(True)          # two hip points cannot define tilt
    if WHEELCHAIR:
        for c in ("pelvis_list", "pelvis_rotation"):  # pelvis fixed in the chair
            cset.get(c).set_locked(True)
    joint_names = [m for m in JOINT_MARKERS if m in raw_mean]
    state = add_joint_center_markers(model, joint_names)
    M0 = model_marker_positions(model, state, joint_names)
    if has_hips:
        anchor = (M0["R_HIP"] + M0["L_HIP"]) / 2
    else:
        anchor = (M0["R_SHOULDER"] + M0["L_SHOULDER"]) / 2

    def transform(D):
        return {m: (x - origin) @ R.T + anchor for m, x in D.items()}

    static_al = transform(markers_s)
    static_mean = {m: np.nanmean(x[win], axis=0) for m, x in static_al.items()
                   if np.isfinite(x[win]).any()}
    base = os.path.splitext(os.path.basename(STATIC_CSV))[0] + "_static"
    static_trc = os.path.join(out, base + ".trc")
    write_trc(static_trc, t_s[win], {m: x[win] for m, x in static_al.items() if m in joint_names})

    # 5c. Scale, then put the joint-center markers back at the scaled joint centers
    scale_model(model, state, static_mean)
    add_joint_center_markers(model, joint_names)
    scaled_path = os.path.join(out, "scaled_joint_markers.osim")
    model.printToXML(scaled_path)

    # 5d. Static IK, then attach the index and little MCP markers to each hand
    static_mot = os.path.join(out, base + ".mot")
    run_ik(scaled_path, static_trc, static_mot, joint_names, t_s[win][0], t_s[win][-1])
    static_coords = read_mot(static_mot).mean(numeric_only=True)
    model = osim.Model(scaled_path)
    state = model.initSystem()
    set_pose(model, state, static_coords)
    hand_names = [m for m in HAND_MARKERS if m in static_mean]
    placed = []
    for m in hand_names:
        body = model.getBodySet().get(HAND_BODY[m])
        loc = model.getGround().findStationLocationInAnotherFrame(
            state, osim.Vec3(*static_mean[m]), body)
        placed.append((m, HAND_BODY[m], loc))
    for m, bname, loc in placed:
        model.addMarker(osim.Marker(m, model.getBodySet().get(bname), loc))
    model.finalizeConnections()
    model.initSystem()
    final_model = os.path.join(out, "scaled_model.osim")
    model.printToXML(final_model)
    print(f"Scaled model: {final_model}")
    return transform, final_model, static_coords, joint_names + hand_names


# =============================================================================
# PART A. ARM KINEMATICS (both arms) from OpenSim
# =============================================================================
def arm_kinematics(rec, t, pose_c, hands_c, lost, transform, model_path, static_coords,
                   ik_names, out):
    """STEP 6. Inverse kinematics on each continuous stretch of usable data,
    then readable angle names for the trunk and EACH arm.

    Angles are blanked on frames where a marker they depend on was lost:
      trunk          both shoulders
      shoulder/elbow that side's shoulder, elbow and wrist
      forearm/wrist  the above plus that side's hand MCP markers
    """
    markers = dict(pose_c)
    for m, (side, idx) in HAND_MARKERS.items():
        if side in hands_c:
            markers[m] = hands_c[side][:, idx]
    al = transform(markers)
    names = [m for m in ik_names if m in al]

    # 6a. IK runs only where both shoulders are present (the trunk anchors the arms)
    usable = ~(lost.get("R_SHOULDER", True) | lost.get("L_SHOULDER", True))
    pieces = []
    for k, (s, e) in enumerate(runs(usable)):
        if e - s < 10:                          # skip stretches shorter than 10 frames
            continue
        trc = os.path.join(out, f"{rec}_part{k + 1:02d}.trc")
        mot = os.path.join(out, f"{rec}_part{k + 1:02d}.mot")
        write_trc(trc, t[s:e], {m: al[m][s:e] for m in names})
        run_ik(model_path, trc, mot, names, t[s], t[e - 1])
        pieces.append(read_mot(mot))
    if not pieces:
        print(f"  {rec}: no stretch with both shoulders visible; arm angles skipped")
        return pd.DataFrame({"time": t})
    ik = pd.concat(pieces, ignore_index=True)

    # 6b. Back onto the recording's own time base (frames outside IK stay NaN)
    half = 0.5 * np.median(np.diff(t))
    ik = pd.merge_asof(pd.DataFrame({"time": t}), ik.sort_values("time"),
                       on="time", direction="nearest", tolerance=half)

    # 6c. Forearm and wrist angles relative to the static posture
    for c in ik.columns:
        if c.rsplit("_", 1)[0] in RELATIVE_TO_STATIC and c in static_coords:
            ik[c] = ik[c] - static_coords[c]

    # 6d. Readable names, trunk then each arm, with blanking of lost frames
    out_df = pd.DataFrame({"time": t})
    trunk_lost = lost.get("R_SHOULDER", True) | lost.get("L_SHOULDER", True)
    for c, new in TRUNK_ANGLES.items():
        if c in ik:
            out_df[new] = np.where(trunk_lost, np.nan, ik[c])
    for s in SIDES:
        S = SIDE_NAME[s]
        arm_lost = np.zeros(len(t), bool)
        for m in (f"{S}_SHOULDER", f"{S}_ELBOW", f"{S}_WRIST"):
            arm_lost |= lost.get(m, np.ones(len(t), bool))
        hand_lost = arm_lost | (~np.isfinite(hands_c[s][:, [5, 17]]).all(axis=(1, 2))
                                if s in hands_c else np.ones(len(t), bool))
        for c, new in ARM_ANGLES.items():
            col = f"{c}_{s}"
            if col in ik:
                gone = hand_lost if c in RELATIVE_TO_STATIC else arm_lost
                out_df[f"{new}_{s}"] = np.where(gone, np.nan, ik[col])
    return out_df


# =============================================================================
# PART B. HAND KINEMATICS (each hand): ISB angles + grasp measures
# =============================================================================
def hand_kinematics(t, hands_c, static_mask=None):
    """STEP 7. For each hand present: ISB finger and thumb angles (isb_hand.py),
    then lateral pinch, tripod and cylindrical measures and labels
    (grasp_metrics.py). Optionally zero the ISB angles at the static posture."""
    out_df = pd.DataFrame({"time": t})
    for s in SIDES:
        if s not in hands_c:
            print(f"  no {SIDE_NAME[s]} hand landmarks; {SIDE_NAME[s]} hand skipped")
            continue
        H = hands_c[s]
        isb = isb_hand_kinematics(t, H, s, mcp_reference=MCP_REFERENCE)       # 7a
        grasp = grasp_metrics(t, H, s, isb=isb)                                 # 7b
        if HAND_STATIC_REFERENCE and static_mask is not None and static_mask.any():
            t0, t1 = t[static_mask][0], t[static_mask][-1]
            isb = apply_offsets(isb, static_offsets(isb, t0, t1))               # 7c
        out_df = out_df.join(isb.drop(columns="time")).join(grasp.drop(columns="time"))
    return out_df


# =============================================================================
# PART C. TASK SEGMENTS, ENDPOINT MEASURES (each arm) AND SUMMARIES
# =============================================================================
def speed_of(P, fs):
    """Tangential speed (m/s) of a (N, 3) trajectory."""
    return np.linalg.norm(np.gradient(P, axis=0), axis=1) * fs


def wrist_paths(pose_c, hands_c):
    """Endpoint per arm: Pose wrist, or the Hands wrist landmark if Pose is missing."""
    paths = {}
    for s in SIDES:
        P = pose_c.get(f"{SIDE_NAME[s]}_WRIST")
        if P is None and s in hands_c:
            P = hands_c[s][:, 0]
        if P is not None:
            paths[s] = P
    return paths


def find_bouts(t, wrists):
    """STEP 8 (automatic). Movement bouts per wrist: speed above BOUT_SPEED,
    pauses shorter than BOUT_MERGE_GAP merged, then kept if long and fast enough."""
    fs = 1.0 / np.median(np.diff(t))
    bouts = []
    for side, P in wrists.items():
        sp = np.nan_to_num(speed_of(P, fs))
        merged = []
        for s, e in runs(sp > BOUT_SPEED):
            if merged and (s - merged[-1][1]) / fs <= BOUT_MERGE_GAP:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        n = 0
        for s, e in merged:
            if (e - s) / fs >= BOUT_MIN_DUR and sp[s:e].max() >= BOUT_MIN_PEAK:
                n += 1
                bouts.append((f"{SIDE_NAME[side]}_bout_{n:03d}", t[s], t[e - 1]))
    return sorted(bouts, key=lambda b: b[1])


def load_events(rec):
    """STEP 8 (coded). Task segments for one recording from EVENTS_CSV."""
    ev = pd.read_csv(EVENTS_CSV)
    ev.columns = [c.strip().lower() for c in ev.columns]
    missing = {"recording", "task", "start", "end"} - set(ev.columns)
    if missing:
        sys.exit(f"EVENTS_CSV is missing columns: {sorted(missing)}")
    ev = ev[ev["recording"].astype(str).str.strip().str.lower() == rec.lower()]
    return [(str(r.task), float(r.start), float(r.end)) for r in ev.itertuples()]


def sparc(speed, fs, fc=10.0, amp_th=0.05):
    """Spectral arc length of a speed profile (more negative = less smooth)."""
    v = np.asarray(speed, float)
    if len(v) < 4 or not np.isfinite(v).all() or v.max() <= 0:
        return np.nan
    nfft = int(2 ** (np.ceil(np.log2(len(v))) + 4))
    f = np.arange(nfft) * fs / nfft
    M = np.abs(np.fft.fft(v, nfft))
    M = M / M.max()
    keep = f <= fc
    f, M = f[keep], M[keep]
    above = np.nonzero(M >= amp_th)[0]
    if len(above) < 2:
        return np.nan
    f, M = f[:above[-1] + 1], M[:above[-1] + 1]
    df = np.diff(f) / (f[-1] - f[0])
    return -np.sum(np.sqrt(df ** 2 + np.diff(M) ** 2))


def ldlj(P, fs):
    """Log dimensionless jerk from the velocity vector (more negative = less smooth):
    -ln( T^3 / v_peak^2 * integral |d2v/dt2|^2 dt )."""
    if len(P) < 6 or not np.isfinite(P).all():
        return np.nan
    dt = 1.0 / fs
    v = np.gradient(P, dt, axis=0)
    j = np.gradient(np.gradient(v, dt, axis=0), dt, axis=0)
    T = (len(P) - 1) * dt
    vpk = np.linalg.norm(v, axis=1).max()
    if vpk <= 0:
        return np.nan
    return -np.log(T ** 3 / vpk ** 2 * np.sum(np.sum(j ** 2, axis=1)) * dt)


def segment_metrics(t, seg, wrists, trunk, angles):
    """STEP 9. Endpoint measures for one segment, for EACH arm.

    Per arm (only when that arm moves, peak speed >= BOUT_MIN_PEAK): peak speed,
    time to peak (s and % of segment), mean speed, movement units, total path
    length, reach extent (start to farthest point), path ratio (outbound path /
    reach extent), SPARC, log dimensionless jerk, shoulder-elbow coordination,
    the share of frames with each grasp label, and peak grip aperture.
    Plus segment duration and trunk displacement (shoulder midpoint).
    """
    name, t0, t1 = seg
    fs = 1.0 / np.median(np.diff(t))
    sel = (t >= t0) & (t <= t1)
    row = {"segment": name, "start": t0, "end": t1, "duration_s": t1 - t0}
    for s, P in wrists.items():
        X = P[sel]
        ok = np.isfinite(X).all(axis=1)
        row[f"valid_pct_{s}"] = 100 * ok.mean() if len(ok) else np.nan
        # Hand measures are reported for both hands, moving or not (a still hand
        # may be holding, as in bimanual tasks)
        # Grasp label shares within the segment
        lab = f"grasp_label_{s}"
        if lab in angles:
            L = angles[lab].values[sel]
            for g in ("lateral_pinch", "tripod", "cylindrical", "other", "missing"):
                row[f"pct_{g}_{s}"] = 100 * np.mean(L == g)
        # Peak grip aperture (thumb tip to index tip) and when it occurs
        ga = f"tripod_th_ix_mm_{s}"
        if ga in angles:
            g = angles[ga].values[sel]
            if np.isfinite(g).any():
                kk = int(np.nanargmax(g))
                row[f"peak_aperture_mm_{s}"] = g[kk]
                row[f"time_peak_aperture_pct_{s}"] = 100 * kk / max(len(g) - 1, 1)
        if ok.sum() < 5 or not ok.all():
            continue                     # measures need an unbroken trajectory
        sp = speed_of(X, fs)
        row[f"moving_{s}"] = bool(sp.max() >= BOUT_MIN_PEAK)
        if not row[f"moving_{s}"]:
            continue                     # this arm did not move in this segment
        k = int(np.argmax(sp))
        # Reach extent and path ratio use the outbound part: start -> farthest point.
        # For a one-way movement the farthest point is the end; for an out-and-back
        # reach it is the turning point, so the ratio stays meaningful.
        far = int(np.argmax(np.linalg.norm(X - X[0], axis=1)))
        straight = np.linalg.norm(X[far] - X[0])
        path_out = np.sum(np.linalg.norm(np.diff(X[:far + 1], axis=0), axis=1))
        path = np.sum(np.linalg.norm(np.diff(X, axis=0), axis=1))
        row.update({
            f"peak_speed_ms_{s}": sp[k],
            f"time_to_peak_s_{s}": k / fs,
            f"time_to_peak_pct_{s}": 100 * k / max(len(sp) - 1, 1),
            f"mean_speed_ms_{s}": sp.mean(),
            f"movement_units_{s}": len(find_peaks(sp, height=BOUT_SPEED, prominence=MU_PROMINENCE)[0]),
            f"path_length_mm_{s}": path * 1000,
            f"reach_extent_mm_{s}": straight * 1000,
            f"path_ratio_{s}": path_out / straight if straight > 0 else np.nan,
            f"sparc_{s}": sparc(sp, fs),
            f"ldlj_{s}": ldlj(X, fs),
        })
        # Shoulder-elbow coordination: correlation of shoulder flexion with elbow
        # EXTENSION (as in the drinking-task literature), when OpenSim angles exist
        sf, ef = f"shoulder_flex_{s}", f"elbow_flex_{s}"
        if sf in angles and ef in angles:
            a, b = angles[sf].values[sel], -angles[ef].values[sel]
            good = np.isfinite(a) & np.isfinite(b)
            if good.sum() > 5 and np.std(a[good]) > 0 and np.std(b[good]) > 0:
                row[f"shoulder_elbow_r_{s}"] = np.corrcoef(a[good], b[good])[0, 1]
    if trunk is not None:
        T = trunk[sel]
        if np.isfinite(T).all() and len(T):
            row["trunk_displacement_mm"] = np.max(np.linalg.norm(T - T[0], axis=1)) * 1000
    return row


def summarize(t, angles, segments):
    """STEP 10. Min, max, range, mean and % valid frames of every numeric variable
    in every segment, in long format."""
    rows = []
    num = [c for c in angles.columns if c != "time" and pd.api.types.is_numeric_dtype(angles[c])]
    for name, t0, t1 in segments:
        sel = (t >= t0) & (t <= t1)
        for c in num:
            v = angles[c].values[sel]
            good = np.isfinite(v)
            side = c[-1] if c.endswith(("_r", "_l")) else ""
            if good.any():
                rows.append({"segment": name, "variable": c, "side": side,
                             "min": v[good].min(), "max": v[good].max(),
                             "range": v[good].max() - v[good].min(), "mean": v[good].mean(),
                             "valid_pct": 100 * good.mean()})
            else:
                rows.append({"segment": name, "variable": c, "side": side, "valid_pct": 0.0})
    return pd.DataFrame(rows)


# =============================================================================
# MAIN: run every step for every recording
# =============================================================================
def process_recording(csv, out, opensim_parts):
    rec = os.path.splitext(os.path.basename(csv))[0]
    print(f"\n=== {rec} ===")
    t, pose, hands = load_recording(csv)                         # STEP 1
    pose_c, hands_c, lost = clean_all(t, pose, hands)            # STEP 2

    # PART A: arm angles, both sides (STEP 6)
    if opensim_parts is not None:
        transform, model_path, static_coords, ik_names = opensim_parts
        angles = arm_kinematics(rec, t, pose_c, hands_c, lost, transform, model_path,
                                static_coords, ik_names, out)
    else:
        angles = pd.DataFrame({"time": t})

    # PART B: hand angles and grasp, each side (STEP 7)
    static_mask = time_window(t, STATIC_WINDOW) if os.path.abspath(csv) == os.path.abspath(STATIC_CSV) else None
    hand = hand_kinematics(t, hands_c, static_mask)
    angles = angles.join(hand.drop(columns="time"))
    angles.to_csv(os.path.join(out, f"{rec}_angles.csv"), index=False)

    # PART C: segments (STEP 8), endpoint measures (STEP 9), summary (STEP 10)
    wrists = wrist_paths(pose_c, hands_c)
    segments = load_events(rec) if EVENTS_CSV else find_bouts(t, wrists)
    if not segments:
        print("  no task segments or movement bouts found")
        return
    trunk = None
    if "R_SHOULDER" in pose_c and "L_SHOULDER" in pose_c:
        trunk = (pose_c["R_SHOULDER"] + pose_c["L_SHOULDER"]) / 2
    seg_df = pd.DataFrame([segment_metrics(t, s, wrists, trunk, angles) for s in segments])
    seg_df.to_csv(os.path.join(out, f"{rec}_segments.csv"), index=False)
    summarize(t, angles, segments).to_csv(os.path.join(out, f"{rec}_summary.csv"), index=False)
    print(f"  {len(segments)} segments; files written to {out}")


def main():
    global osim
    out = os.path.abspath(OUT_DIR)
    os.makedirs(out, exist_ok=True)
    opensim_parts = None
    if "--no-opensim" not in sys.argv:
        try:
            import opensim as _osim
        except ImportError:
            sys.exit("OpenSim not found. Activate its conda environment, "
                     "or run with --no-opensim for the hand and task analysis only.")
        osim = _osim
        opensim_parts = build_scaled_model(out)                  # STEPS 3-5
    for csv in RECORDINGS:
        process_recording(csv, out, opensim_parts)               # STEPS 1-2, 6-10


if __name__ == "__main__":
    main()
