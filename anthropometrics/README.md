# Anthropometric and pinch-cube accuracy checks

Two checks on the triangulated 3D landmarks, both using objects of known size:
the participant's measured segment lengths (sections 1 to 5) and a small and a
large cube pinched between thumb and index finger (section 6). Input is the 3D CSV
from `pipeline/05_triangulate.py`. No camera or video code is involved.

What you get per participant:
- a report comparing tape and video lengths for every segment, per side, with flags
- a scale check of the camera calibration against the body
- a plausibility check of the entered values against total height
- a body model file with a length prior per segment
- for any trial: frame-by-frame length QC and, if wanted, a length-constrained copy

Requirements: Python 3.9+, numpy, scipy, pandas.

## Files

| File | Purpose |
|---|---|
| `anthro_calibrate.py` | command-line tool (template, columns, calibrate, qc) |
| `anthro.py` | segment definitions and all calculations |
| `anthro_config.json` | landmark column names, units, tolerances |
| `cube_check.py` | pinch-cube accuracy check (section 6) |
| `tools/simulate_test.py` | self-test of the anthropometric check |
| `tools/simulate_cube_test.py` | self-test of the cube check |

## 1. Measure the participant

Mark each point with a skin pen first. Use a sliding caliper for the hand and a
tape or anthropometer for the arm. Measure twice and enter the mean, in cm.
Each point is chosen to sit where MediaPipe places its landmark.

| Measure (`measure` in the sheet) | From | To | Notes |
|---|---|---|---|
| `height` | floor | vertex | Standing, no shoes. Leave blank if the person cannot stand. Used only to check entries. |
| `acromion_width` | left acromion, lateral edge | right acromion, lateral edge | MediaPipe shoulders sit inside the acromion, so video is usually 2 to 4 cm shorter. Not used for the scale check or cleanup. |
| `shoulder_elbow` | acromion, lateral edge | lateral epicondyle | Arm at the side, elbow at 90 degrees. |
| `elbow_wrist` | lateral epicondyle | wrist center | Wrist center = midpoint between the radial and ulnar styloids, marked on the back of the wrist. |
| `wrist_index_mcp` | wrist center | 2nd MCP head | Find the knuckle top with the fingers bent, then measure with the hand flat. |
| `wrist_pinky_mcp` | wrist center | 5th MCP head | Same method. |
| `wrist_thumb_tip` | wrist center | thumb tip | Straight line, thumb straight and in the plane of the palm. |
| `index_mcp_pip` | 2nd MCP head | index PIP joint center | Finger straight; PIP center at the back of the joint. |
| `pinky_mcp_pip` | 5th MCP head | pinky PIP joint center | Same method. |
| `palm_width` | 2nd MCP head center | 5th MCP head center | Dot to dot. This is not full hand breadth across the skin edges. |

Measure every arm and hand segment on both sides. Height and acromion width are
one value each (`side` = B).

Make a blank sheet:

```
python anthro_calibrate.py template --participant P01 --out P01_anthro.csv
```

## 2. Record two short trials with all six cameras

- **Static (required):** seated, forearms resting on the table, hands flat, fingers
  straight and slightly apart, thumb out in the plane of the palm. Hold 5 s.
  Both hands must be visible in the close-up cameras. Use the person's own best
  version of this posture if they cannot reach it, and keep it the same every visit.
- **Movement (optional, recommended):** 20 s of slow shoulder raises, elbow bending
  and straightening, and hand opening and closing. This shows whether lengths stay
  stable across the range.

Process both through the pipeline as usual to get 3D CSVs.

## 3. Column names

`anthro_config.json` is preset for the pipeline's 3D CSV (`pose_left_elbow_X`,
`handR_index_mcp_Y`, meters, `frame` column). Set `fps` to your frame rate. If you use
another 3D format, list its landmark names with

```
python anthro_calibrate.py columns --csv session01/3d/P01_static.csv --config anthro_config.json
```

and edit `landmarks.points`, `units` (`m`, `cm` or `mm`) and `xyz_pattern`
(`{name}_{AXIS}` gives `left_elbow_X`, `{name}_{axis}` gives `left_elbow_x`).

The two wrists are separate on purpose: `L_wrist` is the pose model wrist (used
for the forearm) and `L_hand_wrist` is the hand model wrist (used for hand segments).

## 4. Run the calibration

```
python anthro_calibrate.py calibrate --config anthro_config.json \
    --measurements P01_anthro.csv --participant P01 \
    --static session01/3d/P01_static.csv --movement session01/3d/P01_rom.csv \
    --out session01/anthro/P01
```

The still window is found automatically (the stillest 2 s). To set it yourself, add
`--window START_S END_S`.

Outputs: `P01_anthro_report.csv` and `P01_body_model.json`.

### Reading the report

| Flag | Meaning | Action |
|---|---|---|
| `LARGE DIFF` | Tape and video differ by more than 2 cm (arm), 0.8 cm (hand) or 4 cm (shoulders) | Check the landmark marks on the skin, then the tracking for that side |
| `CHECK ENTRY vs HEIGHT` | Arm value is more than 25% off what height predicts (adult ratios) | Look for a typing error. Children's proportions differ, so judge with care. |
| `UNSTABLE STATIC` | Frame-to-frame SD above 1.5 cm (arm) or 0.4 cm (hand) while still | Check occlusion or camera coverage of that segment |
| `UNSTABLE MOVEMENT` | SD more than twice that limit during the movement trial | Tracking breaks down somewhere in the range |
| `NOT TRACKED` | Landmarks missing in the static window | Check the column mapping and camera views |

**Scale check:** the median of tape divided by video over the upper arm, forearm,
wrist to index MCP and wrist to pinky MCP segments. A value outside 0.97 to 1.03 usually
means the camera calibration is off (wrong board square size, poor sync). Fix that
before using the session.

**Prior per segment** (in the body model):
- tape and video agree: the video length is used, because it includes the
  landmark's own offset from the bony point
- tape value fails the height check: the video length is used and marked
  "tape entry suspect"
- video not usable: the tape length is used
- they disagree for any other reason: no prior. That segment is left out of QC and
  cleanup until you re-measure or fix the tracking.

## 5. Use the body model on trials

```
python anthro_calibrate.py qc --config anthro_config.json \
    --body session01/anthro/P01_body_model.json \
    --trial session01/3d/T03.csv --out session01/anthro/T03
```

- `T03_lengthqc.csv`: for each frame, each segment's deviation from its prior (cm),
  plus the number of segments beyond 3 SD. Use it to flag or drop frames.
- Add `--constrain` to also write `T03_constrained.csv`: a copy of the trial where
  each frame's points are moved as little as possible so segment lengths match the
  priors. Shoulder width is not constrained. Missing points stay missing.

Use the constrained file as a sensitivity analysis next to the unconstrained one,
and report which one your outcomes come from. Bone lengths do not change, so the
constraint is valid for atypical hands too. It cannot recover a fingertip that the
model guessed wrongly because it was hidden.

## 6. Pinch-cube accuracy check

This is the hand-based cube check. For the camera-only check with ChArUco cubes, see
`calibration/charuco_cube.py`. Running both separates camera error from fingertip error.

MediaPipe tracks hands, not objects, so each cube is measured through the hand
holding it. In a pinch, the distance from thumb tip to index tip (landmarks 4 and 8)
equals the cube edge plus the thickness of the two finger pads. One cube cannot
separate a scale error from pad thickness. Two cubes can:

    aperture = slope x edge + offset

- **slope** is the system's metric scale. 1.00 is perfect; outside 0.97 to 1.03 means
  check the camera calibration (board square size, sync).
- **offset** is this person's two finger pads together, usually 1 to 2 cm.
- **spread** of the holds around the line is the accuracy across the task space.
  Each hold's position is saved, so you can see whether error grows in one area.

**Cubes:** measure each edge with a caliper and enter it to 0.1 mm. The bigger the
size difference between the cubes, the more precise the slope. With 2.5 and 5 cm
cubes, the simulation gave a scale precise to about 1%.

**Recording (all six cameras):** pinch the small cube with the thumb pad and index
pad centered on opposite faces, fingers square to the faces. Hold it still for about
3 s at each of 5 to 8 places across the task space (center, left, right, near, far,
higher). Repeat with the large cube. Record one file per cube, or one file with both.

```
python cube_check.py --config anthro_config.json --small-cm 2.5 --large-cm 5.0 \
    --small session01/3d/cube_small.csv --large session01/3d/cube_large.csv \
    --hand R --out session01/anthro/cube_check
```

Use `--both session01/3d/cubes.csv` instead of `--small` and `--large` for a single
file. Holds are found automatically: both fingertips nearly still (under 3 cm/s) and
the aperture steady for at least 1 s. These limits are under `cube` in the config.

Outputs: `cube_check_holds.csv` (one row per hold: time, aperture, position, error)
and `cube_check_summary.json` (slope, offset, spread).

**Caution:** a small and a large pinch put the fingers in different postures, and
MediaPipe's fingertip error can change with posture. Part of a slope away from 1.00
can come from that rather than the cameras. Compare with the anthropometric scale
check and the ChArUco cube check: if the cameras and the body agree with the tape and
the pinch does not, suspect the fingertips, not the calibration.

## Self-tests

```
python tools/simulate_test.py
python tools/simulate_cube_test.py
```

The first simulates a person with known lengths, a mistyped forearm value and a 5%
camera scale error, then checks that the still window, the lengths (within 0.5 cm),
both flags, the scale check and the cleanup all behave as expected. The second
simulates pinch holds of 2.5 and 5 cm cubes with a correct calibration and with a 4%
scale error. Both end with a PASSED line.
