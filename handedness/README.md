# Left/right handedness for the six-camera MediaPipe setup

Layout: front camera, two cameras at 45 degrees, two at 90 degrees (one each side),
and an overhead camera. The front and 45-degree cameras are the trusted reference.
The two 90-degree cameras and the overhead camera are checked and corrected.

Two problems are handled:

1. **Coordinate handedness of the calibration.** A camera can come out mirrored
   (rotation with determinant -1) or flipped 180 degrees, which is what a reversed
   board corner order produces. Either way it sits on the wrong side.
   `check_calibration.py` finds this and re-estimates the camera.
2. **MediaPipe left/right labels.** In the side and overhead views, MediaPipe often
   swaps left and right hands, arms, legs or face points, or finds the same hand twice.
   `fix_labels.py` reassigns every detection by where it actually is.

Both use the same idea: the trusted cameras triangulate the left and right
landmarks, those 3D points are projected into the other cameras, and geometry,
not MediaPipe's label, decides which side a detection belongs to.

Where it sits in the pipeline: after `pipeline/04_extract_landmarks.py` (2D CSVs per
camera) and before `pipeline/05_triangulate.py`. Run `fix_labels.py` on every trial and
triangulate the corrected CSVs.

Requirements: Python 3.9+, numpy, scipy, pandas, opencv-python.

## Files

| File | Purpose |
|---|---|
| `check_calibration.py` | step 1: calibration check and fix |
| `fix_labels.py` | step 2: label correction for every trial |
| `config.json` | camera roles, layout, CSV column names, thresholds |
| `cams.py`, `landmarks2d.py`, `handed.py` | shared code |
| `tools/simulate_test.py` | self-test on a simulated six-camera session |

## Setup (once)

`config.json` is preset for this repository: the 2D CSVs from
`pipeline/04_extract_landmarks.py` (columns such as `pose_left_wrist_x`, `handR_index_tip_c`)
and `cameras.json` from `calibration/calibrate_extrinsic.py`. Check:

- **`cameras`**: maps each role to your camera name. Preset: front = cam1, left45 = cam2,
  right45 = cam3, left90 = cam4, right90 = cam5, overhead = cam6. "Left" means the
  **participant's** left. If your names follow the front camera's view instead, set
  `"left_is": "front_camera_view"`.
- **`calibration.pose_convention`**: `world_to_camera` (OpenCV: Xc = R Xw + t), as written
  by the calibration code. Set `units_per_meter` to 1000 if a calibration is in mm.
- **`world_up`**: the vertical axis of the world frame. The calibration code puts Z up: `[0, 0, 1]`.
- **`landmarks_2d`**: how the 2D CSV files and columns are named.
  `file_pattern` `"{trial}_{cam}.csv"` means `P01_T03_cam5.csv`. Column patterns may use
  `{name}` (landmark name) or `{i}` (landmark index).

The calibration loader accepts a JSON with `K`, `dist`, and either a 3x3 `R` or an
`rvec`, plus `t` or `tvec`, per camera (other common key names work too).

## Step 1. Check the calibration

Record a **check trial**: the participant reaches with **one arm at a time** to
several places, then the other arm. This matters: a symmetric pose looks the same
mirrored, so it cannot tell a camera's left from its right.

```
python check_calibration.py --config config.json --calib cameras.json
```
checks rotations and the layout without any data. Then, with the check trial:

```
python check_calibration.py --config config.json --calib cameras.json \
    --dir session01/2d --trial P01_check --fix --out cameras_fixed.json
```

What it reports for each camera:
- `det`: 1.00 is a proper rotation; -1.00 is a mirror.
- `expected` vs `measured`: horizontal angle from the front camera (participant's
  left is positive), or the downward angle for the overhead camera.
- `aim off`: how far the camera's axis points away from the participant.
- Flags: `MIRRORED ROTATION`, `WRONG SIDE`, `AZIMUTH OFF`, `NOT AIMED AT PARTICIPANT`,
  `OVERHEAD NOT LOOKING DOWN`.

For each side and overhead camera it then re-estimates the position three ways:
with MediaPipe's labels as given, all swapped, and both. The solution with the most
matching landmarks wins, so a camera whose own labels are wrong still gets the right
position. Only cameras that were flagged **and** whose new estimate passes the layout
check are replaced; everything else in the file is kept exactly. If two solutions fit
almost equally well from different places, it says `AMBIGUOUS`: record a clearer
one-arm-at-a-time trial.

If a trusted camera (front or 45s) is flagged, fix that first, because everything
else is measured against them.

## Step 2. Correct the labels in every trial

```
python fix_labels.py --config config.json --calib cameras_fixed.json \
    --dir session01/2d --trials P01_T01 P01_T02 P01_T03 --out-dir session01/2d_fixed
```

For each frame, each camera and each body group (face, arms, legs, hands):
1. **Geometry:** detections are compared with the projected left and right 3D points,
   as labeled and swapped. A clear winner (cost ratio under 0.6) decides.
2. **Continuity:** if geometry cannot decide, the last 5 frames decide.
3. **Otherwise uncertain:** that group is dropped for that frame (set
   `"uncertain_action": "keep"` to keep it as labeled), so a wrong side never reaches
   triangulation.
4. **Overlap:** when left and right project within 12 px of each other (common for
   the face in a 90-degree view), the labels are kept; a swap there moves points by
   less than 12 px.
5. **Duplicates:** if both hand detections sit on the same hand, the closer one is
   kept in that hand's slot and the other removed. A hand far from both projected hands
   is dropped as a false detection.

Output: a full set of six CSVs in the same format (trusted cameras copied unchanged),
ready for triangulation, plus `<trial>_label_log.csv` (decision per frame and group)
and `label_summary.csv` (percent kept, swapped, uncertain per camera and group).

Add `--check-trusted` to also check each trusted camera against the other two.

## Self-test

```
python tools/simulate_test.py
```

Simulates the six-camera layout with a seated person reaching one arm at a time,
a calibration with left90 flipped 180 degrees and overhead mirrored, and left/right
swaps in about a quarter of frames plus duplicate hands in the side and overhead
cameras. Checks that both faulty cameras are flagged and recovered (within 1 degree
and 2 cm), the good camera is left alone, and fewer than 1% of decided labels are
wrong. Ends with `ALL CHECKS PASSED`.

Simulated data has no occlusion. In real side views the far arm is often hidden and
MediaPipe guesses where it is; expect more `uncertain` frames there, which is the
intended behavior.
