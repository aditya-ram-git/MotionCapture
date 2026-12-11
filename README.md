# Six-camera MediaPipe upper-limb motion capture

Markerless 3D upper-limb kinematics from six GoPro cameras (front, two at 45 degrees,
two at 90 degrees, overhead) with MediaPipe Pose and Hands: calibration, participant
selection, landmark extraction, left/right correction, triangulation, accuracy checks
with anthropometrics and cubes, task metrics, and OpenSim and ISB joint angles.

## Folders

| Folder | What it does |
|---|---|
| `calibration/` | ChArUco board and cube printing, intrinsic calibration, six-camera bundle-adjusted extrinsic calibration (and re-estimating moved close-up cameras), ChArUco cube accuracy check |
| `pipeline/` | clap sync, participant chair point and box, MediaPipe landmark extraction, triangulation, event annotation, reach and task metrics, export to the kinematics format |
| `handedness/` | checks the 90-degree and overhead cameras for mirrored or flipped calibration, and corrects MediaPipe left/right label swaps |
| `anthropometrics/` | compares tape-measured segment lengths with the 3D landmarks (scale check, length QC, length-constrained cleanup) and the pinch-cube check |
| `kinematics/` | OpenSim (Rajagopal 2015) arm angles for both arms, ISB finger and thumb angles, grasp measures, movement segments and summary tables |

Each folder has its own README with the full procedure.

## Install

```
pip install -r requirements.txt
```

Also needed: `ffmpeg` on the PATH (audio sync), the MediaPipe models
`pose_landmarker_heavy.task` and `hand_landmarker.task` in `pipeline/models/`, and for
OpenSim angles a conda environment: `conda create -n mp2osim -c opensim-org opensim numpy pandas scipy`.

## Order of work

**Once per camera**
1. `calibration/make_targets.py`: print the board and cube faces; measure them; update `calib_config.json`.
2. `calibration/calibrate_intrinsic.py`: lens calibration for each camera.

**Every session**
3. Record the board wave and the board flat on the table (clap first); `pipeline/02_sync_cameras.py`.
4. `calibration/calibrate_extrinsic.py`: all six cameras, world frame on the table.
5. Record the cube check; `calibration/charuco_cube.py`. Accept the session's calibration only if it passes.
6. `pipeline/track_participant.py mark` (and optionally `participant_box.py draw`) for each camera.
7. After repositioning the close-up cameras: `calibrate_extrinsic.py --keep --solve` for those two, and mark them again.

**Every participant**
8. Tape measurements and a static trial: `anthropometrics/anthro_calibrate.py calibrate`.
9. One-arm-at-a-time check trial: `handedness/check_calibration.py`.

**Every trial**
10. `pipeline/02_sync_cameras.py` for the recording block.
11. `pipeline/04_extract_landmarks.py` for each camera.
12. `handedness/fix_labels.py`.
13. `pipeline/05_triangulate.py`.
14. `anthropometrics/anthro_calibrate.py qc` (length QC, optional cleanup).
15. `pipeline/08_annotate.py`, then `pipeline/07_task_metrics.py`.
16. `pipeline/09_export_kinematics_csv.py`, then `kinematics/ue_kinematics.py`.

## File formats that connect the folders

- `cameras.json` (from `calibrate_extrinsic.py`): per camera `K`, `dist`, `image_size`,
  `R`, `t` with X_cam = R X_world + t; world origin on the board's ORIGIN corner, Z up, meters.
- 2D CSV per camera and trial (from `04_extract_landmarks.py`): `frame`, `ts_ms`,
  `pose_<name>_x/_y/_c`, `handL_<name>_x/_y/_c`, `handR_<name>_x/_y/_c` (pixels), `status`.
- 3D CSV per trial (from `05_triangulate.py`): `frame`, `<landmark>_X/_Y/_Z` (m), `_ncam`, `_err`.
- `sync.json` (from `02_sync_cameras.py`): `ref`, `offset_frames` (k_ref = k_cam + offset).

Left and right always mean the participant's sides.

## Testing status

All tests use simulated or rendered data. Nothing here has yet been run on the lab's
real recordings, so check each step on the first pilot session.

| Part | Self-test | Result |
|---|---|---|
| calibration | `calibration/tools/simulate_calibration_test.py` (rendered six-camera video) | cameras within 0.06 deg and 1.1 mm; moved cameras re-estimated; cube scale within 0.3 %; 3 % scale error flagged |
| anthropometrics | `anthropometrics/tools/simulate_test.py`, `simulate_cube_test.py` | passed |
| handedness | `handedness/tools/simulate_test.py` | passed |
| pipeline | triangulation with `cameras.json`; extraction logic with stand-in MediaPipe models | passed (the MediaPipe models themselves could not be downloaded in the test environment) |
| kinematics | `--no-opensim` on a synthetic two-arm recording via the converter | passed; the OpenSim steps were tested with a stand-in for the OpenSim library only |
