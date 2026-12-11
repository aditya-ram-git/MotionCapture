# Six-camera ChArUco calibration and ChArUco cube check

Calibrates all six GoPros together from a ChArUco board and checks the result with
a small and a large ChArUco cube. The output, `cameras.json`, is read by
`pipeline/05_triangulate.py` and by `handedness/`.

Requirements: Python 3.9+, numpy, scipy, pandas, pillow, opencv-contrib-python 4.7 or
later (ChArUco API).

## Files

| File | Purpose |
|---|---|
| `calib_config.json` | board and cube sizes (measured), acceptance limits |
| `make_targets.py` | print-ready board and cube face images at exact size |
| `calibrate_intrinsic.py` | lens calibration, once per camera |
| `calibrate_extrinsic.py` | all six cameras together, bundle adjustment, world frame on the table; also re-estimates moved cameras only |
| `charuco_cube.py` | camera-only accuracy check with the two cubes |
| `calib_common.py` | shared code |
| `tools/simulate_calibration_test.py` | self-test on rendered six-camera video |

## 1. Sizes

Edit `calib_config.json`:
- **board**: squares along the long and short side, square and marker size, dictionary.
  The preset (12 x 8 squares of 70 mm) fits a 36 x 24 in print. Measure the printed
  squares with a caliper across several squares and enter the measured size. A wrong
  square size scales every 3D distance by the same percentage, and nothing else catches it.
  If the board was made with another generator and has an even number of rows, it may use
  OpenCV's older layout: set `"legacy_pattern": true` if detection fails.
- **cubes**: caliper-measured edge (`edge_m`), squares per face (`squares`: 3 gives 4
  corners per face, 4 gives 9), the printed face board width (`board_m`, measured, or
  `margin_m` to compute it), dictionary and first marker id. Each cube needs its own
  range of marker ids; keep them apart from the board's if both use the same dictionary.

## 2. Print the targets

```
python make_targets.py --config calib_config.json --out targets --dpi 300
```

Print at 100 % ("actual size"), on matte paper. Mount the board on a rigid, flat backing.
Cut each cube face along its outer square and glue it centered on the cube face the
label names, with the top edge of the print pointing where the label says. Then measure
the printed squares again and update the config.

Marker size limits what each camera can see: a marker needs about 25 pixels across.
At 1080p and 1.2 to 1.5 m, a 5 cm cube is borderline for the wall cameras and a
2.5 cm cube is usually seen only by the close-up cameras.

## 3. Intrinsics (once per camera)

At the study settings (1080p, 60 fps, Linear lens, HyperSmooth off), record each camera
alone for 60 to 90 s while moving the board through the center, corners and edges of
the image, tilted, near and far. ChArUco is detected even when part of the board is
outside the image, so push it into the corners.

```
python calibrate_intrinsic.py --config calib_config.json --video calib/intrinsic/cam1.MP4 \
    --name cam1 --out calib/cam1_intrinsics.json
```

Accept: RMS under 0.5 px, at least 30 views, no empty cell in the 4 x 4 coverage grid.
Repeat only if resolution, lens mode, frame rate or firmware changes.

## 4. Extrinsics (every session)

1. Cameras in their final positions. Start all six, clap once in view of all.
2. Wave the board slowly through the space where the hands will move, about 90 s.
   Turn it to face each pair of neighboring cameras in turn: front and 45s, 45s and
   90s, each of them and the overhead camera. Every camera must share board views with
   at least one other camera; they do not all need to see it at once.
3. Lay the board flat on the table, printed side up, ORIGIN corner where you want the
   world origin (for example the participant's midline at the table edge), long edge
   toward the participant's right. Mark the spot with tape. Leave it still for 5 s and
   note the time.
4. Stop the cameras. Find the clap offsets with `pipeline/02_sync_cameras.py`.

```
python calibrate_extrinsic.py --config calib_config.json \
    --intrinsics cam1=calib/cam1_intrinsics.json cam2=... cam6=calib/cam6_intrinsics.json \
    --videos cam1=calib/S01/cam1.MP4 cam2=... cam6=calib/S01/cam6.MP4 \
    --sync calib/S01/sync.json --ref cam1 --world-frames 4500:4800 \
    --out calib/S01/cameras.json
```

`--world-frames` is the still segment in camera 1's frames (75 to 80 s at 60 fps is
4500:4800).

How it works: the board pose in every camera comes from PnP; cameras are placed one by
one through shared board views; then one bundle adjustment refines all camera poses and
all board poses together, with a robust loss so a bad detection cannot pull the
solution. The world frame comes from the still board: origin at the ORIGIN corner,
X along the long edge, Y along the short edge, Z up.

Accept when the printout says PASS:
- reprojection RMS under 1 px for every camera
- board geometry error (triangulated corners against the known board) under 3 mm
- static board corner error in world coordinates (also printed)
- `axes_check_<cam>.png`: origin on the ORIGIN corner, red X along the long edge, blue Z up

## 5. After moving cameras (the close-up cameras)

Record a short board wave where the moved cameras and at least one fixed camera see
it, then re-estimate only the moved ones. Everything else stays exactly as it was,
in the same world frame:

```
python calibrate_extrinsic.py --config calib_config.json \
    --keep calib/S01/cameras.json --solve cam5 cam6 \
    --videos cam1=... cam2=... cam5=... cam6=... --sync calib/S01/closeup_sync.json \
    --out calib/S01/cameras_geometryB.json
```

Keep one cameras file per close-up geometry and use the matching one for each trial.

## 6. ChArUco cube check

With all cameras recording (clap first), hold or set each cube at 5 to 8 places in the
task space for 2 to 3 s, turning it so that faces point at different cameras. A face
counts only when two or more cameras see it at the same time.

```
python charuco_cube.py --config calib_config.json --cameras calib/S01/cameras.json \
    --videos cam1=cubes_cam1.MP4 ... cam6=cubes_cam6.MP4 --sync calib/S01/cubes_sync.json \
    --out calib/S01/cube_check
```

What it reports per cube:
- **face scale**: each face's triangulated corners fitted to the printed face board.
  1.000 means the calibration's metric scale is right. It does not depend on how the
  face was glued.
- **face residual (mm)**: how far the corners sit from a perfect face after the fit,
  which is the local 3D accuracy.
- **cube scale**: the same fit over all faces seen together against the whole cube.
  It is more precise because the distances are longer, but it also absorbs gluing errors.

Accept: face scale within 1 % of 1.00 and face residual under 1 mm for both cubes.
The same scale error on both cubes points to the board square size; a check that fails
only in one area of the space (positions are in `<out>_faces.csv`) points to the cameras
covering that area.

## Self-test

```
python tools/simulate_calibration_test.py
```

Renders six cameras in the lab layout (front, two at 45 degrees, two at 90 degrees,
overhead), a ChArUco board waved through the volume and then laid on the table, and
two ChArUco cubes, with the cameras starting at different times. Results:
- intrinsics: focal length and principal point within 1 % of the truth
- six-camera calibration: every camera within 0.06 degrees and 1.1 mm of its true pose;
  reprojection RMS 0.2 to 0.3 px; board geometry error 0.2 mm
- moved cameras: two side cameras re-estimated within 0.04 degrees and 1 mm; the four
  kept cameras unchanged
- cubes: face scale 1.003 (small) and 0.999 (large); a 3 % scale error in the
  calibration was measured as 1.033 and 1.029 and flagged

Rendered video is cleaner than real video (no motion blur, lighting changes or lens
distortion), so expect larger errors on real recordings. The acceptance limits above
are set for real data.
