# Processing pipeline: video to 3D landmarks to task metrics

Run the scripts from this folder. Calibration (`cameras.json`) comes from `../calibration`.

| Step | Script | Input | Output |
|---|---|---|---|
| 1 | `02_sync_cameras.py` | all videos of one recording block | `sync.json` (clap offsets) |
| 2 | `track_participant.py mark` | one video per camera | `seats.json` (chair point per camera) |
| 3 | `participant_box.py draw` (optional) | one video per camera | `boxes.json` (participant box per camera) |
| 4 | `04_extract_landmarks.py` | one trial video, one camera | 2D landmark CSV + settings JSON |
| 5 | `../handedness/fix_labels.py` | 2D CSVs of all cameras | corrected 2D CSVs |
| 6 | `05_triangulate.py` | corrected 2D CSVs, `cameras.json`, `sync.json` | 3D CSV (meters, world frame) |
| 7 | `08_annotate.py` | preview video of camera 1 | `events.csv` |
| 8 | `06_kinematics.py`, `07_task_metrics.py` | 3D CSVs, `events.csv`, `targets.csv` | per-event metrics, `summary.csv` |
| 9 | `09_export_kinematics_csv.py` | 3D CSV | input for `../kinematics/ue_kinematics.py` |

`common.py` holds the camera model, video reading, triangulation and landmark names.
Steps 2 and 3 are once per camera setup (redo after moving a camera).

## Models

Download from the MediaPipe model pages into `models/`: `pose_landmarker_heavy.task`
and `hand_landmarker.task`.

## 1. Sync

Clap once in view of all cameras at the start of every recording block.

```
python 02_sync_cameras.py --ref cam1=S01/T1reach_cam1.MP4 \
    --others cam2=S01/T1reach_cam2.MP4 cam3=... cam6=... --out S01/T1reach_sync.json
```

`offset_frames`: camera frame k_cam matches reference frame k_ref = k_cam + offset.
Check by eye that the clap lands on the same aligned frame in every camera.

## 2 and 3. Tell the code who the participant is

MediaPipe does not recognize people. The code knows the participant by where they sit.

```
python track_participant.py mark --videos cam1.MP4 cam2.MP4 ... cam6.MP4 --out S01/seats.json
python participant_box.py draw --videos cam1.MP4 cam2.MP4 ... cam6.MP4 --out S01/boxes.json
```

Use one short video per camera from this setup, named `cam1.MP4` to `cam6.MP4`, so the
names match the camera names. In `mark`, click the middle of the participant's hips
(where they would be if the table hides them) and press Enter. In `draw`, drag a box
around the participant that includes the chair, the table workspace and the full
forward reach. Add `--frame 300` to show a later frame if the participant is not seated
at frame 30.

## 4. Landmarks

```
python 04_extract_landmarks.py --video S01/T1reach_cam1.MP4 --cam cam1 \
    --out S01/landmarks/T1reach_cam1.csv --seats S01/seats.json --boxes S01/boxes.json \
    --preview S01/landmarks/T1reach_cam1_preview.mp4
```

- **IMAGE mode, CPU** (default): each frame processed on its own, no built-in smoothing,
  identical results every run. `--mode video` is available but changes dropout and
  velocity measures; report the mode used. Every setting is saved in
  `<out>_settings.json` for the methods.
- **Participant selection:** up to 3 people per frame (`--num-poses`); the body whose hip
  midpoint is nearest the chair point is kept, then followed frame to frame. If every
  body is far from the chair, the frame is marked `no_participant` and left empty.
  Count those frames as dropout. Thresholds: `--max-seat-dist` (fraction of frame
  height, default 0.25), `--max-jump`, `--hold-frames`.
- **Box:** everything outside the participant box is blacked out before MediaPipe sees it.
- **Hands:** the hand model runs on a crop around each wrist of the chosen pose, so it
  stays on the participant too. Hand side comes from the pose model.
- Frames are read in order from the start of the file; seeking is not frame-exact on
  GoPro MP4 files.

`track_participant.py extract` is a pose-only version of the same selection, with an
overlay video (participant green, others red), useful for checking a camera quickly.

## 5. Handedness

Run `../handedness/fix_labels.py` on each trial (see its README) before triangulating.

## 6. Triangulation

```
python 05_triangulate.py --cameras ../calibration/S01/cameras.json --sync S01/T1reach_sync.json \
    --landmarks cam1=S01/2d_fixed/T1reach_cam1.csv ... cam6=S01/2d_fixed/T1reach_cam6.csv \
    --out S01/3d/T1reach.csv
```

Confidence-weighted DLT per landmark and frame; a camera is dropped when its
reprojection error is too large. Output per landmark: `_X _Y _Z` (m), `_ncam`, `_err` (px).

## 7 and 8. Events and task metrics

```
python 08_annotate.py --video S01/landmarks/T1reach_cam1_preview.mp4 --trial T1reach --events S01/events.csv
python 07_task_metrics.py --session S01 --events S01/events.csv --targets S01/targets.csv \
    --fps 59.94 --jar-xyz 0.00 0.20 0.05
```

Reach (with endpoint error against measured targets), dynamometer posture, in-hand
manipulation and the jar task; one row per event in `kin/summary.csv`.
`06_kinematics.py` can also be run on a single reach trial.

## 9. OpenSim and hand kinematics

```
python 09_export_kinematics_csv.py --in S01/3d/T1reach.csv --fps 59.94 --out S01/kin_input/P01_T1reach.csv
```

Then see `../kinematics/README.md`.
