# Upper extremity kinematics from MediaPipe: arms, hands and grasp

Three files, kept in one folder:

| File | Role |
|---|---|
| ue_kinematics.py | Main script. Runs every step for every recording |
| isb_hand.py | ISB finger and thumb joint angles (Wu et al., 2005) |
| grasp_metrics.py | Lateral pinch, tripod and cylindrical grasp measures and labels |

## Steps in ue_kinematics.py

Each step is marked in the code with a `STEP` banner.

| Step | Part | What happens |
|---|---|---|
| 0 | Settings | The only block you edit: file paths, units, static window, wheelchair option, segmentation settings |
| 1 | Load | Reads Pose landmarks (shoulders, elbows, wrists, hips) and all 21 Hands landmarks for each hand |
| 2 | Clean | Fills gaps of 10 frames or fewer, low-pass filters at 6 Hz (zero lag), leaves longer gaps missing |
| 3 | Align | Rotates the data into OpenSim axes (X forward, Y up, Z right) from the static posture |
| 4 | Files | Writes OpenSim marker files (.trc) and reads motion files (.mot) |
| 5 | Model | Puts markers at the Rajagopal model's joint centers, scales each segment from measured lengths, runs static IK, attaches index and little MCP markers to each hand |
| 6 | A: Arms | IK on each stretch where both shoulders are visible; trunk angles and, for EACH arm, shoulder flexion, adduction and rotation, elbow flexion, forearm pronation/supination, wrist flexion and deviation. Angles are blanked where the markers they depend on were lost |
| 7 | B: Hands | For EACH hand: ISB finger and thumb angles, then lateral pinch, tripod and cylindrical measures and a grasp label per frame |
| 8 | C: Segments | Task segments from a coded events file, or automatic movement bouts from each wrist's speed |
| 9 | C: Endpoint | For EACH arm in each segment: peak speed, time to peak, mean speed, movement units, path length, reach extent, path ratio, SPARC, log dimensionless jerk, shoulder-elbow coordination; for EACH hand: share of frames per grasp label, peak grip aperture and its timing; trunk displacement |
| 10 | C: Summary | Min, max, range, mean and % valid frames of every variable in every segment, in long format |

## Running

1. Install OpenSim in a conda environment: `conda create -n mp2osim -c opensim-org opensim numpy pandas scipy`
2. Download Rajagopal2015.osim from the OpenSim models repository and set `MODEL_IN`.
3. Prepare one CSV per recording with columns `time`, `pose_<i>_x/_y/_z`, `rhand_<i>_x/_y/_z`, `lhand_<i>_x/_y/_z` (NaN where a landmark was not detected). Right and left are the person's sides; check MediaPipe's hand labels first if the images were mirrored.
4. Record a static posture of 2 to 3 s: seated upright, elbows at 90 degrees, forearms neutral (thumbs up), wrists straight, both hands visible. Set `STATIC_CSV` and `STATIC_WINDOW`.
5. Edit the settings block (Step 0), then run `python ue_kinematics.py`.
6. Without OpenSim, `python ue_kinematics.py --no-opensim` runs the hand, grasp and task steps only.

## Outputs per recording

| File | Contents |
|---|---|
| `<rec>_angles.csv` | Every angle and grasp measure, frame by frame; columns end in `_r` or `_l` |
| `<rec>_segments.csv` | One row per task segment or movement bout, with measures for each arm and hand |
| `<rec>_summary.csv` | Summary statistics per variable and segment, with a `side` column |
| `<rec>_partNN.trc/.mot` | OpenSim marker and motion files for each stretch of usable data |
| `scaled_model.osim` | The participant-scaled model, for checking in the OpenSim GUI |

## Checks before trusting the results

- Open `scaled_model.osim` in the OpenSim GUI, load a `.mot` file, and check the IK marker errors; RMS under about 2 cm is acceptable.
- Look at the printed scale factors; any flagged outside 0.5 to 1.5 means a marker problem in the static posture.
- Compare the automatic movement bouts with the video for one session; raise `BOUT_MIN_PEAK` if tracking jitter creates false bouts.
- Calibrate the grasp label thresholds (`THRESHOLDS` in grasp_metrics.py) against video-coded frames.
- Check one session's thumb CMC angles against the video.

## Conventions

- Arm angles use the Rajagopal model's coordinate definitions, not ISB; shoulder angles are humerothoracic.
- Forearm rotation and wrist angles are relative to the static posture.
- Finger and thumb angles follow ISB conventions; phalangeal axial rotation is not estimated, and thumb CMC angles use a hand-based approximation of the trapezium frame.
- Shoulder-elbow coordination is the correlation of shoulder flexion with elbow extension within a segment.
- Path ratio is the outbound path length divided by the reach extent (start to farthest point), so it stays meaningful for out-and-back reaches.
- Arm measures are left blank for an arm that did not move in a segment (peak speed below `BOUT_MIN_PEAK`); hand and grasp measures are reported for both hands.

## Testing status

All three files were tested on synthetic two-arm recordings. Hand, grasp and task steps ran with the real code; the OpenSim steps ran with a stand-in for the OpenSim library, which cannot be installed in the test environment. Right and left elbow angles matched the true geometry within 0.2 degrees, each arm's angles were blanked only during its own tracking loss, and each hand received the correct grasp label during its reach. The first run with real OpenSim on your computer is the final check.

## Using it with this repository

1. Convert each 3D CSV from `pipeline/05_triangulate.py`:
   `python ../pipeline/09_export_kinematics_csv.py --in session01/3d/T03.csv --fps 59.94 --out data/P01_T03.csv`
2. In Step 0 set `LAB_UP = (0, 0, 1)`. The calibration puts Z up out of the table, so
   the lab vertical is known even when the hips are hidden (wheelchair users, table).
3. Point `RECORDINGS`, `STATIC_CSV` and `STATIC_WINDOW` at the converted files.

Checked in this repository without OpenSim (`--no-opensim`) on a synthetic two-arm
recording passed through the converter: the right and left reaches were found as
separate segments, each with its own arm's measures.
