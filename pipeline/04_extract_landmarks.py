"""
04_extract_landmarks.py
Run MediaPipe on ONE camera view of ONE trial and write a 2D landmark CSV.

Models used (MediaPipe Tasks API, `mediapipe.tasks.python.vision`):
  1. PoseLandmarker  (pose_landmarker_heavy.task), IMAGE running mode by default, up to
       --num-poses people per frame (default 3); the participant is chosen by the
       chair-point rule (track_participant.py) and the frame can be limited to the
       participant box (participant_box.py)
       -> 33 body landmarks: shoulders, elbows, wrists, trunk, hips.
  2. HandLandmarker  (hand_landmarker.task), same running mode, num_hands=1,
       one instance per hand (left / right), each fed a square crop around the wrist
       located by the Pose model ("pose-guided hand ROI").
       -> 21 landmarks per hand: wrist, 4 thumb joints, 4 joints x 4 fingers.

Why two models instead of the single Holistic model:
  - Pose heavy gives better arm/trunk tracking; hand landmarker on a crop gives much
    better finger detail for small hands at 1.5 to 2.5 m than a full-frame model.
  - Handedness is taken from the Pose model (anatomical left/right wrist indices),
    so the mirror ambiguity of the hand model's own "Left/Right" label is avoided.

Running mode:
  IMAGE (default): every frame is processed on its own, with no built-in smoothing, so
  dropout, velocity and smoothness reflect what the model sees and results repeat
  exactly between runs. VIDEO (--mode video) tracks across frames and smooths
  internally; use it only if you report that choice. Always on the CPU delegate.

Participant selection (recommended whenever anyone else can be in view):
  python track_participant.py mark --videos cam1.MP4 ... --out seats.json   (once per camera setup)
  python participant_box.py draw --videos cam1.MP4 ... --out boxes.json     (optional, once per setup)

Usage:
  python 04_extract_landmarks.py --video session01/T03_cam1.MP4 --cam cam1 \
        --out session01/landmarks/T03_cam1.csv \
        --seats calib/S01/seats.json --boxes calib/S01/boxes.json \
        --pose-model models/pose_landmarker_heavy.task \
        --hand-model models/hand_landmarker.task \
        --preview session01/landmarks/T03_cam1_preview.mp4

Output: the 2D CSV read by 05_triangulate.py, plus a 'status' column per frame
(ok, no_detection, no_participant) and <out>_settings.json with every setting used.
"""
import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from common import POSE, HAND, POSE_NAMES, HAND_NAMES, iter_frames, video_info, landmark_columns
from participant_box import apply_box, load_boxes
from track_participant import ParticipantSelector

VisionRunningMode = vision.RunningMode


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------
def _base(model_path):
    return mp_python.BaseOptions(model_asset_path=model_path, delegate=mp_python.BaseOptions.Delegate.CPU)


def make_pose_landmarker(model_path, mode="image", num_poses=3):
    opts = vision.PoseLandmarkerOptions(
        base_options=_base(model_path),
        running_mode=VisionRunningMode.IMAGE if mode == "image" else VisionRunningMode.VIDEO,
        num_poses=num_poses,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    return vision.PoseLandmarker.create_from_options(opts)


def make_hand_landmarker(model_path, mode="image"):
    opts = vision.HandLandmarkerOptions(
        base_options=_base(model_path),
        running_mode=VisionRunningMode.IMAGE if mode == "image" else VisionRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.4,
        min_hand_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    return vision.HandLandmarker.create_from_options(opts)


# ---------------------------------------------------------------------------
# Pose-guided hand ROI
# ---------------------------------------------------------------------------
def hand_roi(pose_px, pose_conf, side, image_size, scale=1.1, min_px=96):
    """Square crop around the hand, sized from forearm length and shifted distally.
    Returns (x0, y0, size) in pixels or None if the wrist is not visible."""
    w, h = image_size
    wr = POSE[f"{side}_wrist"]
    el = POSE[f"{side}_elbow"]
    if pose_conf[wr] < 0.3 or pose_conf[el] < 0.3:
        return None
    wrist, elbow = pose_px[wr], pose_px[el]
    forearm = np.linalg.norm(wrist - elbow)
    size = int(max(min_px, scale * forearm))
    direction = (wrist - elbow) / (forearm + 1e-6)
    center = wrist + 0.25 * forearm * direction  # the hand extends beyond the wrist
    x0 = int(np.clip(center[0] - size / 2, 0, max(0, w - size)))
    y0 = int(np.clip(center[1] - size / 2, 0, max(0, h - size)))
    size = min(size, w - x0, h - y0)
    return x0, y0, size


def run_hand_on_roi(detector, rgb, roi, ts_ms):
    """Run HandLandmarker on the crop and return (21,2) pixel coords in full-image frame, or None."""
    x0, y0, size = roi
    crop = np.ascontiguousarray(rgb[y0:y0 + size, x0:x0 + size])
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)
    res = detector.detect(mp_img) if ts_ms is None else detector.detect_for_video(mp_img, ts_ms)
    if not res.hand_landmarks:
        return None
    lms = res.hand_landmarks[0]
    pts = np.array([[x0 + lm.x * size, y0 + lm.y * size] for lm in lms])
    return pts


# ---------------------------------------------------------------------------
# Drawing (QC preview)
# ---------------------------------------------------------------------------
POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def draw(frame, pose_px, pose_conf, hands, rois):
    if pose_px is not None:
        for a, b in POSE_EDGES:
            if pose_conf[a] > 0.3 and pose_conf[b] > 0.3:
                cv2.line(frame, tuple(pose_px[a].astype(int)), tuple(pose_px[b].astype(int)), (0, 200, 255), 2)
    for side, color in (("L", (255, 120, 0)), ("R", (0, 255, 120))):
        roi = rois.get(side)
        if roi:
            x0, y0, s = roi
            cv2.rectangle(frame, (x0, y0), (x0 + s, y0 + s), color, 1)
        pts = hands.get(side)
        if pts is not None:
            for a, b in HAND_EDGES:
                cv2.line(frame, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)), color, 1)
    return frame


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--cam", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pose-model", default="models/pose_landmarker_heavy.task")
    ap.add_argument("--hand-model", default="models/hand_landmarker.task")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--preview", default=None, help="optional annotated mp4 for QC")
    ap.add_argument("--mode", choices=["image", "video"], default="image")
    ap.add_argument("--num-poses", type=int, default=3)
    ap.add_argument("--seats", default=None, help="seats.json from track_participant.py mark")
    ap.add_argument("--boxes", default=None, help="boxes.json from participant_box.py draw")
    ap.add_argument("--max-seat-dist", type=float, default=0.25, help="fraction of frame height")
    ap.add_argument("--max-jump", type=float, default=0.10, help="fraction of frame height")
    ap.add_argument("--hold-frames", type=int, default=30)
    args = ap.parse_args()

    info = video_info(args.video)
    image_size = (info["width"], info["height"])
    pose = make_pose_landmarker(args.pose_model, args.mode, args.num_poses)
    hands = {"L": make_hand_landmarker(args.hand_model, args.mode),
             "R": make_hand_landmarker(args.hand_model, args.mode)}
    side_name = {"L": "left", "R": "right"}

    box = load_boxes(args.boxes)[args.cam] if args.boxes else None
    selector = None
    if args.seats:
        seat = json.load(open(args.seats))[args.cam]
        if (seat["frame_w"], seat["frame_h"]) != image_size:
            raise SystemExit(f"{args.cam}: chair point was marked on a {seat['frame_w']}x{seat['frame_h']} "
                             f"video, this one is {image_size[0]}x{image_size[1]}")
        selector = ParticipantSelector((seat["x_px"], seat["y_px"]), image_size[1], args.num_poses, 0.3,
                                       args.max_seat_dist, args.max_jump, args.hold_frames)
    elif args.num_poses > 1:
        print("WARNING: no --seats file; with several people in view the most confident body is used. "
              "Mark the chair point with track_participant.py mark.")
    statuses = []

    writer = None
    if args.preview:
        writer = cv2.VideoWriter(args.preview, cv2.VideoWriter_fourcc(*"mp4v"), info["fps"], image_size)

    rows = []
    n_pose = 0
    n_hand = {"L": 0, "R": 0}
    for idx, ts_ms, frame in iter_frames(args.video, start=args.start, stop=args.stop):
        frame_in = apply_box(frame, box, mode="mask")[0] if box else frame
        rgb = cv2.cvtColor(frame_in, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = None if args.mode == "image" else ts_ms

        # ---- 1. Pose model, then choose the participant ------------------------
        res = pose.detect(mp_img) if ts is None else pose.detect_for_video(mp_img, ts)
        poses = res.pose_landmarks or []
        if selector is not None:
            chosen, _, status = selector.choose(poses, image_size[0], image_size[1])
        else:
            chosen, status = (0, "ok") if poses else (None, "no_detection")
        statuses.append(status)
        pose_px = None
        pose_conf = np.zeros(33)
        if chosen is not None:
            lms = poses[chosen]
            pose_px = np.array([[lm.x * image_size[0], lm.y * image_size[1]] for lm in lms])
            # visibility: probability the landmark is in frame and not occluded
            pose_conf = np.array([lm.visibility for lm in lms])
            n_pose += 1

        # ---- 2. Hand model on pose-guided crops ------------------------------
        hand_pts, rois = {}, {}
        for side in ("L", "R"):
            roi = hand_roi(pose_px, pose_conf, side_name[side], image_size) if pose_px is not None else None
            rois[side] = roi
            pts = run_hand_on_roi(hands[side], rgb, roi, ts) if roi else None
            hand_pts[side] = pts
            if pts is not None:
                n_hand[side] += 1

        # ---- 3. Row assembly --------------------------------------------------
        row = [idx, ts_ms]
        for i in range(33):
            if pose_px is None:
                row += [np.nan, np.nan, 0.0]
            else:
                row += [pose_px[i, 0], pose_px[i, 1], pose_conf[i]]
        for side in ("L", "R"):
            pts = hand_pts[side]
            for i in range(21):
                if pts is None:
                    row += [np.nan, np.nan, 0.0]
                else:
                    # hand model has no per-landmark confidence; use the pose wrist visibility
                    row += [pts[i, 0], pts[i, 1], float(pose_conf[POSE[f"{side_name[side]}_wrist"]])]
        rows.append(row)

        if writer:
            writer.write(draw(frame, pose_px, pose_conf, hand_pts, rois))

    if writer:
        writer.release()
    pose.close()
    for d in hands.values():
        d.close()

    df = pd.DataFrame(rows, columns=landmark_columns())
    df["status"] = statuses
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)
    n = len(df)
    counts = {k: int((df["status"] == k).sum()) for k in ("ok", "no_detection", "no_participant")}
    settings = {"video": args.video, "camera": args.cam, "frames": n, "running_mode": args.mode.upper(),
                "delegate": "CPU", "mediapipe_version": getattr(mp, "__version__", "unknown"),
                "pose_model": args.pose_model, "hand_model": args.hand_model, "num_poses": args.num_poses,
                "seats": args.seats, "boxes": args.boxes, "max_seat_dist": args.max_seat_dist,
                "max_jump": args.max_jump, "hold_frames": args.hold_frames, "frame_status": counts}
    json.dump(settings, open(os.path.splitext(args.out)[0] + "_settings.json", "w"), indent=2)
    print(f"[{args.cam}] participant found in {counts['ok']} of {n} frames "
          f"(no detection {counts['no_detection']}, no participant near the chair {counts['no_participant']})")
    print(f"[{args.cam}] {n} frames: pose {100 * n_pose / n:.1f}%, "
          f"hand L {100 * n_hand['L'] / n:.1f}%, hand R {100 * n_hand['R'] / n:.1f}%  -> {args.out}")


if __name__ == "__main__":
    main()
