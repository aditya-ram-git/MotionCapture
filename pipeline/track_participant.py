"""
track_participant.py

Keep MediaPipe on the participant when other people (the examiner) are in view.

Rule: MediaPipe looks for up to 3 people in every frame. The script keeps the
body whose hip midpoint is closest to the participant's chair position in that
camera's image. After the first good frame it compares with where the
participant was in the previous frame, so the track stays continuous. If every
detected body is far from the chair, the frame is coded "no_participant"
instead of taking the wrong person. When the table hides the hips in a view,
the hip point is estimated from the shoulders, using the shoulder-to-hip
distance the script learned for this participant in earlier frames.

------------------------------------------------------------------------------
STEP 1. Mark the chair position (once per camera setup)
------------------------------------------------------------------------------
    python track_participant.py mark --videos cam1.MP4 cam2.MP4 cam3.MP4 --out seats.json

    A frame from each video opens. Click the middle of the participant's
    hips (where the hips meet the chair seat; if the table hides the hips in
    this view, click where they would be). A green dot shows the point.
        ENTER or SPACE  accept and go to the next camera
        R               clear and click again
        ESC             skip this camera
    Redo this whenever a camera moves (for example after repositioning the
    close-up cameras for the other viewing geometry).

------------------------------------------------------------------------------
STEP 2. Extract landmarks for the participant only
------------------------------------------------------------------------------
    python track_participant.py extract --video cam1.MP4 --seats seats.json \
        --model models/pose_landmarker_heavy.task --out landmarks/cam1.csv --overlay

    Optional:
        --boxes boxes.json     also black out everything outside the
                               participant box (needs participant_box.py
                               in the same folder)
        --num-poses 3          how many people MediaPipe may detect per frame
        --overlay              also write <out>_overlay.mp4: participant in
                               green, everyone else in red, chair point in blue.
                               Watch it once per camera to confirm the choice.

    The camera name is the video file name without its extension (cam1.MP4 ->
    cam1), so it must match the name used in Step 1. For trial files with
    longer names, say which camera it is:
        --camera cam1    (for example with P001_GS_T1_R1_C1.MP4)

Output CSV, one row per frame:
    frame, timestamp_ms, status, n_detected, chosen, dist_px,
    then for each of the 33 pose landmarks: <name>_x, <name>_y (full-frame
    pixels), <name>_z (MediaPipe relative depth), <name>_vis (visibility).
status is one of:
    ok              participant found
    no_detection    MediaPipe found nobody
    no_participant  bodies were found, but none near the chair
Landmark columns are empty when status is not ok. Count those frames as
dropout; never fill them with another person's data.

Settings used (report these in the Methods):
    IMAGE running mode (each frame processed on its own, no built-in smoothing)
    CPU delegate, frames read in order from the start of the file
    num_poses, max_seat_dist, max_jump, hold_frames as set below or on the
    command line; the script prints them and writes them to <out>_settings.json

Hands: if you run HandLandmarker on a crop around the wrists, build that crop
from the wrists of the chosen pose in this CSV (left_wrist, right_wrist), so the
hand model also stays on the participant.
"""

import argparse
import csv
import json
import math
import os

# ---------------------------------------------------------------------------
# Landmark names (MediaPipe Pose, 33 points)
# ---------------------------------------------------------------------------
POSE_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
    "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left",
    "mouth_right", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb", "left_hip",
    "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
]
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24

# ---------------------------------------------------------------------------
# Default rule settings (fractions of frame height, so they work at any
# resolution). Change on the command line if needed.
# ---------------------------------------------------------------------------
DEFAULTS = {
    "num_poses": 3,
    "min_vis": 0.3,        # hips below this visibility -> use shoulders instead
    "max_seat_dist": 0.25, # a body farther than this from the chair point is not the participant
    "max_jump": 0.10,      # largest hip movement accepted between consecutive tracked frames
    "hold_frames": 30,     # after this many frames without the participant, go back to the chair point
}


# ---------------------------------------------------------------------------
# The selection rule (pure Python, no MediaPipe needed, easy to test)
# ---------------------------------------------------------------------------
def midpoint(landmarks, a, b, width, height, min_vis):
    """Pixel midpoint of two landmarks, or None if either is not visible."""
    la, lb = landmarks[a], landmarks[b]
    if getattr(la, "visibility", 1.0) < min_vis or getattr(lb, "visibility", 1.0) < min_vis:
        return None
    return ((la.x + lb.x) / 2 * width, (la.y + lb.y) / 2 * height)


class ParticipantSelector:
    """Chooses the participant among the bodies MediaPipe returns for a frame."""

    def __init__(self, seat_px, frame_h, num_poses=3, min_vis=0.3,
                 max_seat_dist=0.25, max_jump=0.10, hold_frames=30):
        self.seat = seat_px
        self.min_vis = min_vis
        self.max_seat_dist_px = max_seat_dist * frame_h
        self.max_jump_px = max_jump * frame_h
        self.hold_frames = hold_frames
        self.prev = None          # participant hip point in the last tracked frame
        self.missed = 0           # frames since the participant was last tracked
        self.offset = None        # participant's shoulder-to-hip vector, learned while both are visible

    def hip_point(self, landmarks, width, height):
        """Hip midpoint in pixels. When the hips are hidden (for example by the
        table), it is estimated from the shoulder midpoint plus the shoulder-to-hip
        offset learned for this participant. Returns (point, exact) or (None, False)."""
        hip = midpoint(landmarks, L_HIP, R_HIP, width, height, self.min_vis)
        if hip is not None:
            return hip, True
        sh = midpoint(landmarks, L_SHOULDER, R_SHOULDER, width, height, self.min_vis)
        if sh is not None and self.offset is not None:
            return (sh[0] + self.offset[0], sh[1] + self.offset[1]), False
        return None, False

    def choose(self, poses, width, height):
        """poses: list of landmark lists for one frame.
        Returns (index or None, distance in px or None, status)."""
        if not poses:
            self._miss()
            return None, None, "no_detection"

        candidates = []
        for i, p in enumerate(poses):
            pt, _ = self.hip_point(p, width, height)
            if pt is not None:
                candidates.append((i, pt))
        if not candidates:
            self._miss()
            return None, None, "no_participant"

        use_prev = self.prev is not None and self.missed <= self.hold_frames
        ref = self.prev if use_prev else self.seat

        best_i, best_a = min(candidates, key=lambda c: math.dist(c[1], ref))
        d_ref = math.dist(best_a, ref)
        d_seat = math.dist(best_a, self.seat)

        # Never accept a body that is far from the chair.
        if d_seat > self.max_seat_dist_px:
            self._miss()
            return None, d_seat, "no_participant"

        # While tracking, a sudden large jump means the participant was missed
        # and the nearest body is probably someone else.
        if use_prev and d_ref > self.max_jump_px * (1 + self.missed):
            self._miss()
            return None, d_ref, "no_participant"

        # Learn this participant's shoulder-to-hip offset while both are visible.
        chosen = poses[best_i]
        hip = midpoint(chosen, L_HIP, R_HIP, width, height, self.min_vis)
        sh = midpoint(chosen, L_SHOULDER, R_SHOULDER, width, height, self.min_vis)
        if hip is not None and sh is not None:
            new = (hip[0] - sh[0], hip[1] - sh[1])
            self.offset = new if self.offset is None else (
                0.9 * self.offset[0] + 0.1 * new[0], 0.9 * self.offset[1] + 0.1 * new[1])

        self.prev = best_a
        self.missed = 0
        return best_i, d_ref, "ok"

    def _miss(self):
        self.missed += 1


# ---------------------------------------------------------------------------
# Step 1: mark the chair point in each camera
# ---------------------------------------------------------------------------
def mark_seats(video_paths, out_path, frame_index=30):
    import cv2

    seats = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            seats = json.load(f)

    for path in video_paths:
        cam = os.path.splitext(os.path.basename(path))[0]
        cap = cv2.VideoCapture(path)
        frame = None
        for _ in range(frame_index + 1):   # read in order; seeking is not exact for GoPro files
            ok, f = cap.read()
            if not ok:
                break
            frame = f
        cap.release()
        if frame is None:
            print(f"Could not read {path}; skipped.")
            continue

        h, w = frame.shape[:2]
        scale = min(1.0, 1400 / w)
        shown = cv2.resize(frame, None, fx=scale, fy=scale)
        state = {"pt": None}
        win = f"Click the participant's hip midpoint: {cam}"

        def on_click(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                state["pt"] = (x, y)

        cv2.namedWindow(win)
        cv2.setMouseCallback(win, on_click)
        accepted = False
        while True:
            img = shown.copy()
            if state["pt"]:
                cv2.circle(img, state["pt"], 8, (0, 255, 0), -1)
            cv2.putText(img, "ENTER accept   R redo   ESC skip", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow(win, img)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 32) and state["pt"]:
                accepted = True
                break
            if key in (ord("r"), ord("R")):
                state["pt"] = None
            if key == 27:
                break
        cv2.destroyAllWindows()

        if not accepted:
            print(f"{cam}: skipped.")
            continue
        x_px, y_px = state["pt"][0] / scale, state["pt"][1] / scale
        seats[cam] = {"x_px": round(x_px, 1), "y_px": round(y_px, 1),
                      "frame_w": w, "frame_h": h}
        print(f"{cam}: {seats[cam]}")

    with open(out_path, "w") as f:
        json.dump(seats, f, indent=2)
    print(f"Saved {len(seats)} chair points to {out_path}")


# ---------------------------------------------------------------------------
# Step 2: extract landmarks, keeping only the participant
# ---------------------------------------------------------------------------
def extract(video_path, seats_path, model_path, out_csv, num_poses, min_vis,
            max_seat_dist, max_jump, hold_frames, boxes_path=None, overlay=False,
            camera=None):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    cam = camera or os.path.splitext(os.path.basename(video_path))[0]
    with open(seats_path) as f:
        seats = json.load(f)
    if cam not in seats:
        raise SystemExit(f"No chair point for '{cam}' in {seats_path}. Run the mark step first.")
    seat = seats[cam]

    box = None
    if boxes_path:
        from participant_box import load_boxes, apply_box
        boxes = load_boxes(boxes_path)
        if cam not in boxes:
            raise SystemExit(f"No box for '{cam}' in {boxes_path}.")
        box = boxes[cam]

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (W, H) != (seat["frame_w"], seat["frame_h"]):
        raise SystemExit(f"{cam}: video is {W}x{H} but the chair point was marked on "
                         f"{seat['frame_w']}x{seat['frame_h']}. Mark it again on this setup.")

    selector = ParticipantSelector((seat["x_px"], seat["y_px"]), H, num_poses, min_vis,
                                   max_seat_dist, max_jump, hold_frames)

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path,
                                           delegate=mp_python.BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=num_poses,
    )

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    header = ["frame", "timestamp_ms", "status", "n_detected", "chosen", "dist_px"]
    for n in POSE_NAMES:
        header += [f"{n}_x", f"{n}_y", f"{n}_z", f"{n}_vis"]

    writer_vid = None
    if overlay:
        ov_path = os.path.splitext(out_csv)[0] + "_overlay.mp4"
        writer_vid = cv2.VideoWriter(ov_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    counts = {"ok": 0, "no_detection": 0, "no_participant": 0}
    with vision.PoseLandmarker.create_from_options(options) as landmarker, \
            open(out_csv, "w", newline="") as fcsv:
        out = csv.writer(fcsv)
        out.writerow(header)
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            img_bgr = apply_box(frame, box, mode="mask")[0] if box else frame
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            poses = result.pose_landmarks or []

            idx, dist, status = selector.choose(poses, W, H)
            counts[status] += 1

            row = [i, round(i * 1000.0 / fps, 3), status, len(poses),
                   "" if idx is None else idx, "" if dist is None else round(dist, 1)]
            if idx is not None:
                for lm in poses[idx]:
                    row += [round(lm.x * W, 3), round(lm.y * H, 3), round(lm.z, 5),
                            round(getattr(lm, "visibility", float("nan")), 4)]
            else:
                row += [""] * (4 * len(POSE_NAMES))
            out.writerow(row)

            if writer_vid is not None:
                vis = frame.copy()
                for j, p in enumerate(poses):
                    color = (0, 200, 0) if j == idx else (0, 0, 255)
                    for lm in p:
                        cv2.circle(vis, (int(lm.x * W), int(lm.y * H)), 4, color, -1)
                cv2.circle(vis, (int(seat["x_px"]), int(seat["y_px"])), 10, (255, 0, 0), 2)
                cv2.putText(vis, f"{i} {status}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (255, 255, 255), 2)
                writer_vid.write(vis)
            i += 1

    cap.release()
    if writer_vid is not None:
        writer_vid.release()

    settings = {"video": video_path, "camera": cam, "frames": i, "fps": fps,
                "running_mode": "IMAGE", "delegate": "CPU", "model": model_path,
                "mediapipe_version": getattr(mp, "__version__", "unknown"),
                "num_poses": num_poses, "min_vis": min_vis, "max_seat_dist": max_seat_dist,
                "max_jump": max_jump, "hold_frames": hold_frames,
                "box_mask": bool(box), "chair_point": seat, "frame_counts": counts}
    with open(os.path.splitext(out_csv)[0] + "_settings.json", "w") as f:
        json.dump(settings, f, indent=2)

    pct = {k: (100.0 * v / i if i else 0.0) for k, v in counts.items()}
    print(f"{cam}: {i} frames | ok {pct['ok']:.1f}% | no_detection "
          f"{pct['no_detection']:.1f}% | no_participant {pct['no_participant']:.1f}%")
    print(f"Wrote {out_csv}")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Keep MediaPipe on the seated participant.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("mark", help="click the chair point once per camera")
    m.add_argument("--videos", nargs="+", required=True)
    m.add_argument("--out", default="seats.json")
    m.add_argument("--frame", type=int, default=30, help="frame to show (default 30)")

    e = sub.add_parser("extract", help="extract landmarks for the participant only")
    e.add_argument("--video", required=True)
    e.add_argument("--seats", default="seats.json")
    e.add_argument("--model", default="models/pose_landmarker_heavy.task")
    e.add_argument("--out", required=True)
    e.add_argument("--camera", default=None,
                   help="camera name as marked in seats.json/boxes.json (default: video file name)")
    e.add_argument("--boxes", default=None)
    e.add_argument("--overlay", action="store_true")
    e.add_argument("--num-poses", type=int, default=DEFAULTS["num_poses"])
    e.add_argument("--min-vis", type=float, default=DEFAULTS["min_vis"])
    e.add_argument("--max-seat-dist", type=float, default=DEFAULTS["max_seat_dist"])
    e.add_argument("--max-jump", type=float, default=DEFAULTS["max_jump"])
    e.add_argument("--hold-frames", type=int, default=DEFAULTS["hold_frames"])

    args = ap.parse_args()
    if args.cmd == "mark":
        mark_seats(args.videos, args.out, args.frame)
    else:
        extract(args.video, args.seats, args.model, args.out, args.num_poses, args.min_vis,
                args.max_seat_dist, args.max_jump, args.hold_frames, args.boxes, args.overlay,
                args.camera)
