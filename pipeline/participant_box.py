"""
participant_box.py

Restrict MediaPipe to a box around the participant in each camera view.

Step 1 (once per camera setup, and again whenever a close-up camera moves):
    python participant_box.py draw --videos cam1.MP4 cam2.MP4 cam3.MP4 cam4.MP4 cam5.MP4 cam6.MP4 --out boxes.json

    A frame from each video opens. Drag a box around the participant (include
    the chair, table workspace, and full reach), press ENTER or SPACE to accept,
    C to redo. Boxes are saved to boxes.json, keyed by camera name.

Step 2 (in your extraction script):
    from participant_box import load_boxes, apply_box, to_full_frame
    boxes = load_boxes("boxes.json")
    ...
    frame_in, info = apply_box(frame_bgr, boxes["cam1"], mode="mask")   # or mode="crop"
    result = landmarker.detect_for_video(mp_image_from(frame_in), timestamp_ms)
    for lm in result.pose_landmarks[0]:
        x_px, y_px = to_full_frame(lm.x, lm.y, info)   # full-frame pixels for triangulation

Two modes:
    mask : pixels outside the box are blacked out. Image size is unchanged, so
           landmarks are already in full-frame coordinates. Simplest option.
    crop : the frame is cut to the box. The participant fills more of the image,
           which helps when they are small in a wide view. Landmarks must be
           mapped back to full-frame coordinates (to_full_frame does this)
           before undistortion and triangulation, because the calibration
           describes the full frame.
"""

import argparse
import json
import os

import cv2
import numpy as np


def draw_boxes(video_paths, out_path, frame_index=30):
    boxes = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            boxes = json.load(f)

    for path in video_paths:
        cam = os.path.splitext(os.path.basename(path))[0]
        cap = cv2.VideoCapture(path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            print(f"Could not read a frame from {path}; skipped.")
            continue

        h, w = frame.shape[:2]
        scale = min(1.0, 1400 / w)  # shrink large frames so they fit on screen
        shown = cv2.resize(frame, None, fx=scale, fy=scale)
        x, y, bw, bh = cv2.selectROI(f"Box the participant: {cam}", shown, showCrosshair=False)
        cv2.destroyAllWindows()
        if bw == 0 or bh == 0:
            print(f"No box drawn for {cam}; skipped.")
            continue

        boxes[cam] = {
            "x": int(x / scale), "y": int(y / scale),
            "w": int(bw / scale), "h": int(bh / scale),
            "frame_w": w, "frame_h": h,
        }
        print(f"{cam}: {boxes[cam]}")

    with open(out_path, "w") as f:
        json.dump(boxes, f, indent=2)
    print(f"Saved {len(boxes)} boxes to {out_path}")


def load_boxes(path):
    with open(path) as f:
        return json.load(f)


def apply_box(frame_bgr, box, mode="mask", pad=0.05):
    """Return (image for MediaPipe, info for mapping back).

    pad enlarges the box by a fraction of its size on every side, so a fast
    reach that touches the edge is not cut off.
    """
    H, W = frame_bgr.shape[:2]
    px, py = int(box["w"] * pad), int(box["h"] * pad)
    x0 = max(0, box["x"] - px)
    y0 = max(0, box["y"] - py)
    x1 = min(W, box["x"] + box["w"] + px)
    y1 = min(H, box["y"] + box["h"] + py)

    if mode == "mask":
        out = np.zeros_like(frame_bgr)
        out[y0:y1, x0:x1] = frame_bgr[y0:y1, x0:x1]
        info = {"mode": "mask", "x0": 0, "y0": 0, "w": W, "h": H}
    elif mode == "crop":
        out = np.ascontiguousarray(frame_bgr[y0:y1, x0:x1])
        info = {"mode": "crop", "x0": x0, "y0": y0, "w": x1 - x0, "h": y1 - y0}
    else:
        raise ValueError("mode must be 'mask' or 'crop'")
    return out, info


def to_full_frame(x_norm, y_norm, info):
    """MediaPipe normalized (x, y) -> full-frame pixel coordinates."""
    return info["x0"] + x_norm * info["w"], info["y0"] + y_norm * info["h"]


def preview(video_path, box, mode="mask", seconds=5):
    """Play a few seconds with the box applied, to check nothing is cut off."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60
    for _ in range(int(fps * seconds)):
        ok, frame = cap.read()
        if not ok:
            break
        img, _ = apply_box(frame, box, mode)
        cv2.imshow("preview (Q to quit)", img)
        if cv2.waitKey(int(1000 / fps)) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--videos", nargs="+", required=True)
    d.add_argument("--out", default="boxes.json")
    d.add_argument("--frame", type=int, default=30)
    p = sub.add_parser("preview")
    p.add_argument("--video", required=True)
    p.add_argument("--boxes", default="boxes.json")
    p.add_argument("--mode", default="mask", choices=["mask", "crop"])
    args = ap.parse_args()

    if args.cmd == "draw":
        draw_boxes(args.videos, args.out, args.frame)
    else:
        cam = os.path.splitext(os.path.basename(args.video))[0]
        preview(args.video, load_boxes(args.boxes)[cam], args.mode)
