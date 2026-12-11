"""
08_annotate.py
Minimal keyboard annotator to build events.csv from the reference camera's preview video.

Usage:
  python 08_annotate.py --video session01/landmarks/T03_cam1_preview.mp4 --trial T03 \
        --events session01/events.csv

Keys:
  space       play / pause
  d / a       next / previous frame            (D / A = jump 30 frames)
  1 2 3 4     set task: reach / dyn / inhand / jar
  l / r / b   set hand: left / right / both
  t           type a target ID in the terminal (e.g. R3)
  s           mark start frame          e   mark stop frame and write the event
  q           quit
The current frame number, task, hand and target are shown on the video.

Frames are decoded in order and kept in a small cache, so stepping backwards is exact
(seeking in GoPro MP4 files is not frame-exact).
"""
import argparse
import csv
from collections import OrderedDict
from pathlib import Path

import cv2

TASKS = {ord("1"): "reach", ord("2"): "dyn", ord("3"): "inhand", ord("4"): "jar"}
HANDS = {ord("l"): "left", ord("r"): "right", ord("b"): "both"}


class FrameReader:
    """Exact random access by reading forward from the start when needed, with an LRU cache."""

    def __init__(self, path, cache=400):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        self.pos = 0
        self.cache = OrderedDict()
        self.size = cache

    def get(self, idx):
        if idx in self.cache:
            self.cache.move_to_end(idx)
            return self.cache[idx]
        if idx < self.pos:                     # restart and read forward
            self.cap.release()
            self.cap = cv2.VideoCapture(self.path)
            self.pos = 0
        frame = None
        while self.pos <= idx:
            ok, frame = self.cap.read()
            if not ok:
                return None
            self.cache[self.pos] = frame
            if len(self.cache) > self.size:
                self.cache.popitem(last=False)
            self.pos += 1
        return frame.copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--trial", required=True)
    ap.add_argument("--events", required=True)
    args = ap.parse_args()

    reader = FrameReader(args.video)
    n = int(cv2.VideoCapture(args.video).get(cv2.CAP_PROP_FRAME_COUNT))
    path = Path(args.events)
    new = not path.exists()
    f = open(path, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["trial", "task", "hand", "target", "start_frame", "stop_frame"])

    idx, playing = 0, False
    task, hand, target, start = "reach", "right", "", None
    while True:
        frame = reader.get(idx)
        if frame is None:
            break
        frame = frame.copy()
        txt = f"{args.trial}  frame {idx}/{n}  task={task} hand={hand} target={target} start={start}"
        cv2.putText(frame, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(frame, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("annotate", frame)
        k = cv2.waitKey(1 if playing else 0) & 0xFF
        if k == ord("q"):
            break
        elif k == ord(" "):
            playing = not playing
        elif k == ord("d"):
            idx = min(n - 1, idx + 1)
        elif k == ord("a"):
            idx = max(0, idx - 1)
        elif k == ord("D"):
            idx = min(n - 1, idx + 30)
        elif k == ord("A"):
            idx = max(0, idx - 30)
        elif k in TASKS:
            task = TASKS[k]
        elif k in HANDS:
            hand = HANDS[k]
        elif k == ord("t"):
            target = input("target ID: ").strip()
        elif k == ord("s"):
            start = idx
        elif k == ord("e") and start is not None:
            w.writerow([args.trial, task, hand, target, start, idx])
            f.flush()
            print(f"event written: {task} {hand} {target} {start}:{idx}")
            start = None
        elif playing:
            idx = min(n - 1, idx + 1)
    f.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
