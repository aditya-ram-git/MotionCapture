"""
02_sync_cameras.py
Temporal alignment of cameras using the audio track (a loud clap or clapperboard
at the start of every recording). Works for GoPros that were not hardware-synced.

Usage:
  python 02_sync_cameras.py --ref cam1=session01/cam1.MP4 \
        --others cam2=session01/cam2.MP4 cam3=session01/cam3.MP4 \
        --out session01/sync.json

Output sync.json:
  {"fps": 59.94, "ref": "cam1",
   "offset_s":      {"cam1": 0.0, "cam2": 1.234, "cam3": -0.512},
   "offset_frames": {"cam1": 0,   "cam2": 74,    "cam3": -31}}

Meaning: cam2 started recording 1.234 s AFTER cam1. To find the cam2 frame that
matches ref frame k, use  k_cam2 = k - offset_frames["cam2"].
Always verify by eye: the clap should land on the same aligned frame in all cameras.
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate

from common import video_info


def extract_audio(video, sr=16000):
    tmp = Path(tempfile.mkdtemp()) / (Path(video).stem + ".wav")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
         "-vn", "-ac", "1", "-ar", str(sr), str(tmp)],
        check=True,
    )
    rate, x = wavfile.read(tmp)
    x = x.astype(np.float64)
    x -= x.mean()
    x /= (np.abs(x).max() + 1e-9)
    return rate, x


def envelope(x, sr, win_ms=5):
    """Rectified, smoothed envelope. Cross-correlating envelopes is far more robust to
    different microphone gains and small clock drift than raw waveforms."""
    n = max(1, int(sr * win_ms / 1000))
    return np.convolve(np.abs(x), np.ones(n) / n, mode="same")


def start_offset_seconds(ref, other, sr, max_lag_s=30.0, use_s=120.0):
    """Return S such that `other` started S seconds AFTER `ref` (negative if before).
    Only the first `use_s` seconds are used; the clap should be in that window."""
    n = int(min(len(ref), len(other), use_s * sr))
    a, b = envelope(ref[:n], sr), envelope(other[:n], sr)
    xc = correlate(a, b, mode="full", method="fft")
    lags = np.arange(-len(b) + 1, len(a))
    max_lag = int(max_lag_s * sr)
    mask = np.abs(lags) <= max_lag
    lag = lags[mask][np.argmax(xc[mask])]
    # peak strength relative to the rest of the correlation (crude confidence)
    peak = xc[mask].max()
    conf = float(peak / (np.median(np.abs(xc[mask])) + 1e-9))
    return lag / sr, conf


def parse_pairs(items):
    out = {}
    for it in items:
        name, path = it.split("=", 1)
        out[name] = path
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="name=path of the reference camera")
    ap.add_argument("--others", nargs="+", required=True, help="name=path ...")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ref_name, ref_path = args.ref.split("=", 1)
    others = parse_pairs(args.others)
    fps = video_info(ref_path)["fps"]

    sr, ref_audio = extract_audio(ref_path)
    offsets_s = {ref_name: 0.0}
    for name, path in others.items():
        sr2, other_audio = extract_audio(path)
        assert sr2 == sr
        S, conf = start_offset_seconds(ref_audio, other_audio, sr)
        offsets_s[name] = float(S)
        print(f"{name}: started {S:+.4f} s relative to {ref_name}  (peak ratio {conf:.1f})")
        if conf < 5:
            print(f"   WARNING: weak correlation for {name}; verify the clap frame manually.")

    out = {
        "fps": fps,
        "ref": ref_name,
        "offset_s": offsets_s,
        "offset_frames": {k: int(round(v * fps)) for k, v in offsets_s.items()},
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
