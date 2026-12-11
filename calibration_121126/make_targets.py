"""
make_targets.py
Print-ready images of the ChArUco calibration board and the ChArUco cube faces,
at exact physical size, from calib_config.json.

    python make_targets.py --config calib_config.json --out targets --dpi 300

Writes
  targets/board.png              the large board, with a white margin and labels
                                 ("ORIGIN" under the bottom-left corner = world origin,
                                 X along the bottom long edge, Y up the short edge)
  targets/cube_<name>_faces.png  six face boards per cube, each labeled with its face
                                 name and which edge of the print points where

Printing
  * Print at 100 % / "actual size", never "fit to page". The PNG carries its DPI.
  * Matte paper or matte vinyl. Glossy surfaces cause glare that breaks detection.
  * Measure the printed squares with a caliper (across several squares, then divide)
    and put the measured values in calib_config.json before calibrating.
  * Mount the board on a rigid, flat backing (foam board, aluminum composite, acrylic).

Cubes
  * Cut each face square out along its outer edge (the white margin is part of the face).
  * Glue it centered on the matching face of a rigid cube: the label says which face,
    and which way the top edge of the print must point. Getting this right matters
    only for the whole-cube check; the per-face scale check does not depend on it.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from calib_common import Cube, load_config, make_board

TOP_EDGE = {"top": "top edge -> BACK", "bottom": "top edge -> FRONT",
            "right": "top edge -> UP", "left": "top edge -> UP",
            "back": "top edge -> UP", "front": "top edge -> UP"}


def px(m, dpi):
    return int(round(m / 0.0254 * dpi))


def font(size):
    for name in ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_board_png(cfg, out, dpi):
    b = cfg["board"]
    board = make_board(b)
    w_m, h_m = b["squares_x"] * b["square_len_m"], b["squares_y"] * b["square_len_m"]
    w, h = px(w_m, dpi), px(h_m, dpi)
    img = board.generateImage((w, h), marginSize=0)
    margin = px(0.03, dpi)
    canvas = Image.new("L", (w + 2 * margin, h + 2 * margin), 255)
    canvas.paste(Image.fromarray(img), (margin, margin))
    d = ImageDraw.Draw(canvas)
    f = font(max(12, margin // 2))
    d.text((margin, h + margin + margin // 8),
           f"^ ORIGIN (this corner)     X -> along this edge     Y: up the short edge", fill=0, font=f)
    d.text((margin, margin // 4),
           f"ChArUco {b['squares_x']}x{b['squares_y']}  square {b['square_len_m'] * 1000:.1f} mm  "
           f"marker {b['marker_len_m'] * 1000:.1f} mm  {b['dictionary']}  print at 100%", fill=0, font=f)
    path = out / "board.png"
    canvas.save(path, dpi=(dpi, dpi))
    print(f"board: {w_m * 1000:.0f} x {h_m * 1000:.0f} mm (+30 mm margin) -> {path}")


def make_cube_png(cube, out, dpi):
    edge = px(cube.edge, dpi)
    blen = px(cube.board_len, dpi)
    gap = px(0.012, dpi)
    fsize = max(9, edge // 11)
    label_h = int(2.6 * fsize)
    cols = 3
    W = cols * edge + (cols + 1) * gap
    H = 2 * (edge + label_h) + 3 * gap
    canvas = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(canvas)
    f = font(fsize)
    for k, face in enumerate(cube.faces):
        r, c = divmod(k, cols)
        x0 = gap + c * (edge + gap)
        y0 = gap + r * (edge + label_h + gap) + label_h
        board_img = cube.boards[face].generateImage((blen, blen), marginSize=0)
        off = (edge - blen) // 2
        canvas.paste(Image.fromarray(board_img), (x0 + off, y0 + off))
        d.rectangle([x0, y0, x0 + edge - 1, y0 + edge - 1], outline=160)        # cut line = cube face
        d.text((x0, y0 - label_h), f"{cube.name} cube, {face.upper()}", fill=0, font=f)
        d.text((x0, y0 - label_h + int(1.25 * fsize)), TOP_EDGE[face], fill=0, font=f)
    path = out / f"cube_{cube.name}_faces.png"
    canvas.save(path, dpi=(dpi, dpi))
    print(f"cube {cube.name}: edge {cube.edge * 1000:.1f} mm, face board {cube.board_len * 1000:.1f} mm, "
          f"square {cube.square_len * 1000:.1f} mm, marker ids {cube.last_marker_id - 6 * len(cube.marker_ids['top']) + 1}"
          f" to {cube.last_marker_id} -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="calib_config.json")
    ap.add_argument("--out", default="targets")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    make_board_png(cfg, out, a.dpi)
    cubes = [Cube(c) for c in cfg.get("cubes", [])]
    used = []
    for cube in cubes:
        lo = cube.last_marker_id - 6 * len(cube.marker_ids["top"]) + 1
        for (n, a_, b_) in used:
            if not (cube.last_marker_id < a_ or lo > b_) and cube.dict is not None:
                print(f"WARNING: marker ids of cube {cube.name} overlap cube {n}; change first_marker_id")
        used.append((cube.name, lo, cube.last_marker_id))
        make_cube_png(cube, out, a.dpi)
    if any(c["dictionary"] == cfg["board"]["dictionary"] for c in cfg.get("cubes", [])):
        print("NOTE: cubes use the board's dictionary; keep their marker ids apart from the board's.")


if __name__ == "__main__":
    main()
