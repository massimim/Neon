#!/usr/bin/env python3
"""Assemble a folder of PPM frames into an animated PNG (APNG).

render_wind_tunnel writes ``<prefix>NNNNN.ppm`` frames (``--render-every`` for the fused
density animation, ``--q-anim-every`` for the Q-criterion one). This joins them, in file-name
order, into one APNG that browsers play directly. Frames are streamed one at a time, so
memory stays at a few frames whatever the sequence length. Only numpy and the standard
library are used.

Usage:
  make_apng.py FRAMES_DIR OUTPUT.png [--pattern 'frame_*.ppm'] [--fps 30] [--downscale N]

Output size is roughly 0.45 MB per 1080p frame for the wind-tunnel views, so a full solve
(about 600 frames) is a few hundred MB; ``--downscale 2`` cuts that by about 2.5x.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

from ppm_png import (
    downscale,
    encode_rows,
    existing_dir,
    output_png,
    png_chunk,
    png_header,
    positive_int,
    read_ppm,
)


def write_apng(path: Path, frames: list[Path], fps: int, factor: int) -> None:
    first = downscale(read_ppm(frames[0]), factor)
    h, w, _ = first.shape
    seq = 0
    with path.open("wb") as f:
        f.write(png_header(w, h))
        f.write(png_chunk(b"acTL", struct.pack(">II", len(frames), 0)))
        for i, frame_path in enumerate(frames):
            img = first if i == 0 else downscale(read_ppm(frame_path), factor)
            if img.shape != first.shape:
                raise ValueError(f"{frame_path}: size {img.shape[1]}x{img.shape[0]} != {w}x{h}")
            f.write(png_chunk(b"fcTL", struct.pack(">IIIIIHHBB", seq, w, h, 0, 0, 1, fps, 0, 0)))
            seq += 1
            data = encode_rows(img)
            if i == 0:
                f.write(png_chunk(b"IDAT", data))
            else:
                f.write(png_chunk(b"fdAT", struct.pack(">I", seq) + data))
                seq += 1
        f.write(png_chunk(b"IEND", b""))
    print(f"{path}: {len(frames)} frames, {w}x{h}, {path.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Join PPM frames into an animated PNG.")
    parser.add_argument("frames_dir", type=existing_dir, help="folder holding the frames")
    parser.add_argument("output", type=output_png, help="APNG file to write")
    parser.add_argument("--pattern", default="frame_*.ppm", help="glob for the frame files")
    parser.add_argument("--fps", type=positive_int, default=30)
    parser.add_argument("--downscale", type=positive_int, default=1, help="box-filter factor")
    args = parser.parse_args()

    if "/" in args.pattern or ".." in args.pattern or not args.pattern.endswith(".ppm"):
        parser.error("--pattern must be a file-name glob ending in .ppm")
    frames = sorted(p for p in args.frames_dir.glob(args.pattern) if p.is_file())
    if not frames:
        parser.error(f"no files matching {args.pattern} in {args.frames_dir}")
    write_apng(args.output, frames, args.fps, args.downscale)


if __name__ == "__main__":
    main()
