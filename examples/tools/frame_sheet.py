#!/usr/bin/env python3
"""Tile evenly spaced frames of an animation into one PNG contact sheet.

A quick way to check a render_wind_tunnel frame sequence (start-up, bubble, shedding)
without opening the full APNG. The first and last frames are always included.

Usage:
  frame_sheet.py FRAMES_DIR OUTPUT.png [--count 6] [--cols 3] [--downscale 3]
"""

from __future__ import annotations

import argparse

from ppm_png import downscale, existing_dir, grid, output_png, positive_int, read_ppm, write_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Contact sheet of evenly spaced PPM frames.")
    parser.add_argument("frames_dir", type=existing_dir, help="folder holding the frames")
    parser.add_argument("output", type=output_png, help="PNG file to write")
    parser.add_argument("--pattern", default="frame_*.ppm", help="glob for the frame files")
    parser.add_argument("--count", type=positive_int, default=6, help="frames to show")
    parser.add_argument("--cols", type=positive_int, default=3, help="frames per row")
    parser.add_argument("--downscale", type=positive_int, default=3, help="box-filter factor")
    args = parser.parse_args()

    if "/" in args.pattern or ".." in args.pattern or not args.pattern.endswith(".ppm"):
        parser.error("--pattern must be a file-name glob ending in .ppm")
    frames = sorted(p for p in args.frames_dir.glob(args.pattern) if p.is_file())
    if not frames:
        parser.error(f"no files matching {args.pattern} in {args.frames_dir}")

    count = min(args.count, len(frames))
    if count == 1:
        picks = [len(frames) - 1]
    else:
        picks = sorted({round(i * (len(frames) - 1) / (count - 1)) for i in range(count)})
    tiles = [downscale(read_ppm(frames[i]), args.downscale) for i in picks]
    rows = [tiles[i : i + args.cols] for i in range(0, len(tiles), args.cols)]
    write_png(args.output, grid(rows))
    print(f"{args.output}: frames {', '.join(frames[i].name for i in picks)}")


if __name__ == "__main__":
    main()
