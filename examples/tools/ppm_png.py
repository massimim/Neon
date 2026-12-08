#!/usr/bin/env python3
"""PPM (P6) reading and PNG writing for the render_* example outputs, plus a converter.

The examples write uncompressed 8-bit binary PPM files because they need no image library.
This module turns them into PNG with only numpy and the standard library (zlib), and holds
the small image helpers the other tools in this folder share.

Usage:
  ppm_png.py FRAME.ppm [FRAME.ppm ...] [--out-dir DIR] [--downscale N]

These are local developer tools, so file paths come from the command line. Every path goes
through the ``existing_*`` / ``output_file`` checks below (resolved, type and suffix
checked, output parent must exist) before any file is opened.
"""

from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

import numpy as np

BACKGROUND = 40


def existing_dir(arg: str) -> Path:
    path = Path(arg).resolve()
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"{arg}: not a directory")
    return path


def existing_file(arg: str, suffix: str) -> Path:
    path = Path(arg).resolve()
    if path.suffix.lower() != suffix or not path.is_file():
        raise argparse.ArgumentTypeError(f"{arg}: not an existing {suffix} file")
    return path


def existing_ppm(arg: str) -> Path:
    return existing_file(arg, ".ppm")


def output_png(arg: str) -> Path:
    path = Path(arg).resolve()
    if path.suffix.lower() != ".png":
        raise argparse.ArgumentTypeError(f"{arg}: output must end in .png")
    if not path.parent.is_dir():
        raise argparse.ArgumentTypeError(f"{arg}: parent directory does not exist")
    if path.is_dir():
        raise argparse.ArgumentTypeError(f"{arg}: is a directory")
    return path


def positive_int(arg: str) -> int:
    value = int(arg)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{arg}: must be >= 1")
    return value


def read_ppm(path: Path) -> np.ndarray:
    """Return an 8-bit P6 file as an (h, w, 3) uint8 array."""
    data = path.read_bytes()
    fields = []
    pos = 0
    while len(fields) < 4:
        while data[pos : pos + 1].isspace():
            pos += 1
        if data[pos : pos + 1] == b"#":
            while data[pos : pos + 1] not in (b"\n", b""):
                pos += 1
            continue
        start = pos
        while data[pos : pos + 1] and not data[pos : pos + 1].isspace():
            pos += 1
        if start == pos:
            raise ValueError(f"{path}: truncated header")
        fields.append(data[start:pos])
    if fields[0] != b"P6" or int(fields[3]) != 255:
        raise ValueError(f"{path}: not an 8-bit P6 file")
    w, h = int(fields[1]), int(fields[2])
    if len(data) < pos + 1 + w * h * 3:
        raise ValueError(f"{path}: truncated pixel data")
    pixels = np.frombuffer(data, dtype=np.uint8, count=w * h * 3, offset=pos + 1)
    return pixels.reshape(h, w, 3)


def png_chunk(tag: bytes, body: bytes) -> bytes:
    return (
        struct.pack(">I", len(body))
        + tag
        + body
        + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)
    )


def png_header(w: int, h: int) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))


def encode_rows(img: np.ndarray) -> bytes:
    """zlib stream of the image with the PNG "Up" filter on every row.

    Smooth flow fields compress far better as row differences than as raw rows.
    """
    h, w, _ = img.shape
    rows = img.reshape(h, w * 3)
    up = np.empty_like(rows)
    up[0] = rows[0]
    up[1:] = rows[1:] - rows[:-1]  # uint8 wraps modulo 256, as the filter requires
    out = np.empty((h, w * 3 + 1), dtype=np.uint8)
    out[:, 0] = 2
    out[:, 1:] = up
    return zlib.compress(out.tobytes(), 6)


def write_png(path: Path, img: np.ndarray) -> None:
    h, w, _ = img.shape
    path.write_bytes(
        png_header(w, h) + png_chunk(b"IDAT", encode_rows(img)) + png_chunk(b"IEND", b"")
    )


def downscale(img: np.ndarray, factor: int) -> np.ndarray:
    """Box-filter downscale by an integer factor."""
    if factor <= 1:
        return img
    h, w, _ = img.shape
    h2, w2 = h // factor, w // factor
    blocks = img[: h2 * factor, : w2 * factor].reshape(h2, factor, w2, factor, 3)
    return blocks.mean(axis=(1, 3)).round().astype(np.uint8)


def crop_frac(img: np.ndarray, x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
    """Crop to a rectangle given as fractions of the width and height."""
    h, w, _ = img.shape
    return img[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)]


def upscale_nearest(img: np.ndarray, factor: int) -> np.ndarray:
    return img.repeat(factor, axis=0).repeat(factor, axis=1)


def grid(rows: list[list[np.ndarray]], pad: int = 6) -> np.ndarray:
    """Tile images row by row on a dark background, each in a cell of the largest tile size."""
    tile_h = max(t.shape[0] for r in rows for t in r)
    tile_w = max(t.shape[1] for r in rows for t in r)
    cols = max(len(r) for r in rows)
    out = np.full(
        (len(rows) * (tile_h + pad) + pad, cols * (tile_w + pad) + pad, 3), BACKGROUND, np.uint8
    )
    for i, r in enumerate(rows):
        for j, t in enumerate(r):
            y = pad + i * (tile_h + pad)
            x = pad + j * (tile_w + pad)
            out[y : y + t.shape[0], x : x + t.shape[1]] = t
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert 8-bit P6 PPM files to PNG.")
    parser.add_argument("inputs", nargs="+", type=existing_ppm, help="PPM files")
    parser.add_argument(
        "--out-dir", type=existing_dir, help="output directory (default: next to each input)"
    )
    parser.add_argument("--downscale", type=positive_int, default=1, help="box-filter factor")
    args = parser.parse_args()

    for src in args.inputs:
        dst = (args.out_dir or src.parent) / (src.stem + ".png")
        write_png(dst, downscale(read_ppm(src), args.downscale))
        print(dst)


if __name__ == "__main__":
    main()
