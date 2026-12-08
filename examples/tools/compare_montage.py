#!/usr/bin/env python3
"""PNG montages of the render_wind_tunnel ``--render-compare`` outputs.

``--render-compare`` writes ``cmp_<W>x<H>_<style>.ppm`` per resolution and style. This
reads whatever of those exist in COMPARE_DIR and writes into OUT_DIR:

  4k_<style>.png / 4k_<style>_preview.png  full 4K frame and a half-size preview
  march_vs_splat_4k.png                    ray march next to density splat, per field
  all_styles_4k.png                        every style at 4K in one sheet
  detail_<style>.png                       the same region near the cylinder at each
                                           resolution, nearest-neighbour magnified so the
                                           pixel grid of the lower resolutions shows
  cp_by_resolution.png                     the Cp surfel view at each resolution

Usage:
  compare_montage.py COMPARE_DIR OUT_DIR
"""

from __future__ import annotations

import argparse

from ppm_png import (
    crop_frac,
    downscale,
    existing_dir,
    grid,
    read_ppm,
    upscale_nearest,
    write_png,
)

SIZES = ["960x540", "1920x1080", "3840x2160"]
STYLES = ["speed", "q", "wake", "q_tinted", "speed_splat", "q_splat", "wake_splat", "cp"]
FOUR_K = "3840x2160"
# Detail region as fractions of the frame (x0, x1, y0, y1) for the top-down camera, which
# fits the flow region to the frame: the cylinder and the start of the wake.
DETAIL_REGION = (0.06, 0.32, 0.30, 0.70)
DETAIL_MAGNIFY = {"960x540": 4, "1920x1080": 2, "3840x2160": 1}


def main() -> None:
    parser = argparse.ArgumentParser(description="Montages of --render-compare outputs.")
    parser.add_argument("compare_dir", type=existing_dir, help="folder with cmp_*.ppm files")
    parser.add_argument("out_dir", type=existing_dir, help="folder to write PNGs into")
    args = parser.parse_args()
    out = args.out_dir

    imgs = {}
    for s in SIZES:
        for st in STYLES:
            p = args.compare_dir / f"cmp_{s}_{st}.ppm"
            if p.is_file():
                imgs[(s, st)] = read_ppm(p)
    if not imgs:
        parser.error(f"no cmp_<W>x<H>_<style>.ppm files in {args.compare_dir}")

    for st in STYLES:
        img = imgs.get((FOUR_K, st))
        if img is not None:
            write_png(out / f"4k_{st}.png", img)
            write_png(out / f"4k_{st}_preview.png", downscale(img, 2))

    rows = []
    for a, b in [("speed", "speed_splat"), ("q", "q_splat"), ("wake", "wake_splat")]:
        if (FOUR_K, a) in imgs and (FOUR_K, b) in imgs:
            rows.append([downscale(imgs[(FOUR_K, a)], 2), downscale(imgs[(FOUR_K, b)], 2)])
    if rows:
        write_png(out / "march_vs_splat_4k.png", grid(rows))

    sheet = []
    for st in STYLES:
        img = imgs.get((FOUR_K, st))
        if img is not None:
            sheet.append(downscale(img, max(1, img.shape[1] // 800)))
    if sheet:
        write_png(out / "all_styles_4k.png", grid([sheet[i : i + 2] for i in range(0, len(sheet), 2)]))

    for st in STYLES:
        if st == "cp" or not all((s, st) in imgs for s in SIZES):
            continue
        row = [upscale_nearest(crop_frac(imgs[(s, st)], *DETAIL_REGION), DETAIL_MAGNIFY[s]) for s in SIZES]
        write_png(out / f"detail_{st}.png", grid([row]))

    cp_row = [
        downscale(imgs[(s, "cp")], max(1, imgs[(s, "cp")].shape[1] // 960))
        for s in SIZES
        if (s, "cp") in imgs
    ]
    if cp_row:
        write_png(out / "cp_by_resolution.png", grid([cp_row]))

    print("\n".join(sorted(str(p) for p in out.glob("*.png"))))


if __name__ == "__main__":
    main()
