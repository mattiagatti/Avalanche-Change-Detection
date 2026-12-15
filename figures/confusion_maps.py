#!/usr/bin/env python3
"""Figure 6 (confusion_maps.pdf): full-scene confusion maps with two enlarged boxes.

Two maps side by side (default: F1-optimised threshold with Gaussian blending
and F2-optimised threshold with max blending), read from the confusion
rasters of ``test_blending.py --save-tif``, on shaded relief of the event DEM
(true negatives). Boxes 1 and 2 are enlarged below each map. The overview is
downsampled by blocks that keep the most important class present
(FP > FN > TP > TN), so small objects stay visible; the zooms are at full
resolution.

Boxes are given as centre (fractions of the map width and height, from the
top-left corner) and side in metres. The defaults reproduce the boxes of the
submitted figure as measured on its rendering; adjust them with ``--box1`` and
``--box2`` if they are off.

Example::

    python figures/confusion_maps.py --run-dir output/test_blending/swinunet_128/Tromso_20241220 \\
        --event-path /path/to/AvalCD/Tromso_20241220 --out figures/out
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figures import style  # noqa: E402
from utils.scene import read_layer  # noqa: E402
from utils.tiling import NODATA  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

TITLES = {"gaussian:F1": "(a) F1-optimised threshold, Gaussian blending",
          "max:F2": "(b) F2-optimised threshold, max blending"}
BOX1 = (0.4255, 0.4115, 2800.0)
BOX2 = (0.548, 0.8335, 1200.0)


def rgb_map(conf: np.ndarray, hs: np.ndarray) -> np.ndarray:
    g = 0.70 + 0.30 * np.nan_to_num(hs, nan=1.0)
    out = np.stack([g, g, g], axis=-1)
    for cls, key in ((1, "tp"), (2, "fn"), (3, "fp")):
        out[conf == cls] = to_rgb(style.COLORS[key])
    out[conf == NODATA] = 1.0
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True, help="test_blending.py output folder of the event.")
    ap.add_argument("--event-path", type=Path, required=True, help="AvalCD event folder (DEM for the relief).")
    ap.add_argument("--maps", nargs=2, default=["gaussian:F1", "max:F2"])
    ap.add_argument("--titles", nargs=2, default=None)
    ap.add_argument("--box1", type=float, nargs=3, default=BOX1, metavar=("CX", "CY", "SIDE_M"))
    ap.add_argument("--box2", type=float, nargs=3, default=BOX2, metavar=("CX", "CY", "SIDE_M"))
    ap.add_argument("--zoom-scales", type=float, nargs=2, default=[500.0, 200.0], help="Scale bars of the zooms (m).")
    ap.add_argument("--scale-km", type=float, nargs="+", default=[0, 1, 2])
    ap.add_argument("--dpi-target", type=float, default=400.0, help="Overview resolution (dots per inch).")
    ap.add_argument("--no-tex", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("figures/out"))
    ap.add_argument("--name", default="confusion_maps")
    args = ap.parse_args(argv)
    style.setup(False if args.no_tex else None)

    confs = []
    for spec in args.maps:
        mode, thr = spec.split(":")
        with rasterio.open(args.run_dir / f"confusion_{mode}_{thr}.tif") as src:
            confs.append(src.read(1))
            px = abs(src.transform.a)
    dem = read_layer(args.event_path, "DEM")[0]
    if dem.shape != confs[0].shape:
        raise SystemExit(f"DEM {dem.shape} and confusion maps {confs[0].shape} differ")
    hs = style.hillshade(dem, px)
    Hp, Wp = confs[0].shape
    Wm, Hm = Wp * px, Hp * px

    W, gap = style.TEXT_WIDTH, 0.12
    w = (W - gap) / 2
    h = w * Hm / Wm
    zgap = 0.08
    z = (w - zgap) / 2
    title_h, legend_h = 0.2, 0.24
    Htot = title_h + h + 0.1 + z + legend_h
    fig = plt.figure(figsize=(W, Htot))
    k = max(1, math.floor(Wp / (w * args.dpi_target)))
    boxes = [args.box1, args.box2]

    for i, (conf, spec) in enumerate(zip(confs, args.maps)):
        x0 = i * (w + gap)
        ax = fig.add_axes([x0 / W, (legend_h + z + 0.1) / Htot, w / W, h / Htot])
        small = style.block_reduce_classes(conf, k)
        hs_small = style.block_mean(hs, k)
        ax.imshow(rgb_map(small, hs_small), extent=(0, Wm, 0, Hm), interpolation="nearest")
        ax.set_xlim(0, Wm)
        ax.set_ylim(0, Hm)
        style.clean_axes(ax)
        title = (args.titles[i] if args.titles else TITLES.get(spec, spec))
        fig.text(x0 / W, (legend_h + z + 0.1 + h + 0.04) / Htot, title, ha="left", va="bottom")
        for j, (cx, cy, side) in enumerate(boxes, start=1):
            bx, by = cx * Wm - side / 2, (1 - cy) * Hm - side / 2
            ax.add_patch(plt.Rectangle((bx, by), side, side, fill=False, edgecolor="black", lw=0.6, zorder=15))
            style.label_box(ax, bx - 0.006 * Wm, by + side + 0.004 * Hm, str(j), ha="right", va="bottom")
            # zoom
            c0, c1 = int(round(bx / px)), int(round((bx + side) / px))
            r0, r1 = int(round((Hm - by - side) / px)), int(round((Hm - by) / px))
            c0, r0 = max(c0, 0), max(r0, 0)
            zax = fig.add_axes([(x0 + (j - 1) * (z + zgap)) / W, legend_h / Htot, z / W, z / Htot])
            zc, zh = conf[r0:r1, c0:c1], hs[r0:r1, c0:c1]
            zw, zhgt = zc.shape[1] * px, zc.shape[0] * px
            zax.imshow(rgb_map(zc, zh), extent=(0, zw, 0, zhgt), interpolation="nearest")
            zax.set_xlim(0, zw)
            zax.set_ylim(0, zhgt)
            style.clean_axes(zax)
            style.label_box(zax, 0.04, 0.96, str(j), transform=zax.transAxes)
            if i == 0:
                style.scale_bar_solid(zax, 0.06 * zw, 0.06 * zhgt, args.zoom_scales[j - 1],
                                      f"{args.zoom_scales[j - 1]:g}" + (r"\,m" if plt.rcParams["text.usetex"] else " m"))
        if i == 0:
            style.scale_bar_segments(ax, 0.04 * Wm, 0.935 * Hm, args.scale_km)
            style.north_arrow(ax, 0.95 * Wm, 0.965 * Hm, 0.05 * Hm)

    lax = fig.add_axes([0, 0, 1, (legend_h - 0.06) / Htot])
    lax.axis("off")
    style.legend_patches(lax, [("True positive", style.COLORS["tp"], "patch"),
                               ("False negative", style.COLORS["fn"], "patch"),
                               ("False positive", style.COLORS["fp"], "patch")], loc="center")
    style.save(fig, args.out, args.name)
    print(f"Scene {Wp} x {Hp} px ({Wm / 1000:.1f} x {Hm / 1000:.1f} km), overview block {k} px")


if __name__ == "__main__":
    main()
