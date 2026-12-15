#!/usr/bin/env python3
"""Figure 3 (input_patch.pdf): one training patch as the network sees it.

Pre- and post-event VV and VH backscatter (each stretched to its own 2-98 %
percentiles), local incidence angle and slope (min-max within the patch) and
the reference avalanche mask. ``pre.tif`` / ``post.tif`` hold band 1 = VH and
band 2 = VV (``utils/encoding.py``).

The patch defaults to folder 299 of Livigno_20240403 at 128 px, the patch of
the paper's figure; for another event or patch size it is chosen automatically
(no invalid backscatter, several avalanches). ``--patch-id`` fixes it and
``--list`` prints the automatic candidates.

Example::

    python figures/input_patch.py --dataset-root /path/to/patches --patch-id 1234 --out figures/out
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figures import style  # noqa: E402
from utils.encoding import valid_sar  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

PAPER_PATCH = ("Livigno_20240403", 128, "299")  # event, patch size, folder of the paper's figure


def read(path, band=None):
    with rasterio.open(path) as src:
        a = src.read().astype(np.float32)
        if src.nodata is not None and not np.isnan(src.nodata):
            a[a == src.nodata] = np.nan
        return (a if band is None else a[band]), abs(src.transform.a)


def candidates(event_dir: Path, top: int = 10, pool: int = 60):
    """Patches with several avalanches and (preferably) no invalid backscatter, best first."""
    out = []
    for d in sorted((p for p in event_dir.iterdir() if p.is_dir()), key=lambda p: (len(p.name), p.name)):
        if not (d / "mask.tif").exists():
            continue
        with rasterio.open(d / "mask.tif") as src:
            m = src.read(1) == 1
        frac = m.mean()
        if frac < 0.01:
            continue
        n = ndimage.label(m, structure=np.ones((3, 3)))[1]
        out.append((min(n, 3), -abs(frac - 0.06), d))
    out.sort(key=lambda t: (t[0], t[1]), reverse=True)
    scored = []
    for n, closeness, d in out[:pool]:
        pre, _ = read(d / "pre.tif")
        post, _ = read(d / "post.tif")
        invalid = 1.0 - (valid_sar(pre).all(axis=0) & valid_sar(post).all(axis=0)).mean()
        scored.append((invalid > 0, -n, invalid, -closeness, d))
    scored.sort(key=lambda t: t[:4])
    return [t[-1] for t in scored[:top]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset-root", type=Path, required=True, help="Patches root (<root>/<size>/<event>/<id>).")
    ap.add_argument("--patch-size", type=int, default=128)
    ap.add_argument("--event", default="Livigno_20240403")
    ap.add_argument("--patch-id", default=None,
                    help="Patch folder name (default: 299 for Livigno_20240403 at 128 px, otherwise automatic).")
    ap.add_argument("--list", action="store_true", help="Print the best candidate patches and exit.")
    ap.add_argument("--scale-m", type=float, default=500.0)
    ap.add_argument("--no-tex", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("figures/out"))
    ap.add_argument("--name", default="input_patch")
    args = ap.parse_args(argv)
    style.setup(False if args.no_tex else None)

    event_dir = args.dataset_root / str(args.patch_size) / args.event
    if args.patch_id is None and not args.list and (args.event, args.patch_size) == PAPER_PATCH[:2]:
        args.patch_id = PAPER_PATCH[2]
    if args.list or args.patch_id is None:
        cands = candidates(event_dir)
        if not cands:
            raise SystemExit(f"no suitable patch in {event_dir}")
        if args.list:
            print("Candidates (best first):", " ".join(d.name for d in cands))
            return
        d = cands[0]
        print(f"Patch {args.event}/{d.name} (automatic choice; --patch-id to fix it)")
    else:
        d = event_dir / str(args.patch_id)

    pre, px = read(d / "pre.tif")
    post, _ = read(d / "post.tif")
    lia, _ = read(d / "lia.tif", 0)
    slope, _ = read(d / "slope.tif", 0)
    mask, _ = read(d / "mask.tif", 0)
    VH, VV = 0, 1
    images = [
        (style.stretch(pre[VV]), "gray", "VV"), (style.stretch(pre[VH]), "gray", "VH"),
        (style.stretch(post[VV]), "gray", "VV"), (style.stretch(post[VH]), "gray", "VH"),
        (style.minmax(lia), "viridis", "LIA"), (style.minmax(slope), "magma", "Slope"),
        ((mask == 1).astype(float), "gray", "Avalanche"),
    ]
    groups = [("Pre-event SAR", 2), ("Post-event SAR", 2), ("Terrain", 2), ("Reference", 1)]

    W = style.TEXT_WIDTH
    g_in, g_out = 0.06, 0.26
    s = (W - 3 * g_in - 3 * g_out) / 7
    top_pad, bottom_pad = 0.42, 0.2
    H = s + top_pad + bottom_pad
    fig = plt.figure(figsize=(W, H))
    x, k = 0.0, 0
    for gi, (title, n) in enumerate(groups):
        x_start = x
        for j in range(n):
            img, cmap, label = images[k]
            ax = fig.add_axes([x / W, bottom_pad / H, s / W, s / H])
            ax.imshow(img, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
            style.clean_axes(ax, lw=0.4)
            fig.text((x + s / 2) / W, (bottom_pad + s + 0.05) / H, label, ha="center", va="bottom",
                     fontsize=style.FONT_SIZE - 1)
            if k == 0:  # scale bar under the first image
                L = args.scale_m / (px * img.shape[1]) * s
                fig.add_artist(plt.Rectangle((x / W, (bottom_pad - 0.1) / H), L / W, 0.025 / H,
                                             facecolor="black", edgecolor="none", transform=fig.transFigure))
                fig.text((x + L + 0.04) / W, (bottom_pad - 0.09) / H, f"{args.scale_m:g}" + (r"\,m" if plt.rcParams["text.usetex"] else " m"),
                         ha="left", va="center", fontsize=style.FONT_SIZE - 2)
            x += s + (g_in if j < n - 1 else 0)
            k += 1
        x_end = x
        y_rule = (bottom_pad + s + 0.21) / H
        fig.add_artist(plt.Line2D([x_start / W, x_end / W], [y_rule, y_rule], color=style.COLORS["text"], lw=0.5,
                                  transform=fig.transFigure))
        fig.text((x_start + x_end) / 2 / W, y_rule + 0.04 / H, title, ha="center", va="bottom")
        x += g_out
    style.save(fig, args.out, args.name)
    print(f"{d} ({img.shape[0]} px, {px:.1f} m pixels)")


if __name__ == "__main__":
    main()
