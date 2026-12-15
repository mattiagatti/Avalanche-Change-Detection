#!/usr/bin/env python3
"""Figure 2 (study_areas.pdf): location of the four study regions and their analysed areas.

Top: overview in a Lambert azimuthal equal-area projection with Natural
Earth countries (``analysis/fetch_external.py --layers naturalearth``) and one
dot per region at the centre of its analysed area. Bottom: the analysed area
of each region at one common scale, on shaded relief of the event DEM, with
the mapped avalanche polygons of all its events and the boundary of the
analysed area (valid SAR data on any date, holes filled). Water is DEM <= 0
(the sea).

Example::

    python figures/study_areas.py --avalcd-root /path/to/AvalCD \\
        --countries external/ne_countries.gpkg --out figures/out
"""

import argparse
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from scipy.ndimage import binary_fill_holes
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figures import style  # noqa: E402
from utils.encoding import valid_sar  # noqa: E402
from utils.tiling import find_layer  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

REGIONS = [("Nuuk", "Nuuk", "Greenland"), ("Livigno", "Livigno", "Italy"),
           ("Tromso", "Tromsø", "Norway"), ("Pish", "Pish", "Tajikistan")]
LAEA = CRS.from_proj4("+proj=laea +lat_0=57 +lon_0=20 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs")


def region_data(avalcd: Path, region: str, max_px: int):
    events = sorted(d for d in avalcd.iterdir() if d.is_dir() and d.name.startswith(region + "_"))
    if not events:
        raise SystemExit(f"no events of {region} in {avalcd}")
    crs, bounds, native = None, None, None
    for ev in events:
        with rasterio.open(find_layer(ev, "GT") or find_layer(ev, "preVH")) as src:
            b = src.bounds if crs is None or src.crs == crs else rasterio.warp.transform_bounds(src.crs, crs, *src.bounds)
            crs = crs or src.crs
            native = abs(src.transform.a) if native is None else min(native, abs(src.transform.a))
            bounds = b if bounds is None else (min(bounds[0], b[0]), min(bounds[1], b[1]),
                                               max(bounds[2], b[2]), max(bounds[3], b[3]))
    w, h = bounds[2] - bounds[0], bounds[3] - bounds[1]
    res = max(max(w, h) / max_px, native)  # never upsample (stripes in the relief)
    W, H = int(math.ceil(w / res)), int(math.ceil(h / res))
    tr = from_origin(bounds[0], bounds[3], res, res)

    def warp(path, resampling):
        with rasterio.open(path) as src, WarpedVRT(src, crs=crs, transform=tr, width=W, height=H,
                                                   resampling=resampling, nodata=np.nan,
                                                   dtype="float32") as vrt:
            a = vrt.read(1).astype(np.float32)
            if src.nodata is not None and not np.isnan(src.nodata):
                a[a == src.nodata] = np.nan
            return a

    dem = np.full((H, W), np.nan, np.float32)
    valid = np.zeros((H, W), bool)
    polys = []
    for ev in events:
        p = find_layer(ev, "DEM")
        if p is not None:
            d = warp(p, Resampling.average)
            dem = np.where(np.isfinite(dem), dem, d)
        ok = np.ones((H, W), bool)
        for key in ("preVH", "preVV", "postVH", "postVV"):
            q = find_layer(ev, key)
            if q is not None:
                ok &= valid_sar(warp(q, Resampling.nearest))
        valid |= binary_fill_holes(ok)
        g = sorted(ev.glob("*_GT.gpkg"))
        if g:
            polys.append(gpd.read_file(g[0]).to_crs(crs))
    polys = gpd.GeoDataFrame(pd.concat(polys, ignore_index=True), crs=crs) if polys else gpd.GeoDataFrame(geometry=[], crs=crs)
    ys, xs = np.nonzero(valid)
    cx, cy = (tr * (xs.mean() + 0.5, ys.mean() + 0.5)) if xs.size else ((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2)
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(cx, cy)
    return {"events": events, "crs": crs, "bounds": bounds, "res": res, "dem": dem, "valid": valid,
            "polys": polys, "lon": lon, "lat": lat, "w": w, "h": h}


def overview(ax, countries: Path, points, aspect: float):
    gdf = gpd.read_file(countries).to_crs("EPSG:4326")
    gdf = gdf.clip(box(-90, 15, 120, 86))
    gdf = gdf[~gdf.geometry.is_empty].to_crs(LAEA)
    tf = Transformer.from_crs("EPSG:4326", LAEA, always_xy=True)
    xy = np.array([tf.transform(lon, lat) for lon, lat, _ in points])
    x0, x1 = xy[:, 0].min(), xy[:, 0].max()
    y0, y1 = xy[:, 1].min(), xy[:, 1].max()
    sx, sy = x1 - x0, y1 - y0
    x0, x1 = x0 - 0.19 * sx, x1 + 0.19 * sx
    y0, y1 = y0 - 0.16 * sy, y1 + 0.16 * sy
    w, h = x1 - x0, y1 - y0
    if w / h > aspect:
        extra = w / aspect - h
        y0, y1 = y0 - extra / 2, y1 + extra / 2
    else:
        extra = h * aspect - w
        x0, x1 = x0 - extra / 2, x1 + extra / 2
    ax.set_facecolor(style.COLORS["ocean"])
    gdf.plot(ax=ax, color=style.COLORS["land"], edgecolor="white", linewidth=0.4, zorder=1)
    for lon in range(-80, 121, 20):
        line = np.array([tf.transform(lon, lat) for lat in np.linspace(15, 86, 120)])
        ax.plot(line[:, 0], line[:, 1], color=style.COLORS["graticule"], lw=0.4, zorder=2)
    for lat in range(20, 81, 10):
        line = np.array([tf.transform(lon, lat) for lon in np.linspace(-90, 120, 300)])
        ax.plot(line[:, 0], line[:, 1], color=style.COLORS["graticule"], lw=0.4, zorder=2)
    for (x, y), (_, _, label) in zip(xy, points):
        ax.plot(x, y, "o", ms=2.6, color="black", zorder=5)
        ax.text(x + 0.012 * (x1 - x0), y + 0.012 * (y1 - y0), label, fontsize=style.FONT_SIZE - 1, zorder=6)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    style.clean_axes(ax)


def nice_scale(width_m: float, frac: float = 0.6):
    for km in (0.5, 1, 2, 5, 10, 20, 50, 100):
        if km * 1000 > frac * width_m:
            break
        best = km
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--avalcd-root", type=Path, required=True)
    ap.add_argument("--countries", type=Path, required=True, help="Natural Earth countries (any vector format).")
    ap.add_argument("--max-px", type=int, default=900, help="Raster size of the largest panel (pixels).")
    ap.add_argument("--no-tex", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("figures/out"))
    ap.add_argument("--name", default="study_areas")
    args = ap.parse_args(argv)
    style.setup(False if args.no_tex else None)

    data = [region_data(args.avalcd_root, r, args.max_px) for r, _, _ in REGIONS]
    letters = "abcd"
    W, gap = style.TEXT_WIDTH, 0.18
    s = (W - gap * (len(data) - 1)) / sum(d["w"] for d in data)  # inches per metre, common scale
    widths = [d["w"] * s for d in data]
    heights = [d["h"] * s for d in data]
    hmax = max(heights)
    ov_h = W / 2.4
    title_h, mid_gap, legend_h = 0.3, 0.22, 0.62
    low = max(hmax, max(heights[2:]) + legend_h) + 0.3
    Htot = ov_h + mid_gap + title_h + low
    fig = plt.figure(figsize=(W, Htot))

    ax = fig.add_axes([0, (Htot - ov_h) / Htot, 1, ov_h / Htot])
    overview(ax, args.countries, [(d["lon"], d["lat"], f"({letters[i]})") for i, d in enumerate(data)], W / ov_h)

    top = Htot - ov_h - mid_gap - title_h
    x = 0.0
    for i, (d, (_, name, country)) in enumerate(zip(data, REGIONS)):
        w, h = widths[i], heights[i]
        pax = fig.add_axes([x / W, (top - h) / Htot, w / W, h / Htot])
        b = d["bounds"]
        ext = (b[0], b[0] + d["dem"].shape[1] * d["res"], b[3] - d["dem"].shape[0] * d["res"], b[3])
        hs = style.hillshade(d["dem"], d["res"])
        g = 0.45 + 0.55 * np.nan_to_num(hs, nan=1.0)
        rgb = np.stack([g, g, g], axis=-1)
        water = ~np.isfinite(d["dem"]) | (d["dem"] <= 0)
        rgb[water] = to_rgb(style.COLORS["ocean"])
        pax.imshow(rgb, extent=ext, interpolation="bilinear")
        if not d["polys"].empty:
            d["polys"].plot(ax=pax, color=style.COLORS["avalanche"], linewidth=0.15,
                            edgecolor=style.COLORS["avalanche"], zorder=3)
        yy = np.linspace(ext[3], ext[2], d["valid"].shape[0])
        xx = np.linspace(ext[0], ext[1], d["valid"].shape[1])
        pax.contour(xx, yy, d["valid"].astype(float), levels=[0.5], colors="black", linewidths=0.6, zorder=4)
        pax.set_xlim(b[0], b[2])
        pax.set_ylim(b[1], b[3])
        style.clean_axes(pax)
        lat_s = style.deg(abs(d["lat"]), "N" if d["lat"] >= 0 else "S")
        lon_s = style.deg(abs(d["lon"]), "E" if d["lon"] >= 0 else "W")
        fig.text(x / W, (top + 0.16) / Htot, f"({letters[i]}) {name}", ha="left", va="bottom")
        fig.text(x / W, (top + 0.03) / Htot, f"{lat_s}, {lon_s}", ha="left", va="bottom", fontsize=style.FONT_SIZE - 2)
        if i == 0:  # scale bar under the first panel, in the panel's units
            km = nice_scale(d["w"])
            sax = fig.add_axes([x / W, (top - h - 0.22) / Htot, w / W, 0.16 / Htot])
            sax.set_xlim(0, d["w"])
            sax.set_ylim(0, 1)
            sax.axis("off")
            style.scale_bar_segments(sax, 0, 0.1, [0, km / 2, km], height=0.22)
        x += w + gap

    # legend under panels (c) and (d)
    xl = (widths[0] + widths[1] + 2 * gap) / W
    yl = (top - max(heights[2:]) - 0.08) / Htot
    lax = fig.add_axes([xl, yl - (legend_h - 0.08) / Htot, 0.4, (legend_h - 0.08) / Htot])
    lax.axis("off")
    style.legend_patches(lax, [("Mapped avalanche", style.COLORS["avalanche"], "patch"),
                               ("Analysed-area boundary", "black", "line"),
                               ("Shaded relief", "#BDBDBD", "patch"),
                               ("Water", style.COLORS["ocean"], "patch")], loc="upper left", ncol=1,
                         fontsize=style.FONT_SIZE - 2, handlelength=1.2)
    style.save(fig, args.out, args.name)
    for (r, _, _), d in zip(REGIONS, data):
        print(f"{r}: {len(d['events'])} events, {len(d['polys'])} polygons, {d['w'] / 1000:.1f} x {d['h'] / 1000:.1f} km, "
              f"centre {d['lat']:.2f}, {d['lon']:.2f}")


if __name__ == "__main__":
    main()
