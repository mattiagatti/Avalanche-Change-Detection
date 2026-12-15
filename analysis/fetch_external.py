#!/usr/bin/env python3
"""Fetch the external layers used by the analyses and figures, cropped to an event.

Layers (all open, no account needed):

* ``wbm``: Copernicus DEM GLO-30 Water Body Mask (AWS open data), used by
  ``terrain_masks.py`` and ``error_breakdown.py``;
* ``worldcover``: ESA WorldCover 10 m 2021 v200 (AWS open data), used by
  ``error_breakdown.py``;
* ``nve``: NVE snow-avalanche susceptibility zones ("aktsomhetsområder
  snøskred", Geonorge WFS, Norway only), used by ``inventory.py``;
* ``naturalearth``: Natural Earth 1:50m countries, used by the study-area figure.

The raster layers are cloud-optimised GeoTIFFs: only the window over the event
(plus ``--margin`` degrees) is read and written, not the whole tile.

Example::

    python analysis/fetch_external.py --event-path /path/to/AvalCD/Tromso_20241220 \\
        --layers wbm worldcover nve --out external
    python analysis/fetch_external.py --layers naturalearth --out external
"""

import argparse
import io
import math
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

WBM_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/{name}_DEM/AUXFILES/{name}_WBM.tif")
WORLDCOVER_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
                  "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif")
NVE_WFS = "https://wfs.geonorge.no/skwms1/wfs.aktsomhetskartforsnoskred"
NVE_LAYER = "app:PotensieltSkredfareOmr"
NVE_CRS = "EPSG:25833"
NATURAL_EARTH_URL = "https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip"


def event_bounds(event_path: Path, margin: float):
    tif = sorted(Path(event_path).glob("*_GT.tif")) or sorted(Path(event_path).glob("*.tif"))
    if not tif:
        sys.exit(f"no rasters in {event_path}")
    with rasterio.open(tif[0]) as src:
        w, s, e, n = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    return w - margin, s - margin, e + margin, n + margin


def crop_cog(url: str, bounds, out: Path) -> bool:
    """Write the window of a remote COG over ``bounds`` (EPSG:4326); False if the tile does not exist."""
    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="3"):
            with rasterio.open(f"/vsicurl/{url}") as src:
                b = transform_bounds("EPSG:4326", src.crs, *bounds)
                win = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
                try:
                    win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
                except rasterio.errors.WindowError:  # the area only touches this tile's edge
                    return False
                data = src.read(1, window=win)
                prof = src.profile.copy()
                prof.update(height=data.shape[0], width=data.shape[1], transform=src.window_transform(win),
                            driver="GTiff", compress="LZW", tiled=True, blockxsize=256, blockysize=256)
                for k in ("copy_src_overviews", "interleave"):
                    prof.pop(k, None)
        with rasterio.open(out, "w", **prof) as dst:
            dst.write(data, 1)
        return True
    except rasterio.errors.RasterioIOError as e:
        if "404" in str(e) or "does not exist" in str(e) or "not recognized" in str(e):
            return False
        raise


def fetch_wbm(bounds, out: Path):
    w, s, e, n = bounds
    done = []
    for lat in range(math.floor(s), math.ceil(n)):
        for lon in range(math.floor(w), math.ceil(e)):
            name = (f"Copernicus_DSM_COG_10_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_"
                    f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00")
            dst = out / f"{name}_WBM.tif"
            if crop_cog(WBM_URL.format(name=name), bounds, dst):
                done.append(dst)
    return done


def fetch_worldcover(bounds, out: Path):
    w, s, e, n = bounds
    done = []
    for lat in range(3 * math.floor(s / 3), 3 * math.ceil(n / 3), 3):
        for lon in range(3 * math.floor(w / 3), 3 * math.ceil(e / 3), 3):
            tile = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
            dst = out / f"ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
            if crop_cog(WORLDCOVER_URL.format(tile=tile), bounds, dst):
                done.append(dst)
    return done


def fetch_nve(bounds, out: Path, page: int = 1000) -> Path:
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", NVE_CRS, *bounds)
    parts, start = [], 0
    while True:
        q = urllib.parse.urlencode({
            "service": "WFS", "version": "2.0.0", "request": "GetFeature", "typeNames": NVE_LAYER,
            "srsName": f"urn:ogc:def:crs:{NVE_CRS.replace(':', '::')}",
            "bbox": f"{x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f},urn:ogc:def:crs:{NVE_CRS.replace(':', '::')}",
            "count": page, "startIndex": start})
        with urllib.request.urlopen(f"{NVE_WFS}?{q}", timeout=300) as resp:
            gml = resp.read()
        gdf = gpd.read_file(io.BytesIO(gml))
        if gdf.empty:
            break
        parts.append(gdf)
        if len(gdf) < page:
            break
        start += page
    if not parts:
        raise SystemExit("the NVE WFS returned no zones for this area (outside Norway?)")
    gdf = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs or NVE_CRS)
    gdf = gdf.drop_duplicates(subset="lokalId") if "lokalId" in gdf else gdf
    for c in gdf.columns:  # GeoPackage needs plain types
        if c != "geometry" and str(gdf[c].dtype).startswith("datetime"):
            gdf[c] = gdf[c].astype(str)
    dst = out / "nve_snoskred_aktsomhet.gpkg"
    gdf.to_file(dst, driver="GPKG")
    return dst


def fetch_naturalearth(out: Path) -> Path:
    gdf = gpd.read_file(NATURAL_EARTH_URL)
    keep = [c for c in ("NAME", "NAME_EN", "ADM0_A3", "CONTINENT") if c in gdf.columns]
    dst = out / "ne_countries.gpkg"
    gdf[keep + ["geometry"]].to_file(dst, driver="GPKG")
    return dst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--event-path", type=Path, default=None, help="Event folder: the area to fetch.")
    ap.add_argument("--bbox", type=float, nargs=4, default=None, metavar=("W", "S", "E", "N"),
                    help="Area in degrees instead of --event-path.")
    ap.add_argument("--margin", type=float, default=0.02, help="Margin around the area (degrees).")
    ap.add_argument("--layers", nargs="+", default=["wbm", "worldcover", "nve"],
                    choices=["wbm", "worldcover", "nve", "naturalearth"])
    ap.add_argument("--out", type=Path, default=Path("external"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    needs_area = any(l in args.layers for l in ("wbm", "worldcover", "nve"))
    bounds = None
    if needs_area:
        if args.bbox:
            w, s, e, n = args.bbox
            bounds = (w - args.margin, s - args.margin, e + args.margin, n + args.margin)
        elif args.event_path:
            bounds = event_bounds(args.event_path, args.margin)
        else:
            sys.exit("give --event-path or --bbox")
        print(f"Area: {np.round(bounds, 4).tolist()} (W, S, E, N)")
    if "wbm" in args.layers:
        print("WBM:", [p.name for p in fetch_wbm(bounds, args.out)])
    if "worldcover" in args.layers:
        print("WorldCover:", [p.name for p in fetch_worldcover(bounds, args.out)])
    if "nve" in args.layers:
        dst = fetch_nve(bounds, args.out)
        print(f"NVE zones: {len(gpd.read_file(dst))} polygons -> {dst}")
    if "naturalearth" in args.layers:
        print("Natural Earth:", fetch_naturalearth(args.out))


if __name__ == "__main__":
    main()
