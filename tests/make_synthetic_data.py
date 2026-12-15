#!/usr/bin/env python3
"""Build a small synthetic AvalCD-like dataset for the smoke test.

Nothing here is real data. The rasters only reproduce the layout, the band
order and the value ranges of the Zenodo release (AvalCD) and of the patch
folders written by ``preprocessing/patchify.py``, so that every script in the
repository can be run end to end on a CPU in a few minutes.

Layout written under ``--out``::

    AvalCD/<event>/<event>_{preVH,preVV,postVH,postVV,LIA,DEM,SLP,ASP,GT}.tif
    AvalCD/<event>/<event>_GT.gpkg                 (polygons with a 'size' field)
    patches/<P>/<event>/<id>/{pre,post,lia,dem,slope,aspect,mask}.tif
    external/...                                   (stand-ins for the downloaded layers)
"""

from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from scipy.ndimage import binary_fill_holes, gaussian_filter
from shapely.affinity import rotate, scale, translate
from shapely.geometry import Point, box, shape
from skimage.util.shape import view_as_windows

# event: (CRS, origin x, origin y, height, width, pixel size)
EVENTS = {
    "Livigno_20240403": ("EPSG:32632", 590000.0, 5152000.0, 160, 200, 10.0),
    "Livigno_20250129": ("EPSG:32632", 590000.0, 5152000.0, 160, 200, 10.0),
    "Nuuk_20160413": ("EPSG:32622", 470000.0, 7112000.0, 160, 200, 5.0),
    "Nuuk_20210411": ("EPSG:32622", 470000.0, 7112000.0, 160, 200, 5.0),
    "Pish_20230221": ("EPSG:32642", 680000.0, 4142000.0, 160, 200, 10.0),
    "Tromso_20241220": ("EPSG:32634", 430000.0, 7712000.0, 256, 320, 10.0),
}


def smooth_field(rng, h, w, sigma):
    f = gaussian_filter(rng.normal(size=(h, w)), sigma)
    f -= f.min()
    return f / (f.max() + 1e-9)


def write(path, arr, transform, crs, nodata=None, dtype="float32"):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None]
    meta = dict(driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                dtype=dtype, crs=crs, transform=transform, nodata=nodata)
    with rasterio.open(path, "w", **meta) as dst:
        dst.write(arr.astype(dtype))


def make_event(root: Path, event: str, seed: int):
    crs, x0, y0, h, w, px = EVENTS[event]
    rng = np.random.default_rng(seed)
    region_seed = zlib.crc32(event.split("_")[0].encode())
    trng = np.random.default_rng(region_seed)  # terrain shared by events of one region
    transform = from_origin(x0, y0, px, px)

    dem = 200.0 + 1300.0 * smooth_field(trng, h, w, sigma=18)
    lake = np.zeros((h, w), bool)
    cy, cx = int(h * 0.75), int(w * 0.25)
    yy, xx = np.mgrid[0:h, 0:w]
    lake[((yy - cy) / (h * 0.08)) ** 2 + ((xx - cx) / (w * 0.08)) ** 2 < 1] = True
    dem[lake] = dem[lake].min()
    gy, gx = np.gradient(dem, px)
    slope = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
    aspect = (np.degrees(np.arctan2(-gx, gy)) % 360).astype(np.float32)
    lia = np.clip(38.0 + 0.8 * (slope - slope.mean()) + rng.normal(0, 2, (h, w)), 5, 85).astype(np.float32)

    # analysed area: an ellipse covering most of the scene (outside -> no SAR data)
    region = ((yy - h / 2) / (h * 0.62)) ** 2 + ((xx - w / 2) / (w * 0.62)) ** 2 < 1
    region = binary_fill_holes(region)

    base_vh = -22 + 4 * smooth_field(trng, h, w, 6) + rng.normal(0, 1.2, (h, w))
    base_vv = -14 + 4 * smooth_field(trng, h, w, 6) + rng.normal(0, 1.2, (h, w))
    pre_vh = base_vh + rng.normal(0, 0.8, (h, w))
    pre_vv = base_vv + rng.normal(0, 0.8, (h, w))
    post_vh = base_vh + rng.normal(0, 0.8, (h, w))
    post_vv = base_vv + rng.normal(0, 0.8, (h, w))

    # avalanches: ellipses on steep-ish ground, brighter after the event
    polys, sizes = [], []
    n_aval = 14 if event.startswith("Tromso") else 9
    tries = 0
    while len(polys) < n_aval and tries < 500:
        tries += 1
        r, c = rng.integers(8, h - 8), rng.integers(8, w - 8)
        if not region[r, c] or lake[r, c] or slope[r, c] < 12:
            continue
        a, b = rng.uniform(2, 9), rng.uniform(1.5, 4)
        g = scale(Point(0, 0).buffer(1.0, 16), a * px, b * px)
        g = rotate(g, rng.uniform(0, 180))
        x, y = transform * (c + 0.5, r + 0.5)
        g = translate(g, x, y)
        if any(g.intersects(p) for p in polys):
            continue
        polys.append(g)
        sizes.append(int(rng.choice([1, 2, 2, 3, 3, 4])))
    gt = rasterize([(p, 1) for p in polys], out_shape=(h, w), transform=transform, fill=0, dtype="uint8")
    inc = gt.astype(bool)
    post_vh[inc] += rng.uniform(3, 6)
    post_vv[inc] += rng.uniform(2.5, 5)
    # a false alarm look-alike on the lake (refrozen surface) and a broad wet-snow decrease
    post_vh[lake] += 3.0
    post_vv[lake] += 2.0
    post_vv[:, : w // 6] -= 3.0

    # invalid values: shadow (<-40 dB) and layover (>20 dB) spots, NaN outside the area
    for arr in (pre_vh, pre_vv, post_vh, post_vv):
        arr[rng.random((h, w)) < 0.002] = -45.0
        arr[rng.random((h, w)) < 0.002] = 25.0
        arr[~region] = np.nan

    ev_dir = root / "AvalCD" / event
    ev_dir.mkdir(parents=True, exist_ok=True)
    for name, arr in (("preVH", pre_vh), ("preVV", pre_vv), ("postVH", post_vh), ("postVV", post_vv)):
        write(ev_dir / f"{event}_{name}.tif", arr, transform, crs, nodata=np.nan)
    write(ev_dir / f"{event}_LIA.tif", lia, transform, crs, nodata=np.nan)
    write(ev_dir / f"{event}_DEM.tif", dem, transform, crs, nodata=np.nan)
    write(ev_dir / f"{event}_SLP.tif", slope, transform, crs, nodata=np.nan)
    write(ev_dir / f"{event}_ASP.tif", aspect, transform, crs, nodata=np.nan)
    write(ev_dir / f"{event}_GT.tif", gt, transform, crs, nodata=255, dtype="uint8")
    areas = [round(p.area) for p in polys]
    gpd.GeoDataFrame({"size": sizes, "area": areas}, geometry=polys, crs=crs).to_file(
        ev_dir / f"{event}_GT.gpkg", driver="GPKG")

    return dict(crs=crs, transform=transform, shape=(h, w), lake=lake, slope=slope,
                region=region, arrays=dict(vh_pre=pre_vh, vv_pre=pre_vv, vh_post=post_vh, vv_post=post_vv,
                                           lia=lia, dem=dem, slp=slope, asp=aspect, gt=gt))


def write_patches(root: Path, event: str, info: dict, patch: int, stride: int):
    """Same selection and numbering as preprocessing/patchify.py (positives first)."""
    a = info["arrays"]
    h, w = info["shape"]
    region = info["region"].astype(np.uint8)
    win = lambda x: view_as_windows(x, (patch, patch), stride)  # noqa: E731
    W = {k: win(v) for k, v in a.items()}
    R = win(region)
    ny, nx = R.shape[:2]
    pos, neg = [], []
    for i in range(ny):
        for j in range(nx):
            if not np.all(R[i, j] == 1):
                nan = (np.isnan(W["vh_pre"][i, j]) | np.isnan(W["vv_pre"][i, j])
                       | np.isnan(W["vh_post"][i, j]) | np.isnan(W["vv_post"][i, j]))
                if nan.mean() >= 0.5:
                    continue
            (pos if W["gt"][i, j].max() >= 1 else neg).append((i, j))
    out = root / "patches" / str(patch) / event
    pid = 1
    for i, j in pos + neg:
        d = out / str(pid)
        d.mkdir(parents=True, exist_ok=True)
        t = info["transform"] * rasterio.Affine.translation(j * stride, i * stride)
        write(d / "pre.tif", np.stack([W["vh_pre"][i, j], W["vv_pre"][i, j]]), t, info["crs"], nodata=np.nan)
        write(d / "post.tif", np.stack([W["vh_post"][i, j], W["vv_post"][i, j]]), t, info["crs"], nodata=np.nan)
        for name, key in (("lia", "lia"), ("dem", "dem"), ("slope", "slp"), ("aspect", "asp")):
            write(d / f"{name}.tif", W[key][i, j], t, info["crs"], nodata=np.nan)
        write(d / "mask.tif", W["gt"][i, j], t, info["crs"], nodata=255, dtype="uint8")
        pid += 1
    return len(pos), len(neg)


def make_external(root: Path, info: dict):
    """Stand-ins for the layers fetched by analysis/fetch_external.py (Tromsø only)."""
    ext = root / "external"
    ext.mkdir(parents=True, exist_ok=True)
    crs, transform, (h, w) = info["crs"], info["transform"], info["shape"]
    lake = info["lake"]

    # Water body mask and WorldCover in EPSG:4326, as the downloaded tiles are
    west, south, east, north = transform_bounds(crs, "EPSG:4326", *rasterio.transform.array_bounds(h, w, transform))
    res = 1 / 3600
    t4326 = from_origin(west - 0.01, north + 0.01, res, res)
    H = int(np.ceil((north - south + 0.02) / res))
    Wd = int(np.ceil((east - west + 0.02) / res))
    lake_geoms = [shape(g) for g, v in shapes(lake.astype(np.uint8), mask=lake, transform=transform)]
    lake_4326 = gpd.GeoSeries(lake_geoms, crs=crs).to_crs("EPSG:4326")
    wbm = rasterize([(g, 1) for g in lake_4326], out_shape=(H, Wd), transform=t4326, fill=0, dtype="uint8")
    write(ext / "Copernicus_DSM_COG_10_N69_00_E019_00_WBM.tif", wbm, t4326, "EPSG:4326", nodata=None, dtype="uint8")

    forest_band = box(west, south, east, south + (north - south) * 0.25)
    wc = np.full((H, Wd), 70, np.uint8)  # snow and ice
    forest = rasterize([(forest_band, 1)], out_shape=(H, Wd), transform=t4326, fill=0, dtype="uint8").astype(bool)
    wc[forest] = 10
    wc[wbm == 1] = 80
    write(ext / "ESA_WorldCover_10m_2021_v200_N69E018_Map.tif", wc, t4326, "EPSG:4326", nodata=0, dtype="uint8")

    # NVE susceptibility zones: steep ground and the slopes below it
    steep = (info["slope"] > 22).astype(np.uint8)
    zones = [shape(g) for g, v in shapes(steep, mask=steep.astype(bool), transform=transform)]
    gpd.GeoDataFrame(geometry=gpd.GeoSeries(zones, crs=crs).buffer(60).to_crs("EPSG:25833")).to_file(
        ext / "nve_snoskred_aktsomhet.gpkg", driver="GPKG")

    # Natural Earth-like countries around the four regions
    centres = {"Greenland": (-51.4, 64.1), "Italy": (10.1, 46.5), "Norway": (19.2, 69.5), "Tajikistan": (71.5, 37.4)}
    geoms = [box(x - 6, y - 4, x + 6, y + 4) for x, y in centres.values()]
    gpd.GeoDataFrame({"NAME": list(centres)}, geometry=geoms, crs="EPSG:4326").to_file(
        ext / "ne_countries.gpkg", driver="GPKG")

    # Context tables in the format written by analysis/fetch_context.py
    ctx = ext / "context"
    ctx.mkdir(parents=True, exist_ok=True)
    t = pd.date_range("2024-12-08", "2024-12-20 23:00", freq="h")
    rng = np.random.default_rng(3)
    temp = -4 + 4 * np.sin(np.arange(len(t)) / 40) + rng.normal(0, 0.5, len(t))
    precip = np.clip(rng.gamma(0.3, 0.8, len(t)), 0, None)
    rain = np.where(temp > 0, precip, 0.0)
    pd.DataFrame({"time": t.strftime("%Y-%m-%dT%H:%M"), "temperature_2m": temp.round(1),
                  "snow_depth": np.round(0.8 + np.cumsum(precip - rain) / 1000, 3),
                  "precipitation": precip.round(1), "rain": rain.round(1),
                  "snowfall": ((precip - rain) * 0.7).round(2), "temperature_2m_era5": (temp + 0.5).round(1)}).to_csv(
        ctx / "weather_hourly.csv", index=False)
    days = pd.date_range("2024-12-08", "2024-12-20", freq="D")
    pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "region": "Tromsø", "danger_level": rng.integers(1, 4, len(days)),
                  "danger_level_name": "", "problems": "Wind drifted snow (slab avalanches) (>300 m, all, , Possible)",
                  "main_text": "", "avalanche_danger": "", "latest_activity": "", "mountain_weather": ""}).to_csv(
        ctx / "varsom_3011.csv", index=False)
    pd.DataFrame({"reg_id": [1, 2], "obs_time": ["2024-12-10T12:00:00+01:00", "2024-12-14T09:30:00+01:00"],
                  "latitude": [69.6, 69.55], "longitude": [19.0, 19.3], "height_m": [400, 650],
                  "registrations": ["Avalanche Activity", "Avalanche Activity"],
                  "activity": ["Few (2-5) (Not given, Wet loose snow avalanche, 2024-12-10..2024-12-10, all)", ""],
                  "no_activity": [False, True], "single_avalanche": ["", ""], "details": ["", ""]}).to_csv(
        ctx / "regobs_3011.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--patch-size", type=int, default=32)
    ap.add_argument("--stride", type=int, default=16)
    args = ap.parse_args()
    report = {}
    for k, event in enumerate(EVENTS):
        info = make_event(args.out, event, seed=100 + k)
        report[event] = write_patches(args.out, event, info, args.patch_size, args.stride)
        if event.startswith("Tromso"):
            make_external(args.out, info)
    print(json.dumps({e: {"pos": p, "neg": n} for e, (p, n) in report.items()}, indent=1))


if __name__ == "__main__":
    main()
