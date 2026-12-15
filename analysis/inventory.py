#!/usr/bin/env python3
"""What avalanche activity the maps show: inventories, topography, susceptibility zones.

The closed binary maps of ``test_blending.py --save-tif`` (default: F1-opt
Gaussian and F2-opt max) are turned into inventories, one object per
8-connected component, and compared with the reference polygons:

* counts, total and median area;
* per object: median elevation and slope, mean aspect (Copernicus DEM layers
  of the event, on the SAR grid), and whether it is a true positive (it
  overlaps the reference) or a false positive;
* the share of objects inside the NVE snow-avalanche susceptibility zones
  (``analysis/fetch_external.py --layers nve``): ``nve`` uses the zones mapped without
  the protective effect of forest (the larger, conservative map) and
  ``nve_forest`` the zones mapped with it (a subset). An object counts as
  inside when at least half of it is.

Sets: Reference, F1 (all / TP / FP), F2 (all / TP / FP) and F2-only, the
F2 objects that share no pixel with the F1 map (all / TP / FP).

Outputs in ``--out``: ``inventory.csv/.md`` (one row per set),
``objects.csv`` (one row per object) and ``inventory.gpkg`` (one layer per set,
for ``figures/tromso_activity.py`` and for GIS).

Example::

    python analysis/inventory.py \\
        --run-dir output/test_blending/swinunet_128/Tromso_20241220 \\
        --event-path /path/to/AvalCD/Tromso_20241220 \\
        --nve external/nve_snoskred_aktsomhet.gpkg --out results/inventory
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize, shapes
from scipy import ndimage
from shapely.geometry import shape

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.common import (  # noqa: E402
    DEFAULT_MAPS,
    Scene,
    aspect_class,
    circular_mean_deg,
    components,
    load_binary,
    write_table,
)

SET_ORDER = ["Reference", "F1", "F2", "F2-only"]


def aspect_from_dem(dem: np.ndarray, pixel: float, min_slope_deg: float = 1.0) -> np.ndarray:
    """Downslope direction in degrees clockwise from north (north-up grid); NaN on flat ground."""
    dzdr, dzdc = np.gradient(dem, pixel)  # rows grow southwards, columns eastwards
    east, north = -dzdc, dzdr
    asp = (np.degrees(np.arctan2(east, north)) + 360) % 360
    slope = np.degrees(np.arctan(np.hypot(dzdr, dzdc)))
    asp[~(slope >= min_slope_deg)] = np.nan
    return asp


def zones_mask(scene: Scene, path: Path):
    """(all zones, zones mapped with forest effect) rasterised on the SAR grid."""
    z = gpd.read_file(path).to_crs(scene.crs)
    def rast(g):
        if g.empty:
            return np.zeros(scene.shape, bool)
        return rasterize(((geom, 1) for geom in g.geometry), out_shape=scene.shape, transform=scene.transform,
                         fill=0, dtype="uint8").astype(bool)
    if "skogeffekt" not in z:
        return rast(z), None
    forest = z[z["skogeffekt"].astype(str).str.lower().isin(["ja", "yes", "true", "1"])]
    return rast(z), rast(forest)


def object_table(labels: np.ndarray, n: int, scene: Scene, layers: dict, set_name: str) -> pd.DataFrame:
    """Per-object statistics of a labelled image (1..n)."""
    idx = np.arange(1, n + 1)
    if n == 0:
        return pd.DataFrame()
    px = ndimage.sum(np.ones_like(labels, dtype=float), labels, idx)
    gt = scene.gt == 1
    rows = {"set": set_name, "object": idx, "pixels": px.astype(int), "area_m2": px * scene.pixel_area,
            "gt_pixels": ndimage.sum(gt.astype(float), labels, idx).astype(int)}
    for key in ("elevation", "slope"):
        arr = layers[key]
        rows[f"{key}_median"] = ndimage.labeled_comprehension(arr, labels, idx, lambda v: np.nanmedian(v) if np.isfinite(v).any() else np.nan, float, np.nan)
    rows["aspect_mean"] = ndimage.labeled_comprehension(layers["aspect"], labels, idx, circular_mean_deg, float, np.nan)
    if layers.get("nve") is not None:
        rows["nve_share"] = ndimage.mean(layers["nve"].astype(float), labels, idx)
    if layers.get("nve_forest") is not None:
        rows["nve_forest_share"] = ndimage.mean(layers["nve_forest"].astype(float), labels, idx)
    com = ndimage.center_of_mass(np.ones_like(labels), labels, idx)
    xs, ys = zip(*[scene.transform * (c + 0.5, r + 0.5) for r, c in com])
    rows["x"], rows["y"] = xs, ys
    df = pd.DataFrame(rows)
    df["aspect_class"] = df["aspect_mean"].map(aspect_class)
    return df


def polygons_of(labels: np.ndarray, scene: Scene) -> gpd.GeoDataFrame:
    geoms = {}
    for g, v in shapes(labels.astype(np.int32), mask=labels > 0, transform=scene.transform, connectivity=8):
        geoms.setdefault(int(v), []).append(shape(g))
    from shapely.ops import unary_union
    ids = sorted(geoms)
    return gpd.GeoDataFrame({"object": ids}, geometry=[unary_union(geoms[i]) for i in ids], crs=scene.crs)


def summarize(df: pd.DataFrame, label: str, pixel_area: float) -> dict:
    q = lambda s, p: float(np.nanpercentile(s, p)) if len(s) and np.isfinite(s).any() else float("nan")
    row = {"set": label, "objects": len(df), "area_km2": df["area_m2"].sum() / 1e6 if len(df) else 0.0,
           "median_area_m2": float(df["area_m2"].median()) if len(df) else float("nan"),
           "elev_median": q(df.get("elevation_median", pd.Series(dtype=float)), 50),
           "elev_q25": q(df.get("elevation_median", pd.Series(dtype=float)), 25),
           "elev_q75": q(df.get("elevation_median", pd.Series(dtype=float)), 75),
           "slope_median": q(df.get("slope_median", pd.Series(dtype=float)), 50),
           "aspect_mean": circular_mean_deg(df["aspect_mean"].to_numpy()) if len(df) else float("nan")}
    row["aspect"] = aspect_class(row["aspect_mean"]) if len(df) else ""
    if "nve_share" in df:
        row["in_nve"] = float((df["nve_share"] >= 0.5).mean()) if len(df) else float("nan")
        row["area_in_nve"] = float((df["nve_share"] * df["area_m2"]).sum() / max(df["area_m2"].sum(), 1e-9)) if len(df) else float("nan")
    if "nve_forest_share" in df:
        row["in_nve_forest"] = float((df["nve_forest_share"] >= 0.5).mean()) if len(df) else float("nan")
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True, help="test_blending.py output folder of the event.")
    ap.add_argument("--event-path", type=Path, required=True)
    ap.add_argument("--maps", nargs=2, default=DEFAULT_MAPS, metavar=("F1_MAP", "F2_MAP"),
                    help="mode:threshold of the F1 and the F2 map.")
    ap.add_argument("--nve", type=Path, default=None, help="NVE susceptibility zones (GeoPackage).")
    ap.add_argument("--min-pixels", type=int, default=1, help="Ignore predicted objects smaller than this.")
    ap.add_argument("--out", type=Path, default=Path("results/inventory"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    scene = Scene(args.event_path)
    dem = scene.layer("DEM")
    try:
        slope = scene.layer("SLP")
    except FileNotFoundError:
        gy, gx = np.gradient(dem, scene.pixel_size)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    try:
        aspect = scene.layer("ASP")
        aspect = np.where((aspect >= 0) & (aspect <= 360), aspect, np.nan)
    except FileNotFoundError:
        aspect = aspect_from_dem(dem, scene.pixel_size)
    layers = {"elevation": dem, "slope": slope, "aspect": aspect, "nve": None, "nve_forest": None}
    if args.nve:
        layers["nve"], layers["nve_forest"] = zones_mask(scene, args.nve)

    # reference polygons: one object per polygon (rasterised, all_touched=False)
    ref_ids = scene.polygon_ids()
    ref = object_table(ref_ids, len(scene.polygons), scene, layers, "Reference")
    if not ref.empty:
        ref["area_m2"] = scene.polygons.geometry.area.to_numpy()  # exact polygon area
        if "size" in scene.polygons:
            ref["size"] = pd.to_numeric(scene.polygons["size"], errors="coerce").to_numpy()

    maps, tables, gpkg_layers = {}, [ref], {"Reference": scene.polygons.assign(object=np.arange(1, len(scene.polygons) + 1))}
    for name, spec in zip(("F1", "F2"), args.maps):
        b = load_binary(args.run_dir, spec) == 1
        lab, n = components(b)
        if args.min_pixels > 1:
            sizes = ndimage.sum(np.ones_like(lab), lab, np.arange(1, n + 1))
            small = np.concatenate([[False], sizes < args.min_pixels])
            lab[small[lab]] = 0
            lab, n = components(lab > 0)
        maps[name] = (b, lab, n)
        t = object_table(lab, n, scene, layers, name)
        t["tp"] = t["gt_pixels"] > 0
        t["map"] = spec
        tables.append(t)
        gpkg_layers[name] = polygons_of(lab, scene).merge(t.drop(columns=["set"]), on="object")

    # F2-only: F2 objects with no pixel in the F1 map
    b1 = maps["F1"][0]
    _, lab2, n2 = maps["F2"]
    overlap = ndimage.sum(b1.astype(float), lab2, np.arange(1, n2 + 1)) > 0
    t2 = tables[-1]
    only = t2[~overlap[t2["object"].to_numpy() - 1]].copy()
    only["set"] = "F2-only"
    tables.append(only)
    gpkg_layers["F2_only"] = gpkg_layers["F2"][gpkg_layers["F2"]["object"].isin(only["object"])]

    objects = pd.concat(tables, ignore_index=True)
    rows = []
    for s in SET_ORDER:
        d = objects[objects["set"] == s]
        rows.append(summarize(d, s, scene.pixel_area))
        if s != "Reference":
            tp = d["tp"].astype(bool)
            rows.append(summarize(d[tp], f"{s} TP", scene.pixel_area))
            rows.append(summarize(d[~tp], f"{s} FP", scene.pixel_area))
    summary = pd.DataFrame(rows)
    write_table(summary, args.out / "inventory", floatfmt=".3f")
    objects.to_csv(args.out / "objects.csv", index=False)
    gpkg = args.out / "inventory.gpkg"
    if gpkg.exists():
        gpkg.unlink()
    for name, g in gpkg_layers.items():
        if not g.empty:
            g.to_file(gpkg, layer=name, driver="GPKG")
    pd.set_option("display.width", 220)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nWritten {args.out}/inventory.csv/.md, objects.csv, inventory.gpkg")


if __name__ == "__main__":
    main()
