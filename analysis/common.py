"""Helpers shared by the analyses and the figure scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize

from utils.scene import load_polygons, read_layer, reference_polygons_path
from utils.terrain_mask import EIGHT, components, expand_paths, on_grid  # noqa: F401 (used by the analyses)
from utils.tiling import NODATA

# Default maps of the paper's full-scene results (Table 8, Fig. 6)
DEFAULT_MAPS = ["gaussian:F1", "max:F2"]
MAP_LABELS = {"gaussian:F1": "F1-opt, Gaussian", "max:F2": "F2-opt, max"}

WORLDCOVER_TREES = 10
WORLDCOVER_WATER = 80


class Scene:
    """Reference raster, polygons and terrain of one event on the SAR grid."""

    def __init__(self, event_path: Path):
        self.event_path = Path(event_path)
        self.gt, prof = read_layer(self.event_path, "GT", dtype="uint8")
        self.transform, self.crs = prof["transform"], prof["crs"]
        self.shape = self.gt.shape
        self.meta = {"transform": self.transform, "crs": self.crs}
        self.pixel_size = abs(self.transform.a)
        self.pixel_area = abs(self.transform.a * self.transform.e)
        self._layers = {}
        p = reference_polygons_path(self.event_path)
        self.polygons = load_polygons(p, self.crs) if p else gpd.GeoDataFrame(geometry=[], crs=self.crs)

    def layer(self, key: str) -> np.ndarray:
        """Float layer on the SAR grid: SLP, DEM, ASP, LIA, preVH, ..."""
        if key not in self._layers:
            self._layers[key] = read_layer(self.event_path, key)[0]
        return self._layers[key]

    def external(self, paths: Sequence[Path], resampling=Resampling.nearest, dtype="float32", fill=np.nan) -> np.ndarray:
        """Mosaic of external rasters (any CRS) reprojected onto the SAR grid."""
        return on_grid(paths, self.shape, self.transform, self.crs, resampling=resampling, dtype=dtype, fill=fill)

    def polygon_ids(self, polys: Optional[gpd.GeoDataFrame] = None) -> np.ndarray:
        polys = self.polygons if polys is None else polys
        if polys.empty:
            return np.zeros(self.shape, np.int32)
        return rasterize([(g, i + 1) for i, g in enumerate(polys.geometry)], out_shape=self.shape,
                         transform=self.transform, fill=0, dtype="int32", all_touched=False)


def load_binary(run_dir: Path, spec: str) -> np.ndarray:
    """Closed binary map written by ``test_blending.py --save-tif`` (spec ``mode:threshold``)."""
    mode, thr = spec.split(":")
    path = Path(run_dir) / f"binary_{mode}_{thr}.tif"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run test_blending.py --save-tif --modes {mode} first")
    with rasterio.open(path) as src:
        return src.read(1)


def circular_mean_deg(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    th = np.deg2rad(a)
    return float(np.rad2deg(np.arctan2(np.sin(th).mean(), np.cos(th).mean())) % 360)


def aspect_class(deg: float) -> str:
    if not np.isfinite(deg):
        return "flat"
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((deg + 22.5) % 360) // 45)]


def write_table(df: pd.DataFrame, out_base: Path, floatfmt: str = ".4f") -> None:
    """``<out_base>.csv`` and ``<out_base>.md``."""
    out_base.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_base.with_suffix(".csv"), index=False)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(format(v, floatfmt) if isinstance(v, (float, np.floating)) and np.isfinite(v) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    out_base.with_suffix(".md").write_text("\n".join(lines) + "\n")


def dump_json(obj, path: Path) -> None:
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    path.write_text(json.dumps(obj, indent=1, default=conv))


def valid_area(binary: np.ndarray) -> np.ndarray:
    return binary != NODATA
