"""Full-scene inference and scoring.

One place for what ``test_blending.py``, ``infer.py``, the analyses
(``analysis/``) and the figure scripts (``figures/``) all need: tiled
inference over an event folder, blending, thresholding with the 3 x 3
closing, pixel metrics, polygon hit rates and GeoTIFF / GeoPackage output.
"""

from __future__ import annotations

import logging
import timeit
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.features import rasterize, shapes
from skimage.util.shape import view_as_windows
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from utils.morph import morph_close
from utils.thresholds import binarize, confusion_counts, metrics_from_counts, oracle_candidates, oracle_search
from utils.tiling import (
    NODATA,
    TiledInferenceDataset,
    build_region_mask,
    extract_patches_stack,
    find_layer,
    find_raster_paths,
    merge_patches,
    ordered_band_paths,
)

BLEND_MODES = ["none", "mean", "max", "min", "gaussian", "center_crop"]
CLASS_LABELS = {0: "TN", 1: "TP", 2: "FN", 3: "FP"}
HIT_SIZES = (2, 3, 4)          # EAWS size classes scored by the hit rate (size 1 excluded)
MIN_FRACTION_INSIDE = 0.5      # a polygon is detected when >= 50 % of it is predicted

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def event_name(event_path: Path) -> str:
    return Path(event_path).name


def read_layer(event_path: Path, key: str, dtype="float32") -> Tuple[np.ndarray, dict]:
    """Read ``<event>_<key>.tif`` (e.g. ``GT``, ``SLP``, ``DEM``) as an array plus profile."""
    path = find_layer(event_path, key)
    if path is None:
        raise FileNotFoundError(f"no *_{key}.tif in {event_path}")
    with rasterio.open(path) as src:
        arr = src.read(1).astype(dtype)
        prof = src.profile.copy()
        if np.issubdtype(np.dtype(dtype), np.floating) and src.nodata is not None and not np.isnan(src.nodata):
            arr[arr == src.nodata] = np.nan
    return arr, prof


def reference_polygons_path(event_path: Path) -> Optional[Path]:
    """The reference inventory of an event (``<event>_GT.gpkg``, else ``<event>.gpkg``)."""
    event_path = Path(event_path)
    for cand in (event_path / f"{event_path.name}_GT.gpkg", event_path / f"{event_path.name}.gpkg"):
        if cand.exists():
            return cand
    hits = sorted(event_path.glob("*.gpkg"))
    return hits[0] if hits else None


def load_polygons(path: Path, crs) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        raise ValueError(f"{path} has no CRS")
    gdf = gdf.to_crs(crs)
    gdf = gdf[gdf.geometry.notnull() & gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    return gdf.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
class SceneRun:
    """Tiled inference over one event folder; blend with :meth:`probability`."""

    def __init__(self, model, cfg: Dict, stats: Dict, event_path: Path, device,
                 stride: Optional[int] = None, nan_percent: float = 0.8, batch_size: int = 32,
                 with_gt: bool = True):
        self.event_path = Path(event_path)
        ps = int(cfg["patch_size"])
        self.patch_size = (ps, ps)
        self.stride = (stride or ps // 2,) * 2
        use_aux, aux = bool(cfg["use_aux"]), cfg["aux"]
        paths = find_raster_paths(self.event_path, use_aux=use_aux, aux=aux)
        ordered = ordered_band_paths(paths, use_aux, aux)
        self.region_mask = build_region_mask(ordered[:4])
        stacked, self.grid_shape, self.shape, self.meta = extract_patches_stack(
            ordered, self.patch_size, self.stride, self.region_mask)
        patches = stacked.reshape(-1, *stacked.shape[3:])
        region_patches = view_as_windows(self.region_mask, self.patch_size, self.stride).reshape(-1, *self.patch_size)
        self.gt = None
        if with_gt and find_layer(self.event_path, "GT") is not None:
            self.gt = read_layer(self.event_path, "GT", dtype="uint8")[0]
        ds = TiledInferenceDataset(patches, region_patches, stats, use_aux=use_aux, nan_percent=nan_percent,
                                   aux=aux, input_encoding=cfg["input_encoding"])
        self.valid_indices = ds.get_valid_indices()
        loader = DataLoader(Subset(ds, self.valid_indices), batch_size=batch_size, shuffle=False)
        outs = []
        model.eval()
        start = timeit.default_timer()
        with torch.no_grad():
            for batch in tqdm(loader, desc=f"Inference {self.event_path.name}", ncols=100):
                pre, post = batch["pre"].to(device), batch["post"].to(device)
                logits = model(pre, post, batch["aux"].to(device)) if use_aux else model(pre, post)
                outs.append(torch.sigmoid(logits).squeeze(1).float().cpu().numpy())
        self.inference_s = timeit.default_timer() - start  # loading the tiles and the forward passes
        self.patch_probs = outs
        log.info("%s: %d x %d tiles, %d used", self.event_path.name, *self.grid_shape, len(self.valid_indices))

    @property
    def transform(self):
        return self.meta["transform"]

    @property
    def crs(self):
        return self.meta["crs"]

    @property
    def area_km2(self) -> float:
        """Ground area of the region mapped."""
        return float(self.region_mask.sum()) * abs(self.transform.a * self.transform.e) / 1e6

    def probability(self, mode: str) -> np.ndarray:
        """Blended probability map; NaN where no tile covers the pixel."""
        full = merge_patches(self.patch_probs, self.grid_shape, self.patch_size, self.stride, self.shape,
                             self.valid_indices, mode=mode)
        return np.where(full == NODATA, np.nan, full).astype(np.float32)


# --------------------------------------------------------------------------- #
# Thresholding and scoring
# --------------------------------------------------------------------------- #
def binary_map(prob: np.ndarray, thr: float, close: Optional[Tuple[int, int]] = (3, 1)) -> np.ndarray:
    """Threshold (prob >= thr) and close; uint8 0/1 with NODATA where prob is NaN."""
    valid = np.isfinite(prob)
    b = np.zeros(prob.shape, np.uint8)
    b[valid] = binarize(prob[valid], thr)
    if close is not None:
        b = morph_close(b, kernel_size=close[0], iterations=close[1]).astype(np.uint8)
    b[~valid] = NODATA
    return b


def scene_oracle(prob: np.ndarray, gt: np.ndarray, close: Optional[Tuple[int, int]] = (3, 1),
                 extra: Sequence[float] = (), post: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                 ) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Thresholds maximising F1 and F2 of the final (closed) map of this scene, chosen on the scene itself.

    ``post`` is applied to the closed map before scoring (e.g. a terrain mask,
    ``utils/terrain_mask.py``). An upper bound for any single threshold on this
    scene, not an operating point. Returns ({"F1": τ, "F2": τ}, raw optima
    before the closing).
    """
    valid = np.isfinite(prob)
    cands, raw = oracle_candidates(prob[valid], gt[valid] == 1, extra=extra)
    raw = {"F1": raw[0], "F2": raw[1]}
    if close is None and post is None:
        return dict(raw), raw

    def count_fn(t):
        b = binary_map(prob, t, close=close)
        if post is not None:
            b = post(b)
        tp, fp, fn, _ = confusion_counts(b == 1, gt == 1, b != NODATA)
        return int(tp), int(fp), int(fn)

    found = oracle_search(count_fn, cands)
    return {k: v["threshold"] for k, v in found.items()}, raw


def confusion_map(gt: np.ndarray, binary: np.ndarray) -> np.ndarray:
    """0 = TN, 1 = TP, 2 = FN, 3 = FP, NODATA where the prediction is undefined."""
    valid = binary != NODATA
    g, p = gt == 1, binary == 1
    conf = np.full(gt.shape, NODATA, np.uint8)
    conf[valid & ~g & ~p] = 0
    conf[valid & g & p] = 1
    conf[valid & g & ~p] = 2
    conf[valid & ~g & p] = 3
    return conf


def pixel_metrics(gt: np.ndarray, binary: np.ndarray, extra_valid: Optional[np.ndarray] = None) -> Dict:
    valid = binary != NODATA
    if extra_valid is not None:
        valid &= extra_valid
    return metrics_from_counts(*confusion_counts(binary == 1, gt == 1, valid))


def polygon_fractions(polys: gpd.GeoDataFrame, pred: np.ndarray, transform, valid: np.ndarray) -> np.ndarray:
    """Share of each polygon's valid pixels predicted positive (all_touched=False)."""
    if polys.empty:
        return np.zeros(0)
    ids = rasterize([(g, i + 1) for i, g in enumerate(polys.geometry)], out_shape=pred.shape,
                    transform=transform, fill=0, dtype="int32", all_touched=False)
    n = len(polys)
    tot = np.bincount(ids[valid].ravel(), minlength=n + 1)[1:]
    pos = np.bincount(ids[valid & pred].ravel(), minlength=n + 1)[1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tot > 0, pos / np.maximum(tot, 1), 0.0)


def hit_rates(polys: gpd.GeoDataFrame, binary: np.ndarray, transform, sizes: Sequence[int] = HIT_SIZES,
              min_fraction: float = MIN_FRACTION_INSIDE, size_field: str = "size") -> Dict:
    """Polygon hit rate by size class: {size: (hits, total)} and 'total'."""
    sz = pd.to_numeric(polys[size_field], errors="coerce") if size_field in polys else pd.Series(np.nan, index=polys.index)
    keep = sz.isin(list(sizes)).to_numpy()
    sub = polys[keep].reset_index(drop=True)
    sub_sizes = sz[keep].astype(int).to_numpy()
    frac = polygon_fractions(sub, binary == 1, transform, binary != NODATA)
    hit = frac >= min_fraction
    out = {int(s): (int((hit & (sub_sizes == s)).sum()), int((sub_sizes == s).sum())) for s in sizes}
    out["total"] = (int(hit.sum()), int(len(sub)))
    return out


def fmt_hits(h: Dict) -> str:
    hits, tot = h["total"]
    return f"{100 * hits / tot:.2f}% ({hits}/{tot})" if tot else "n/a"


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def write_raster(path: Path, arr: np.ndarray, meta: dict, nodata=None, dtype=None,
                 tags: Optional[Dict[str, str]] = None) -> None:
    prof = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                dtype=dtype or arr.dtype.name, crs=meta["crs"], transform=meta["transform"],
                nodata=nodata, compress="LZW", tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype(prof["dtype"]), 1)
        if tags:
            dst.update_tags(**tags)


def vectorize(mask: np.ndarray, transform, crs, connectivity: int = 8) -> gpd.GeoDataFrame:
    """Polygons of the True pixels of ``mask`` (one feature per connected component)."""
    from shapely.geometry import shape
    geoms = [shape(g) for g, v in shapes(mask.astype(np.uint8), mask=mask.astype(bool),
                                         transform=transform, connectivity=connectivity) if v == 1]
    return gpd.GeoDataFrame(geometry=geoms, crs=crs)


def confusion_to_gdf(conf: np.ndarray, transform, crs) -> gpd.GeoDataFrame:
    """TP / FN / FP polygons (TN dropped), dissolved per class."""
    from shapely.geometry import shape
    keep = np.isin(conf, (1, 2, 3))
    recs = [{"geometry": shape(g), "class": int(v)} for g, v in shapes(conf, mask=keep, transform=transform,
                                                                      connectivity=4)]
    if not recs:
        return gpd.GeoDataFrame(geometry=[], crs=crs)
    gdf = gpd.GeoDataFrame(recs, crs=crs).dissolve(by="class", as_index=False)
    gdf["label"] = gdf["class"].map(CLASS_LABELS)
    return gdf
