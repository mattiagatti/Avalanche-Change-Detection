"""Terrain and water masks applied after inference.

The final model sees SAR only. Terrain enters afterwards, as a constraint on
where an avalanche deposit can lie: each mask removes detections (sets them to
0) from the closed binary map, and no-data pixels stay no-data. The masks, with
their label (used by ``analysis/terrain_masks.py``) and the option of
``infer.py``, ``test_blending.py`` and ``analysis/sar_baseline.py``:

* ``slope<X`` (``--min-slope X``): pixels on ground flatter than X degrees
  (valley floors, frozen lakes);
* ``slope>X`` (``--max-slope X``): pixels on ground steeper than X degrees, where
  snow does not stay, deposits do not rest and slopes facing the sensor are
  strongly foreshortened;
* ``water`` (``--water-mask``): pixels on the Copernicus GLO-30 Water Body Mask
  (any class > 0; tiles from ``analysis/fetch_external.py --layers wbm``);
* ``object>=X`` (``--object-steep X``): whole objects (8-connected) without steep
  ground. An object is kept when at least ``min_steep_px`` pixels with slope >= X
  lie in it or within ``uphill_radius`` metres of it on ground higher than its
  median elevation. Deposits lie below steep release terrain, so isolated
  detections on valley floors and lakes go, while runouts that stop on flat
  ground below a slope are kept, which ``slope<X`` would cut.

Labels combine with ``+`` (e.g. ``slope>50+water+object>=25``). The object rule
looks at the map as predicted and the pixel masks at single pixels, so the
order does not matter. Slope comes from ``<event>_SLP.tif`` and elevation from
``<event>_DEM.tif`` (on the SAR grid in AvalCD; other grids are resampled
bilinearly). A pixel with no slope value counts as flat.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy import ndimage

from utils.tiling import find_layer

EIGHT = np.ones((3, 3), bool)  # 8-connectivity for connected components
WBM_PATTERNS = ("*WBM*.tif",)
DEFAULT_UPHILL_RADIUS = 500.0  # m
DEFAULT_MIN_STEEP_PX = 3

_TERMS = {"slope<": "min_slope", "slope>": "max_slope", "object>=": "object_steep"}


# --------------------------------------------------------------------------- #
# Layers
# --------------------------------------------------------------------------- #
def components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """8-connected components (labels, count)."""
    return ndimage.label(mask, structure=EIGHT)


def expand_paths(items: Optional[Iterable[str]], patterns: Sequence[str] = ("*.tif",)) -> List[Path]:
    """Files given directly or found in the given folders."""
    out: List[Path] = []
    for it in items or []:
        p = Path(it)
        if p.is_dir():
            for pat in patterns:
                out += sorted(p.glob(pat))
        elif p.exists():
            out.append(p)
    return out


def on_grid(paths: Sequence[Path], shape, transform, crs, resampling=Resampling.nearest, dtype="float32",
            fill=np.nan) -> np.ndarray:
    """Mosaic of rasters (any CRS) reprojected onto a grid; ``fill`` where none covers."""
    out = np.full(shape, fill, dtype=dtype)
    for path in paths:
        with rasterio.open(path) as src:
            tmp = np.full(shape, fill, dtype=dtype)
            reproject(source=rasterio.band(src, 1), destination=tmp, dst_transform=transform, dst_crs=crs,
                      resampling=resampling, dst_nodata=fill)
        take = np.isfinite(tmp) if np.issubdtype(np.dtype(dtype), np.floating) else tmp != fill
        out[take] = tmp[take]
    return out


def layer_on_grid(event_path: Path, key: str, shape, transform, crs) -> np.ndarray:
    """``<event>_<key>.tif`` on the given grid (read as is when it already matches)."""
    path = find_layer(event_path, key)
    if path is None:
        raise FileNotFoundError(f"no *_{key}.tif in {event_path}: the terrain mask needs it")
    with rasterio.open(path) as src:
        if src.shape == tuple(shape) and src.crs == crs and src.transform.almost_equals(transform):
            arr = src.read(1).astype(np.float32)
            if src.nodata is not None and not np.isnan(src.nodata):
                arr[arr == src.nodata] = np.nan
            return arr
    return on_grid([path], shape, transform, crs, resampling=Resampling.bilinear)


@dataclass
class TerrainLayers:
    """Terrain of one scene on its SAR grid."""

    pixel_size: float                    # m
    slope: Optional[np.ndarray] = None   # degrees
    dem: Optional[np.ndarray] = None     # m
    water: Optional[np.ndarray] = None   # bool

    def get(self, name: str) -> np.ndarray:
        arr = getattr(self, name)
        if arr is None:
            raise ValueError(f"this terrain mask needs the {name} layer")
        return arr


# --------------------------------------------------------------------------- #
# Masks
# --------------------------------------------------------------------------- #
def object_keep(pred: np.ndarray, slope: np.ndarray, dem: np.ndarray, theta: float, radius_px: int,
                min_steep: int = DEFAULT_MIN_STEEP_PX) -> np.ndarray:
    """True on predicted pixels whose object has steep ground (slope >= theta) in or uphill of it."""
    pred = np.asarray(pred, bool)
    lab, n = components(pred)
    if n == 0:
        return np.zeros(pred.shape, bool)
    steep = np.nan_to_num(slope, nan=0.0) >= theta
    keep = np.zeros(n + 1, bool)
    keep[1:] = np.asarray(ndimage.sum(steep, lab, index=np.arange(1, n + 1))) >= min_steep
    z = np.nan_to_num(np.asarray(dem, np.float32), nan=-np.inf)
    h, w = pred.shape
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None or keep[i]:
            continue
        y0, y1 = max(sl[0].start - radius_px, 0), min(sl[0].stop + radius_px, h)
        x0, x1 = max(sl[1].start - radius_px, 0), min(sl[1].stop + radius_px, w)
        obj = lab[y0:y1, x0:x1] == i
        zw = z[y0:y1, x0:x1]
        zin = zw[obj]
        zin = zin[np.isfinite(zin)]
        zmed = np.median(zin) if zin.size else -np.inf
        near = ndimage.distance_transform_edt(~obj) <= radius_px  # the object dilated by a disk
        keep[i] = (steep[y0:y1, x0:x1] & near & (obj | (zw > zmed))).sum() >= min_steep
    return keep[lab] & pred


@dataclass(frozen=True)
class TerrainMask:
    """A combination of the masks above; the default removes nothing."""

    min_slope: Optional[float] = None
    max_slope: Optional[float] = None
    water: bool = False
    object_steep: Optional[float] = None
    uphill_radius: float = DEFAULT_UPHILL_RADIUS
    min_steep_px: int = DEFAULT_MIN_STEEP_PX

    def __post_init__(self):
        for v in (self.min_slope, self.max_slope, self.object_steep):
            if v is not None and not 0 <= v <= 90:
                raise ValueError(f"slope limits are degrees in [0, 90], got {v:g}")
        if self.min_slope is not None and self.max_slope is not None and self.min_slope >= self.max_slope:
            raise ValueError(f"the flat limit ({self.min_slope:g}) must be below the steep limit ({self.max_slope:g})")

    @property
    def active(self) -> bool:
        return self.water or any(v is not None for v in (self.min_slope, self.max_slope, self.object_steep))

    @property
    def label(self) -> str:
        """``slope<10+slope>50+water+object>=25``, or ``none``."""
        parts = [f"slope<{self.min_slope:g}"] if self.min_slope is not None else []
        parts += [f"slope>{self.max_slope:g}"] if self.max_slope is not None else []
        parts += ["water"] if self.water else []
        parts += [f"object>={self.object_steep:g}"] if self.object_steep is not None else []
        return "+".join(parts) or "none"

    @property
    def slug(self) -> str:
        """The label as a file-name part: ``flat10-steep50-water-object25``."""
        parts = [f"flat{self.min_slope:g}"] if self.min_slope is not None else []
        parts += [f"steep{self.max_slope:g}"] if self.max_slope is not None else []
        parts += ["water"] if self.water else []
        parts += [f"object{self.object_steep:g}"] if self.object_steep is not None else []
        return "-".join(parts) or "none"

    @classmethod
    def parse(cls, label: str, **kwargs) -> "TerrainMask":
        """A mask from its label (terms in any order); ``none`` removes nothing."""
        fields: Dict[str, object] = {}
        if label.strip() not in ("", "none"):
            for term in label.split("+"):
                term = term.strip()
                key, value = ("water", True) if term == "water" else (None, None)
                if key is None:
                    m = re.fullmatch(r"(slope<|slope>|object>=)(\d+(?:\.\d+)?)", term)
                    if not m:
                        raise ValueError(f"unknown mask term {term!r} in {label!r}: use slope<X, slope>X, water "
                                         f"or object>=X")
                    key, value = _TERMS[m.group(1)], float(m.group(2))
                if key in fields:
                    raise ValueError(f"{term!r} repeats a term of {label!r}")
                fields[key] = value
        return cls(**fields, **kwargs)

    def needs(self) -> Set[str]:
        """Layers this mask reads: slope, dem, water."""
        out = set()
        if any(v is not None for v in (self.min_slope, self.max_slope, self.object_steep)):
            out.add("slope")
        if self.object_steep is not None:
            out.add("dem")
        if self.water:
            out.add("water")
        return out

    def describe(self) -> Dict:
        d = {"label": self.label, "min_slope": self.min_slope, "max_slope": self.max_slope, "water": self.water,
             "object_steep": self.object_steep}
        if self.object_steep is not None:
            d.update(uphill_radius_m=self.uphill_radius, min_steep_px=self.min_steep_px)
        return d

    def removal(self, binary: np.ndarray, layers: TerrainLayers) -> np.ndarray:
        """Predicted pixels (``binary == 1``) that this mask removes."""
        pred = binary == 1
        remove = np.zeros(binary.shape, bool)
        if not self.active or not pred.any():
            return remove
        slope = np.nan_to_num(layers.get("slope"), nan=0.0) if "slope" in self.needs() else None
        if self.object_steep is not None:
            radius_px = max(int(round(self.uphill_radius / layers.pixel_size)), 1)
            remove |= pred & ~object_keep(pred, slope, layers.get("dem"), self.object_steep, radius_px,
                                          self.min_steep_px)
        if self.min_slope is not None:
            remove |= pred & (slope < self.min_slope)
        if self.max_slope is not None:
            remove |= pred & (slope > self.max_slope)
        if self.water:
            remove |= pred & layers.get("water")
        return remove

    def apply(self, binary: np.ndarray, layers: TerrainLayers) -> np.ndarray:
        """The binary map without the removed detections (same dtype, no-data kept)."""
        if not self.active:
            return binary
        out = binary.copy()
        out[self.removal(binary, layers)] = 0
        return out


def load_terrain(event_path: Path, meta: Dict, shape, mask: TerrainMask,
                 water_paths: Sequence[Path] = ()) -> TerrainLayers:
    """The layers ``mask`` needs, on the grid of ``meta`` (``transform``, ``crs``) and ``shape``."""
    transform, crs = meta["transform"], meta["crs"]
    needs = mask.needs()
    if "dem" in needs and crs is not None and crs.is_geographic:
        raise ValueError("the object rule needs a projected grid in metres")
    layers = TerrainLayers(pixel_size=abs(transform.a))
    if "slope" in needs:
        layers.slope = layer_on_grid(event_path, "SLP", shape, transform, crs)
    if "dem" in needs:
        layers.dem = layer_on_grid(event_path, "DEM", shape, transform, crs)
    if "water" in needs:
        if not water_paths:
            raise ValueError("the water mask needs Copernicus GLO-30 WBM tiles (--water-mask)")
        layers.water = np.nan_to_num(on_grid(water_paths, shape, transform, crs), nan=0.0) > 0
    return layers


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def add_mask_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group(
        "terrain masks", "Remove detections after thresholding and closing (utils/terrain_mask.py). "
                         "The label of each mask in the tables is in brackets.")
    g.add_argument("--min-slope", type=float, default=None, metavar="DEG",
                   help="Remove detections on ground flatter than DEG ['slope<DEG'].")
    g.add_argument("--max-slope", type=float, default=None, metavar="DEG",
                   help="Remove detections on ground steeper than DEG ['slope>DEG'].")
    g.add_argument("--water-mask", nargs="+", default=None, metavar="PATH",
                   help="Copernicus GLO-30 Water Body Mask tiles, or folders with *WBM*.tif: remove detections "
                        "on water ['water'].")
    g.add_argument("--object-steep", type=float, default=None, metavar="DEG",
                   help="Remove detected objects with no slope >= DEG in them or uphill of them within "
                        "--uphill-radius ['object>=DEG'].")
    g.add_argument("--uphill-radius", type=float, default=DEFAULT_UPHILL_RADIUS, metavar="M",
                   help="Search radius of --object-steep (default: %(default)g m).")
    g.add_argument("--min-steep-px", type=int, default=DEFAULT_MIN_STEEP_PX, metavar="N",
                   help="Steep pixels --object-steep needs (default: %(default)d).")


def mask_from_args(args) -> Tuple[TerrainMask, List[Path]]:
    """The mask of the options of :func:`add_mask_args`, and the water tiles."""
    water = expand_paths(args.water_mask, WBM_PATTERNS)
    if args.water_mask and not water:
        raise SystemExit(f"--water-mask: no *WBM*.tif in {' '.join(args.water_mask)}")
    try:
        mask = TerrainMask(min_slope=args.min_slope, max_slope=args.max_slope, water=bool(water),
                           object_steep=args.object_steep, uphill_radius=args.uphill_radius,
                           min_steep_px=args.min_steep_px)
    except ValueError as e:
        raise SystemExit(str(e))
    return mask, water
