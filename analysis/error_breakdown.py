#!/usr/bin/env python3
"""Where the errors are: boundary versus isolated, and isolated false positives by terrain.

For each map (default: F1-opt Gaussian and F2-opt max, closed binaries from
``test_blending.py --save-tif``):

* False-positive pixels within ``--boundary-px`` pixels of a reference
  polygon are *boundary* errors (outline disagreement); the others are
  *isolated* (a false alarm with no avalanche next to it).
* False-negative pixels inside reference polygons that are detected (>= 50 %
  of the polygon predicted) are *boundary* errors; those in polygons that are
  missed are *missed avalanches*. Size-1 polygons are not scored by the hit
  rate and are reported apart.
* Isolated false positives are grouped into objects (8-connected) and each
  object gets one terrain class, checked in this order:
  ``water`` (>= 50 % on the Copernicus Water Body Mask),
  ``flat`` (median slope < ``--flat-deg``),
  ``forest`` (>= 50 % ESA WorldCover tree cover),
  ``steep`` (everything else). Refreeze and wind effects on open steep slopes
  cannot be separated without snow data and stay in ``steep``.

Example::

    python analysis/error_breakdown.py \\
        --run-dir output/test_blending/swinunet_128/Tromso_20241220 \\
        --event-path /path/to/AvalCD/Tromso_20241220 \\
        --wbm external --worldcover external --out results/error_breakdown
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.common import (  # noqa: E402
    DEFAULT_MAPS,
    MAP_LABELS,
    WORLDCOVER_TREES,
    Scene,
    components,
    expand_paths,
    load_binary,
    write_table,
)
from utils.scene import HIT_SIZES, MIN_FRACTION_INSIDE, polygon_fractions  # noqa: E402
from utils.tiling import NODATA  # noqa: E402

CLASSES = ["water", "flat", "forest", "steep"]


def breakdown(scene: Scene, binary: np.ndarray, spec: str, water, trees, boundary_px: int, flat_deg: float):
    valid = binary != NODATA
    pred, gt = (binary == 1) & valid, (scene.gt == 1) & valid
    fp, fn = pred & ~gt, gt & ~pred

    dist = ndimage.distance_transform_edt(~(scene.gt == 1))
    fp_boundary = fp & (dist <= boundary_px)
    fp_isolated = fp & ~fp_boundary

    ids = scene.polygon_ids()
    sizes = pd.to_numeric(scene.polygons.get("size"), errors="coerce").to_numpy() if not scene.polygons.empty else np.zeros(0)
    frac = polygon_fractions(scene.polygons, pred, scene.transform, valid)
    scored = np.isin(sizes, HIT_SIZES)
    hit = (frac >= MIN_FRACTION_INSIDE) & scored
    poly_of = ids - 1
    in_poly = ids > 0
    fn_in_hit = fn & in_poly & hit[np.clip(poly_of, 0, None)]
    fn_in_missed = fn & in_poly & scored[np.clip(poly_of, 0, None)] & ~hit[np.clip(poly_of, 0, None)]
    fn_unscored = fn & in_poly & ~scored[np.clip(poly_of, 0, None)]
    fn_outside = fn & ~in_poly  # rasterisation edge effects (GT pixel not under any polygon)

    n_fp, n_fn = max(int(fp.sum()), 1), max(int(fn.sum()), 1)
    row = {
        "map": MAP_LABELS.get(spec, spec),
        "fp_px": int(fp.sum()),
        "fp_boundary_px": int(fp_boundary.sum()), "fp_boundary_share": fp_boundary.sum() / n_fp,
        "fp_isolated_px": int(fp_isolated.sum()), "fp_isolated_share": fp_isolated.sum() / n_fp,
        "fn_px": int(fn.sum()),
        "fn_in_detected_px": int(fn_in_hit.sum()), "fn_in_detected_share": fn_in_hit.sum() / n_fn,
        "fn_in_missed_px": int(fn_in_missed.sum()), "fn_in_missed_share": fn_in_missed.sum() / n_fn,
        "fn_size1_px": int(fn_unscored.sum()), "fn_other_px": int(fn_outside.sum()),
        "missed_polygons": int((scored & ~hit).sum()), "scored_polygons": int(scored.sum()),
    }

    # terrain class of the isolated false-positive objects
    lab, n = components(fp_isolated)
    slope = scene.layer("SLP")
    objs = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        m = lab[sl] == i
        cls = "steep"
        if water is not None and water[sl][m].mean() >= 0.5:
            cls = "water"
        elif np.nanmedian(slope[sl][m]) < flat_deg:
            cls = "flat"
        elif trees is not None and trees[sl][m].mean() >= 0.5:
            cls = "forest"
        objs.append({"map": row["map"], "object": i, "class": cls, "pixels": int(m.sum()),
                     "median_slope": float(np.nanmedian(slope[sl][m]))})
    obj_df = pd.DataFrame(objs, columns=["map", "object", "class", "pixels", "median_slope"])
    cls_rows = []
    for c in CLASSES:
        sub = obj_df[obj_df["class"] == c]
        cls_rows.append({"map": row["map"], "class": c, "objects": len(sub), "pixels": int(sub["pixels"].sum()),
                         "pixel_share": sub["pixels"].sum() / max(int(fp_isolated.sum()), 1),
                         "area_km2": sub["pixels"].sum() * scene.pixel_area / 1e6})
    if water is None:
        cls_rows[0]["objects"] = "n/a (no WBM)"
    if trees is None:
        cls_rows[2]["objects"] = "n/a (no WorldCover)"
    return row, pd.DataFrame(cls_rows), obj_df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--event-path", type=Path, required=True)
    ap.add_argument("--maps", nargs="+", default=DEFAULT_MAPS)
    ap.add_argument("--wbm", nargs="*", default=None, help="Copernicus WBM tiles or folders.")
    ap.add_argument("--worldcover", nargs="*", default=None, help="ESA WorldCover tiles or folders.")
    ap.add_argument("--boundary-px", type=int, default=2, help="FP within this distance of a polygon = boundary.")
    ap.add_argument("--flat-deg", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=Path("results/error_breakdown"))
    args = ap.parse_args(argv)

    scene = Scene(args.event_path)
    wbm = expand_paths(args.wbm, patterns=("*WBM*.tif",))
    wc = expand_paths(args.worldcover, patterns=("*WorldCover*.tif",))
    water = np.nan_to_num(scene.external(wbm), nan=0) > 0 if wbm else None
    trees = np.nan_to_num(scene.external(wc), nan=0) == WORLDCOVER_TREES if wc else None

    rows, cls, objs = [], [], []
    for spec in args.maps:
        r, c, o = breakdown(scene, load_binary(args.run_dir, spec), spec, water, trees, args.boundary_px, args.flat_deg)
        rows.append(r); cls.append(c); objs.append(o)
    df = pd.DataFrame(rows)
    cdf = pd.concat(cls, ignore_index=True)
    write_table(df, args.out / "boundary_vs_isolated")
    write_table(cdf, args.out / "isolated_fp_by_terrain")
    pd.concat(objs, ignore_index=True).to_csv(args.out / "isolated_fp_objects.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()
    print(cdf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
