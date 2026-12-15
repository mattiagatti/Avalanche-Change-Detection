#!/usr/bin/env python3
"""Terrain and water masks applied after inference: what each one gains and costs.

How many false positives does terrain remove when it is used as a
post-processing constraint, and how many true positives does it cost?

The masks of ``utils/terrain_mask.py``, applied to the closed binary maps
written by ``test_blending.py --save-tif`` (default: F1-opt Gaussian and
F2-opt max):

* ``slope<5`` / ``slope<10``: pixels on slopes below 5 or 10 degrees are removed
  (slope from ``<event>_SLP.tif`` on the SAR grid).
* ``slope>45`` / ``slope>50``: pixels on slopes above 45 or 50 degrees are
  removed: deposits do not rest there, and slopes that steep facing the sensor
  are strongly foreshortened. The limits are fixed in advance, not chosen on the
  test scene; the 30 m DEM flattens steep faces, so few pixels exceed them.
* ``water``: pixels on the Copernicus GLO-30 Water Body Mask (any class > 0)
  are removed (tiles fetched with ``analysis/fetch_external.py --layers wbm``).
* ``object>=θ``: a predicted object (8-connected component) is removed only if
  neither it nor its uphill surroundings contain steep ground: the object is
  kept when at least ``--min-steep-px`` pixels with slope >= θ lie in the object
  or within ``--uphill-radius`` metres of it on ground higher than the
  object's median elevation. Runouts that stop on flat ground below a steep
  slope are kept, which a pixel mask would cut (deposits accumulate where the
  slope decreases).
* combinations: ``water+object>=θ``, and ``slope>50+water+object>=25``, every
  constraint at once with the milder limits.

``--masks`` takes any other set of labels (terms joined by ``+``). The same
masks are options of ``infer.py`` and ``test_blending.py`` (``--min-slope``,
``--max-slope``, ``--water-mask``, ``--object-steep``).

Reported per map and mask: precision, recall, F1, F2, IoU, hit rate
(sizes 2-4), removed false-positive pixels and objects, lost true-positive
pixels and lost hits.

Example::

    python analysis/terrain_masks.py \\
        --run-dir output/test_blending/swinunet_128/Tromso_20241220 \\
        --event-path /path/to/AvalCD/Tromso_20241220 --wbm external --out results/terrain_masks
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.common import (  # noqa: E402
    DEFAULT_MAPS,
    MAP_LABELS,
    Scene,
    components,
    expand_paths,
    load_binary,
    write_table,
)
from utils.scene import HIT_SIZES, hit_rates, pixel_metrics  # noqa: E402
from utils.terrain_mask import (  # noqa: E402
    DEFAULT_MIN_STEEP_PX,
    DEFAULT_UPHILL_RADIUS,
    WBM_PATTERNS,
    TerrainLayers,
    TerrainMask,
)

DEFAULT_MASKS = ["slope<5", "slope<10", "slope>45", "slope>50", "water", "object>=25", "object>=30",
                 "water+object>=25", "water+object>=30", "slope>50+water+object>=25"]


def summarize(scene: Scene, base: np.ndarray, masked: np.ndarray, name: str, spec: str):
    m = pixel_metrics(scene.gt, masked)
    h = hit_rates(scene.polygons, masked, scene.transform, HIT_SIZES)
    h0 = hit_rates(scene.polygons, base, scene.transform, HIT_SIZES)
    gt = scene.gt == 1
    b, k = base == 1, masked == 1
    removed = b & ~k
    # predicted objects of the base map with no reference pixel, removed entirely
    lab, n = components(b)
    fp_obj = np.ones(n + 1, bool)
    fp_obj[np.unique(lab[b & gt])] = False
    gone = np.ones(n + 1, bool)
    gone[np.unique(lab[k])] = False
    fp_obj[0] = gone[0] = False
    return {
        "map": MAP_LABELS.get(spec, spec), "mask": name,
        "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "f2": m["f2"], "iou": m["iou"],
        "hit_rate": h["total"][0] / max(h["total"][1], 1), "hits": h["total"][0], "polygons": h["total"][1],
        "fp_px_removed": int((removed & ~gt).sum()), "fp_px_before": int((b & ~gt).sum()),
        "fp_objects_removed": int((fp_obj & gone).sum()), "fp_objects_before": int(fp_obj.sum()),
        "tp_px_lost": int((removed & gt).sum()), "tp_px_before": int((b & gt).sum()),
        "hits_lost": h0["total"][0] - h["total"][0],
        "area_removed_km2": float(removed.sum() * scene.pixel_area / 1e6),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True, help="test_blending.py output folder of the event.")
    ap.add_argument("--event-path", type=Path, required=True, help="AvalCD event folder (GT, SLP, DEM).")
    ap.add_argument("--maps", nargs="+", default=DEFAULT_MAPS, help="mode:threshold pairs.")
    ap.add_argument("--wbm", nargs="*", default=None, help="Copernicus WBM tiles or folders (optional).")
    ap.add_argument("--masks", nargs="+", default=DEFAULT_MASKS,
                    help="Mask labels: slope<X, slope>X, water, object>=X, joined by '+' (quote them in the shell).")
    ap.add_argument("--uphill-radius", type=float, default=DEFAULT_UPHILL_RADIUS,
                    help="Search radius uphill of an object (m).")
    ap.add_argument("--min-steep-px", type=int, default=DEFAULT_MIN_STEEP_PX)
    ap.add_argument("--out", type=Path, default=Path("results/terrain_masks"))
    args = ap.parse_args(argv)

    try:
        masks = [TerrainMask.parse(m, uphill_radius=args.uphill_radius, min_steep_px=args.min_steep_px)
                 for m in args.masks]
    except ValueError as e:
        raise SystemExit(f"--masks: {e}")
    scene = Scene(args.event_path)
    layers = TerrainLayers(pixel_size=scene.pixel_size, slope=scene.layer("SLP"))
    if any("dem" in m.needs() for m in masks):
        layers.dem = scene.layer("DEM")
    wbm = expand_paths(args.wbm, patterns=WBM_PATTERNS)
    if wbm:
        layers.water = np.nan_to_num(scene.external(wbm), nan=0.0) > 0
        print(f"Water body mask: {layers.water.sum()} pixels of the scene ({len(wbm)} tile(s))")
    elif any(m.water for m in masks):
        print("No WBM tiles given (--wbm): the water masks are skipped")
        masks = [m for m in masks if not m.water]

    rows = []
    for spec in args.maps:
        base = load_binary(args.run_dir, spec)
        rows.append(summarize(scene, base, base, "none", spec))
        for m in masks:
            rows.append(summarize(scene, base, m.apply(base, layers), m.label, spec))
    df = pd.DataFrame(rows)
    write_table(df, args.out / "terrain_masks")
    pd.set_option("display.width", 200)
    print(df[["map", "mask", "precision", "recall", "f1", "f2", "iou", "hit_rate", "fp_px_removed",
              "fp_objects_removed", "tp_px_lost", "hits_lost"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nWritten {args.out / 'terrain_masks'}.csv/.md  (object rule: radius {args.uphill_radius:g} m, "
          f"min {args.min_steep_px} steep px)")


if __name__ == "__main__":
    main()
