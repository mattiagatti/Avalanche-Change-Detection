#!/usr/bin/env python3
"""Full-scene evaluation: tiled inference, tile blending, τF1 / τF2, hit rates.

For every blending mode and every operating point the blended probability map
is thresholded (``prob >= τ``), closed with a 3 x 3 closing (one iteration)
and scored against the reference raster: precision, recall, F1, F2, IoU and
the polygon hit rate (a reference polygon of size 2-4 counts as detected when
at least 50 % of its area is predicted). The operating points are τF1 and τF2
from validation, plus, per blending mode, the thresholds that maximise F1 and
F2 of the closed map of the scene itself (``F1_oracle``, ``F2_oracle``): an
upper bound that shows what the transfer of the validation thresholds costs,
not an operating point. Hit rates are also computed on the
unclosed maps (``hit_unclosed`` columns), as in the earlier code, so earlier
tables can be checked.

With a terrain mask (``--min-slope``, ``--max-slope``, ``--water-mask``,
``--object-steep``; see ``utils/terrain_mask.py``) every point is scored twice,
as predicted and after the mask (column ``mask``), and the oracle thresholds of
the masked rows are searched on the masked maps.

Outputs in ``<rasters-dir>/<model-name>/<event>/``:

* ``metrics.csv`` / ``metrics.json``: one row per (mode, threshold); the JSON file also
  has the mapping time (tile inference, blending, threshold and closing);
* ``confusion.gpkg``: TP / FN / FP polygons, one layer per (mode, threshold);
* with ``--save-prob``: ``prob_<mode>.tif`` (float32, NaN outside the area);
* with ``--save-tif``: ``binary_<mode>_<thr>.tif`` (closed map, 0/1, 255 = no data)
  and ``confusion_<mode>_<thr>.tif`` (0 TN, 1 TP, 2 FN, 3 FP, 255 = no data);
  the masked maps add ``_mask-<mask>`` (e.g. ``binary_max_F2_mask-steep50-water.tif``).

Maps for the analyses (``scripts/analyses.sh``) and Fig. 6::

    python test_blending.py --model-ckpt exp/swinunet_128/best_model.pth \\
        --modes gaussian max --save-prob --save-tif
"""

import argparse
import json
import logging
import shutil
import timeit
from pathlib import Path

import pandas as pd

from models.build import model_choices
from utils.checkpoint import checkpoint_stats, checkpoint_thresholds, load_model, resolve_thresholds
from utils.encoding import AUX_CHOICES, INPUT_ENCODINGS
from utils.runtime import device_name, get_device
from utils.terrain_mask import TerrainMask, add_mask_args, load_terrain, mask_from_args
from utils.scene import (
    BLEND_MODES,
    HIT_SIZES,
    MIN_FRACTION_INSIDE,
    SceneRun,
    binary_map,
    confusion_map,
    confusion_to_gdf,
    fmt_hits,
    hit_rates,
    load_polygons,
    pixel_metrics,
    reference_polygons_path,
    scene_oracle,
    write_raster,
)
from utils.tiling import NODATA

DEFAULT_EVENT_PATH = Path("/home/jovyan/nfs/mgatti/datasets/Avalanches/AvalCD/Tromso_20241220/")
DEFAULT_RASTERS_DIR = Path("output/test_blending")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model-ckpt", type=Path, required=True, help="Checkpoint; its folder name names the outputs.")
    p.add_argument("--event-path", type=Path, nargs="+", default=[DEFAULT_EVENT_PATH],
                   help="Event folder(s) with the AvalCD rasters (default: Tromsø).")
    p.add_argument("--rasters-dir", type=Path, default=DEFAULT_RASTERS_DIR)
    p.add_argument("--modes", nargs="+", default=BLEND_MODES, choices=BLEND_MODES)
    p.add_argument("--thresholds", nargs="+", default=["F1", "F2"],
                   help="Operating points: F1, F2 (from the checkpoint) or numbers.")
    p.add_argument("--stride", type=int, default=None, help="Tile stride in pixels (default: half the patch).")
    p.add_argument("--nan-percent", type=float, default=0.8,
                   help="Keep a tile if fully inside the area or its no-data share is below this.")
    p.add_argument("--shapefile", type=Path, default=None,
                   help="Reference polygons with a 'size' field (default: <event>_GT.gpkg).")
    p.add_argument("--min-fraction-inside", type=float, default=MIN_FRACTION_INSIDE)
    p.add_argument("--no-morph", action="store_true", help="Do not close the binary maps.")
    p.add_argument("--save-prob", action="store_true", help="Write the blended probability GeoTIFFs.")
    p.add_argument("--save-tif", action="store_true", help="Write closed binary and confusion GeoTIFFs.")
    p.add_argument("--no-vector", action="store_true", help="Skip the confusion GeoPackage.")
    p.add_argument("--no-oracle", action="store_true",
                   help="Skip the oracle rows (F1_oracle, F2_oracle: thresholds maximising F1 / F2 of the closed "
                        "map on this scene itself, an upper bound).")
    p.add_argument("--save-oracle-maps", action="store_true", help="Also write rasters and layers of the oracle rows.")
    p.add_argument("--no-gt-copy", action="store_true", help="Do not copy the reference raster to the output.")
    p.add_argument("--stats-path", type=Path, default=None, help="Override the checkpoint's normalisation stats.")
    p.add_argument("--batch-size", type=int, default=32)
    # Overrides for checkpoints of the earlier code
    p.add_argument("--model", choices=model_choices(), default=None)
    p.add_argument("--patch-size", type=int, default=None)
    p.add_argument("--use-aux", action="store_true", default=None)
    p.add_argument("--aux", choices=list(AUX_CHOICES), default=None)
    p.add_argument("--input-encoding", choices=INPUT_ENCODINGS, default=None)
    p.add_argument("--loglevel", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    add_mask_args(p)
    return p.parse_args(argv)


def score_points(args, run, prob, mode, tm: TerrainMask, post, thresholds, polys, close, out_dir, gpkg):
    """Rows of one blending mode and mask: τF1, τF2 and the oracle thresholds."""
    final = post or (lambda b: b)
    suffix = f"_mask-{tm.slug}" if tm.active else ""
    points = [(name, thr, False) for name, thr in thresholds.items()]
    if not args.no_oracle:
        best, _ = scene_oracle(prob, run.gt, close=close, extra=list(thresholds.values()), post=post)
        points += [(f"{k}_oracle", t, True) for k, t in best.items()]
    rows = []
    for name, thr, is_oracle in points:
        binary = final(binary_map(prob, thr, close=close))
        m = pixel_metrics(run.gt, binary)
        row = {"event": run.event_path.name, "mode": mode, "mask": tm.label, "threshold": name, "tau": thr,
               "oracle": is_oracle, **m}
        if polys is not None:
            h = hit_rates(polys, binary, run.transform, HIT_SIZES, args.min_fraction_inside)
            h0 = hit_rates(polys, final(binary_map(prob, thr, close=None)), run.transform, HIT_SIZES,
                           args.min_fraction_inside)
            row.update({"hits": h["total"][0], "polygons": h["total"][1],
                        "hit_rate": h["total"][0] / max(h["total"][1], 1),
                        "hits_unclosed": h0["total"][0],
                        "hit_rate_unclosed": h0["total"][0] / max(h0["total"][1], 1)})
            for s in HIT_SIZES:
                row[f"hits_size{s}"], row[f"polygons_size{s}"] = h[s]
        rows.append(row)
        logging.info("%s | %-11s %s%s τ=%.4f  P %.4f R %.4f F1 %.4f F2 %.4f IoU %.4f  hit %s",
                     run.event_path.name, mode, name, f" [{tm.label}]" if tm.active else "", thr, m["precision"],
                     m["recall"], m["f1"], m["f2"], m["iou"], fmt_hits(h) if polys is not None else "n/a")
        if is_oracle and not args.save_oracle_maps:
            continue
        conf = confusion_map(run.gt, binary)
        if args.save_tif:
            write_raster(out_dir / f"binary_{mode}_{name}{suffix}.tif", binary, run.meta, nodata=NODATA, dtype="uint8")
            write_raster(out_dir / f"confusion_{mode}_{name}{suffix}.tif", conf, run.meta, nodata=NODATA,
                         dtype="uint8")
        if not args.no_vector:
            gdf = confusion_to_gdf(conf, run.transform, run.crs)
            if not gdf.empty:
                gdf.to_file(gpkg, layer=f"confusion_{mode}_{name}{suffix}", driver="GPKG")
    return rows


def evaluate_event(args, model, cfg, stats, thresholds, event_path: Path, device, threshold_source="",
                   tmask: TerrainMask = TerrainMask(), water=()):
    out_dir = args.rasters_dir / args.model_ckpt.parent.name / event_path.name
    out_dir.mkdir(parents=True, exist_ok=True)
    run = SceneRun(model, cfg, stats, event_path, device, stride=args.stride, nan_percent=args.nan_percent,
                   batch_size=args.batch_size)
    if run.gt is None:
        raise SystemExit(f"{event_path} has no *_GT.tif reference raster")
    if not args.no_gt_copy:
        gt_src = next(event_path.glob("*_GT.tif"))
        shutil.copy(gt_src, out_dir / "ground_truth.tif")
    poly_path = args.shapefile or reference_polygons_path(event_path)
    polys = load_polygons(poly_path, run.crs) if poly_path else None
    gpkg = out_dir / "confusion.gpkg"
    if gpkg.exists():
        gpkg.unlink()

    close = None if args.no_morph else (3, 1)
    masks, terrain = [TerrainMask()], None
    if tmask.active:
        terrain = load_terrain(event_path, run.meta, run.shape, tmask, water)
        masks.append(tmask)
    rows, seconds = [], {}
    for mode in args.modes:
        start = timeit.default_timer()
        prob = run.probability(mode)
        binary_map(prob, next(iter(thresholds.values())), close=close)
        seconds[mode] = round(run.inference_s + timeit.default_timer() - start, 3)
        if args.save_prob:
            write_raster(out_dir / f"prob_{mode}.tif", prob, run.meta, nodata=float("nan"), dtype="float32")
        for tm in masks:
            post = (lambda b, tm=tm: tm.apply(b, terrain)) if tm.active else None
            rows += score_points(args, run, prob, mode, tm, post, thresholds, polys, close, out_dir, gpkg)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "metrics.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps({
        "checkpoint": str(args.model_ckpt), "event": event_path.name, "thresholds": thresholds,
        "threshold_source": threshold_source, "closing": close,
        "terrain_mask": dict(tmask.describe(), water_tiles=[str(w) for w in water]) if tmask.active else None,
        "runtime": {"device": device_name(device), "area_km2": round(run.area_km2, 3), "tiles": len(run.valid_indices),
                    "seconds": seconds},
        "rows": rows}, indent=1))
    print(f"\n{event_path.name}  ({out_dir})")
    cols = (["mode"] + (["mask"] if tmask.active else []) + ["threshold", "tau", "recall", "precision", "f1", "f2",
            "iou"] + (["hit_rate", "hits", "polygons"] if polys is not None else []))
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if not args.no_oracle:
        print("*_oracle: thresholds maximising F1 / F2 of the closed map of this scene itself "
              "(upper bound, not an operating point)")
    return df


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.loglevel), format="%(levelname)s: %(message)s")
    device = get_device()
    overrides = dict(model=args.model, patch_size=args.patch_size, use_aux=args.use_aux, aux=args.aux,
                     input_encoding=args.input_encoding)
    model, cfg, ckpt = load_model(args.model_ckpt, device, overrides)
    stats = checkpoint_stats(ckpt, args.stats_path)
    available = checkpoint_thresholds(ckpt, args.model_ckpt)
    thresholds = resolve_thresholds(args.thresholds, available)
    tmask, water = mask_from_args(args)
    logging.info("Model %s, thresholds %s (%s)%s", cfg, thresholds, available["source"],
                 f", terrain mask {tmask.label}" if tmask.active else "")
    return [evaluate_event(args, model, cfg, stats, thresholds, Path(e), device, available["source"], tmask, water)
            for e in args.event_path]


if __name__ == "__main__":
    main()
