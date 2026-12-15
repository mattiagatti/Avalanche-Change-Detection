#!/usr/bin/env python3
"""Map avalanches over one event folder with a trained checkpoint.

Writes ``<event>.tif`` (closed binary map, 1 = avalanche, 255 = no data) and
``<event>.gpkg`` (one polygon per detected avalanche) under
``<output-dir>/<area>[/<date>]/``; ``--save-prob`` also writes the blended
probability map.

A terrain mask (``--min-slope``, ``--max-slope``, ``--water-mask``,
``--object-steep``; see ``utils/terrain_mask.py``) removes detections after the
closing; the outputs are then named ``<event>_mask-<mask>.tif`` / ``.gpkg``
(e.g. ``Tromso_20241220_mask-steep50-water.tif``) and the probability map
stays unmasked.
"""

import argparse
import re
import timeit
from datetime import datetime
from pathlib import Path

import torch

from models.build import model_choices
from utils.checkpoint import checkpoint_stats, checkpoint_thresholds, load_model, resolve_thresholds
from utils.encoding import AUX_CHOICES, INPUT_ENCODINGS
from utils.runtime import get_device
from utils.scene import BLEND_MODES, SceneRun, binary_map, vectorize, write_raster
from utils.terrain_mask import add_mask_args, load_terrain, mask_from_args
from utils.tiling import NODATA

torch.set_num_threads(8)  # intra-op: threads inside a single op
torch.set_num_interop_threads(4)  # inter-op: parallelism across ops


def is_yyyymmdd(s: str) -> bool:
    if not re.fullmatch(r"\d{8}", s):
        return False
    try:
        datetime.strptime(s, "%Y%m%d")
        return True
    except ValueError:
        return False


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--event-path", type=str, required=True, help="Folder with the SAR (and terrain) rasters.")
    p.add_argument("--model-ckpt", type=str, default="exp/swinunet_128/best_model.pth")
    p.add_argument("--output-dir", type=str, default="output/infer")
    p.add_argument("--stride", type=int, default=None, help="Tile stride (default: half the patch size).")
    p.add_argument("--blending", type=str, choices=BLEND_MODES, default="center_crop")
    p.add_argument("--threshold", type=str, default="F1",
                   help="F1 (default operating point), F2 (recall-oriented) or a number.")
    p.add_argument("--save-prob", action="store_true", help="Also write the probability map.")
    p.add_argument("--force", action="store_true", help="Recompute even if outputs already exist.")
    # Overrides for checkpoints of the earlier code
    p.add_argument("--model", choices=model_choices(), default=None)
    p.add_argument("--patch-size", type=int, default=None)
    p.add_argument("--use-aux", action="store_true", default=None)
    p.add_argument("--aux", choices=list(AUX_CHOICES), default=None)
    p.add_argument("--input-encoding", choices=INPUT_ENCODINGS, default=None)
    add_mask_args(p)
    args = p.parse_args(argv)
    tmask, water = mask_from_args(args)

    event_path = Path(args.event_path)
    area = event_path.parts[-2] if len(event_path.parts) >= 2 else "unknown"
    out_dir = Path(args.output_dir) / area / event_path.name if is_yyyymmdd(event_path.name) else Path(args.output_dir) / area
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = event_path.name + (f"_mask-{tmask.slug}" if tmask.active else "")
    out_tif = out_dir / f"{stem}.tif"
    out_gpkg = out_dir / f"{stem}.gpkg"
    if not args.force and out_tif.exists() and out_gpkg.exists():
        print(f"Outputs already exist: {out_tif} and {out_gpkg}. Skipping (use --force to recompute).")
        return

    device = get_device()
    overrides = dict(model=args.model, patch_size=args.patch_size, use_aux=args.use_aux, aux=args.aux,
                     input_encoding=args.input_encoding)
    model, cfg, ckpt = load_model(args.model_ckpt, device, overrides)
    name, thr = next(iter(resolve_thresholds([args.threshold], checkpoint_thresholds(ckpt, args.model_ckpt)).items()))

    run = SceneRun(model, cfg, checkpoint_stats(ckpt), event_path, device, stride=args.stride, with_gt=False)
    start = timeit.default_timer()
    prob = run.probability(args.blending)
    binary = binary_map(prob, thr, close=(3, 1))
    seconds = run.inference_s + timeit.default_timer() - start
    print(f"Inference + reconstruction time: {seconds:.2f} s for {run.area_km2:.0f} km² "
          f"(blending {args.blending}, τ{name} = {thr:.4f})")
    if tmask.active:
        terrain = load_terrain(event_path, run.meta, binary.shape, tmask, water)
        masked = tmask.apply(binary, terrain)
        print(f"Terrain mask {tmask.label}: {int(((binary == 1) & (masked == 0)).sum())} of "
              f"{int((binary == 1).sum())} detected pixels removed")
        binary = masked

    tags = {"threshold": f"{name} = {thr:.6g}", "blending": args.blending, "closing": "3x3, 1 iteration",
            "terrain_mask": tmask.label, "checkpoint": str(args.model_ckpt)}
    write_raster(out_tif, binary, run.meta, nodata=NODATA, dtype="uint8", tags=tags)
    if args.save_prob:
        write_raster(out_dir / f"{event_path.name}_prob.tif", prob, run.meta, nodata=float("nan"), dtype="float32")
    vectorize(binary == 1, run.transform, run.crs).to_file(out_gpkg, driver="GPKG")
    print(f"Saved {out_tif} and {out_gpkg}")


if __name__ == "__main__":
    main()
