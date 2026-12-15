#!/usr/bin/env python3
"""A plain backscatter-difference threshold as a SAR-specific baseline.

The change score is post - pre in dB on VH, on VV, or the sum of the two
differences (``--bands``), in the style of Eckerstorfer et al. (2019), with
an optional K x K mean filter (``--smooth``). Pixels with invalid
backscatter on either date (outside [-40, 20] dB, or missing) are never
detected. Everything else follows the deep models:

* τF1 and τF2 are chosen on the same validation patches with the same rule
  (default: the region-wise ``macro`` rule of ``utils/thresholds.py``), over
  the unique score values; the thresholds are in dB;
* binary maps are ``score >= τ`` followed by a 3 x 3 closing;
* scores on the Tromsø test patches (pooled pixels, Table 5 style) and on the
  full Tromsø scene (pixel metrics and polygon hit rates, sizes 2-4), also
  after a terrain mask (``--min-slope``, ``--max-slope``, ``--water-mask``,
  ``--object-steep``; ``utils/terrain_mask.py``);
* as for the models, the thresholds that maximise F1 and F2 of the closed maps
  on the test data itself (``F1_oracle``, ``F2_oracle``), an upper bound.

With ``--model-ckpt`` the split (and patch size and dataset root) are read
from that checkpoint, so the baseline sees exactly the model's validation
patches. ``--save-tif`` writes the full-scene binary and confusion maps under
``<rasters-dir>/sar_diff_<band>/<event>/`` with the names ``test_blending.py``
uses (mode ``none``), so ``terrain_masks.py``, ``error_breakdown.py`` and the figure
scripts accept them.

Example::

    python analysis/sar_baseline.py --model-ckpt exp/swinunet_128/best_model.pth \\
        --bands VH VV sum --out results/sar_baseline --save-tif
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.common import write_table  # noqa: E402
from dataset.splits import ALL_EVENTS, LEGACY_VAL_EVENTS, SIDES, SPLITS, TEST_EVENTS, make_split, rebuild_split, scan_patches  # noqa: E402
from utils.checkpoint import load_checkpoint, checkpoint_config  # noqa: E402
from utils.encoding import valid_sar  # noqa: E402
from utils.evaluate import evaluate_patches  # noqa: E402
from utils.scene import (  # noqa: E402
    HIT_SIZES, binary_map, confusion_map, hit_rates, load_polygons, pixel_metrics, read_layer,
    reference_polygons_path, scene_oracle, write_raster,
)
from utils.terrain_mask import TerrainMask, add_mask_args, load_terrain, mask_from_args  # noqa: E402
from utils.thresholds import DEFAULT_THRESHOLD_RULE, THRESHOLD_RULES, region_of, select_thresholds  # noqa: E402
from utils.tiling import NODATA, build_region_mask, find_raster_paths  # noqa: E402

BANDS = ("VH", "VV", "sum")
NEVER = -1e3  # score of invalid pixels: below any threshold


def change_score(pre: np.ndarray, post: np.ndarray, band: str, smooth: int = 0) -> np.ndarray:
    """post - pre (dB) of (2, H, W) arrays [VH, VV]; invalid pixels get NEVER."""
    ok = valid_sar(pre) & valid_sar(post)
    diff = np.where(ok, post - pre, 0.0).astype(np.float32)
    if band == "VH":
        s, v = diff[0], ok[0]
    elif band == "VV":
        s, v = diff[1], ok[1]
    else:
        s, v = diff[0] + diff[1], ok[0] & ok[1]
    if smooth and smooth > 1:
        s = ndimage.uniform_filter(np.where(v, s, 0.0), size=smooth, mode="nearest").astype(np.float32)
    return np.where(v, s, NEVER).astype(np.float32)


class DiffPatches(Dataset):
    def __init__(self, records, band, smooth):
        self.records, self.band, self.smooth = list(records), band, smooth

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        folder = Path(r["folder"])
        with rasterio.open(folder / "pre.tif") as src:
            pre = src.read().astype(np.float32)
        with rasterio.open(folder / "post.tif") as src:
            post = src.read().astype(np.float32)
        with rasterio.open(folder / "mask.tif") as src:
            mask = src.read(1) == 1
        return {"score": torch.from_numpy(change_score(pre, post, self.band, self.smooth)).unsqueeze(0),
                "mask": torch.from_numpy(mask).unsqueeze(0), "event": r["event"]}


def collect(loader, regions):
    s, l, g = [], [], []
    for b in loader:
        s.append(b["score"].flatten())
        l.append(b["mask"].flatten())
        hw = b["score"][0].numel()
        g.append(torch.tensor([regions.index(region_of(e)) for e in b["event"]]).repeat_interleave(hw))
    return torch.cat(s), torch.cat(l), torch.cat(g)


def full_scene(event_path: Path, band: str, smooth: int, thresholds: dict, tmask: TerrainMask, water, save_dir):
    paths = find_raster_paths(event_path, use_aux=False)
    bands = []
    for k in ("preVH", "preVV", "postVH", "postVV"):
        with rasterio.open(paths[k]) as src:
            a = src.read(1).astype(np.float32)
            if src.nodata is not None and not np.isnan(src.nodata):
                a[a == src.nodata] = np.nan
            meta = {"crs": src.crs, "transform": src.transform}
            bands.append(a)
    pre, post = np.stack(bands[:2]), np.stack(bands[2:])
    score = change_score(pre, post, band, smooth)
    region = build_region_mask([paths[k] for k in ("preVH", "preVV", "postVH", "postVV")]).astype(bool)
    score = np.where(region, score, np.nan)
    gt = read_layer(event_path, "GT", dtype="uint8")[0]
    poly_path = reference_polygons_path(event_path)
    polys = load_polygons(poly_path, meta["crs"]) if poly_path else None
    variants = [("", None)]
    if tmask.active:
        terrain = load_terrain(event_path, meta, score.shape, tmask, water)
        variants.append((f" + {tmask.label}", lambda b: tmask.apply(b, terrain)))
    rows = []
    for suffix, mask_fn in variants:
        # oracle thresholds searched on the final maps of this variant (masked maps for the masked rows)
        best, _ = scene_oracle(score, gt, close=(3, 1), extra=list(thresholds.values()), post=mask_fn)
        points = dict(thresholds, **{f"{k}_oracle": t for k, t in best.items()})
        for name, thr in points.items():
            bb = binary_map(score, thr, close=(3, 1))
            if mask_fn is not None:
                bb = mask_fn(bb)
            m = pixel_metrics(gt, bb)
            row = {"set": f"full scene{suffix}", "threshold": name, "tau_db": thr,
                   **{k: m[k] for k in ("precision", "recall", "f1", "f2", "iou")}}
            if polys is not None:
                h = hit_rates(polys, bb, meta["transform"], HIT_SIZES)
                row.update(hit_rate=h["total"][0] / max(h["total"][1], 1), hits=h["total"][0], polygons=h["total"][1])
            rows.append(row)
            if save_dir is not None and not suffix and not name.endswith("_oracle"):
                save_dir.mkdir(parents=True, exist_ok=True)
                write_raster(save_dir / f"binary_none_{name}.tif", bb, meta, nodata=NODATA, dtype="uint8")
                write_raster(save_dir / f"confusion_none_{name}.tif", confusion_map(gt, bb), meta, nodata=NODATA,
                             dtype="uint8")
    if save_dir is not None:
        write_raster(save_dir / "score.tif", score, meta, nodata=float("nan"), dtype="float32")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-ckpt", type=Path, default=None, help="Reuse this checkpoint's split and patch size.")
    ap.add_argument("--dataset-root", type=Path, default=Path("/home/jovyan/nfs/mgatti/datasets/Avalanches/patches/"))
    ap.add_argument("--avalcd-root", type=Path, default=None, help="Default: <dataset-root>/../AvalCD.")
    ap.add_argument("--patch-size", type=int, default=None, help="Default: the checkpoint's, else 128.")
    ap.add_argument("--split", choices=SPLITS, default="blocked")
    ap.add_argument("--events", nargs="+", default=ALL_EVENTS)
    ap.add_argument("--val-events", nargs="+", default=LEGACY_VAL_EVENTS)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--val-side", choices=SIDES, default="east")
    ap.add_argument("--test-events", nargs="+", default=TEST_EVENTS)
    ap.add_argument("--bands", nargs="+", default=list(BANDS), choices=BANDS)
    ap.add_argument("--smooth", type=int, default=0, help="K x K mean filter on the difference (0: none).")
    ap.add_argument("--threshold-rule", choices=THRESHOLD_RULES, default=DEFAULT_THRESHOLD_RULE)
    ap.add_argument("--no-full-scene", action="store_true")
    ap.add_argument("--save-tif", action="store_true")
    ap.add_argument("--rasters-dir", type=Path, default=Path("output/test_blending"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("results/sar_baseline"))
    add_mask_args(ap)
    args = ap.parse_args(argv)
    tmask, water = mask_from_args(args)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.model_ckpt:
        cfg = checkpoint_config(load_checkpoint(args.model_ckpt), {"patch_size": args.patch_size})
        root = Path(cfg.get("dataset_root") or args.dataset_root)
        patches_dir = root / str(cfg["patch_size"])
        if "split" not in cfg:
            raise SystemExit("this checkpoint stores no split: drop --model-ckpt and pass --split / --val-events")
        _, val_recs, _ = rebuild_split(patches_dir, cfg)
    else:
        root = args.dataset_root
        patches_dir = root / str(args.patch_size or 128)
        _, val_recs, _ = make_split(patches_dir, args.events, split=args.split, val_events=args.val_events,
                                    val_fraction=args.val_fraction, side=args.val_side)
    test_recs = scan_patches(patches_dir, args.test_events)
    avalcd = args.avalcd_root or root.parent / "AvalCD"
    regions = sorted({r["region"] for r in val_recs})
    if not val_recs:
        raise SystemExit(f"no validation patches in {patches_dir}")
    print(f"Validation: {len(val_recs)} patches ({', '.join(regions)}); test: {len(test_recs)} patches")

    rows, chosen = [], {}
    for band in args.bands:
        dl = DataLoader(DiffPatches(val_recs, band, args.smooth), batch_size=args.batch_size,
                        num_workers=args.num_workers)
        s, l, g = collect(dl, regions)
        sel = select_thresholds(s, l, g, regions, rule=args.threshold_rule)
        thr = {k: sel[k]["threshold"] for k in ("F1", "F2")}
        chosen[band] = {"thresholds_db": thr, "rule": args.threshold_rule, "smooth": args.smooth,
                        "val_auprc": sel["auprc"], "val_macro_auprc": sel["macro_auprc"],
                        "val_per_region": {k: sel[k]["per_group"] for k in ("F1", "F2")}}
        for k in ("F1", "F2"):
            m = sel[k]["pooled"]
            rows.append({"band": band, "set": "validation", "threshold": k, "tau_db": thr[k],
                         **{x: m[x] for x in ("precision", "recall", "f1", "f2", "iou")}})
        if test_recs:
            tl = DataLoader(DiffPatches(test_recs, band, args.smooth), batch_size=args.batch_size,
                            num_workers=args.num_workers)
            res = evaluate_patches(None, tl, False, "cpu", thr, predict=lambda b: b["score"])
            chosen[band]["test_auprc"] = res.get("auprc")
            taus = dict(thr, **res.get("oracle_thresholds", {}))
            for k in ("F1", "F2", "F1_oracle", "F2_oracle"):
                m = res["overall"].get(k)
                if m:
                    rows.append({"band": band, "set": "test patches", "threshold": k, "tau_db": taus[k],
                                 **{x: m[x] for x in ("precision", "recall", "f1", "f2", "iou")}})
        if not args.no_full_scene:
            for ev in args.test_events:
                save = args.rasters_dir / f"sar_diff_{band}" / ev if args.save_tif else None
                for r in full_scene(avalcd / ev, band, args.smooth, thr, tmask, water, save):
                    rows.append({"band": band, **r, "set": f"{r['set']} {ev}"})
        print(f"{band}: τF1 = {thr['F1']:+.3f} dB, τF2 = {thr['F2']:+.3f} dB")

    df = pd.DataFrame(rows)
    for c in ("hits", "polygons"):
        if c in df:
            df[c] = df[c].astype("Int64")
    write_table(df, args.out / "sar_baseline")
    (args.out / "sar_baseline_thresholds.json").write_text(json.dumps(chosen, indent=1))
    pd.set_option("display.width", 220)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
