#!/usr/bin/env python3
"""The validation set: its size and the scores per region and per event.

For a checkpoint trained with ``train.py``, the training / validation split
is rebuilt from the configuration stored in the checkpoint (for a checkpoint
of the earlier code, pass ``--split events --val-events Nuuk_20210411``).
Reported per region and per event:

* size: validation and training patches (all and with avalanches), the area
  covered by the validation patches (union of their footprints) and the
  number of reference polygons in it (a polygon belongs to the side that
  holds at least half of its area);
* scores at τF1 and τF2 on the validation patches, with the same 3 x 3
  closing as the test: precision, recall, F1, F2 and IoU. Nuuk is the HH-HV
  region, so its row gives the score for that polarisation pair.

Outputs ``validation_size.csv/.md`` and ``validation_scores.csv/.md`` in ``--out``.

Example::

    python analysis/validation_set.py --model-ckpt exp/swinunet_128/best_model.pth --out results/validation_set
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.common import write_table  # noqa: E402
from dataset.avalanches import AvalancheDataset  # noqa: E402
from dataset.splits import ALL_EVENTS, LEGACY_VAL_EVENTS, SIDES, SPLITS, make_split, rebuild_split  # noqa: E402
from utils.checkpoint import checkpoint_stats, checkpoint_thresholds, load_model, resolve_thresholds  # noqa: E402
from utils.evaluate import evaluate_patches  # noqa: E402
from utils.runtime import get_device  # noqa: E402
from utils.thresholds import region_of  # noqa: E402

POLARISATION = {"Nuuk": "HH-HV"}  # every other region is VV-VH


def footprints(records):
    from shapely.ops import unary_union
    return unary_union([box(*r["bounds"]) for r in records]) if records else None


def polygon_sides(gt_path: Path, crs_wkt: str, train_area, val_area):
    """Number of reference polygons on the training side, validation side and neither."""
    if not gt_path.exists():
        return None
    g = gpd.read_file(gt_path).to_crs(crs_wkt)
    g = g[g.geometry.notnull()]
    out = {"train": 0, "val": 0, "dropped": 0}
    for geom in g.geometry:
        a = geom.area or 1.0
        v = geom.intersection(val_area).area / a if val_area is not None else 0
        t = geom.intersection(train_area).area / a if train_area is not None else 0
        out["val" if v >= 0.5 else "train" if t >= 0.5 else "dropped"] += 1
    return out


def size_table(train_recs, val_recs, avalcd: Path):
    rows = []
    by_event = defaultdict(lambda: {"train": [], "val": []})
    for name, recs in (("train", train_recs), ("val", val_recs)):
        for r in recs:
            by_event[r["event"]][name].append(r)
    region_rows = defaultdict(lambda: defaultdict(float))
    for ev in sorted(by_event):
        d = by_event[ev]
        crs = (d["val"] or d["train"])[0]["crs"]
        va, ta = footprints(d["val"]), footprints(d["train"])
        polys = polygon_sides(avalcd / ev / f"{ev}_GT.gpkg", crs, ta, va)
        row = {"region": region_of(ev), "event": ev, "polarisation": POLARISATION.get(region_of(ev), "VV-VH"),
               "val_patches": len(d["val"]), "val_positive": sum(r["positive"] for r in d["val"]),
               "val_area_km2": (va.area / 1e6) if va is not None else 0.0,
               "val_polygons": polys["val"] if polys else np.nan,
               "train_patches": len(d["train"]), "train_positive": sum(r["positive"] for r in d["train"]),
               "train_area_km2": (ta.area / 1e6) if ta is not None else 0.0,
               "train_polygons": polys["train"] if polys else np.nan,
               "polygons_dropped": polys["dropped"] if polys else np.nan}
        rows.append(row)
        rr = region_rows[row["region"]]
        for k in ("val_patches", "val_positive", "val_polygons", "train_patches", "train_positive", "train_polygons",
                  "polygons_dropped"):
            rr[k] += row[k]
        # one block per region: the events of a region cover the same ground, so take the largest event area
        rr["val_area_km2"] = max(rr["val_area_km2"], row["val_area_km2"])
        rr["train_area_km2"] = max(rr["train_area_km2"], row["train_area_km2"])
    for region, rr in sorted(region_rows.items()):
        rows.append({"region": region, "event": "(all)", "polarisation": POLARISATION.get(region, "VV-VH"), **rr})
    df = pd.DataFrame(rows)
    tot = {"region": "Total", "event": "", "polarisation": ""}
    sub = df[df["event"] == "(all)"]
    for k in df.columns[3:]:
        tot[k] = sub[k].sum()
    df = pd.concat([df, pd.DataFrame([tot])], ignore_index=True)
    for k in ("val_patches", "val_positive", "train_patches", "train_positive"):
        df[k] = df[k].astype(int)
    for k in ("val_polygons", "train_polygons", "polygons_dropped"):
        df[k] = pd.to_numeric(df[k], errors="coerce").round().astype("Int64")
    return df


def score_table(res):
    rows = []
    def add(region, event, tab):
        for thr, m in tab.items():
            pol = "" if region == "Overall" else POLARISATION.get(region, "VV-VH")
            rows.append({"region": region, "event": event, "polarisation": pol,
                         "threshold": thr, **{k: m[k] for k in ("precision", "recall", "f1", "f2", "iou")}})
    for region, tab in sorted(res["per_region"].items()):
        add(region, "(all)", tab)
        for ev, t in sorted(res["per_event"].items()):
            if region_of(ev) == region:
                add(region, ev, t)
    add("Overall", "", res["overall"])
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-ckpt", type=Path, required=True)
    ap.add_argument("--dataset-root", type=Path, default=None, help="Patches root (default: from the checkpoint).")
    ap.add_argument("--avalcd-root", type=Path, default=None,
                    help="AvalCD folder with <event>/<event>_GT.gpkg (default: <dataset-root>/../AvalCD).")
    ap.add_argument("--split", choices=SPLITS, default=None, help="Only for checkpoints that store no split.")
    ap.add_argument("--events", nargs="+", default=ALL_EVENTS)
    ap.add_argument("--val-events", nargs="+", default=LEGACY_VAL_EVENTS)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--val-side", choices=SIDES, default="east")
    ap.add_argument("--thresholds", nargs="+", default=["F1", "F2"])
    ap.add_argument("--no-scores", action="store_true", help="Only the size table (no GPU needed).")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--patch-size", type=int, default=None, help="Override for checkpoints of the earlier code.")
    ap.add_argument("--out", type=Path, default=Path("results/validation_set"))
    args = ap.parse_args(argv)

    device = get_device()
    model, cfg, ckpt = load_model(args.model_ckpt, device, {"patch_size": args.patch_size})
    root = Path(args.dataset_root or cfg.get("dataset_root") or "/home/jovyan/nfs/mgatti/datasets/Avalanches/patches/")
    patches_dir = root / str(cfg["patch_size"])
    avalcd = args.avalcd_root or root.parent / "AvalCD"
    if args.split is None and "split" in cfg:
        train_recs, val_recs, info = rebuild_split(patches_dir, cfg)
    else:
        if args.split is None:
            raise SystemExit("this checkpoint stores no split: pass --split (and --val-events for 'events')")
        train_recs, val_recs, info = make_split(patches_dir, args.events, split=args.split,
                                                val_events=args.val_events, val_fraction=args.val_fraction,
                                                side=args.val_side)
    size = size_table(train_recs, val_recs, avalcd)
    write_table(size, args.out / "validation_size", floatfmt=".2f")
    pd.set_option("display.width", 220)
    print(size.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    if args.no_scores:
        return

    thresholds = resolve_thresholds(args.thresholds, checkpoint_thresholds(ckpt, args.model_ckpt))
    ds = AvalancheDataset(patches_dir, records=val_recs, apply_transform=False, aux=cfg["aux"],
                          input_encoding=cfg["input_encoding"], stats=checkpoint_stats(ckpt))
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers)
    res = evaluate_patches(model, dl, cfg["use_aux"], device, thresholds, keep_probs=False)
    scores = score_table(res)
    write_table(scores, args.out / "validation_scores")
    print()
    print(scores.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nThresholds {thresholds}. Written to {args.out}")


if __name__ == "__main__":
    main()
