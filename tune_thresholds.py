#!/usr/bin/env python3
"""Compute τF1 and τF2 for an existing checkpoint on a validation set.

Checkpoints written by ``train.py`` already contain both thresholds. Use this
script for checkpoints of the earlier code (whose
``best_threshold`` came from the precision-floor rule), or to compare
threshold rules on the same model. For an old checkpoint the result is
written to ``thresholds.json`` next to it (the checkpoint is not modified),
where the evaluation scripts pick it up; for a new one, whose own thresholds
the evaluation scripts use, to ``thresholds_<rule>.json``.

The validation set must be one the checkpoint was not trained on. For a
checkpoint of the earlier code, that is its own validation event::

    python tune_thresholds.py --model-ckpt exp/swinunet_128/best_model.pth \\
        --patch-size 128 --split events --val-events Nuuk_20210411 --threshold-rule pooled
"""

import argparse
import json
import logging
from pathlib import Path

from torch.utils.data import DataLoader

from dataset.avalanches import AvalancheDataset
from dataset.splits import ALL_EVENTS, LEGACY_VAL_EVENTS, SIDES, SPLITS, make_split, rebuild_split
from models.build import model_choices
from train import predict_loader
from utils.checkpoint import checkpoint_stats, load_model
from utils.encoding import AUX_CHOICES, INPUT_ENCODINGS
from utils.runtime import get_device, setup_logging
from utils.thresholds import DEFAULT_THRESHOLD_RULE, THRESHOLD_RULES, select_thresholds, thresholds_summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model-ckpt", type=Path, required=True)
    p.add_argument("--dataset-root", type=str, default=None)
    p.add_argument("--split", choices=SPLITS, default=None,
                   help="Default: the split stored in the checkpoint (required for older checkpoints).")
    p.add_argument("--events", nargs="+", default=ALL_EVENTS)
    p.add_argument("--val-events", nargs="+", default=LEGACY_VAL_EVENTS)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--val-side", choices=SIDES, default="east")
    p.add_argument("--threshold-rule", choices=THRESHOLD_RULES, default=DEFAULT_THRESHOLD_RULE)
    p.add_argument("--out", type=Path, default=None, help="Default: thresholds.json next to the checkpoint.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--model", choices=model_choices(), default=None)
    p.add_argument("--patch-size", type=int, default=None)
    p.add_argument("--use-aux", action="store_true", default=None)
    p.add_argument("--aux", choices=list(AUX_CHOICES), default=None)
    p.add_argument("--input-encoding", choices=INPUT_ENCODINGS, default=None)
    args = p.parse_args(argv)
    setup_logging()
    device = get_device()

    model, cfg, ckpt = load_model(args.model_ckpt, device, dict(
        model=args.model, patch_size=args.patch_size, use_aux=args.use_aux, aux=args.aux,
        input_encoding=args.input_encoding))
    root = Path(args.dataset_root or cfg.get("dataset_root") or "/home/jovyan/nfs/mgatti/datasets/Avalanches/patches/")
    patches_dir = root / str(cfg["patch_size"])
    if args.split is None:
        if "split" not in cfg:
            raise SystemExit("this checkpoint stores no split: pass --split (and --val-events for 'events')")
        _, val_recs, _ = rebuild_split(patches_dir, cfg)
    else:
        _, val_recs, _ = make_split(patches_dir, args.events, split=args.split, val_events=args.val_events,
                                    val_fraction=args.val_fraction, side=args.val_side)
    regions = sorted({r["region"] for r in val_recs})
    ds = AvalancheDataset(patches_dir, records=val_recs, apply_transform=False, aux=cfg["aux"],
                          input_encoding=cfg["input_encoding"], stats=checkpoint_stats(ckpt))
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers)
    logging.info("Validation: %d patches, regions %s", len(ds), regions)
    probs, labels, groups, _ = predict_loader(model, dl, cfg["use_aux"], device, regions)
    sel = select_thresholds(probs, labels, groups, regions, rule=args.threshold_rule)
    print(thresholds_summary(sel))
    out = args.out
    if out is None:
        if "thresholds" in ckpt:
            # the evaluation scripts read the checkpoint's own thresholds first: keep the
            # thresholds.json that train.py wrote and store this comparison apart
            out = args.model_ckpt.with_name(f"thresholds_{args.threshold_rule}.json")
            logging.info("The checkpoint already holds τF1 / τF2 (used by the evaluation scripts); "
                         "this result is written apart, to %s", out.name)
        else:
            out = args.model_ckpt.with_name("thresholds.json")
    out.write_text(json.dumps(sel, indent=2))
    logging.info("Written %s", out)


if __name__ == "__main__":
    main()
