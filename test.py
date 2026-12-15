#!/usr/bin/env python3
"""Patch-level evaluation of a checkpoint at τF1 and τF2.

By default the Tromsø test patches are scored. ``--subset val`` rebuilds the
checkpoint's validation split instead, and ``--events`` scores any other events
(e.g. the two Nuuk events for the runs trained without Nuuk).

Predictions are binarised with ``prob >= τ`` and closed with a 3 x 3
morphological closing (``--no-morph`` disables it). Results are printed and
written as JSON next to the checkpoint.
"""

import argparse
import json
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset.avalanches import AvalancheDataset
from dataset.splits import TEST_EVENTS, rebuild_split, scan_patches
from models.build import model_choices
from utils.checkpoint import checkpoint_stats, checkpoint_thresholds, load_model, resolve_thresholds
from utils.encoding import AUX_CHOICES, INPUT_ENCODINGS
from utils.evaluate import evaluate_patches, format_results
from utils.runtime import get_device, log_param_count, setup_logging
from utils.visualization import save_test_quicklooks


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model-ckpt", type=str, default=None, help="Checkpoint (best_model.pth).")
    p.add_argument("--exp-root", type=str, default="exp",
                   help="Used with --model/--patch-size when --model-ckpt is not given.")
    p.add_argument("--dataset-root", type=str, default=None,
                   help="Patch root without the patch size (default: the one stored in the checkpoint).")
    p.add_argument("--subset", choices=["test", "val"], default="test",
                   help="test: the events in --events; val: the checkpoint's validation split.")
    p.add_argument("--events", nargs="+", default=TEST_EVENTS)
    p.add_argument("--thresholds", nargs="+", default=["F1", "F2"],
                   help="Operating points: F1, F2 (from the checkpoint) or numbers.")
    p.add_argument("--no-morph", dest="use_morph", action="store_false", help="Disable the closing.")
    p.add_argument("--kernel-size", type=int, default=3)
    p.add_argument("--iterations", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--out", type=str, default=None, help="JSON output (default: next to the checkpoint).")
    p.add_argument("--plot-every", type=int, default=0,
                   help="Save quick-looks for every Nth patch with avalanches (0 = none).")
    # Overrides, needed only for checkpoints of the earlier code
    p.add_argument("--model", type=str, choices=model_choices(), default=None)
    p.add_argument("--patch-size", type=int, default=None)
    p.add_argument("--use-aux", action="store_true", default=None)
    p.add_argument("--aux", choices=list(AUX_CHOICES), default=None)
    p.add_argument("--input-encoding", choices=INPUT_ENCODINGS, default=None)
    p.add_argument("--model-size", choices=["tiny", "small", "base"], default=None)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    setup_logging()
    device = get_device()
    ckpt_path = Path(args.model_ckpt) if args.model_ckpt else (
        Path(args.exp_root) / f"{args.model}_{args.patch_size}{'_aux' if args.use_aux else ''}" / "best_model.pth")
    overrides = dict(model=args.model, patch_size=args.patch_size, use_aux=args.use_aux, aux=args.aux,
                     input_encoding=args.input_encoding, model_size=args.model_size)
    model, cfg, ckpt = load_model(ckpt_path, device, overrides)
    log_param_count(model)
    stats = checkpoint_stats(ckpt)
    thr = resolve_thresholds(args.thresholds, checkpoint_thresholds(ckpt, ckpt_path))
    logging.info("Thresholds: %s", thr)

    root = Path(args.dataset_root or cfg.get("dataset_root") or "/home/jovyan/nfs/mgatti/datasets/Avalanches/patches/")
    patches_dir = root / str(cfg["patch_size"])
    if args.subset == "val":
        if "split" not in cfg:
            raise SystemExit("this checkpoint stores no split; use --subset test --events ...")
        _, records, _ = rebuild_split(patches_dir, cfg)
        tag = "val"
    else:
        records = scan_patches(patches_dir, args.events)
        tag = "test_" + "-".join(args.events)
    ds = AvalancheDataset(patches_dir, records=records, apply_transform=False, aux=cfg["aux"],
                          input_encoding=cfg["input_encoding"], stats=stats)
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers)
    logging.info("%d patches (%s)", len(ds), tag)

    on_batch = None
    if args.plot_every > 0:
        out_dir = ckpt_path.parent / f"quicklooks_{tag}"
        counter = {"i": 0}
        t1 = list(thr.values())[0]

        def on_batch(batch, prob):
            for b in range(prob.shape[0]):
                if counter["i"] % args.plot_every == 0 and bool(batch["mask"][b].any()):
                    save_test_quicklooks(int(batch["index"][b]), batch["pre"][b], batch["post"][b], batch["aux"][b],
                                         batch["mask"][b], prob[b].cpu(), (prob[b] >= t1).float().cpu(), out_dir,
                                         stats["img_mean"], stats["img_std"], stats["sentinel_z_low"])
                counter["i"] += 1

    res = evaluate_patches(model, dl, cfg["use_aux"], device, thr,
                           morph=(args.kernel_size, args.iterations) if args.use_morph else None,
                           on_batch=on_batch, oracle=(args.subset == "test"))
    res.update({"checkpoint": str(ckpt_path), "subset": tag, "n_patches": len(ds),
                "threshold_source": checkpoint_thresholds(ckpt, ckpt_path)["source"]})
    print(format_results(res))
    out = Path(args.out) if args.out else ckpt_path.parent / f"{tag}.json"
    out.write_text(json.dumps(res, indent=1))
    logging.info("Results written to %s", out)
    return res


if __name__ == "__main__":
    main()
