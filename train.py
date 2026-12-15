#!/usr/bin/env python3
"""Train a bi-temporal change-detection model for avalanche mapping.

Protocol (paper Sect. 3.5):

* Split: training and validation patches come from the training regions
  (Livigno, Nuuk, Pish). By default the split is spatially blocked: each region
  is cut by one line, validation on one side, training on the other, patches
  crossing the line dropped (``dataset/splits.py``). Tromsø is never loaded.
* Checkpoint: the epoch with the highest validation AUPRC (threshold-free).
* Operating points: τF1 and τF2 are computed from the retained checkpoint's
  validation probabilities; every unique probability is a candidate. With the
  default ``--threshold-rule macro`` each τ maximises the mean of the
  per-region F-beta, so every validation region weighs the same
  (``utils/thresholds.py``). Both are stored in the checkpoint and applied
  unchanged at test time.

Shared building blocks (losses, model construction, seeding, plotting, runtime
helpers) live in the ``utils`` / ``models`` packages.
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.optim as optim  # noqa: E402
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from torch.utils.tensorboard import SummaryWriter  # noqa: E402
from tqdm import tqdm  # noqa: E402

from dataset.avalanches import AvalancheDataset  # noqa: E402
from dataset.sampler import BalancedPosNegSampler  # noqa: E402
from dataset.splits import ALL_EVENTS, LEGACY_VAL_EVENTS, SIDES, SPLITS, make_split, split_config  # noqa: E402
from models.build import model_choices  # noqa: E402
from utils.checkpoint import build_from_config  # noqa: E402
from utils.encoding import AUX_CHOICES, DEFAULT_AUX, DEFAULT_INPUT_ENCODING, INPUT_ENCODINGS, stats_to_json  # noqa: E402
from utils.losses import build_loss  # noqa: E402
from utils.reproducibility import SEED, make_generator, seed_worker, set_seed  # noqa: E402
from utils.runtime import count_parameters, device_name, get_device, log_param_count, setup_logging  # noqa: E402
from utils.thresholds import (  # noqa: E402
    DEFAULT_THRESHOLD_RULE,
    THRESHOLD_RULES,
    pr_points,
    region_of,
    select_thresholds,
    thresholds_summary,
)

MODEL_SELECTION_METRIC = "AUPRC"  # checkpoint = highest validation AUPRC


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train a change-detection model for avalanches.")
    # Experiment
    p.add_argument("--description", type=str, required=True, help="Experiment note (logged in the CSV).")
    p.add_argument("--exp-root", type=str, default="exp", help="Folder holding experiment folders.")
    p.add_argument("--exp-name", type=str, default=None,
                   help="Experiment folder name (default: built from the model options).")
    p.add_argument("--seed", type=int, default=SEED, help="Seed for weights, sampling and augmentation.")
    # Model
    p.add_argument("--model", type=str, choices=model_choices(), default="swinunet", help="Architecture.")
    p.add_argument("--model-size", type=str, choices=["tiny", "small", "base"], default="tiny")
    p.add_argument("--fusion-type", type=str, choices=["diff", "agm", "cross"], default="diff",
                   help="Fusion of the per-stage features inside SwinUNet.")
    p.add_argument("--encoder-stages", type=int, choices=[2, 3, 4], default=2,
                   help="Swin stages kept in the SwinUNet encoder (2 in the paper's model, 4 = full backbone).")
    p.add_argument("--patch-size", type=int, default=128)
    p.add_argument("--use-aux", action="store_true", help="Add the auxiliary terrain encoder.")
    p.add_argument("--aux", type=str, choices=list(AUX_CHOICES), default=DEFAULT_AUX,
                   help="Terrain layers fed to the auxiliary encoder (default: LIA and slope).")
    p.add_argument("--input-encoding", type=str, choices=INPUT_ENCODINGS, default=DEFAULT_INPUT_ENCODING,
                   help="Encoding of invalid SAR values (default: two sentinels, as in the paper).")
    p.add_argument("--single-date", action="store_true",
                   help="Control model that sees the post-event image only (no temporal difference).")
    # Data and split
    p.add_argument("--dataset-root", type=str, default="/home/jovyan/nfs/mgatti/datasets/Avalanches/patches/",
                   help="Patch root (without the patch size).")
    p.add_argument("--events", nargs="+", default=ALL_EVENTS,
                   help="Events used for training and validation (never include Tromsø).")
    p.add_argument("--split", choices=SPLITS, default="blocked",
                   help="blocked: one spatial block per region for validation; events: whole events.")
    p.add_argument("--val-events", nargs="+", default=LEGACY_VAL_EVENTS,
                   help="Validation events for --split events.")
    p.add_argument("--val-fraction", type=float, default=0.2,
                   help="Share of each region's positive patches placed in its validation block.")
    p.add_argument("--val-side", choices=SIDES, default="east", help="Side of the cut line used for validation.")
    p.add_argument("--split-patch-size", type=int, default=None,
                   help="Place the cut lines of the blocked split with the patches of this size (default: --patch-size), "
                        "so that runs with other patch sizes validate on the same ground.")
    p.add_argument("--threshold-rule", choices=THRESHOLD_RULES, default=DEFAULT_THRESHOLD_RULE,
                   help="macro: mean of per-region F-beta; worst: lowest region; pooled: all pixels together.")
    # Optimisation
    p.add_argument("--warmup-epochs", type=int, default=10, help="Linear warm-up epochs (no checkpointing).")
    p.add_argument("--epochs", type=int, default=100, help="Cosine-annealing epochs after the warm-up.")
    p.add_argument("--patience", type=int, default=20,
                   help="Stop after this many epochs without AUPRC improvement (0 disables).")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--pos-ratio", type=float, default=1.0, help="Positive : negative patches per epoch.")
    p.add_argument("--loss", type=str, choices=["bce", "bce_dice", "focal_tversky"], default="bce")
    p.add_argument("--pos-weight", type=float, default=3.0, help="Positive-class weight w_p of the BCE loss.")
    p.add_argument("--dice-weight", type=float, default=0.5)
    p.add_argument("--bce-weight", type=float, default=0.5)
    p.add_argument("--tversky-alpha", type=float, default=0.7)
    p.add_argument("--tversky-beta", type=float, default=0.3)
    p.add_argument("--tversky-gamma", type=float, default=1.33)
    args = p.parse_args(argv)
    if any(region_of(e) == "Tromso" for e in args.events + args.val_events):
        p.error("Tromsø is the test region and must not be used for training or validation")
    return args


def default_exp_name(args) -> str:
    name = f"{args.model}_{args.patch_size}"
    if args.use_aux:
        name += "_aux" if args.aux == DEFAULT_AUX else f"_aux-{args.aux}"
    if args.fusion_type != "diff":
        name += f"_{args.fusion_type}"
    if args.encoder_stages != 2:
        name += f"_stages{args.encoder_stages}"
    if args.input_encoding != DEFAULT_INPUT_ENCODING:
        name += f"_{args.input_encoding}"
    if args.single_date:
        name += "_postonly"
    if args.split == "events":
        name += "_eventsplit"
    if sorted(args.events) != sorted(ALL_EVENTS):
        held = sorted({region_of(e) for e in ALL_EVENTS} - {region_of(e) for e in args.events})
        if held:
            name += "_no" + "-".join(held)
    if args.seed != SEED:
        name += f"_s{args.seed}"
    return name


def create_experiment_dir(root: Path, name: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    d, k = root / name, 2
    while d.exists():
        d, k = root / f"{name}_{k}", k + 1
    d.mkdir(parents=True)
    return d


def forward(model, batch, use_aux: bool, device):
    pre = batch["pre"].to(device, non_blocking=True)
    post = batch["post"].to(device, non_blocking=True)
    if use_aux:
        return model(pre, post, batch["aux"].to(device, non_blocking=True))
    return model(pre, post)


@torch.no_grad()
def predict_loader(model, loader, use_aux: bool, device, region_names: List[str], loss_fn=None):
    """Probabilities, labels and region index of every pixel of ``loader``."""
    model.eval()
    index = {r: i for i, r in enumerate(region_names)}
    probs, labels, groups = [], [], []
    running, n = 0.0, 0
    for batch in tqdm(loader, desc="Validating", ncols=100, leave=False):
        logits = forward(model, batch, use_aux, device)
        gt = batch["mask"].to(device, non_blocking=True)
        if loss_fn is not None:
            running += float(loss_fn(logits, gt.float()))
            n += 1
        p = torch.sigmoid(logits).float()
        hw = p[0].numel()
        probs.append(p.flatten())
        labels.append(gt.flatten().bool())
        g = torch.tensor([index[region_of(e)] for e in batch["event"]], dtype=torch.int8, device=device)
        groups.append(g.repeat_interleave(hw))
    return torch.cat(probs), torch.cat(labels), torch.cat(groups).long(), (running / max(n, 1))


def validation_metrics(sel: Dict, val_loss: float) -> Dict[str, float]:
    m = {
        "val_loss": val_loss,
        "AUPRC": sel["auprc"],
        "macro_AUPRC": sel["macro_auprc"],
        "tau_F1": sel["F1"]["threshold"],
        "tau_F2": sel["F2"]["threshold"],
        "F1": sel["F1"]["pooled"]["f1"],
        "F2": sel["F2"]["pooled"]["f2"],
        "precision": sel["F1"]["pooled"]["precision"],
        "recall": sel["F1"]["pooled"]["recall"],
        "iou": sel["F1"]["pooled"]["iou"],
        "F1_objective": sel["F1"]["objective"],
        "F2_objective": sel["F2"]["objective"],
    }
    for g, r in sel["F1"]["per_group"].items():
        m[f"F1_{g}"] = r["f1"]
    for g, r in sel["F2"]["per_group"].items():
        m[f"F2_{g}"] = r["f2"]
    return m


def plot_pr(points: Dict, sel: Dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, c in points.items():
        ax.plot(c["recall"], c["precision"], lw=2 if name == "pooled" else 1.2,
                label=f"{name} (AP {sel['auprc'] if name == 'pooled' else sel['auprc_per_group'].get(name, float('nan')):.3f})")
    for k, mk in (("F1", "o"), ("F2", "s")):
        r = sel[k]["pooled"]
        ax.scatter([r["recall"]], [r["precision"]], marker=mk, s=50, zorder=5, color="k",
                   label=f"τ{k} = {sel[k]['threshold']:.3f} (pooled point)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.grid(alpha=0.3)
    ax.set_title(f"Validation PR curves ({sel['rule']} threshold rule)")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def log_experiment(args, exp_dir: Path, cfg: Dict, metrics: Dict, epoch: int) -> None:
    """One row per experiment in <exp-root>/experiments.csv (updated in place)."""
    log_file = Path(args.exp_root) / "experiments.csv"
    headers = ["Timestamp", "Experiment_Dir", "Description", "Model", "Params_M", "Patch_Size", "Aux", "Fusion",
               "Encoder_Stages", "Input_Encoding", "Single_Date", "Seed", "Split", "Events", "Threshold_Rule", "Epoch",
               "Tau_F1", "Tau_F2", "AUPRC", "Macro_AUPRC", "F1", "F2", "Precision", "Recall", "IoU",
               "F1_per_region", "Validation_Loss", "Loss", "Pos_Weight", "LR", "Batch_Size"]
    per_region = "; ".join(f"{k[3:]}={v:.4f}" for k, v in metrics.items() if k.startswith("F1_") and k != "F1_objective")
    row = [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), str(exp_dir), args.description, args.model, cfg["params_m"],
           args.patch_size, cfg["aux"] if args.use_aux else "none", args.fusion_type, args.encoder_stages,
           args.input_encoding, args.single_date, args.seed, args.split, ";".join(args.events), args.threshold_rule, epoch,
           f"{metrics['tau_F1']:.6f}", f"{metrics['tau_F2']:.6f}", f"{metrics['AUPRC']:.4f}",
           f"{metrics['macro_AUPRC']:.4f}", f"{metrics['F1']:.4f}", f"{metrics['F2']:.4f}",
           f"{metrics['precision']:.4f}", f"{metrics['recall']:.4f}", f"{metrics['iou']:.4f}", per_region,
           f"{metrics['val_loss']:.4f}", args.loss, args.pos_weight, args.lr, args.batch_size]
    rows = []
    if log_file.exists():
        with open(log_file, newline="") as f:
            rows = list(csv.reader(f))
        if rows and rows[0] != headers:
            # File of the earlier code: keep it under another name.
            log_file.rename(log_file.with_name("experiments_earlier_code.csv"))
            rows = []
        else:
            rows = [r for r in rows[1:] if r and r[1] != str(exp_dir)]
    rows.append(row)
    tmp = log_file.with_name(f"{log_file.name}.{os.getpid()}")  # runs on two GPUs share the file
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    tmp.replace(log_file)


def main(argv=None):
    args = parse_args(argv)
    logger = setup_logging("TrainLogger")
    set_seed(args.seed)
    gen = make_generator(args.seed)
    device = get_device()

    patches_dir = Path(args.dataset_root) / str(args.patch_size)
    train_recs, val_recs, split_info = make_split(
        patches_dir, args.events, split=args.split, val_events=args.val_events,
        val_fraction=args.val_fraction, side=args.val_side, line_patch_size=args.split_patch_size)
    region_names = sorted({r["region"] for r in val_recs})
    logger.info("Split (%s): %d training and %d validation patches; validation regions: %s",
                args.split, len(train_recs), len(val_recs), region_names)
    for region, info in split_info.items():
        logger.info("  %s: %s", region, {k: v for k, v in info.items() if k not in ("crs", "val_bounds")})
    if not val_recs:
        raise SystemExit("empty validation set")

    data_kw = dict(aux=args.aux, input_encoding=args.input_encoding)
    train_ds = AvalancheDataset(patches_dir, records=train_recs, apply_transform=True, **data_kw)
    val_ds = AvalancheDataset(patches_dir, records=val_recs, apply_transform=False, stats=train_ds.stats, **data_kw)

    sampler = BalancedPosNegSampler(train_ds, patch_size=args.patch_size, ratio=args.pos_ratio, rng_seed=args.seed)
    worker_init = functools.partial(seed_worker, base_seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers,
                              worker_init_fn=worker_init, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                            worker_init_fn=worker_init, generator=gen)

    cfg = {
        "model": args.model, "model_size": args.model_size, "fusion_type": args.fusion_type,
        "patch_size": args.patch_size, "use_aux": args.use_aux, "aux": args.aux,
        "input_encoding": args.input_encoding, "single_date": args.single_date,
        "encoder_stages": args.encoder_stages,
        "seed": args.seed, "threshold_rule": args.threshold_rule, "loss": args.loss,
        "pos_weight": args.pos_weight, "lr": args.lr, "batch_size": args.batch_size,
        "warmup_epochs": args.warmup_epochs, "epochs": args.epochs, "patience": args.patience,
        "dataset_root": str(Path(args.dataset_root)), **split_config(args),
    }
    model = build_from_config(cfg, device)
    log_param_count(model, logger)
    cfg["params_m"] = round(count_parameters(model) / 1e6, 2)

    criterion = build_loss(args.loss, device=device, pos_weight=args.pos_weight, bce_weight=args.bce_weight,
                           dice_weight=args.dice_weight, tversky_alpha=args.tversky_alpha,
                           tversky_beta=args.tversky_beta, tversky_gamma=args.tversky_gamma)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    cosine = CosineAnnealingLR(optimizer, T_max=args.epochs)
    if args.warmup_epochs > 0:
        warmup = LinearLR(optimizer, start_factor=0.1, total_iters=args.warmup_epochs)
        scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[args.warmup_epochs])
    else:
        scheduler = cosine

    exp_dir = create_experiment_dir(Path(args.exp_root), args.exp_name or default_exp_name(args))
    logger.info("Experiment folder: %s", exp_dir)
    (exp_dir / "config.json").write_text(json.dumps({**cfg, "description": args.description}, indent=2))
    (exp_dir / "split.json").write_text(json.dumps({
        "info": split_info,
        "val_patches": [str(Path(r["folder"]).relative_to(patches_dir)) for r in val_recs],
        "train_patches": [str(Path(r["folder"]).relative_to(patches_dir)) for r in train_recs],
    }, indent=1))
    writer = SummaryWriter(log_dir=str(exp_dir / "logs"))

    total = args.warmup_epochs + args.epochs
    start = time.time()
    best_score, best_epoch, stale = -1.0, None, 0
    best_metrics: Optional[Dict] = None
    for epoch in range(total):
        model.train()
        loss_sum, seen = 0.0, 0
        with tqdm(train_loader, desc=f"Epoch {epoch + 1}/{total}", ncols=100) as pbar:
            for batch in pbar:
                gt = batch["mask"].to(device).float()
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(forward(model, batch, args.use_aux, device), gt)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * gt.shape[0]
                seen += gt.shape[0]
                pbar.set_postfix(loss=loss_sum / max(seen, 1))
        scheduler.step()
        train_loss = loss_sum / max(seen, 1)

        probs, labels, groups, val_loss = predict_loader(model, val_loader, args.use_aux, device, region_names, criterion)
        sel = select_thresholds(probs, labels, groups, region_names, rule=args.threshold_rule)
        metrics = validation_metrics(sel, val_loss)
        logger.info("Epoch %d: train loss %.4f | %s", epoch + 1, train_loss, thresholds_summary(sel))
        writer.add_scalar("Train/Loss", train_loss, epoch)
        for k, v in metrics.items():
            writer.add_scalar(f"Val/{k}", v, epoch)

        if epoch < args.warmup_epochs:
            continue  # warm-up: no checkpoint, no early stopping
        score = metrics[MODEL_SELECTION_METRIC]
        if score > best_score:
            best_score, best_epoch, best_metrics, stale = score, epoch + 1, metrics, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "norm_stats": {k: v.detach().cpu() for k, v in train_ds.stats.items()},
                "config": cfg,
                "epoch": epoch + 1,
                "thresholds": {"F1": sel["F1"]["threshold"], "F2": sel["F2"]["threshold"]},
                "threshold_rule": args.threshold_rule,
                "threshold_selection": sel,
                "best_threshold": sel["F1"]["threshold"],  # kept for older scripts
                "val_metrics": metrics,
            }, exp_dir / "best_model.pth")
            (exp_dir / "thresholds.json").write_text(json.dumps(sel, indent=2))
            plot_pr(pr_points(probs, labels, groups, region_names), sel, exp_dir / "val_pr_curve.png")
            log_experiment(args, exp_dir, cfg, metrics, epoch + 1)
            logger.info("New best AUPRC %.4f at epoch %d; checkpoint saved.", score, epoch + 1)
        else:
            stale += 1
            if args.patience and stale >= args.patience:
                logger.info("Early stopping at epoch %d (no AUPRC gain for %d epochs).", epoch + 1, stale)
                break
        del probs, labels, groups

    writer.close()
    hours = (time.time() - start) / 3600
    logger.info("Trained %d epochs in %.2f h", epoch + 1, hours)
    if best_metrics is not None:
        logger.info("Best epoch %d: %s", best_epoch, json.dumps(best_metrics, indent=1))
    (exp_dir / "train_done.json").write_text(json.dumps({
        "best_epoch": best_epoch, "epochs_run": epoch + 1, "train_hours": round(hours, 4),
        "device": device_name(device), "metrics": best_metrics, "norm_stats": stats_to_json(train_ds.stats)}, indent=1))
    return exp_dir


if __name__ == "__main__":
    main()
