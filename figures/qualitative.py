#!/usr/bin/env python3
"""Figure 5 (qualitative.pdf): visual results for three Tromsø test patches.

Per row (one patch): VV and VH composites of the pre- and post-event
backscatter (red and blue: pre-event, green: post-event, one joint 2-98 %
stretch per composite, so green marks an increase and magenta a decrease),
the predicted probability, and the error map of the thresholded and closed
prediction (``prob >= τ``, 3 x 3 closing) against the reference mask.

Defaults: patch folders 134, 143 and 175 of Tromso_20241220 at the checkpoint's
patch size, τF1 of the checkpoint.

Example::

    python figures/qualitative.py --model-ckpt exp/swinunet_128/best_model.pth --out figures/out
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.avalanches import AvalancheDataset  # noqa: E402
from dataset.splits import scan_patches  # noqa: E402
from figures import style  # noqa: E402
from utils.checkpoint import checkpoint_stats, checkpoint_thresholds, load_model, resolve_thresholds  # noqa: E402
from utils.morph import morph_close  # noqa: E402
from utils.runtime import get_device  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

VH, VV = 0, 1


def read_db(path):
    with rasterio.open(path) as src:
        a = src.read().astype(np.float32)
        if src.nodata is not None and not np.isnan(src.nodata):
            a[a == src.nodata] = np.nan
        return a, abs(src.transform.a)


def composite(pre: np.ndarray, post: np.ndarray) -> np.ndarray:
    joint = np.concatenate([pre[np.isfinite(pre)], post[np.isfinite(post)]])
    p, q = style.stretch(pre, ref=joint), style.stretch(post, ref=joint)
    rgb = np.stack([p, q, p], axis=-1)
    return np.nan_to_num(rgb, nan=0.0)


def error_rgb(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    from matplotlib.colors import to_rgb
    out = np.empty(gt.shape + (3,))
    out[:] = to_rgb(style.COLORS["tn"])
    out[gt & pred] = to_rgb(style.COLORS["tp"])
    out[gt & ~pred] = to_rgb(style.COLORS["fn"])
    out[~gt & pred] = to_rgb(style.COLORS["fp"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-ckpt", type=Path, required=True)
    ap.add_argument("--dataset-root", type=Path, default=None, help="Patches root (default: from the checkpoint).")
    ap.add_argument("--event", default="Tromso_20241220")
    ap.add_argument("--patch-ids", nargs="+", default=["134", "143", "175"], help="Patch folder names.")
    ap.add_argument("--threshold", default="F1", help="F1, F2 or a number.")
    ap.add_argument("--no-morph", action="store_true")
    ap.add_argument("--scale-m", type=float, default=500.0)
    ap.add_argument("--width", type=float, default=4.9, help="Figure width (in); the paper uses natural size.")
    ap.add_argument("--no-tex", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("figures/out"))
    ap.add_argument("--name", default="qualitative")
    args = ap.parse_args(argv)
    style.setup(False if args.no_tex else None)

    device = get_device()
    model, cfg, ckpt = load_model(args.model_ckpt, device)
    root = Path(args.dataset_root or cfg.get("dataset_root"))
    patches_dir = root / str(cfg["patch_size"])
    name, thr = next(iter(resolve_thresholds([args.threshold], checkpoint_thresholds(ckpt, args.model_ckpt)).items()))
    recs = {Path(r["folder"]).name: r for r in scan_patches(patches_dir, [args.event])}
    missing = [i for i in args.patch_ids if i not in recs]
    if missing:
        raise SystemExit(f"patches {missing} not found in {patches_dir / args.event}")
    ds = AvalancheDataset(patches_dir, records=[recs[i] for i in args.patch_ids], apply_transform=False,
                          aux=cfg["aux"], input_encoding=cfg["input_encoding"], stats=checkpoint_stats(ckpt))

    rows = []
    model.eval()
    with torch.no_grad():
        for k, pid in enumerate(args.patch_ids):
            it = ds[k]
            pre, post = it["pre"][None].to(device), it["post"][None].to(device)
            logits = model(pre, post, it["aux"][None].to(device)) if cfg["use_aux"] else model(pre, post)
            prob = torch.sigmoid(logits).float()
            pred = (prob >= thr).float()
            if not args.no_morph:
                pred = morph_close(pred, kernel_size=3, iterations=1)
            folder = Path(recs[pid]["folder"])
            pre_db, px = read_db(folder / "pre.tif")
            post_db, _ = read_db(folder / "post.tif")
            gt = it["mask"][0].numpy().astype(bool)
            rows.append({"vv": composite(pre_db[VV], post_db[VV]), "vh": composite(pre_db[VH], post_db[VH]),
                         "prob": prob[0, 0].cpu().numpy(), "err": error_rgb(gt, pred[0, 0].cpu().numpy() > 0.5),
                         "px": px, "n": gt.shape[1]})

    n = len(rows)
    W, gap = args.width, 0.08
    s = (W - 3 * gap) / 4
    top, bottom = 0.23, 0.29
    H = n * s + (n - 1) * gap + top + bottom
    fig = plt.figure(figsize=(W, H))
    titles = ["VV composite", "VH composite", "Probability", "Error map"]
    for r, row in enumerate(rows):
        y = bottom + (n - 1 - r) * (s + gap)
        for c, key in enumerate(("vv", "vh", "prob", "err")):
            ax = fig.add_axes([c * (s + gap) / W, y / H, s / W, s / H])
            if key == "prob":
                ax.imshow(row[key], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            else:
                ax.imshow(row[key], interpolation="nearest")
            style.clean_axes(ax, lw=0.4)
            if r == 0:
                ax.set_title(titles[c], pad=6)
            if r == n - 1 and c == 0:
                ax.set_xlim(-0.5, row["n"] - 0.5)
                ax.set_ylim(row["n"] - 0.5, -0.5)
                L = args.scale_m / row["px"]
                x0, y0 = 0.06 * row["n"], 0.93 * row["n"]
                ax.add_patch(plt.Rectangle((x0 - 0.03 * row["n"], y0 - 0.16 * row["n"]), L + 0.06 * row["n"],
                                           0.21 * row["n"], facecolor="white", edgecolor="none", alpha=0.85,
                                           zorder=19))
                ax.add_patch(plt.Rectangle((x0, y0 - 0.025 * row["n"]), L, 0.025 * row["n"], facecolor="black",
                                           edgecolor="none", zorder=20))
                ax.text(x0, y0 - 0.05 * row["n"], f"{args.scale_m:g}" + (r"\,m" if plt.rcParams["text.usetex"] else " m"),
                        ha="left", va="bottom", fontsize=style.FONT_SIZE - 2, zorder=21)

    # legend row
    yl = (bottom - 0.20) / H
    lax = fig.add_axes([0, yl, 2 * s / W + gap / W, 0.1 / H])
    lax.axis("off")
    style.legend_patches(lax, [("backscatter increase", style.COLORS["increase"], "patch"),
                               ("decrease", style.COLORS["decrease"], "patch")], loc="center", ncol=2,
                         fontsize=style.FONT_SIZE - 1)
    cax = fig.add_axes([(2 * (s + gap) + 0.12) / W, yl + 0.02 / H, (s - 0.24) / W, 0.06 / H])
    cax.imshow(np.linspace(0, 1, 256)[None], cmap=LinearSegmentedColormap.from_list("g", ["black", "white"]),
               aspect="auto")
    style.clean_axes(cax, lw=0.4)
    fig.text((2 * (s + gap) + 0.09) / W, yl + 0.05 / H, "0", ha="right", va="center", fontsize=style.FONT_SIZE - 1)
    fig.text((3 * (s + gap) - gap - 0.09) / W, yl + 0.05 / H, "1", ha="left", va="center", fontsize=style.FONT_SIZE - 1)
    eax = fig.add_axes([3 * (s + gap) / W, yl, s / W, 0.1 / H])
    eax.axis("off")
    style.legend_patches(eax, [("TP", style.COLORS["tp"], "patch"), ("FN", style.COLORS["fn"], "patch"),
                               ("FP", style.COLORS["fp"], "patch")], loc="center", ncol=3,
                         fontsize=style.FONT_SIZE - 1, handlelength=1.0)
    style.save(fig, args.out, args.name)
    print(f"Patches {args.event} {args.patch_ids}, τ{name} = {thr:.4f}")


if __name__ == "__main__":
    main()
