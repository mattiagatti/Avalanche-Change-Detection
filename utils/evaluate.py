"""Patch-level evaluation shared by ``test.py`` and the analysis scripts."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Optional, Tuple

import torch
from tqdm import tqdm

from utils.morph import morph_close
from utils.thresholds import (binarize, metrics_from_counts, oracle_candidates, oracle_search, region_of,
                              select_thresholds)


ORACLE_SUFFIX = "_oracle"


def _accumulate(counts, prob, gt, events, thresholds, morph):
    """Add the confusion counts of one batch at each threshold (after the optional closing)."""
    for name, thr in thresholds.items():
        pred = binarize(prob, thr).float()
        if morph is not None:
            pred = morph_close(pred, kernel_size=morph[0], iterations=morph[1])
        pred = pred.bool()
        tp = (pred & gt).flatten(1).sum(1)
        fp = (pred & ~gt).flatten(1).sum(1)
        fn = (~pred & gt).flatten(1).sum(1)
        tn = (~pred & ~gt).flatten(1).sum(1)
        for i, ev in enumerate(events):
            for key in ("__all__", f"event:{ev}", f"region:{region_of(ev)}"):
                c = counts[key][name]
                c[0] += int(tp[i]); c[1] += int(fp[i]); c[2] += int(fn[i]); c[3] += int(tn[i])


@torch.no_grad()
def evaluate_patches(
    model,
    loader,
    use_aux: bool,
    device,
    thresholds: Dict[str, float],
    morph: Optional[Tuple[int, int]] = (3, 1),
    keep_probs: bool = True,
    on_batch=None,
    predict=None,
    oracle: bool = True,
) -> Dict:
    """Score a patch loader at fixed thresholds.

    Pixels of all patches are pooled (overlapping patches count once per patch,
    as in the paper's patch-level tables). Each binary map is closed with a
    ``morph = (kernel, iterations)`` closing before scoring, unless None.

    ``predict(batch) -> (B, 1, H, W)`` replaces the model when given (the
    backscatter-difference baseline of ``analysis/sar_baseline.py`` scores
    in dB, so its thresholds are in dB too).

    With ``keep_probs`` the AUPRC is computed and, with ``oracle``, the
    thresholds that maximise F1 and F2 of the final (closed) maps of these very
    patches, reported under the names ``F1_oracle`` and ``F2_oracle``: the best
    any single threshold could do on the test data, an upper bound and not an
    operating point. The search covers the exact optima of the raw
    probabilities, a quantile grid, a fine grid around the optima and the given
    thresholds, so the oracle never scores below them.

    Returns ``{"overall": {thr: metrics}, "per_event": {event: {thr: metrics}},
    "per_region": {...}, "auprc": float, "auprc_per_region": {...},
    "oracle": {"F1": {"threshold": τ, **metrics}, "F2": {...}}}``.
    """
    if model is not None:
        model.eval()
    counts = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))  # [key][thr] -> tp, fp, fn, tn
    kept, regions = [], []
    for batch in tqdm(loader, desc="Testing", ncols=100):
        if predict is not None:
            prob = predict(batch).float()
        else:
            pre = batch["pre"].to(device)
            post = batch["post"].to(device)
            logits = model(pre, post, batch["aux"].to(device)) if use_aux else model(pre, post)
            prob = torch.sigmoid(logits).float()
        gt = batch["mask"].to(prob.device).bool()
        events = list(batch["event"])
        _accumulate(counts, prob, gt, events, thresholds, morph)
        if keep_probs:
            for ev in events:
                if region_of(ev) not in regions:
                    regions.append(region_of(ev))
            kept.append((prob.cpu(), gt.cpu(), events))
        if on_batch is not None:
            on_batch(batch, prob)

    out = {"thresholds": dict(thresholds), "morph": list(morph) if morph else None}
    if keep_probs and kept:
        probs = torch.cat([k[0].flatten() for k in kept])
        labels = torch.cat([k[1].flatten() for k in kept])
        groups = torch.cat([torch.tensor([regions.index(region_of(e)) for e in k[2]]).repeat_interleave(k[0][0].numel())
                            for k in kept])
        sel = select_thresholds(probs, labels, groups, regions, rule="pooled")
        out["auprc"] = sel["auprc"]
        out["auprc_per_region"] = sel["auprc_per_group"]
        if oracle:
            dev = device if predict is None else "cpu"
            P = torch.cat([k[0] for k in kept]).to(dev)
            G = torch.cat([k[1] for k in kept]).to(dev)
            cands, raw = oracle_candidates(probs, labels, extra=list(thresholds.values()))
            if morph is None:  # the exact optimum of the raw probabilities is the answer
                best = {f"F1{ORACLE_SUFFIX}": raw[0], f"F2{ORACLE_SUFFIX}": raw[1]}
            else:
                def count_fn(t, chunk=512):
                    tp = fp = fn = 0
                    for i in range(0, P.shape[0], chunk):
                        pred = morph_close(binarize(P[i:i + chunk], t).float(), kernel_size=morph[0],
                                           iterations=morph[1]).bool()
                        g = G[i:i + chunk]
                        tp += int((pred & g).sum()); fp += int((pred & ~g).sum()); fn += int((~pred & g).sum())
                    return tp, fp, fn
                found = oracle_search(count_fn, cands)
                best = {f"{k}{ORACLE_SUFFIX}": v["threshold"] for k, v in found.items()}
            i0 = 0
            for prob, gt, events in kept:
                n = prob.shape[0]
                _accumulate(counts, P[i0:i0 + n], G[i0:i0 + n], events, best, morph)
                i0 += n
            out["oracle_thresholds"] = best
            out["oracle_raw_thresholds"] = {"F1": raw[0], "F2": raw[1]}

    def table(key):
        return {name: metrics_from_counts(*c) for name, c in counts[key].items()}

    out.update({
        "overall": table("__all__"),
        "per_event": {k[6:]: table(k) for k in counts if k.startswith("event:")},
        "per_region": {k[7:]: table(k) for k in counts if k.startswith("region:")},
    })
    if "oracle_thresholds" in out:
        out["oracle"] = {k[:2]: {"threshold": t, **out["overall"][k]} for k, t in out["oracle_thresholds"].items()}
    return out


def format_results(res: Dict) -> str:
    lines = []
    head = f"{'subset':<28}{'thr':>10}{'tau':>8}{'P':>8}{'R':>8}{'F1':>8}{'F2':>8}{'IoU':>8}"
    taus = dict(res.get("thresholds", {}), **res.get("oracle_thresholds", {}))
    lines.append(head)
    rows = [("overall", res["overall"])]
    rows += [(f"region {k}", v) for k, v in sorted(res["per_region"].items())]
    rows += [(f"event {k}", v) for k, v in sorted(res["per_event"].items())]
    for label, tab in rows:
        for name, m in tab.items():
            t = taus.get(name)
            lines.append(f"{label:<28}{name:>10}{t if t is not None else float('nan'):8.4f}{m['precision']:8.4f}"
                         f"{m['recall']:8.4f}{m['f1']:8.4f}{m['f2']:8.4f}{m['iou']:8.4f}")
    if "oracle_thresholds" in res:
        lines.append("*_oracle: thresholds maximising F1 / F2 of the closed maps of these patches themselves "
                     "(upper bound, not an operating point)")
    if "auprc" in res:
        lines.append(f"AUPRC {res['auprc']:.4f}; per region: "
                     + ", ".join(f"{k} {v:.4f}" for k, v in res["auprc_per_region"].items()))
    return "\n".join(lines)
