"""Operating-point selection and metrics from confusion counts.

Candidate thresholds are the unique predicted validation probabilities; a
pixel is positive when ``prob >= threshold`` (the same rule is used by every
evaluation script, see :func:`binarize`).

Selection rules (``--threshold-rule``):

* ``macro`` (default): maximise the mean over validation regions of the
  per-region F-beta. Every region weighs the same, however many pixels it
  contributes, so the operating point is not set by the largest region alone.
* ``worst``: maximise the lowest per-region F-beta.
* ``pooled``: maximise F-beta over all validation pixels pooled together (the
  protocol of the first submission).

τF1 uses beta = 1 and τF2 beta = 2; both come from the same model output.
"""

from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch

THRESHOLD_RULES = ("macro", "worst", "pooled")
DEFAULT_THRESHOLD_RULE = "macro"
BETAS = {"F1": 1.0, "F2": 2.0}

log = logging.getLogger(__name__)


def binarize(prob, thr: float):
    """The decision rule used everywhere: positive when prob >= thr."""
    return prob >= thr


def fbeta_from_counts(tp, fp, fn, beta: float):
    b2 = beta * beta
    if isinstance(tp, torch.Tensor):
        tp, fp, fn = tp.double(), fp.double(), fn.double()
        den = (1 + b2) * tp + b2 * fn + fp
        return torch.where(den > 0, (1 + b2) * tp / den.clamp(min=1e-12), torch.zeros_like(den))
    den = (1 + b2) * tp + b2 * fn + fp
    return float((1 + b2) * tp / den) if den > 0 else 0.0


def metrics_from_counts(tp: int, fp: int, fn: int, tn: Optional[int] = None) -> Dict[str, float]:
    tp, fp, fn = int(tp), int(fp), int(fn)
    out = {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": fbeta_from_counts(tp, fp, fn, 1.0),
        "f2": fbeta_from_counts(tp, fp, fn, 2.0),
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
    }
    if tn is not None:
        out["tn"] = int(tn)
    return out


def confusion_counts(pred, gt, valid=None):
    """(tp, fp, fn, tn) for boolean arrays or tensors of the same shape."""
    if isinstance(pred, torch.Tensor):
        pred, gt = pred.bool(), gt.bool()
        if valid is not None:
            pred, gt = pred[valid.bool()], gt[valid.bool()]
        tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum())
        fn = int((~pred & gt).sum()); tn = int((~pred & ~gt).sum())
        return tp, fp, fn, tn
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    if valid is not None:
        valid = np.asarray(valid, bool)
        pred, gt = pred[valid], gt[valid]
    tp = int(np.count_nonzero(pred & gt)); fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt)); tn = int(np.count_nonzero(~pred & ~gt))
    return tp, fp, fn, tn


def _as_tensor(x, dtype=None):
    if isinstance(x, torch.Tensor):
        return x if dtype is None else x.to(dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype)


def _counts_at(sorted_vals: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    """Number of values >= each candidate (``sorted_vals`` ascending)."""
    return sorted_vals.numel() - torch.searchsorted(sorted_vals, cand, right=False)


def _average_precision(tp: torch.Tensor, fp: torch.Tensor, n_pos: int) -> float:
    """AP over thresholds given counts at ascending candidates (as sklearn / torchmetrics)."""
    if n_pos == 0:
        return float("nan")
    tp, fp = tp.flip(0).double(), fp.flip(0).double()  # descending thresholds
    recall = tp / n_pos
    precision = torch.where(tp + fp > 0, tp / (tp + fp).clamp(min=1), torch.ones_like(tp))
    d_recall = torch.diff(recall, prepend=torch.zeros(1, dtype=recall.dtype, device=recall.device))
    return float((d_recall * precision).sum())


def select_thresholds(
    probs,
    labels,
    groups=None,
    group_names: Optional[Sequence[str]] = None,
    rule: str = DEFAULT_THRESHOLD_RULE,
    betas: Dict[str, float] = BETAS,
) -> Dict:
    """Pick τF1 and τF2 from validation probabilities.

    Args:
        probs: (N,) predicted probabilities (tensor or array, any device).
        labels: (N,) reference labels (bool / 0-1).
        groups: (N,) integer region index of every pixel, or None for one group.
        group_names: names of the regions, indexed by ``groups``.
        rule: ``macro``, ``worst`` or ``pooled`` (see module docstring).

    Returns:
        dict with ``rule``, ``groups``, ``auprc`` (pooled), ``auprc_per_group``,
        ``macro_auprc`` and, for every key of ``betas`` ("F1", "F2"), the chosen
        ``threshold``, the ``objective`` value, and the ``pooled`` and
        ``per_group`` metrics at that threshold.
    """
    if rule not in THRESHOLD_RULES:
        raise ValueError(f"rule must be one of {THRESHOLD_RULES}")
    probs = _as_tensor(probs).float().flatten()
    labels = _as_tensor(labels).bool().flatten().to(probs.device)
    if groups is None:
        groups = torch.zeros_like(probs, dtype=torch.long)
        group_names = ["all"]
    groups = _as_tensor(groups).long().flatten().to(probs.device)
    if group_names is None:
        group_names = [str(int(g)) for g in torch.unique(groups).tolist()]
    if probs.numel() == 0:
        raise ValueError("no validation pixels")

    cand = torch.unique(probs)  # ascending
    n_cand = cand.numel()
    pooled_tp = torch.zeros(n_cand, dtype=torch.long, device=probs.device)
    pooled_fp = torch.zeros_like(pooled_tp)
    acc = {k: (torch.full((n_cand,), float("inf"), dtype=torch.float64, device=probs.device)
               if rule == "worst" else torch.zeros(n_cand, dtype=torch.float64, device=probs.device))
           for k in betas}
    n_used, ap_group, n_pos_total = 0, {}, 0
    present = []

    for gi, name in enumerate(group_names):
        sel = groups == gi
        if not bool(sel.any()):
            continue
        present.append((gi, name))
        pos = torch.sort(probs[sel & labels]).values
        neg = torch.sort(probs[sel & ~labels]).values
        tp = _counts_at(pos, cand)
        fp = _counts_at(neg, cand)
        pooled_tp += tp
        pooled_fp += fp
        n_pos = pos.numel()
        n_pos_total += n_pos
        ap_group[name] = _average_precision(tp, fp, n_pos)
        if rule == "pooled":
            continue
        if n_pos == 0:
            log.warning("Validation region %s has no positive pixels; it is left out of the %s rule.", name, rule)
            continue
        n_used += 1
        for k, beta in betas.items():
            f = fbeta_from_counts(tp, fp, n_pos - tp, beta)
            acc[k] = torch.minimum(acc[k], f) if rule == "worst" else acc[k] + f
        del tp, fp, pos, neg

    if rule != "pooled" and n_used == 0:
        raise ValueError("no validation region contains positive pixels")

    result = {
        "rule": rule,
        "groups": [n for _, n in present],
        "auprc": _average_precision(pooled_tp, pooled_fp, n_pos_total),
        "auprc_per_group": ap_group,
        "macro_auprc": float(np.nanmean([v for v in ap_group.values()])) if ap_group else float("nan"),
        "n_pixels": int(probs.numel()),
        "n_positive": int(n_pos_total),
    }
    for k, beta in betas.items():
        if rule == "pooled":
            score = fbeta_from_counts(pooled_tp, pooled_fp, n_pos_total - pooled_tp, beta)
        elif rule == "macro":
            score = acc[k] / n_used
        else:
            score = acc[k]
        # ties: keep the highest threshold
        idx = n_cand - 1 - int(torch.argmax(score.flip(0)))
        thr = float(cand[idx])
        pred = binarize(probs, thr)
        per_group = {}
        for gi, name in present:
            sel = groups == gi
            per_group[name] = metrics_from_counts(*confusion_counts(pred[sel], labels[sel]))
        result[k] = {
            "threshold": thr,
            "objective": float(score[idx]),
            "pooled": metrics_from_counts(*confusion_counts(pred, labels)),
            "per_group": per_group,
        }
    return result


def thresholds_summary(sel: Dict) -> str:
    parts = [f"rule={sel['rule']}", f"AUPRC={sel['auprc']:.4f}", f"macroAUPRC={sel['macro_auprc']:.4f}"]
    for k in BETAS:
        if k in sel:
            r = sel[k]
            groups = ", ".join(f"{g}:{m['f1' if k == 'F1' else 'f2']:.3f}" for g, m in r["per_group"].items())
            parts.append(f"τ{k}={r['threshold']:.4f} ({k} per region: {groups})")
    return " | ".join(parts)


def region_of(event: str) -> str:
    """Region name of an event folder (``Livigno_20240403`` -> ``Livigno``)."""
    return event.split("_")[0]


def group_index(names: Iterable[str]) -> List[str]:
    """Stable, sorted list of distinct names."""
    return sorted(set(names))


def pr_points(probs, labels, groups=None, group_names: Optional[Sequence[str]] = None, n: int = 501) -> Dict:
    """Precision and recall on a regular threshold grid, pooled and per region (for plots)."""
    probs = _as_tensor(probs).float().flatten()
    labels = _as_tensor(labels).bool().flatten().to(probs.device)
    grid = torch.linspace(0, 1, n, device=probs.device)
    parts = {"pooled": torch.ones_like(labels)}
    if groups is not None:
        groups = _as_tensor(groups).long().flatten().to(probs.device)
        for gi, name in enumerate(group_names):
            parts[name] = groups == gi
    out = {}
    for name, sel in parts.items():
        if not bool(sel.any()):
            continue
        pos = torch.sort(probs[sel & labels]).values
        neg = torch.sort(probs[sel & ~labels]).values
        tp = _counts_at(pos, grid).double()
        fp = _counts_at(neg, grid).double()
        prec = torch.where(tp + fp > 0, tp / (tp + fp).clamp(min=1), torch.ones_like(tp))
        rec = tp / max(pos.numel(), 1)
        out[name] = {"threshold": grid.tolist(), "precision": prec.tolist(), "recall": rec.tolist()}
    return out


# --------------------------------------------------------------------------- #
# Oracle thresholds (chosen on the test data itself: an upper bound)
# --------------------------------------------------------------------------- #
def oracle_candidates(probs, labels, extra: Sequence[float] = (), n_tail: int = 60, n_lin: int = 30,
                      n_local: int = 41, sample: int = 2_000_000, seed: int = 0) -> np.ndarray:
    """Candidate thresholds for a search on post-processed (closed) maps.

    The exact pooled F1 / F2 optima of the raw scores, a log-spaced grid of upper
    quantiles (where avalanche pixels sit), a linear grid over the score range,
    a fine local grid around the raw optima, and ``extra`` (e.g. the validation
    thresholds, so the oracle can never score below them).
    """
    p = _as_tensor(probs, torch.float32).flatten()
    y = _as_tensor(labels).flatten().bool()
    sel = select_thresholds(p, y, rule="pooled")
    raw = [sel["F1"]["threshold"], sel["F2"]["threshold"]]
    v = p.numpy() if p.numel() <= sample else p[torch.from_numpy(
        np.random.default_rng(seed).choice(p.numel(), sample, replace=False))].numpy()
    lo, hi = float(v.min()), float(v.max())
    qs = np.quantile(v, 1 - np.logspace(-4, -0.1, n_tail))
    lin = np.linspace(lo, hi, n_lin)
    local = [t + np.linspace(-1, 1, n_local) * 0.3 * max(abs(t), 1e-3) for t in raw]
    cand = np.concatenate([qs, lin, *local, raw, np.asarray(list(extra), float)])
    cand = cand[np.isfinite(cand)]
    return np.unique(np.clip(cand, lo, hi)), raw


def oracle_search(count_fn, candidates: np.ndarray, betas: Dict[str, float] = BETAS, refine: int = 41) -> Dict:
    """Best threshold per F-beta when maps are post-processed.

    ``count_fn(thr) -> (tp, fp, fn)`` scores the final map at one threshold.
    Each beta's best candidate is refined once on a fine local grid. Ties go to
    the higher threshold. Returns ``{name: {"threshold": τ, "objective": F}}``.
    """
    cache = {}

    def score(t):
        t = float(t)
        if t not in cache:
            cache[t] = count_fn(t)
        return cache[t]

    for t in candidates:
        score(t)
    out = {}
    for name, beta in betas.items():
        def best_of(ts):
            vals = [(fbeta_from_counts(*score(t), beta=beta), t) for t in ts]
            return max(vals, key=lambda x: (x[0], x[1]))
        f, t = best_of(sorted(cache))
        srt = sorted(cache)
        i = srt.index(t)
        lo = srt[i - 1] if i > 0 else t
        hi = srt[i + 1] if i + 1 < len(srt) else t
        if refine and hi > lo:
            f, t = best_of(list(np.linspace(lo, hi, refine)) + [t])
        out[name] = {"threshold": float(t), "objective": float(f)}
    return out
