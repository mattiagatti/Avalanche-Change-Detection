"""Read checkpoints: model configuration, normalisation statistics, thresholds.

Checkpoints written by ``train.py`` store a ``config``
dictionary (model, input encoding, auxiliary channels, split, seed) and both
operating points (``thresholds = {"F1": ..., "F2": ...}``), so evaluation
scripts rebuild exactly what was trained.

Older checkpoints only hold ``model_state_dict``, ``best_threshold`` and
``norm_stats``. For those the configuration is inferred from the weights
(auxiliary branch and its channel count, SAR input channels) and the input
encoding defaults to ``sentinel_single``, the encoding of the earlier code they
were trained with; override it with ``--input-encoding`` if needed. Their
``best_threshold`` came from the precision-floor rule; run
``tune_thresholds.py`` to compute τF1 and τF2 (written to ``thresholds.json``
next to the checkpoint).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from models.build import build_model
from utils.encoding import (
    DEFAULT_AUX,
    DEFAULT_INPUT_ENCODING,
    aux_in_channels,
    complete_stats,
    sar_in_channels,
)

log = logging.getLogger(__name__)

MODEL_KEYS = ("model", "model_size", "fusion_type", "patch_size", "use_aux", "aux", "input_encoding", "single_date",
              "encoder_stages")
MODEL_DEFAULTS = dict(model="swinunet", model_size="tiny", fusion_type="diff", use_aux=False,
                      aux=DEFAULT_AUX, input_encoding=DEFAULT_INPUT_ENCODING, single_date=False, encoder_stages=2)


def load_checkpoint(path, map_location="cpu") -> Dict:
    return torch.load(Path(path), weights_only=False, map_location=map_location)


def _legacy_config(ckpt: Dict) -> Dict:
    sd = ckpt["model_state_dict"]
    cfg = dict(MODEL_DEFAULTS, legacy=True, input_encoding="sentinel_single")
    cfg["use_aux"] = any(k.startswith("aux_encoder.") for k in sd)
    if cfg["use_aux"]:
        w = sd.get("aux_encoder.model.patch_embed.proj.weight")
        n = int(w.shape[1]) if w is not None else 2
        cfg["aux"] = {4: "dem_slope_aspect", 2: "lia_slope", 1: "lia"}.get(n, DEFAULT_AUX)
    w = sd.get("sar_encoder.model.patch_embed.proj.weight")
    if w is not None and int(w.shape[1]) == 4:
        cfg["input_encoding"] = "mask"
    if not any(k.startswith("sar_encoder.") for k in sd):
        cfg["model"] = None  # a baseline: the name must come from --model
    return cfg


def checkpoint_config(ckpt: Dict, overrides: Optional[Dict] = None) -> Dict:
    """Model / data configuration of a checkpoint; ``overrides`` win when not None."""
    if "config" in ckpt:
        cfg = dict(MODEL_DEFAULTS)
        cfg.update(ckpt["config"])
    else:
        cfg = _legacy_config(ckpt)
        log.warning("Checkpoint has no stored configuration (written by the earlier code); inferred: %s",
                    {k: cfg.get(k) for k in ("use_aux", "aux", "input_encoding")})
    for k, v in (overrides or {}).items():
        if v is not None:
            cfg[k] = v
    if cfg.get("model") is None:
        raise ValueError("cannot infer the model name from this checkpoint; pass --model")
    if cfg.get("patch_size") is None:
        raise ValueError("cannot infer the patch size from this checkpoint; pass --patch-size")
    return cfg


def build_from_config(cfg: Dict, device) -> torch.nn.Module:
    return build_model(
        cfg["model"],
        patch_size=int(cfg["patch_size"]),
        use_aux=bool(cfg["use_aux"]),
        model_size=cfg.get("model_size", "tiny"),
        fusion_type=cfg.get("fusion_type", "diff"),
        device=device,
        sar_in_channels=sar_in_channels(cfg["input_encoding"]),
        aux_in_channels=aux_in_channels(cfg["aux"]),
        single_date=bool(cfg.get("single_date", False)),
        encoder_stages=int(cfg.get("encoder_stages", 2)),
    )


def load_model(path, device, overrides: Optional[Dict] = None) -> Tuple[torch.nn.Module, Dict, Dict]:
    """Return (model in eval mode, config, raw checkpoint)."""
    ckpt = load_checkpoint(path)
    cfg = checkpoint_config(ckpt, overrides)
    model = build_from_config(cfg, device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg, ckpt


def checkpoint_stats(ckpt: Dict, stats_path: Optional[Path] = None) -> Dict[str, torch.Tensor]:
    """Normalisation statistics stored with the checkpoint (or read from ``stats_path``)."""
    if stats_path is not None:
        return complete_stats(json.loads(Path(stats_path).read_text()))
    if "norm_stats" not in ckpt:
        raise ValueError("checkpoint has no norm_stats; pass --stats-path")
    return complete_stats(ckpt["norm_stats"])


def checkpoint_thresholds(ckpt: Dict, path) -> Dict:
    """Operating points: {"F1": float, "F2": float or None, "source": str}."""
    if "thresholds" in ckpt:
        t = dict(ckpt["thresholds"])
        return {"F1": t.get("F1"), "F2": t.get("F2"), "source": f"checkpoint ({ckpt.get('threshold_rule', '?')} rule)"}
    side = Path(path).with_name("thresholds.json")
    if side.exists():
        t = json.loads(side.read_text())
        return {"F1": t["F1"]["threshold"], "F2": t["F2"]["threshold"], "source": f"{side} ({t.get('rule', '?')} rule)"}
    log.warning("No τF1/τF2 stored for %s; using its best_threshold as τF1 and no τF2. "
                "Run tune_thresholds.py to compute both.", path)
    return {"F1": float(ckpt.get("best_threshold", 0.5)), "F2": None, "source": "best_threshold (legacy)"}


def resolve_thresholds(specs, thresholds: Dict) -> Dict[str, float]:
    """Map names like ``F1``, ``F2`` or numbers like ``0.37`` to threshold values."""
    out = {}
    for s in specs:
        key = str(s).upper()
        if key in ("F1", "F2"):
            if thresholds.get(key) is None:
                log.warning("τ%s is not available for this checkpoint; skipped", key)
                continue
            out[key] = float(thresholds[key])
        else:
            out[f"t{float(s):g}"] = float(s)
    if not out:
        raise ValueError("no usable threshold")
    return out
