"""Training / validation splits over patch folders.

Two splits are available:

* ``blocked`` (default, paper Sect. 3.5.1): every region (Livigno, Nuuk, Pish)
  is cut by one straight line, the same for all events of that region. Patches
  entirely on one side are validation, patches entirely on the other side are
  training, and the patches that cross the line are dropped, so no validation
  patch shares a pixel, on any date, with a training patch. The line is placed
  so that the validation side holds about ``val_fraction`` of the region's
  positive patches. Every region contributes validation data, which the
  region-wise threshold rule (``utils/thresholds.py``) needs. The line can be
  placed with the patches of another size (``line_patch_size``), so that runs
  with different patch sizes validate on the same ground.
* ``events``: whole events are used for validation (the earlier code
  validated on ``Nuuk_20210411`` only).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.warp import transform_bounds
from tqdm import tqdm

from utils.thresholds import region_of

INDEX_VERSION = 1
SPLITS = ("blocked", "events")
SIDES = ("east", "west", "north", "south")

ALL_EVENTS = [
    "Livigno_20240403",
    "Livigno_20250129",
    "Livigno_20250318",
    "Nuuk_20160413",
    "Nuuk_20210411",
    "Pish_20230221",
]
TEST_EVENTS = ["Tromso_20241220"]
LEGACY_TRAIN_EVENTS = [e for e in ALL_EVENTS if e != "Nuuk_20210411"]
LEGACY_VAL_EVENTS = ["Nuuk_20210411"]

log = logging.getLogger(__name__)


def _patch_dirs(event_dir: Path) -> List[Path]:
    return sorted((p for p in event_dir.iterdir() if p.is_dir() and (p / "mask.tif").exists()),
                  key=lambda p: (len(p.name), p.name))


def scan_patches(patches_dir: Path, events: Sequence[str]) -> List[Dict]:
    """Footprint and label of every patch of ``events`` (cached per event).

    Each record: ``event``, ``region``, ``folder`` (absolute path), ``bounds``
    (left, bottom, right, top in the patch CRS), ``crs`` (WKT) and
    ``positive`` (the mask has at least one avalanche pixel).
    """
    patches_dir = Path(patches_dir)
    cache_dir = patches_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict] = []
    for event in events:
        event_dir = patches_dir / event
        if not event_dir.exists():
            log.warning("No patches for event %s in %s", event, patches_dir)
            continue
        dirs = _patch_dirs(event_dir)
        names = [d.name for d in dirs]
        cache = cache_dir / f"patch_index_v{INDEX_VERSION}_{event}.json"
        if cache.exists():
            data = json.loads(cache.read_text())
            if data.get("names") == names:
                for r in data["records"]:
                    r["folder"] = str(event_dir / r.pop("name"))
                records.extend(data["records"])
                continue
        recs = []
        for d in tqdm(dirs, desc=f"Indexing {event}", leave=False):
            with rasterio.open(d / "mask.tif") as src:
                m = src.read(1)
                bounds = tuple(src.bounds)
                crs = src.crs.to_wkt() if src.crs else ""
            recs.append({"event": event, "region": region_of(event), "name": d.name,
                         "bounds": list(bounds), "crs": crs, "positive": bool((m == 1).any())})
        tmp = cache.with_name(f"{cache.name}.{os.getpid()}")  # runs on two GPUs may index at the same time
        tmp.write_text(json.dumps({"names": names, "records": recs}))
        tmp.replace(cache)
        for r in recs:
            r["folder"] = str(event_dir / r.pop("name"))
        records.extend(recs)
    return records


def _bounds_in(rec: Dict, crs_ref: str) -> Tuple[float, float, float, float]:
    if not rec["crs"] or not crs_ref or rec["crs"] == crs_ref:
        return tuple(rec["bounds"])
    return transform_bounds(CRS.from_wkt(rec["crs"]), CRS.from_wkt(crs_ref), *rec["bounds"])


def _by_region(records: Sequence[Dict]) -> Dict[str, List[Dict]]:
    out = defaultdict(list)
    for r in records:
        out[r["region"]].append(r)
    return dict(sorted(out.items()))


def _extent(recs: Sequence[Dict], crs_ref: str, side: str):
    """Bounds (n, 4) of the patches in ``crs_ref``, and their two edges across the cut line."""
    b = np.array([_bounds_in(r, crs_ref) for r in recs])  # l, b, r, t
    return (b, b[:, 0], b[:, 2]) if side in ("east", "west") else (b, b[:, 1], b[:, 3])


def _cut_line(recs: Sequence[Dict], crs_ref: str, val_fraction: float, side: str) -> float:
    """Line that leaves about ``val_fraction`` of the positive patches of a region on its ``side``."""
    region = recs[0]["region"]
    _, lo, hi = _extent(recs, crs_ref, side)
    pos = np.array([r["positive"] for r in recs])
    if pos.sum() < 2:
        raise ValueError(f"region {region} has fewer than two positive patches; cannot split")
    if side in ("east", "north"):
        cands = np.unique(lo[pos])           # validation: lo >= s, training: hi <= s
        frac = np.array([(lo[pos] >= s).mean() for s in cands])
    else:
        cands = np.unique(hi[pos])           # validation: hi <= s, training: lo >= s
        frac = np.array([(hi[pos] <= s).mean() for s in cands])
    ok = (frac > 0) & (frac < 1)
    if not ok.any():
        raise ValueError(f"region {region}: no cut line leaves positives on both sides (do the patch files "
                         "have their map coordinates?)")
    k = np.flatnonzero(ok)[np.argmin(np.abs(frac[ok] - val_fraction))]
    return float(cands[k])


def blocked_split(records: Sequence[Dict], val_fraction: float = 0.2, side: str = "east",
                  line_records: Optional[Sequence[Dict]] = None):
    """Spatially blocked split, one cut line per region (see module docstring).

    The lines are placed with ``line_records`` (default: ``records`` themselves).
    Returns (train_records, val_records, info) where ``info[region]`` describes
    the line and the counts.
    """
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}")
    line_by_region = _by_region(records if line_records is None else line_records)

    train, val, info = [], [], {}
    for region, recs in _by_region(records).items():
        if region not in line_by_region:
            raise ValueError(f"region {region} has no patches to place its cut line with")
        crs_ref = line_by_region[region][0]["crs"]
        s = _cut_line(line_by_region[region], crs_ref, val_fraction, side)
        b, lo, hi = _extent(recs, crs_ref, side)
        pos = np.array([r["positive"] for r in recs])
        if side in ("east", "north"):
            is_val, is_train = lo >= s, hi <= s
        else:
            is_val, is_train = hi <= s, lo >= s
        if not (is_val & pos).any() or not (is_train & pos).any():
            raise ValueError(f"region {region}: the cut line leaves no positive patches on one side "
                             "(place the lines with the largest patch size)")
        for r, v, t in zip(recs, is_val, is_train):
            if v:
                val.append(r)
            elif t:
                train.append(r)
        vb = b[is_val]
        info[region] = {
            "side": side,
            "axis": "x" if side in ("east", "west") else "y",
            "cut": s,
            "crs": crs_ref,
            "events": sorted({r["event"] for r in recs}),
            "train_patches": int(is_train.sum()),
            "val_patches": int(is_val.sum()),
            "dropped_patches": int((~is_train & ~is_val).sum()),
            "train_positive": int((is_train & pos).sum()),
            "val_positive": int((is_val & pos).sum()),
            "val_bounds": [float(vb[:, 0].min()), float(vb[:, 1].min()), float(vb[:, 2].max()), float(vb[:, 3].max())],
        }
    return train, val, info


def event_split(records: Sequence[Dict], val_events: Sequence[str]):
    val_set = set(val_events)
    train = [r for r in records if r["event"] not in val_set]
    val = [r for r in records if r["event"] in val_set]
    counts = defaultdict(lambda: defaultdict(int))
    for name, part in (("train", train), ("val", val)):
        for r in part:
            counts[r["region"]][f"{name}_patches"] += 1
            counts[r["region"]][f"{name}_positive"] += int(r["positive"])
    info = {k: dict(v, val_events=[e for e in val_events if region_of(e) == k]) for k, v in counts.items()}
    return train, val, info


def make_split(patches_dir: Path, events: Sequence[str], split: str = "blocked",
               val_events: Sequence[str] = (), val_fraction: float = 0.2, side: str = "east",
               line_patch_size: Optional[int] = None):
    """Index the patches of ``events`` and split them. Returns (train, val, info).

    ``line_patch_size``: place the cut lines of the blocked split with the patches of
    that size (the sibling folder of ``patches_dir``) instead of these.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if split == "events":  # the blocked split uses ``events`` only, so a held-out region stays out
        events = list(events) + [e for e in val_events if e not in events]
    records = scan_patches(patches_dir, events)
    if split == "blocked":
        line_dir = Path(patches_dir).parent / str(line_patch_size) if line_patch_size else Path(patches_dir)
        line_records = None
        if line_dir.name != Path(patches_dir).name:
            if not line_dir.is_dir():
                raise FileNotFoundError(f"{line_dir}: the patches that place the cut lines are missing")
            line_records = scan_patches(line_dir, events)
        return blocked_split(records, val_fraction=val_fraction, side=side, line_records=line_records)
    return event_split(records, val_events)


def records_key(records: Sequence[Dict]) -> str:
    """Short hash identifying a list of patch folders."""
    h = hashlib.md5("\n".join(sorted(str(r["folder"]) for r in records)).encode()).hexdigest()
    return h[:12]


def split_config(args) -> Dict:
    """The split settings stored in a checkpoint, from parsed CLI args."""
    return {
        "split": args.split,
        "events": list(args.events),
        "val_events": list(args.val_events) if args.split == "events" else [],
        "val_fraction": args.val_fraction,
        "val_side": args.val_side,
        "split_patch_size": args.split_patch_size,
    }


def rebuild_split(patches_dir: Path, cfg: Dict):
    """Rebuild the training / validation split stored in a checkpoint config."""
    return make_split(patches_dir, cfg["events"], split=cfg["split"], val_events=cfg.get("val_events", []),
                      val_fraction=cfg.get("val_fraction", 0.2), side=cfg.get("val_side", "east"),
                      line_patch_size=cfg.get("split_patch_size"))
