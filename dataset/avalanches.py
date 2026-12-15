"""Patch dataset for bi-temporal avalanche change detection.

Each patch folder (written by ``preprocessing/patchify.py``) holds
``pre.tif`` and ``post.tif`` (band 1 = VH, band 2 = VV, in dB), ``lia.tif``,
``slope.tif``, ``dem.tif``, ``aspect.tif`` and ``mask.tif`` (1 = avalanche).

SAR values are normalised and invalid values encoded by
:func:`utils.encoding.encode_sar` (two sentinels by default, as in the
paper); the auxiliary input is built by :func:`utils.encoding.build_aux`
(LIA and slope by default).
"""

from __future__ import annotations

import json
import os
import random
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import rasterio
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from dataset.splits import records_key, scan_patches
from utils.encoding import (
    DEFAULT_AUX,
    DEFAULT_INPUT_ENCODING,
    SarMoments,
    aux_layers,
    build_aux,
    complete_stats,
    encode_sar,
    stats_to_json,
)

FILES = {
    "pre": "pre.tif",
    "post": "post.tif",
    "lia": "lia.tif",
    "slope": "slope.tif",
    "dem": "dem.tif",
    "aspect": "aspect.tif",
    "mask": "mask.tif",
}


@lru_cache(maxsize=256)  # per process / worker
def _read_raster_cached(path_str: str) -> np.ndarray:
    """Raw raster values as float32 (B, H, W); the nodata value becomes NaN."""
    with rasterio.open(path_str) as src:
        img = src.read().astype("float32")
        if src.nodata is not None and not np.isnan(src.nodata):
            img[img == src.nodata] = np.nan
    return img


def read_raster(path, band: Optional[int] = None) -> np.ndarray:
    arr = _read_raster_cached(str(path))
    return (arr if band is None else arr[band]).copy()


class AvalancheDataset(Dataset):
    def __init__(
        self,
        patches_dir,
        events: Optional[Sequence[str]] = None,
        records: Optional[Sequence[Dict]] = None,
        apply_transform: bool = True,
        aux: str = DEFAULT_AUX,
        input_encoding: str = DEFAULT_INPUT_ENCODING,
        stats: Optional[Dict] = None,
        stats_path: Optional[Path] = None,
        gdal_cache_mb: Optional[int] = None,
    ):
        """
        Args:
            patches_dir: folder with one sub-folder per event (``<root>/<patch size>``).
            events: events to load (ignored when ``records`` is given).
            records: patch records from :mod:`dataset.splits` (a split part).
            apply_transform: geometric and radiometric augmentation.
            aux: auxiliary input, a key of ``utils.encoding.AUX_CHOICES``.
            input_encoding: SAR encoding, see ``utils.encoding``.
            stats: normalisation statistics to use (validation and test sets
                must reuse the training statistics). When None they are loaded
                from, or computed and saved to, ``stats_path``.
            stats_path: defaults to ``<patches_dir>/stats_<hash of the patch list>.json``.
            gdal_cache_mb: optional GDAL block cache size.
        """
        self.patches_dir = Path(patches_dir)
        self.apply_transform = apply_transform
        self.aux = aux
        self.input_encoding = input_encoding
        self._aux_layers = aux_layers(aux)

        self._rio_env = None
        if gdal_cache_mb is not None:
            self._rio_env = rasterio.Env(GDAL_CACHEMAX=int(gdal_cache_mb))
            self._rio_env.__enter__()

        if records is None:
            if events is None:
                raise ValueError("give events or records")
            records = scan_patches(self.patches_dir, events)
        self.records = list(records)
        self.folders: List[Dict[str, Path]] = [
            {k: Path(r["folder"]) / f for k, f in FILES.items()} for r in self.records
        ]
        self.is_positive = [bool(r["positive"]) for r in self.records]
        self.event_of = [r["event"] for r in self.records]

        if stats is not None:
            self.stats = complete_stats(stats)
        else:
            self.stats_path = Path(stats_path) if stats_path else self.patches_dir / f"stats_{records_key(self.records)}.json"
            self.stats = self._load_or_compute_stats()

    # ---------------------- PyTorch protocol ----------------------
    def __len__(self):
        return len(self.folders)

    def __getitem__(self, idx):
        paths = self.folders[idx]
        pre = torch.from_numpy(read_raster(paths["pre"]))     # (2, H, W) dB
        post = torch.from_numpy(read_raster(paths["post"]))
        layers = {k: read_raster(paths[k], 0) for k in self._aux_layers}
        aux = torch.from_numpy(build_aux(self.aux, **layers))
        mask = torch.from_numpy(read_raster(paths["mask"], 0) == 1).unsqueeze(0)  # (1, H, W) bool

        if self.apply_transform:
            pre, post, aux, mask = self._geom_aug(pre, post, aux, mask)

        pre = encode_sar(pre, self.stats, self.input_encoding)
        post = encode_sar(post, self.stats, self.input_encoding)

        if self.apply_transform:
            pre, post, aux = self._radiom_aug_z(pre, post, aux)

        return {
            "pre": pre,      # (2, H, W), or (4, H, W) with the mask encoding
            "post": post,
            "aux": aux,      # (k, H, W)
            "mask": mask,    # (1, H, W)
            "event": self.event_of[idx],
            "index": idx,
        }

    # ---------------------- Augmentation ----------------------
    def _geom_aug(self, pre, post, aux, mask):
        # 8-way rigid pose
        if random.random() < 0.5:
            pre, post, aux, mask = map(TF.hflip, (pre, post, aux, mask))
        k = random.randint(0, 3)
        if k:
            pre, post, aux, mask = (torch.rot90(t, k, (1, 2)) for t in (pre, post, aux, mask))
        # mild affine jitter
        if random.random() < 0.5:
            ang = random.uniform(-7, 7)
            trans = [random.uniform(-2, 2), random.uniform(-2, 2)]
            scl = random.uniform(0.95, 1.05)
            shr = random.uniform(-3, 3)
            kw = dict(angle=ang, translate=trans, scale=scl, shear=shr)
            pre = TF.affine(pre, interpolation=InterpolationMode.BILINEAR, **kw)
            post = TF.affine(post, interpolation=InterpolationMode.BILINEAR, **kw)
            aux = TF.affine(aux, interpolation=InterpolationMode.BILINEAR, **kw)
            mask = TF.affine(mask, interpolation=InterpolationMode.NEAREST, **kw)
        return pre, post, aux, mask

    @staticmethod
    def _radiom_aug_z(pre_z, post_z, aux_z):
        # Noise and gain on the normalised backscatter channels only (never on masks).
        if random.random() < 0.5:
            pre_z[:2] += torch.randn_like(pre_z[:2]) * 0.05
            post_z[:2] += torch.randn_like(post_z[:2]) * 0.05
        if random.random() < 0.5:
            gain = 1.0 + random.uniform(-0.03, 0.03)
            pre_z[:2] *= gain
            post_z[:2] *= gain
        if random.random() < 0.5:
            aux_z += torch.randn_like(aux_z) * 0.02
        if random.random() < 0.5:
            aux_z *= 1.0 + random.uniform(-0.05, 0.05)
            aux_z += random.uniform(-0.05, 0.05)
        return pre_z, post_z, aux_z

    # ---------------------- Statistics ----------------------
    def _load_or_compute_stats(self):
        if self.stats_path.exists():
            print(f"Loading dataset statistics from {self.stats_path}")
            return complete_stats(json.loads(self.stats_path.read_text()))
        print(f"Computing dataset statistics over {len(self)} patches...")
        moments = SarMoments(2)
        for paths in tqdm(self.folders, desc="Computing mean/std"):
            moments.update(read_raster(paths["pre"]))
            moments.update(read_raster(paths["post"]))
        stats = moments.stats()
        tmp = self.stats_path.with_name(f"{self.stats_path.name}.{os.getpid()}")
        tmp.write_text(json.dumps(stats_to_json(stats), indent=2))
        tmp.replace(self.stats_path)
        return stats

    def __del__(self):
        if getattr(self, "_rio_env", None) is not None:
            try:
                self._rio_env.__exit__(None, None, None)
            except Exception:
                pass
