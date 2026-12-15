"""Input encoding shared by training, patch testing and full-scene inference.

Every script that feeds SAR or terrain data to a model goes through
:func:`encode_sar` and :func:`build_aux`, so the patch dataset and the tiled
full-scene pipeline cannot drift apart.

SAR band order
--------------
``pre.tif`` and ``post.tif`` (written by ``preprocessing/patchify.py``) hold
two bands, **band 1 = VH, band 2 = VV** (HV and HH over Nuuk). The full-scene
stack uses the same order (``preVH, preVV, postVH, postVV``). Channel 0 of a
model input is therefore the cross-polarised band and channel 1 the
co-polarised one.

Invalid SAR values (paper, Sect. 3.2.8)
---------------------------------------
Backscatter is valid in [-40, 20] dB. Per-channel mean and standard deviation
are computed over valid observations only. After normalisation:

* values below -40 dB and non-finite values (radar shadow, no data) take the
  low sentinel ``s- = (-50 - mean) / std``;
* values above 20 dB (layover, strong point targets) take the high sentinel
  ``s+ = (30 - mean) / std``.

Other encodings are kept for the ablation (``scripts/encoding.sh``) and to evaluate old
checkpoints exactly as they were trained:

* ``sentinel_single``: every invalid value takes the low sentinel (the
  earlier code);
* ``mask``: invalid values set to 0 after normalisation, plus one binary
  validity mask per polarisation (4 input channels per date);
* ``clip``: values clipped to [-40, 20] dB (non-finite values to -40 dB) and
  normalised, with no sentinel and no mask.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

SAR_BANDS = ("VH", "VV")            # band 1, band 2 of pre.tif / post.tif
SAR_VALID_MIN_DB = -40.0
SAR_VALID_MAX_DB = 20.0
SENTINEL_LOW_DB = -50.0
SENTINEL_HIGH_DB = 30.0

INPUT_ENCODINGS = ("sentinel", "sentinel_single", "mask", "clip")
DEFAULT_INPUT_ENCODING = "sentinel"

# Terrain auxiliaries. The paper's auxiliary branch uses LIA and slope.
AUX_CHOICES = {
    "lia_slope": ("lia", "slope"),
    "lia": ("lia",),
    "slope": ("slope",),
    # Four channels used by the earlier code (elevation in metres,
    # slope / 90, sin and cos of aspect). Kept only to evaluate old checkpoints.
    "dem_slope_aspect": ("dem", "slope", "aspect_sin", "aspect_cos"),
}
DEFAULT_AUX = "lia_slope"


def sar_in_channels(encoding: str) -> int:
    """Channels per date seen by the SAR encoder."""
    _check_encoding(encoding)
    return 4 if encoding == "mask" else 2


def aux_in_channels(aux: str) -> int:
    return len(AUX_CHOICES[aux])


def aux_layers(aux: str) -> set:
    """Raster layers needed to build the auxiliary input."""
    need = set()
    for name in AUX_CHOICES[aux]:
        need.add("aspect" if name.startswith("aspect") else name)
    if "aspect" in need:
        need.add("slope")
    return need


def _check_encoding(encoding: str) -> None:
    if encoding not in INPUT_ENCODINGS:
        raise ValueError(f"input encoding must be one of {INPUT_ENCODINGS}, got {encoding!r}")


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def valid_sar(x: np.ndarray) -> np.ndarray:
    """Boolean mask of valid backscatter values (finite and in [-40, 20] dB)."""
    return np.isfinite(x) & (x >= SAR_VALID_MIN_DB) & (x <= SAR_VALID_MAX_DB)


class SarMoments:
    """Running per-channel sums over valid SAR values (for mean / std)."""

    def __init__(self, channels: int = 2) -> None:
        self.s = np.zeros(channels, np.float64)
        self.s2 = np.zeros(channels, np.float64)
        self.n = np.zeros(channels, np.float64)

    def update(self, x: np.ndarray) -> None:
        """``x``: (C, H, W) backscatter in dB."""
        for c in range(x.shape[0]):
            v = x[c][valid_sar(x[c])].astype(np.float64)
            self.s[c] += v.sum()
            self.s2[c] += (v ** 2).sum()
            self.n[c] += v.size

    def stats(self) -> Dict[str, torch.Tensor]:
        n = np.maximum(self.n, 1)
        mean = self.s / n
        std = np.sqrt(np.maximum(self.s2 / n - mean ** 2, 1e-12))
        return complete_stats({"img_mean": torch.tensor(mean, dtype=torch.float32),
                               "img_std": torch.tensor(std, dtype=torch.float32)})


def complete_stats(stats: Dict) -> Dict[str, torch.Tensor]:
    """Return stats as float tensors with both sentinels.

    Accepts the ``stats.json`` / ``norm_stats`` dictionaries written by the
    earlier code (``img_mean``, ``img_std``, ``sentinel_z_img``) and adds the
    missing entries. ``sentinel_z_img`` is kept as an alias of the low sentinel.
    """
    out = {k: torch.as_tensor(v, dtype=torch.float32).flatten() for k, v in stats.items()
           if k in ("img_mean", "img_std", "sentinel_z_img", "sentinel_z_low", "sentinel_z_high")}
    mean, std = out["img_mean"], out["img_std"]
    out["sentinel_z_low"] = (SENTINEL_LOW_DB - mean) / std
    out["sentinel_z_high"] = (SENTINEL_HIGH_DB - mean) / std
    out["sentinel_z_img"] = out["sentinel_z_low"]
    return out


def stats_to_json(stats: Dict[str, torch.Tensor]) -> Dict[str, list]:
    return {k: torch.as_tensor(v).flatten().tolist() for k, v in stats.items()}


# --------------------------------------------------------------------------- #
# Encoding
# --------------------------------------------------------------------------- #
def encode_sar(x_db: torch.Tensor, stats: Dict[str, torch.Tensor], encoding: str = DEFAULT_INPUT_ENCODING) -> torch.Tensor:
    """Normalise backscatter in dB and encode invalid values.

    Args:
        x_db: (C, H, W) or (B, C, H, W) float tensor in dB; NaN marks no data.
        stats: output of :func:`complete_stats` (per-channel tensors of length C).
        encoding: one of :data:`INPUT_ENCODINGS`.

    Returns:
        A finite tensor of shape (C, H, W) / (B, C, H, W), or with 2C channels
        for the ``mask`` encoding (normalised values first, then the masks).
    """
    _check_encoding(encoding)
    ch_dim = 0 if x_db.dim() == 3 else 1
    shape = [1] * x_db.dim()
    shape[ch_dim] = -1

    def per_channel(key):
        return stats[key].to(device=x_db.device, dtype=x_db.dtype).view(shape)

    mean, std = per_channel("img_mean"), per_channel("img_std")
    finite = torch.isfinite(x_db)

    if encoding == "clip":
        x = torch.where(finite, x_db, torch.full_like(x_db, SAR_VALID_MIN_DB))
        x = x.clamp(SAR_VALID_MIN_DB, SAR_VALID_MAX_DB)
        return (x - mean) / std

    x = torch.where(finite, x_db, torch.zeros_like(x_db))
    low = ~finite | (x < SAR_VALID_MIN_DB)
    high = finite & (x > SAR_VALID_MAX_DB)
    z = (x - mean) / std

    if encoding == "mask":
        invalid = low | high
        z = torch.where(invalid, torch.zeros_like(z), z)
        return torch.cat([z, invalid.to(z.dtype)], dim=ch_dim)

    s_low = per_channel("sentinel_z_low").expand_as(z)
    z = torch.where(low, s_low, z)
    if encoding == "sentinel":
        s_high = per_channel("sentinel_z_high").expand_as(z)
        z = torch.where(high, s_high, z)
    else:  # sentinel_single
        z = torch.where(high, s_low, z)
    return z


def build_aux(aux: str, lia: Optional[np.ndarray] = None, slope: Optional[np.ndarray] = None,
              dem: Optional[np.ndarray] = None, aspect: Optional[np.ndarray] = None) -> np.ndarray:
    """Stack the terrain auxiliaries as a (k, H, W) float32 array.

    LIA (degrees) is divided by 180 and slope (degrees) by 90, so both lie in
    [0, 1]. Non-finite values are set to 0.
    """
    chans = []
    for name in AUX_CHOICES[aux]:
        if name == "lia":
            chans.append(lia / 180.0)
        elif name == "slope":
            chans.append(slope / 90.0)
        elif name == "dem":
            chans.append(dem)
        elif name in ("aspect_sin", "aspect_cos"):
            undef = (~np.isfinite(aspect)) | (~np.isfinite(slope)) | (slope < 1.0)
            theta = np.deg2rad(np.where(np.isfinite(aspect), aspect, 0.0))
            v = np.sin(theta) if name == "aspect_sin" else np.cos(theta)
            chans.append(np.where(undef, 0.0, v))
    out = np.stack(chans, axis=0).astype(np.float32)
    out[~np.isfinite(out)] = 0.0
    return out
