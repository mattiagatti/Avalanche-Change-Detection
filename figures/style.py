"""Shared style of the paper figures: fonts, colours, sizes and map furniture.

Text is set with LaTeX (Computer Modern, as in the paper) when there is a
working LaTeX installation, otherwise with a serif fallback; ``--no-tex`` on
any figure script forces the fallback.
"""

from __future__ import annotations

import io
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

TEXT_WIDTH = 5.6   # in, the \linewidth of the paper (interact class, A4)
FONT_SIZE = 8

COLORS = {
    "tp": "#00976E",
    "fn": "#D55E00",
    "fp": "#0072B2",
    "tn": "#F0F0F0",
    "avalanche": "#B2182B",
    "addition": "#2166AC",
    "text": "#2B2B2B",
    "land": "#E3E3E3",
    "ocean": "#EEF3F8",
    "graticule": "#D6DCE2",
    "frame": "#757575",
    "increase": "#00E000",
    "decrease": "#E000E0",
}
# EAWS danger-level colours
DANGER = {1: "#CCFF66", 2: "#FFFF00", 3: "#FF9900", 4: "#FF0000", 5: "#000000"}

LATEX_PREAMBLE = r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{textcomp}\usepackage{amssymb}"
_TEX = False


def latex_works() -> bool:
    """Whether LaTeX can set the text of a PDF and of a PNG: some servers have only a part of it."""
    if shutil.which("latex") is None:
        return False
    fig = plt.figure(figsize=(1, 1))
    try:
        with matplotlib.rc_context({"text.usetex": True, "text.latex.preamble": LATEX_PREAMBLE, "font.family": "serif"}):
            fig.text(0.1, 0.5, r"Tromsø $10^{\circ}$")
            for fmt in ("pdf", "png"):
                fig.savefig(io.BytesIO(), format=fmt)
        return True
    except Exception as e:  # matplotlib raises several types: no package, no dvipng, no font
        print(f"LaTeX is installed but does not work here, using another serif font ({type(e).__name__})")
        return False
    finally:
        plt.close(fig)


def setup(tex: bool | None = None) -> bool:
    """Apply the paper style; returns whether LaTeX is used."""
    global _TEX
    use = latex_works() if tex is None else tex
    rc = {
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE - 1,
        "ytick.labelsize": FONT_SIZE - 1,
        "legend.fontsize": FONT_SIZE - 1,
        "text.color": COLORS["text"],
        "axes.edgecolor": COLORS["frame"],
        "axes.labelcolor": COLORS["text"],
        "xtick.color": COLORS["text"],
        "ytick.color": COLORS["text"],
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 0.9,
        "legend.frameon": False,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "font.family": "serif",
    }
    if use:
        rc.update({"text.usetex": True,
                   "text.latex.preamble": LATEX_PREAMBLE})
    else:
        rc.update({"text.usetex": False, "font.serif": ["CMU Serif", "Latin Modern Roman", "STIX Two Text",
                                                       "DejaVu Serif"],
                   "mathtext.fontset": "stix"})
    plt.rcParams.update(rc)
    _TEX = use
    return use


def tex_safe(s: str) -> str:
    """Escape LaTeX special characters when LaTeX is used."""
    if not _TEX:
        return s
    for a, b in (("\\", r"\textbackslash{}"), ("%", r"\%"), ("&", r"\&"), ("_", r"\_"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def deg(value: float, hemi: str) -> str:
    return (f"{value:.1f}" + (r"\textdegree{}" if _TEX else "°") + hemi)


def save(fig, out_dir: Path, name: str, png: bool = True) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / f"{name}.pdf"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.01)
    if png:
        fig.savefig(out_dir / f"{name}.png", bbox_inches="tight", pad_inches=0.01, dpi=300)
    plt.close(fig)
    print(f"Written {pdf}")
    return pdf


# --------------------------------------------------------------------------- #
# Rasters
# --------------------------------------------------------------------------- #
def hillshade(dem: np.ndarray, pixel: float, azimuth: float = 315.0, altitude: float = 45.0,
              z: float = 1.0) -> np.ndarray:
    """Shaded relief in [0, 1] (NaN where the DEM is NaN)."""
    d = np.where(np.isfinite(dem), dem, np.nanmean(dem) if np.isfinite(dem).any() else 0.0)
    dy, dx = np.gradient(d * z, pixel)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    az, alt = np.radians(360.0 - azimuth + 90.0), np.radians(altitude)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    hs = np.clip(hs, 0, 1)
    hs[~np.isfinite(dem)] = np.nan
    return hs


def stretch(a: np.ndarray, lo: float = 2, hi: float = 98, ref: np.ndarray | None = None) -> np.ndarray:
    """Linear stretch to [0, 1] between percentiles of ``ref`` (default ``a``), NaN-safe."""
    r = a if ref is None else ref
    v = r[np.isfinite(r)]
    if v.size == 0:
        return np.zeros_like(a, dtype=float)
    p0, p1 = np.percentile(v, (lo, hi))
    if p1 <= p0:
        p0, p1 = float(v.min()), float(v.max()) + 1e-9
    return np.clip((a - p0) / (p1 - p0), 0, 1)


def minmax(a: np.ndarray) -> np.ndarray:
    v = a[np.isfinite(a)]
    if v.size == 0 or v.max() == v.min():
        return np.zeros_like(a, dtype=float)
    return np.clip((a - v.min()) / (v.max() - v.min()), 0, 1)


def block_reduce_classes(classes: np.ndarray, k: int, priority=(3, 2, 1, 0), nodata: int = 255) -> np.ndarray:
    """Downsample a class raster by k x k blocks, keeping the highest-priority class present
    (small objects stay visible on overview maps)."""
    if k <= 1:
        return classes
    h, w = (classes.shape[0] // k) * k, (classes.shape[1] // k) * k
    c = classes[:h, :w].reshape(h // k, k, w // k, k)
    out = np.full((h // k, w // k), nodata, classes.dtype)
    for cls in reversed(priority):  # lowest priority first, overwritten by higher ones
        out[(c == cls).any(axis=(1, 3))] = cls
    return out


def block_mean(a: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return a
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return np.nanmean(a[:h, :w].reshape(h // k, k, w // k, k), axis=(1, 3))


# --------------------------------------------------------------------------- #
# Map furniture (axes in data units of metres, or pixels with ``units_per_m``)
# --------------------------------------------------------------------------- #
def clean_axes(ax, frame: bool = True, lw: float = 0.6):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(frame)
        s.set_linewidth(lw)
        s.set_edgecolor(COLORS["frame"])


def scale_bar_segments(ax, x0: float, y0: float, km_ticks, units_per_m: float = 1.0, height: float = None,
                       fontsize: float = FONT_SIZE - 1):
    """Alternating black / white bar with labels above the ticks, e.g. ticks (0, 1, 2) km.
    ``x0, y0``: left end in data units; y grows upwards in data units."""
    ticks = [t * 1000 * units_per_m for t in km_ticks]
    height = height or 0.012 * abs(np.diff(ax.get_ylim())[0])
    for i in range(len(ticks) - 1):
        ax.add_patch(Rectangle((x0 + ticks[i], y0), ticks[i + 1] - ticks[i], height,
                               facecolor="black" if i % 2 == 0 else "white", edgecolor="black", lw=0.5, zorder=20))
    for t, km in zip(ticks, km_ticks):
        label = f"{km:g}" + (r"\,km" if (_TEX and km == km_ticks[-1]) else (" km" if km == km_ticks[-1] else ""))
        ax.text(x0 + t, y0 + height * 1.8, label, ha="center" if km != km_ticks[-1] else "left",
                va="bottom", fontsize=fontsize, zorder=21)


def scale_bar_solid(ax, x0: float, y0: float, length_m: float, label: str, units_per_m: float = 1.0,
                    box: bool = True, fontsize: float = FONT_SIZE - 1, height: float = None):
    """Solid bar with its label above; optional white box behind (for image backgrounds)."""
    L = length_m * units_per_m
    yr = abs(np.diff(ax.get_ylim())[0])
    height = height or 0.025 * yr
    if box:
        ax.add_patch(FancyBboxPatch((x0 - 0.02 * yr, y0 - 0.02 * yr), L + 0.04 * yr, height + 0.16 * yr,
                                    boxstyle="round,pad=0,rounding_size=%g" % (0.02 * yr),
                                    facecolor="white", edgecolor="none", alpha=0.85, zorder=19))
    ax.add_patch(Rectangle((x0, y0), L, height, facecolor="black", edgecolor="none", zorder=20))
    ax.text(x0, y0 + height + 0.02 * yr, label, ha="left", va="bottom", fontsize=fontsize, zorder=21)


def north_arrow(ax, x: float, y: float, size: float, fontsize: float = FONT_SIZE - 1):
    """Small north arrow with 'N' above, at (x, y) in data units (tip at y)."""
    from matplotlib.patches import Polygon
    w = size * 0.35
    ax.add_patch(Polygon([[x, y], [x - w, y - size], [x, y - 0.7 * size]], closed=True, facecolor="black",
                         edgecolor="black", lw=0.4, zorder=20))
    ax.add_patch(Polygon([[x, y], [x + w, y - size], [x, y - 0.7 * size]], closed=True, facecolor="white",
                         edgecolor="black", lw=0.4, zorder=20))
    ax.text(x, y + 0.15 * size, "N", ha="center", va="bottom", fontsize=fontsize, zorder=21)


def label_box(ax, x: float, y: float, text: str, ha="left", va="top", fontsize: float = FONT_SIZE - 1,
              transform=None):
    ax.text(x, y, text, ha=ha, va=va, fontsize=fontsize, zorder=22, transform=transform or ax.transData,
            bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.25", facecolor="white", edgecolor="black", lw=0.5))


def legend_patches(ax_or_fig, items, loc="lower center", ncol=None, bbox=None, handlelength=1.4, **kw):
    """Legend of filled patches / lines: items = [(label, colour, kind)], kind 'patch' or 'line'."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = []
    for label, color, kind in items:
        if kind == "line":
            handles.append(Line2D([], [], color=color, lw=0.9, label=label))
        elif kind == "marker":
            handles.append(Line2D([], [], color=color, marker="v", ls="none", ms=4, label=label))
        else:
            handles.append(Patch(facecolor=color, edgecolor="none", label=label))
    return ax_or_fig.legend(handles=handles, loc=loc, ncol=ncol or len(items), bbox_to_anchor=bbox,
                            handlelength=handlelength, handleheight=0.8, columnspacing=1.2, borderaxespad=0, **kw)
