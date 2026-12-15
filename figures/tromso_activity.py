#!/usr/bin/env python3
"""The avalanche activity mapped over Tromsø.

(a) Thematic map on a colour DEM with hillshade: objects of the F1 map, the
    additions of the F2 map (F2 objects that share no pixel with the F1 map),
    the outlines of the reference polygons and, if given, the NVE
    snow-avalanche susceptibility zones.
(b) Elevation of the objects (median per object): reference, F1 and the F2
    additions, split into true positives (touching the reference) and false
    positives.
(c) Aspect of the objects (mean per object), share per 45-degree sector.
(d) Weather between the acquisitions: hourly air temperature (ERA5-Land),
    daily rain and snow water equivalent (ERA5), the Varsom danger level per
    day, the days with avalanches reported in regObs (registrations that give
    a number of avalanches), and the two Sentinel-1 acquisition days.

Inputs come from ``analysis/inventory.py`` (``--inventory``) and
``analysis/fetch_context.py`` (``--context``).

Example::

    python figures/tromso_activity.py --inventory results/inventory \\
        --event-path /path/to/AvalCD/Tromso_20241220 --context external/context \\
        --nve external/nve_snoskred_aktsomhet.gpkg --out figures/out
"""

import argparse
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figures import style  # noqa: E402
from utils.scene import read_layer  # noqa: E402

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

HYPSO = LinearSegmentedColormap.from_list("hypso", ["#7A9A72", "#B5BF8E", "#D9CBA0", "#C9B49A", "#E9E4DE", "#FAFAFA"])
SETS = [("Reference", None, "Reference"), ("F1", True, "F1 TP"), ("F1", False, "F1 FP"),
        ("F2-only", True, "F2 additions TP"), ("F2-only", False, "F2 additions FP")]
SET_COLOR = {"Reference": "#4D4D4D", "F1": style.COLORS["avalanche"], "F2-only": style.COLORS["addition"]}
SET_NAME = {"Reference": "Reference", "F1": "F1", "F2-only": "F2 additions"}  # as the sets are named in the figure
SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def color_relief(dem: np.ndarray, pixel: float, vmin: float, vmax: float) -> np.ndarray:
    hs = style.hillshade(dem, pixel)
    tint = HYPSO(np.clip((dem - vmin) / max(vmax - vmin, 1), 0, 1))[..., :3]
    rgb = tint * (0.55 + 0.45 * np.nan_to_num(hs, nan=1.0))[..., None]
    water = ~np.isfinite(dem) | (dem <= 0)
    rgb[water] = to_rgb(style.COLORS["ocean"])
    return np.clip(rgb, 0, 1)


def panel_map(ax, args, layers, dem, prof):
    px = abs(prof["transform"].a)
    H, W = dem.shape
    k = max(1, math.floor(W / 1100))
    d = style.block_mean(dem, k) if k > 1 else dem
    left, top = prof["transform"].c, prof["transform"].f
    ext = (left, left + d.shape[1] * k * px, top - d.shape[0] * k * px, top)
    finite = dem[np.isfinite(dem) & (dem > 0)]
    vmin, vmax = (float(np.percentile(finite, 1)), float(np.percentile(finite, 99.5))) if finite.size else (0, 1)
    ax.imshow(color_relief(d, px * k, vmin, vmax), extent=ext, interpolation="bilinear")
    if args.nve and Path(args.nve).exists():
        z = gpd.read_file(args.nve).to_crs(prof["crs"]).clip(gpd.GeoSeries.from_xy([ext[0], ext[1]], [ext[2], ext[3]],
                                                                                    crs=prof["crs"]).total_bounds)
        if not z.empty:
            z.boundary.plot(ax=ax, color="#3A3A3A", linewidth=0.25, alpha=0.7, zorder=3)
    if "F1" in layers:
        layers["F1"].plot(ax=ax, color=SET_COLOR["F1"], linewidth=0.2, edgecolor=SET_COLOR["F1"], zorder=5)
    if "F2_only" in layers:
        layers["F2_only"].plot(ax=ax, color=SET_COLOR["F2-only"], linewidth=0.2, edgecolor=SET_COLOR["F2-only"],
                               zorder=5)
    if "Reference" in layers:
        layers["Reference"].boundary.plot(ax=ax, color="black", linewidth=0.35, zorder=6)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    style.clean_axes(ax)
    Wm, Hm = ext[1] - ext[0], ext[3] - ext[2]
    km = max([k for k in (0.25, 0.5, 1, 2, 5, 10, 20) if 2000 * k <= 0.3 * Wm] or [0.25])
    # the white box also holds the unit written after the last tick
    ax.add_patch(plt.Rectangle((ext[0] + 0.02 * Wm, ext[3] - 0.105 * Hm), 0.17 * Wm + 2 * km * 1000, 0.09 * Hm,
                               facecolor="white", alpha=0.8, edgecolor="none", zorder=18))
    style.scale_bar_segments(ax, ext[0] + 0.04 * Wm, ext[3] - 0.08 * Hm, [0, km, 2 * km])
    style.north_arrow(ax, ext[0] + 0.94 * Wm, ext[3] - 0.075 * Hm, 0.05 * Hm)  # its N stays inside the frame
    return vmin, vmax


def panel_elevation(ax, objects: pd.DataFrame):
    data, labels, colors, filled = [], [], [], []
    for s, tp, label in SETS:
        d = objects[objects["set"] == s]
        if tp is not None:
            d = d[d["tp"].astype(bool) == tp]
        v = d["elevation_median"].dropna().to_numpy()
        data.append(v if v.size else np.array([np.nan]))
        labels.append(f"{label} ({len(d)})")  # objects in the set, also one that covers no pixel centre
        colors.append(SET_COLOR[s])
        filled.append(tp is not False)
    pos = np.arange(len(data))[::-1]
    bp = ax.boxplot(data, positions=pos, vert=False, widths=0.6, patch_artist=True, showfliers=True,
                    flierprops=dict(marker=".", markersize=1.5, alpha=0.5),
                    medianprops=dict(color="black", lw=0.8), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    for patch, c, f in zip(bp["boxes"], colors, filled):
        patch.set_facecolor(c if f else "white")
        patch.set_edgecolor(c)
        patch.set_linewidth(0.8)
        if f:
            patch.set_alpha(0.85)
    for fl, c in zip(bp["fliers"], colors):
        fl.set_markeredgecolor(c)
    ax.set_yticks(pos)
    ax.set_yticklabels(labels, fontsize=style.FONT_SIZE - 2)
    ax.set_xlabel("Elevation (m a.s.l.)", fontsize=style.FONT_SIZE - 1)
    ax.tick_params(axis="x", labelsize=style.FONT_SIZE - 2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def panel_aspect(ax, objects: pd.DataFrame):
    theta = np.deg2rad(np.arange(0, 360, 45))
    for s in ("Reference", "F1", "F2-only"):
        n = int((objects["set"] == s).sum())  # objects in the set, as in (b)
        d = objects[objects["set"] == s]["aspect_class"]
        d = d[d.isin(SECTORS)]
        if d.empty:
            continue
        share = d.value_counts(normalize=True).reindex(SECTORS, fill_value=0).to_numpy()
        ax.plot(np.append(theta, theta[0]), np.append(share, share[0]), color=SET_COLOR[s], lw=1.0,
                label=f"{SET_NAME[s]} ({n})")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_xticks(theta)
    ax.set_xticklabels(SECTORS, fontsize=style.FONT_SIZE - 2)
    ax.tick_params(axis="y", labelsize=style.FONT_SIZE - 3)
    top = ax.get_ylim()[1]
    step = 0.05 if top <= 0.25 else 0.1
    ticks = np.arange(step, top + 1e-9, step)
    ax.set_yticks(ticks[1::2] if len(ticks) > 3 else ticks)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}" + (r"\%" if plt.rcParams["text.usetex"] else "%")))
    ax.set_rlabel_position(157.5)
    for t in ax.get_yticklabels():
        t.set_bbox(dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.6))
    ax.grid(lw=0.3, color=style.COLORS["graticule"])
    ax.spines["polar"].set_linewidth(0.5)


def panel_weather(ax, dax, ctx: Path, acquisitions, region: int):
    w = pd.read_csv(ctx / "weather_hourly.csv", parse_dates=["time"])
    w["time"] = pd.to_datetime(w["time"], utc=True).dt.tz_localize(None)
    ax.plot(w["time"], w["temperature_2m"], color="#2B2B2B", lw=0.8, zorder=4)
    ax.axhline(0, color="#2B2B2B", lw=0.5, ls=(0, (3, 2)), zorder=3)
    ax.set_ylabel(r"Air temp.\ (\textdegree{}C)" if plt.rcParams["text.usetex"] else "Air temp. (°C)",
                  fontsize=style.FONT_SIZE - 1)
    day = w.set_index("time").resample("D").sum(numeric_only=True)
    bx = ax.twinx()
    rain = day["rain"] if "rain" in day else day["precipitation"] * 0
    snow = (day["precipitation"] - rain).clip(lower=0)
    centers = day.index + pd.Timedelta(hours=12)
    bx.bar(centers, rain, width=0.8, color="#4393C3", zorder=1, label="Rain")
    bx.bar(centers, snow, width=0.8, bottom=rain, color="#B9CCE0", zorder=1, label="Snow (w.e.)")
    bx.set_ylabel("Precip. (mm/day)", fontsize=style.FONT_SIZE - 1)
    bx.set_ylim(0, max(1.0, float((rain + snow).max()) * 1.25))
    ax.set_zorder(bx.get_zorder() + 1)
    ax.patch.set_visible(False)
    t0, t1 = day.index.min(), day.index.max() + pd.Timedelta(days=1)
    for a, label in zip(acquisitions, ("S1 pre", "S1 post")):
        ax.axvspan(a, a + pd.Timedelta(days=1), color="#E6E6E6", zorder=0, lw=0)
    reg = ctx / f"regobs_{region}.csv"
    if reg.exists():
        r = pd.read_csv(reg)
        if not r.empty and "activity" in r:
            r["day"] = pd.to_datetime(r["obs_time"], utc=True).dt.tz_localize(None).dt.floor("D")
            none = r["no_activity"].astype(bool) if "no_activity" in r else pd.Series(False, index=r.index)
            text = r["activity"].fillna("").astype(str)
            # avalanches reported: not "No avalanche activity", and a number of avalanches given
            act = r[(text != "") & ~none & ~text.str.startswith("Not given")]
            yl = ax.get_ylim()
            for dday, n in act.groupby("day").size().items():
                ax.plot(dday + pd.Timedelta(hours=12), yl[1] - 0.06 * (yl[1] - yl[0]), marker="v", ms=3.5,
                        color="black", zorder=6)
            ax.set_ylim(yl)
    ax.set_xlim(t0, t1)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.tick_params(labelsize=style.FONT_SIZE - 2)
    bx.tick_params(labelsize=style.FONT_SIZE - 2)
    # danger levels
    var = ctx / f"varsom_{region}.csv"
    dax.set_xlim(t0, t1)
    dax.set_ylim(0, 1)
    dax.axis("off")
    if var.exists():
        v = pd.read_csv(var)
        for _, row in v.iterrows():
            if pd.isna(row.get("danger_level")):
                continue
            lvl = int(row["danger_level"])
            d0 = pd.Timestamp(row["date"])
            dax.add_patch(plt.Rectangle((mdates.date2num(d0), 0.05), 1, 0.9, facecolor=style.DANGER.get(lvl, "white"),
                                        edgecolor="white", lw=0.6))
            dax.text(mdates.date2num(d0) + 0.5, 0.5, str(lvl), ha="center", va="center", fontsize=style.FONT_SIZE - 2,
                     color="white" if lvl >= 4 else "black")
        dax.text(mdates.date2num(t0) - 0.15, 0.5, "Danger", ha="right", va="center", fontsize=style.FONT_SIZE - 2)
    for a, label in zip(acquisitions, ("S1 pre", "S1 post")):
        ax.text(a + pd.Timedelta(hours=12), ax.get_ylim()[0] + 0.04 * np.diff(ax.get_ylim())[0], label, rotation=90,
                ha="center", va="bottom", fontsize=style.FONT_SIZE - 3, zorder=7)
    return bx


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inventory", type=Path, required=True, help="Output folder of analysis/inventory.py.")
    ap.add_argument("--event-path", type=Path, required=True)
    ap.add_argument("--context", type=Path, required=True, help="Output folder of analysis/fetch_context.py.")
    ap.add_argument("--nve", type=Path, default=None)
    ap.add_argument("--region", type=int, default=3011)
    ap.add_argument("--acquisitions", nargs=2, default=["2024-12-08", "2024-12-20"])
    ap.add_argument("--no-tex", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("figures/out"))
    ap.add_argument("--name", default="tromso_activity")
    args = ap.parse_args(argv)
    style.setup(False if args.no_tex else None)

    import pyogrio
    gpkg = args.inventory / "inventory.gpkg"
    layers = {name: gpd.read_file(gpkg, layer=name) for name, _ in pyogrio.list_layers(gpkg)}
    objects = pd.read_csv(args.inventory / "objects.csv")
    dem, prof = read_layer(args.event_path, "DEM")
    acq = [pd.Timestamp(a) for a in args.acquisitions]

    W = style.TEXT_WIDTH
    Hm, Wm = dem.shape
    # Layout in inches, from the top down. Everything lies within the text width, so the paper shows the figure
    # at its own size; each panel label sits LAB_GAP above its panel, in a row LAB high.
    LAB, LAB_GAP = 0.22, 0.07
    map_w = 2.85
    map_h = map_w * Hm / Wm
    x_r = map_w + 0.3                    # right column, (b) and (c): 0.3 in from the map
    tick_w = 1.08                        # room for the longest set name of (b)
    b_h, b_lab = 1.3, 0.32               # (b) and its axis labels under it
    rose = 1.22                          # diameter of (c)
    rose_leg = 0.65                      # under the rose: its S and its legend
    leg_gap, leg_h, cbar_gap, cbar_h, cbar_lab = 0.14, 0.28, 0.12, 0.06, 0.13
    left_h = map_h + leg_gap + leg_h + cbar_gap + cbar_h + cbar_lab
    right_h = 0.03 + b_h + b_lab + 0.2 + LAB + 0.08 + rose + rose_leg
    gap_d, danger_h, wx_gap, wx_h, wx_bottom = 0.24, 0.14, 0.05, 0.98, 0.4   # wx_bottom: dates, gap, legend
    Htot = LAB + max(left_h, right_h) + gap_d + LAB + danger_h + wx_gap + wx_h + wx_bottom
    fig = plt.figure(figsize=(W, Htot))

    def axes(x, y, w, h, **kw):          # inches from the bottom left of the figure
        return fig.add_axes([x / W, y / Htot, w / W, h / Htot], **kw)

    def label(x, panel_top, text):
        fig.text(x / W, (panel_top + LAB_GAP) / Htot, text, ha="left", va="bottom")

    top = Htot - LAB
    # (a) map, with its legend and the elevation colour bar under it
    ax = axes(0, top - map_h, map_w, map_h)
    vmin, vmax = panel_map(ax, args, layers, dem, prof)
    label(0, top, "(a)")
    y = top - map_h - leg_gap - leg_h
    lax = axes(0, y, map_w, leg_h)
    lax.axis("off")
    items = [("F1 map", SET_COLOR["F1"], "patch"), ("F2 additions", SET_COLOR["F2-only"], "patch"),
             ("Reference outline", "black", "line")]
    if args.nve:
        items.append(("NVE susceptibility zone", "#3A3A3A", "line"))
    style.legend_patches(lax, items, loc="upper left", ncol=2, fontsize=style.FONT_SIZE - 2, handlelength=1.1)
    y -= cbar_gap + cbar_h
    cbar_w = map_w * 0.38
    cax = axes(0.03, y, cbar_w, cbar_h)
    cax.imshow(np.linspace(0, 1, 256)[None], cmap=HYPSO, aspect="auto", extent=(vmin, vmax, 0, 1))
    cax.set_yticks([])
    cax.tick_params(axis="x", labelsize=style.FONT_SIZE - 3, length=1.5, pad=1)
    for sp in cax.spines.values():
        sp.set_linewidth(0.4)
    fig.text((0.03 + cbar_w + 0.15) / W, (y + cbar_h / 2) / Htot, "Elevation (m)", fontsize=style.FONT_SIZE - 2,
             va="center")

    # (b) elevation, right of the map
    yb = top - 0.03 - b_h
    bax = axes(x_r + tick_w, yb, W - 0.06 - x_r - tick_w, b_h)
    panel_elevation(bax, objects)
    label(x_r, top, "(b)")

    # (c) aspect, under (b), with its legend under the rose
    c_top = yb - b_lab - 0.2 - LAB
    cx = (x_r + W) / 2                  # centre of the rose
    rax = axes(cx - rose / 2, c_top - 0.08 - rose, rose, rose, projection="polar")
    panel_aspect(rax, objects)
    rax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=style.FONT_SIZE - 2, handlelength=1.2)
    label(x_r, c_top, "(c)")

    # (d) weather, across the width
    d_top = top - max(left_h, right_h) - gap_d - LAB
    x_w, w_w = 0.42, W - 0.9
    dax = axes(x_w, d_top - danger_h, w_w, danger_h)
    wax = axes(x_w, d_top - danger_h - wx_gap - wx_h, w_w, wx_h)
    panel_weather(wax, dax, args.context, acq, args.region)
    label(0, d_top, "(d)")
    wl = axes(x_w, 0.0, w_w, 0.13)
    wl.axis("off")
    witems = [("Air temperature", "#2B2B2B", "line"), ("Rain", "#4393C3", "patch"), ("Snow (w.e.)", "#B9CCE0", "patch"),
              ("Acquisition day", "#E6E6E6", "patch")]
    if (args.context / f"regobs_{args.region}.csv").exists():
        witems.append(("Avalanches reported (regObs)", "black", "marker"))
    style.legend_patches(wl, witems, loc="center", fontsize=style.FONT_SIZE - 2, handlelength=1.1)
    style.save(fig, args.out, args.name)


if __name__ == "__main__":
    main()
