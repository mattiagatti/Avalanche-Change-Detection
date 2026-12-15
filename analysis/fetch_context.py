#!/usr/bin/env python3
"""Fetch the avalanche and weather context of an event (for ``figures/tromso_activity.py``).

Three public sources, no account needed:

* ``varsom``: daily avalanche forecasts of a Varsom forecasting region
  (NVE API; Tromsø is region 3011): danger level, avalanche problems, main text.
* ``regobs``: snow observations registered in regObs for that region
  (avalanche activity, single avalanches, danger signs). Observer names,
  observer groups and attachments are dropped.
* ``weather``: hourly reanalysis at one point from the Open-Meteo archive:
  air temperature and snow depth from ERA5-Land (0.1 deg); precipitation,
  rain and snowfall from ERA5 (0.25 deg), because Open-Meteo does not serve
  the ERA5-Land precipitation fields. Temperature is downscaled to
  ``--elevation`` (``auto``: the median elevation of the reference avalanche
  pixels of the event; the point itself is often at sea level).

Writes ``varsom_<region>.csv``, ``regobs_<region>.csv``,
``weather_hourly.csv`` and ``weather_point.json`` to ``--out``. The point
defaults to the centre of the event rasters.

Example (Tromsø, the 12 days between the two acquisitions)::

    python analysis/fetch_context.py --event-path /path/to/AvalCD/Tromso_20241220 \\
        --start 2024-12-08 --end 2024-12-20 --region 3011 --out external/context
"""

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

VARSOM_URL = ("https://api01.nve.no/hydrology/forecast/avalanche/v6.3.0/api/"
              "AvalancheWarningByRegion/Detail/{region}/{lang}/{start}/{end}")
REGOBS_URL = "https://api.regobs.no/v5/Search"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
ERA5_LAND_VARS = ["temperature_2m", "snow_depth"]
ERA5_VARS = ["temperature_2m", "precipitation", "rain", "snowfall"]

SNOW_GEOHAZARD = 10
LANG_EN = 2
# regObs fields that identify people or point to their photos: never kept.
PERSONAL_FIELDS = ("Observer", "ObserverGroupID", "ObserverGroupName", "Anonymous", "Attachments",
                   "AttachmentSummaries")


def http_json(url: str, payload=None, retries: int = 3, timeout: int = 60):
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:  # network hiccups: retry, then give up
            if attempt == retries - 1:
                raise RuntimeError(f"request failed: {url}: {e}") from e
            time.sleep(2 * (attempt + 1))


# --------------------------------------------------------------------------- #
# Varsom
# --------------------------------------------------------------------------- #
def exposition(code: str) -> str:
    """'11111000' (N, NE, E, SE, S, SW, W, NW) -> 'N-NE-E-SE-S'."""
    names = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    if not code or len(code) != 8:
        return ""
    sel = [n for n, c in zip(names, code) if c == "1"]
    return "all" if len(sel) == 8 else "-".join(sel)


def height(p: dict) -> str:
    h1, fill = p.get("ExposedHeight1"), p.get("ExposedHeightFill")
    if not h1:
        return ""
    return {1: f">{h1} m", 2: f"<{h1} m"}.get(fill, f"{h1} m")


def fetch_varsom(region: int, start: str, end: str) -> pd.DataFrame:
    rows = []
    for d in http_json(VARSOM_URL.format(region=region, lang=LANG_EN, start=start, end=end)):
        probs = d.get("AvalancheProblems") or []
        rows.append({
            "date": str(d.get("ValidFrom", ""))[:10],
            "region": d.get("RegionName"),
            "danger_level": int(d["DangerLevel"]) if str(d.get("DangerLevel", "")).isdigit() else None,
            "danger_level_name": d.get("DangerLevelName"),
            "problems": "; ".join(
                f"{p.get('AvalancheProblemTypeName')} ({height(p)}, {exposition(p.get('ValidExpositions', ''))}, "
                f"{p.get('DestructiveSizeName', '')}, {p.get('AvalProbabilityName', '')})" for p in probs),
            "main_text": (d.get("MainText") or "").strip(),
            "avalanche_danger": (d.get("AvalancheDanger") or "").strip(),
            "latest_activity": (d.get("LatestAvalancheActivity") or "").strip(),
            "mountain_weather": json.dumps(d.get("MountainWeather"), ensure_ascii=False) if d.get("MountainWeather") else "",
        })
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# regObs
# --------------------------------------------------------------------------- #
def summary_text(reg: dict) -> str:
    parts = []
    for s in reg.get("Summaries") or []:
        facts = "; ".join(f"{f.get('Header')}: {f.get('Value')}" for f in s.get("Summaries") or [] if f.get("Value"))
        if facts:
            parts.append(f"[{s.get('RegistrationName')}] {facts}")
    return " | ".join(parts)


def fetch_regobs(region: int, start: str, end: str, page: int = 100) -> pd.DataFrame:
    rows, offset = [], 0
    while True:
        batch = http_json(REGOBS_URL, {
            "FromDtObsTime": f"{start}T00:00:00", "ToDtObsTime": f"{end}T23:59:59",
            "SelectedGeoHazards": [SNOW_GEOHAZARD], "SelectedRegions": [region],
            "NumberOfRecords": page, "Offset": offset, "LangKey": LANG_EN})
        for r in batch:
            r = {k: v for k, v in r.items() if k not in PERSONAL_FIELDS}
            loc = r.get("ObsLocation") or {}
            act = r.get("AvalancheActivityObs2") or []
            single = r.get("AvalancheObs") or {}
            rows.append({
                "reg_id": r.get("RegId"),
                "obs_time": r.get("DtObsTime"),
                "latitude": loc.get("Latitude"), "longitude": loc.get("Longitude"),
                "height_m": loc.get("Height"),
                "registrations": ", ".join(s.get("RegistrationName", "") for s in r.get("Summaries") or []),
                "activity": "; ".join(
                    f"{a.get('EstimatedNumName')} ({a.get('DestructiveSizeName')}, {a.get('AvalancheExtName')}, "
                    f"{str(a.get('DtStart', ''))[:10]}..{str(a.get('DtEnd', ''))[:10]}, {exposition(a.get('ValidExposition', ''))})"
                    for a in act),
                "no_activity": bool(act) and all(a.get("EstimatedNumTID") == 1 for a in act),
                "single_avalanche": (f"{single.get('AvalancheName', '')} {single.get('DestructiveSizeName', '')} "
                                     f"at {single.get('DtAvalancheTime', '')}").strip() if single else "",
                "details": summary_text(r),
            })
        if len(batch) < page:
            break
        offset += page
    df = pd.DataFrame(rows)
    return df.sort_values("obs_time").reset_index(drop=True) if not df.empty else df


# --------------------------------------------------------------------------- #
# Reanalysis via Open-Meteo
# --------------------------------------------------------------------------- #
def open_meteo(lat, lon, start, end, variables, model, elevation=None):
    q = {"latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}", "start_date": start, "end_date": end,
         "hourly": ",".join(variables), "models": model, "timezone": "UTC"}
    if elevation is not None:
        q["elevation"] = f"{elevation:.0f}"
    return http_json(f"{OPEN_METEO_URL}?{urllib.parse.urlencode(q)}")


def fetch_weather(lat: float, lon: float, start: str, end: str, elevation=None):
    """Hourly table (UTC) and a description of the grid cells used."""
    land = open_meteo(lat, lon, start, end, ERA5_LAND_VARS, "era5_land", elevation)
    era5 = open_meteo(lat, lon, start, end, ERA5_VARS, "era5", elevation)
    df = pd.DataFrame(land["hourly"]).merge(
        pd.DataFrame(era5["hourly"]).rename(columns={"temperature_2m": "temperature_2m_era5"}), on="time")
    info = {"requested": {"latitude": lat, "longitude": lon, "elevation": elevation},
            "era5_land": {k: land.get(k) for k in ("latitude", "longitude", "elevation")} | {"variables": ERA5_LAND_VARS},
            "era5": {k: era5.get(k) for k in ("latitude", "longitude", "elevation")} | {"variables": ERA5_VARS},
            "units": land.get("hourly_units", {}) | era5.get("hourly_units", {}),
            "source": "Open-Meteo historical weather API (archive-api.open-meteo.com), ERA5-Land and ERA5"}
    return df, info


def scene_centre(event_path: Path):
    import rasterio
    from rasterio.warp import transform as warp
    tif = sorted(Path(event_path).glob("*_GT.tif")) or sorted(Path(event_path).glob("*.tif"))
    with rasterio.open(tif[0]) as src:
        b = src.bounds
        xs, ys = warp(src.crs, "EPSG:4326", [(b.left + b.right) / 2], [(b.bottom + b.top) / 2])
    return ys[0], xs[0]


def avalanche_elevation(event_path: Path) -> float:
    """Median DEM elevation of the reference avalanche pixels of an event."""
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils.scene import read_layer
    gt = read_layer(event_path, "GT", dtype="uint8")[0]
    dem = read_layer(event_path, "DEM")[0]
    return float(np.nanmedian(dem[gt == 1]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--event-path", type=Path, default=None, help="Event folder (for the point; or --lat/--lon).")
    ap.add_argument("--lat", type=float, default=None)
    ap.add_argument("--lon", type=float, default=None)
    ap.add_argument("--start", default="2024-12-08", help="First day (YYYY-MM-DD), the pre-event acquisition.")
    ap.add_argument("--end", default="2024-12-20", help="Last day, the post-event acquisition.")
    ap.add_argument("--region", type=int, default=3011, help="Varsom forecasting region (3011 = Tromsø).")
    ap.add_argument("--elevation", default="auto",
                    help="Elevation (m) for the temperature downscaling: a number, 'auto' (median elevation of "
                         "the reference avalanches, needs --event-path) or 'none' (Open-Meteo default: the point).")
    ap.add_argument("--sources", nargs="+", default=["varsom", "regobs", "weather"],
                    choices=["varsom", "regobs", "weather"])
    ap.add_argument("--out", type=Path, default=Path("external/context"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    if "varsom" in args.sources:
        df = fetch_varsom(args.region, args.start, args.end)
        df.to_csv(args.out / f"varsom_{args.region}.csv", index=False)
        print(f"Varsom: {len(df)} daily forecasts, danger levels {df['danger_level'].tolist()}")
    if "regobs" in args.sources:
        df = fetch_regobs(args.region, args.start, args.end)
        df.to_csv(args.out / f"regobs_{args.region}.csv", index=False)
        n_act = int((df["activity"].astype(bool) & ~df["no_activity"]).sum()) if not df.empty else 0
        print(f"regObs: {len(df)} registrations, {n_act} with reported avalanche activity")
    if "weather" in args.sources:
        lat, lon = args.lat, args.lon
        if lat is None or lon is None:
            if args.event_path is None:
                sys.exit("give --event-path or --lat/--lon for the weather series")
            lat, lon = scene_centre(args.event_path)
        elevation = None
        if args.elevation == "auto":
            elevation = avalanche_elevation(args.event_path) if args.event_path else None
        elif args.elevation.lower() != "none":
            elevation = float(args.elevation)
        df, info = fetch_weather(lat, lon, args.start, args.end, elevation)
        df.to_csv(args.out / "weather_hourly.csv", index=False)
        (args.out / "weather_point.json").write_text(json.dumps(info, indent=1))
        print(f"Weather: {len(df)} hours at {lat:.3f} N {lon:.3f} E, temperature at "
              f"{info['era5_land']['elevation']:.0f} m: {df['temperature_2m'].min():.1f}..{df['temperature_2m'].max():.1f} °C; "
              f"precipitation {df['precipitation'].sum():.1f} mm (rain {df['rain'].sum():.1f} mm, "
              f"snowfall {df['snowfall'].sum():.1f} cm)")


if __name__ == "__main__":
    main()
