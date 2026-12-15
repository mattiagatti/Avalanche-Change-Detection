#!/usr/bin/env python3
"""Collect the results of every finished run into two tables.

For each finished run in ``--exp-root`` (a folder with ``train_done.json``):
its configuration, τF1 / τF2 and validation scores, patch-level test scores
(``test_<events>.json`` from ``test.py``), and full-scene scores from
``test_blending.py`` (``<rasters-dir>/<run>/<event>/metrics.csv``) for the
operating points of the paper (default: F1-opt Gaussian and F2-opt max).

Outputs in ``--out``:

* ``runs.csv/.md``: one row per run, including the oracle thresholds of the
  test data (``*_oracle``: the τ that maximise F1 / F2 of the closed maps on
  the test patches and on the full scene, an upper bound) next to τF1 / τF2;
* ``seeds.csv/.md``: runs that differ only by seed (``_s<seed>`` suffix)
  grouped, mean ± sample SD over seeds.

Example::

    python analysis/run_summary.py --exp-root exp --rasters-dir output/test_blending --out results/run_summary
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.common import write_table  # noqa: E402

DEFAULT_POINTS = ["gaussian:F1", "max:F2"]
# columns that describe a run (everything else is a score or a threshold)
SETTINGS = ("run", "group", "model", "params_m", "patch_size", "aux", "fusion", "encoder_stages", "encoding",
            "single_date", "seed", "split", "events", "best_epoch", "epochs_run", "train_hours", "device")
METRICS = ("precision", "recall", "f1", "f2", "iou")


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def run_row(d: Path, rasters_dir: Path, event: str, points):
    cfg = load_json(d / "config.json") or {}
    swin = cfg.get("model") == "swinunet"  # the fusion and the encoder depth are options of this model only
    row = {"run": d.name, "group": re.sub(r"_s\d+$", "", d.name), "model": cfg.get("model"),
           "params_m": cfg.get("params_m"), "patch_size": cfg.get("patch_size"),
           "aux": cfg.get("aux") if cfg.get("use_aux") else "none", "fusion": cfg.get("fusion_type") if swin else None,
           "encoder_stages": cfg.get("encoder_stages") if swin else None, "encoding": cfg.get("input_encoding"),
           "single_date": cfg.get("single_date"), "seed": cfg.get("seed"), "split": cfg.get("split"),
           "events": " ".join(cfg.get("events", [])) or None}
    done = load_json(d / "train_done.json") or {}
    row.update({k: done.get(k) for k in ("best_epoch", "epochs_run", "train_hours", "device")})
    thr = load_json(d / "thresholds.json") or {}
    for k in ("F1", "F2"):
        if k in thr:
            row[f"tau_{k}"] = thr[k]["threshold"]
            row[f"val_{k.lower()}"] = thr[k]["pooled"][k.lower()]
    row["val_auprc"] = thr.get("auprc")
    for test in sorted(d.glob("test_*.json")):
        res = load_json(test)
        tag = test.stem[5:]
        short = "test" if tag == event else f"test[{tag}]"
        taus = dict(res.get("thresholds", {}), **res.get("oracle_thresholds", {}))
        for k in ("F1", "F2", "F1_oracle", "F2_oracle"):
            m = res["overall"].get(k)
            if m:
                row[f"{short}@{k}_tau"] = taus.get(k)
                for x in METRICS:
                    row[f"{short}@{k}_{x}"] = m[x]
        row[f"{short}_auprc"] = res.get("auprc")
    for csv in sorted((rasters_dir / d.name).glob("*/metrics.csv")):
        ev = csv.parent.name
        df = pd.read_csv(csv)
        if "mask" in df:  # rows after a terrain mask (test_blending.py --max-slope ...) are not summarised
            df = df[df["mask"].fillna("none") == "none"]
        pre = "scene" if ev == event else f"scene[{ev}]"
        for p in points:
            mode, k0 = p.split(":")
            for k in (k0, f"{k0}_oracle"):
                r = df[(df["mode"] == mode) & (df["threshold"] == k)]
                if r.empty:
                    continue
                r = r.iloc[0]
                for x in ("tau",) + METRICS + ("hit_rate",):
                    if x in r:
                        row[f"{pre}@{mode}-{k}_{x}"] = r[x]
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp-root", type=Path, default=Path("exp"))
    ap.add_argument("--rasters-dir", type=Path, default=Path("output/test_blending"))
    ap.add_argument("--event", default="Tromso_20241220", help="The test event (other events are labelled).")
    ap.add_argument("--points", nargs="+", default=DEFAULT_POINTS, help="Full-scene mode:threshold pairs.")
    ap.add_argument("--out", type=Path, default=Path("results/run_summary"))
    args = ap.parse_args(argv)

    runs = sorted(p.parent for p in args.exp_root.glob("*/train_done.json"))
    if not runs:
        raise SystemExit(f"no finished runs in {args.exp_root}")
    df = pd.DataFrame([run_row(d, args.rasters_dir, args.event, args.points) for d in runs])
    write_table(df, args.out / "runs")

    num = [c for c in df.columns if c not in SETTINGS and pd.api.types.is_numeric_dtype(df[c])]
    rows = []
    for g, sub in df.groupby("group", sort=True):
        r = {"group": g, "seeds": " ".join(str(s) for s in sub["seed"].tolist()), "n": len(sub)}
        for c in num:
            v = sub[c].dropna().to_numpy(dtype=float)
            if v.size == 0:
                continue
            r[c] = f"{v.mean():.4f} ± {v.std(ddof=1):.4f}" if v.size > 1 else f"{v.mean():.4f}"
        rows.append(r)
    seeds = pd.DataFrame(rows)
    write_table(seeds, args.out / "seeds")
    show = ["group", "n"] + [c for c in seeds.columns if c.startswith((
        "test@F1_f1", "test@F1_oracle_tau", "test@F1_oracle_f1", "test@F2_f2", "test@F2_oracle_tau",
        "test@F2_oracle_f2", "scene@gaussian-F1_f1", "scene@gaussian-F1_oracle_f1", "scene@max-F2_f2",
        "scene@max-F2_oracle_f2", "scene@max-F2_hit"))]
    pd.set_option("display.width", 220)
    print(seeds[[c for c in show if c in seeds]].to_string(index=False))
    print(f"\n{len(df)} runs. Written {args.out}/runs.csv/.md and seeds.csv/.md")


if __name__ == "__main__":
    main()
