#!/usr/bin/env python3
"""All the results of the paper, in the layout of its tables.

Nothing is computed from the data here. The script reads what the experiment
scripts wrote: the run folders (``config.json``, ``thresholds.json``,
``test_*.json``), the full-scene scores of ``test_blending.py``
(``metrics.csv``) and the tables of the analyses. It writes in ``--out``:

* ``paper_results.md``: every table, to read;
* ``paper_tables.tex``: the same tables as LaTeX ``tabular`` environments with
  the columns, row names and bold of the paper, to paste over the old ones.

Every model is trained once per seed (``--seeds``). A number that depends on
a trained model is the mean ± SD (sample SD) over its trainings: the scores of
every run, and the analyses of the final model, which run once per training
(``<analysis>/`` for seed 42, ``<analysis>_s<seed>/`` for the others). A number
without ± comes from one training, or is the same in all of them. Differences
quoted in the notes are taken training by training, paired by seed.

Results that are not there yet are shown as ``--`` and listed at the end, so
the script can be run at any time (``scripts/paper_results.sh``).

Example::

    python analysis/paper_tables.py --exp-root exp --rasters-dir output/test_blending --results results
"""

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.scene import HIT_SIZES  # noqa: E402

MISSING = "--"
ALPS_KM2 = 200_000
BASE_SEED = 42  # train.py's default seed: its trainings keep the plain run name, the others add _s<seed>
SEEDLESS = {"sar_baseline"}  # analyses that do not depend on the trained model: run once
ANALYSIS_KEYS = {  # columns that identify a row of an analysis table, to match the trainings
    "terrain_masks": ("map", "mask"), "boundary_vs_isolated": ("map",), "isolated_fp_by_terrain": ("map", "class"),
    "inventory": ("set",), "validation_size": ("region", "event"), "validation_scores": ("region", "event", "threshold")}
BASELINES = [  # model, name and citation in the paper, in the order of its table
    ("siamunet_diff", "SiamUnet-diff", "daudt2018fully"),
    ("siamunet_conc", "SiamUnet-conc", "daudt2018fully"),
    ("stanet", "STANet", "Chen2020"),
    ("bit", "BIT", "chen2021remote"),
    ("snunet", "SNUNet-CD", "fang2021snunet"),
    ("changeformer", "ChangeFormer", "bandara2022transformer"),
    ("tinycd", "TinyCD", "codegoni2023tinycd"),
    ("stnet", "STNet", "10219826"),
]
BLENDING = [("none", "None"), ("min", "Min"), ("max", "Max"), ("mean", "Mean"), ("gaussian", "Gaussian"),
            ("center_crop", "Centre crop")]
POINTS = [("max", "F1", "Max (F1-opt)"), ("gaussian", "F1", "Gauss (F1-opt)"), ("max", "F2", "Max (F2-opt)"),
          ("gaussian", "F2", "Gauss (F2-opt)")]


# --------------------------------------------------------------------------- #
# Several trainings of one model
# --------------------------------------------------------------------------- #
def _num(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


class Mean(float):
    """A number of a model over its trainings (seed -> value).

    As a float it is their mean, which is what comparisons and ``float()`` see. With another
    Mean, arithmetic is done training by training, paired by seed. Formatted with a spec, it
    reads ``mean ± SD`` (sample SD), unless there is one training or the trainings agree.
    """

    def __new__(cls, values: Dict[str, Any]):
        vals = {s: float(v) for s, v in values.items() if v is not None and np.isfinite(float(v))}
        self = super().__new__(cls, float(np.mean(list(vals.values()))) if vals else float("nan"))
        self.values = vals
        return self

    @property
    def sd(self) -> float:
        return float(np.std(list(self.values.values()), ddof=1)) if len(self.values) > 1 else 0.0

    @property
    def spread(self) -> bool:
        """Several trainings that do not all agree."""
        return len(set(self.values.values())) > 1

    def _pair(self, other, f):
        if isinstance(other, Mean):
            return Mean({s: f(v, other.values[s]) for s, v in self.values.items() if s in other.values})
        if _num(other):
            return Mean({s: f(v, float(other)) for s, v in self.values.items()})
        return NotImplemented

    def __add__(self, o): return self._pair(o, lambda a, b: a + b)
    def __radd__(self, o): return self._pair(o, lambda a, b: b + a)
    def __sub__(self, o): return self._pair(o, lambda a, b: a - b)
    def __rsub__(self, o): return self._pair(o, lambda a, b: b - a)
    def __mul__(self, o): return self._pair(o, lambda a, b: a * b)
    def __rmul__(self, o): return self._pair(o, lambda a, b: b * a)
    def __truediv__(self, o): return self._pair(o, lambda a, b: a / b if b else float("nan"))
    def __rtruediv__(self, o): return self._pair(o, lambda a, b: b / a if a else float("nan"))
    def __neg__(self): return Mean({s: -v for s, v in self.values.items()})

    def __format__(self, spec: str) -> str:
        if not self.spread:
            return format(float(self), spec)
        return f"{format(float(self), spec)} ± {format(self.sd, spec.lstrip('+- '))}"

    def __str__(self) -> str:
        return format(self, ".4g")

    def __repr__(self) -> str:
        return f"Mean({float(self)!r}, sd={self.sd!r}, n={len(self.values)})"


def combine(values: Dict[str, Any]) -> Any:
    """The same entry of several trainings (seed -> value) as one: numbers become a Mean, dicts are
    combined key by key, texts that differ are joined with "/", anything else comes from the first."""
    vals = {s: v for s, v in values.items() if v is not None}
    if not vals:
        return None
    known = [v for v in vals.values() if not (_num(v) and np.isnan(float(v)))]
    first = known[0] if known else next(iter(vals.values()))
    if isinstance(first, dict):
        keys = dict.fromkeys(k for v in vals.values() if isinstance(v, dict) for k in v)
        return {k: combine({s: v.get(k) for s, v in vals.items() if isinstance(v, dict)}) for k in keys}
    if _num(first):
        return Mean({s: v for s, v in vals.items() if _num(v)})
    if isinstance(first, str):
        texts = [t for t in dict.fromkeys(v for v in vals.values() if isinstance(v, str)) if t] or [""]
        return "/".join(texts)
    return first


def combine_frames(frames: Dict[str, pd.DataFrame], keys: Optional[Sequence[str]]) -> pd.DataFrame:
    """The same table of several trainings (seed -> table) as one. Rows are matched by ``keys``
    (by position when None) and their entries combined as by ``combine``; the order is the first's."""
    columns = list(dict.fromkeys(c for df in frames.values() for c in df.columns))
    order, rows = [], {}
    for s, df in frames.items():
        seen: Dict[Any, int] = {}
        for i, (_, r) in enumerate(df.iterrows()):
            k = i if keys is None else tuple("" if pd.isna(r.get(c)) else str(r.get(c)) for c in keys)
            seen[k] = seen.get(k, -1) + 1
            k = (k, seen[k])
            if k not in rows:
                rows[k] = {}
                order.append(k)
            rows[k][s] = r.to_dict()
    data = [combine(rows[k]) for k in order]
    return pd.DataFrame({c: pd.Series([d.get(c) for d in data], dtype=object) for c in columns})


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
TEX = [("\\", r"\textbackslash{}"), ("%", r"\%"), ("_", r"\_"), ("&", r"\&"), ("±", r"$\pm$"), ("×", r"$\times$"),
       ("≥", r"$\geq$"), ("<", "$<$"), (">", "$>$"), ("°", r"$^\circ$"), ("²", "$^2$"), ("τ", r"$\tau$"), ("–", "--"),
       ("−", "$-$")]


def tex(s: str) -> str:
    """Plain text to LaTeX."""
    for a, b in TEX:
        s = s.replace(a, b)
    return s


@dataclass
class Cell:
    """A table cell: its text, the value that decides the bold, and its LaTeX when it is not ``tex(text)``."""
    text: str
    value: Optional[float] = None
    latex: Optional[str] = None


def num(v, fmt="{:.4f}") -> Cell:
    ok = v is not None and np.isfinite(float(v))
    return Cell(fmt.format(v), float(v)) if ok else Cell(MISSING)


def pct(v, digits=1) -> Cell:
    return num(None if v is None else 100 * v, f"{{:.{digits}f}}%")


def count(v) -> str:
    """A count: a whole number, or mean ± SD with one decimal over trainings that differ."""
    if v is None or pd.isna(v):
        return MISSING
    return format(v, ".1f") if isinstance(v, Mean) and v.spread else f"{float(v):.0f}"


def hits(row, style="{p:.2f}% ({h}/{n})", suffix="") -> Cell:
    """Hit rate of a full-scene row; ``suffix`` is ``_size2`` etc. for one size class. Over trainings
    that differ: mean ± SD of the rate, with the number of polygons when ``style`` shows it."""
    if row is None or pd.isna(row.get(f"hits{suffix}")) or not row.get(f"polygons{suffix}"):
        return Cell(MISSING)
    h, n = row[f"hits{suffix}"], float(row[f"polygons{suffix}"])
    if isinstance(h, Mean) and h.spread:
        text = f"{100 * h / n:.2f}" + ("%" if "%" in style else "") + (f" (of {n:.0f})" if "{n}" in style else "")
        return Cell(text, float(h) / n)
    h, n = round(float(h)), round(n)
    return Cell(style.format(p=100 * h / n, h=h, n=n), h / n)


def get(m, key):
    return None if m is None else m.get(key)


@dataclass
class Table:
    title: str
    columns: List[str]
    rows: list                 # lists of str / Cell; None draws a rule
    bold: Sequence[int] = ()   # columns whose highest value is bold
    align: str = ""            # LaTeX column types (default: l for the first column, c for the others)
    label: str = ""            # label of the paper's table; empty for a new table
    note: str = ""

    def cells(self):
        return [None if r is None else [c if isinstance(c, Cell) else Cell(str(c)) for c in r] for r in self.rows]

    def best(self, rows):
        """(row, column) of the bold cells: the highest displayed value, unless every row has it."""
        out = set()
        for j in self.bold:
            col = [(i, r[j]) for i, r in enumerate(rows) if r is not None and r[j].value is not None]
            if len({c.text for _, c in col}) < 2:
                continue
            top = max(col, key=lambda x: x[1].value)[1].text
            out |= {(i, j) for i, c in col if c.text == top}
        return out

    def markdown(self) -> str:
        rows = self.cells()
        best = self.best(rows)
        lines = [f"## {self.title}", "", "| " + " | ".join(self.columns) + " |",
                 "|" + "---|" * len(self.columns)]
        for i, r in enumerate(rows):
            if r is not None:
                lines.append("| " + " | ".join(f"**{c.text}**" if (i, j) in best else c.text
                                               for j, c in enumerate(r)) + " |")
        if self.note:
            lines += ["", self.note]
        return "\n".join(lines) + "\n"

    def latex(self) -> str:
        rows = self.cells()
        best = self.best(rows)
        align = self.align or "l" + "c" * (len(self.columns) - 1)
        where = f"\\label{{{self.label}}} in the paper" if self.label else "new table"
        lines = [f"% {self.title} ({where})", f"\\begin{{tabular}}{{{align}}}", "\\toprule",
                 " & ".join(f"\\textbf{{{tex(c)}}}" if c else "" for c in self.columns) + " \\\\", "\\midrule"]
        for i, r in enumerate(rows):
            if r is None:
                lines.append("\\midrule")
                continue
            out = []
            for j, c in enumerate(r):
                s = c.latex if c.latex is not None else tex(c.text)
                out.append(f"\\textbf{{{s}}}" if (i, j) in best else s)
            lines.append(" & ".join(out) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        if self.note:
            lines.append("% " + self.note.replace("\n", "\n% "))
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Results on disk
# --------------------------------------------------------------------------- #
class Results:
    """What the experiments wrote. A model is named by its run with seed 42; the accessors
    combine its trainings with every seed (``trainings``)."""

    def __init__(self, exp_root: Path, rasters_dir: Path, results: Path, event: str,
                 seeds: Sequence[int] = (BASE_SEED,), main: str = ""):
        self.exp_root, self.rasters_dir, self.results, self.event = exp_root, rasters_dir, results, event
        self.seeds, self.main = list(seeds), main
        self.missing: List[str] = []

    def lacks(self, what: str) -> None:
        if what not in self.missing:
            self.missing.append(what)

    def trainings(self, run: str) -> Dict[str, str]:
        """Seed -> run folder, for each training of a model."""
        return {str(s): run if s == BASE_SEED else f"{run}_s{s}" for s in self.seeds}

    def finished(self, run: str) -> bool:
        ok = (self.exp_root / run / "train_done.json").exists()
        if not ok:
            self.lacks(f"training run `{run}`")
        return ok

    def _json(self, run: str, name: str):
        p = self.exp_root / run / name
        return json.loads(p.read_text()) if p.exists() else None

    def json(self, run: str, name: str):
        """A file of the run folders of a model, its trainings combined."""
        return combine({s: self._json(r, name) for s, r in self.trainings(run).items()})

    def params(self, run: str) -> Cell:
        cfg = combine({s: self._json(r, "config.json") for s, r in self.trainings(run).items() if self.finished(r)})
        return num(get(cfg, "params_m"), "{:.2f}")

    def _test(self, run: str, events: Optional[str]):
        """The patch-level test file of one training (``events`` names it), or None."""
        if not self.finished(run):
            return None
        res = self._json(run, f"test_{events or self.event}.json")
        if res is None:
            self.lacks(f"patch-level test of `{run}` on {events or self.event}")
        return res

    def _patch(self, run: str, threshold: str, events: Optional[str], event: Optional[str]):
        res = self._test(run, events)
        if res is None:
            return None
        return (res["per_event"].get(event, {}) if event else res["overall"]).get(threshold)

    def patch(self, run: str, threshold: str = "F1", events: Optional[str] = None, event: Optional[str] = None):
        """Patch-level scores of a model; ``events`` names the test file, ``event`` one of its events."""
        return combine({s: self._patch(r, threshold, events, event) for s, r in self.trainings(run).items()})

    def auprc(self, run: str, events: Optional[str] = None):
        """Test AUPRC of a model: the raw probabilities of all the patches of a test file, every threshold.
        A file holds one AUPRC for all its events, none per event."""
        return combine({s: (self._test(r, events) or {}).get("auprc") for s, r in self.trainings(run).items()})

    def _scene(self, run: str, mode: str, threshold: str, event: Optional[str]):
        if not self.finished(run):
            return None
        p = self.rasters_dir / run / (event or self.event) / "metrics.csv"
        if not p.exists():
            self.lacks(f"full-scene test of `{run}` on {event or self.event}")
            return None
        df = pd.read_csv(p)
        if "mask" in df:
            df = df[df["mask"].fillna("none") == "none"]
        r = df[(df["mode"] == mode) & (df["threshold"] == threshold)]
        return None if r.empty else r.iloc[0].to_dict()

    def scene(self, run: str, mode: str, threshold: str, event: Optional[str] = None):
        """Full-scene scores of a model (no terrain mask)."""
        return combine({s: self._scene(r, mode, threshold, event) for s, r in self.trainings(run).items()})

    def analysis(self, name: str, file: str) -> Optional[pd.DataFrame]:
        """A table of an analysis. Those of the final model (all but ``SEEDLESS``) are combined over
        its trainings: ``<name>/`` holds seed 42, ``<name>_s<seed>/`` the others."""
        runs = {"": ""} if name in SEEDLESS else {s: r[len(self.main):] for s, r in self.trainings(self.main).items()}
        frames = {}
        for s, suffix in runs.items():
            p = self.results / f"{name}{suffix}" / f"{file}.csv"
            if p.exists():
                frames[s] = pd.read_csv(p)
            else:
                self.lacks(f"analysis `{name}{suffix}` ({p.name})")
        if not frames:
            return None
        return frames[""] if name in SEEDLESS else combine_frames(frames, ANALYSIS_KEYS.get(file))


SCORES = ("recall", "precision", "f1", "iou")


def scores(m, keys=SCORES) -> List[Cell]:
    return [num(get(m, k)) for k in keys]


# Two scores that rank models without the choice of the threshold, both on the test patches: F1 at the
# threshold that maximises it there, found with their labels (test.py, ``F1_oracle``), an upper bound and
# not an operating point; and the AUPRC (average precision) of the raw probabilities, over every threshold.
ORACLE = "F1_oracle"
BEST_TAU = "F1 (best τ)"
FREE_NOTE = ("F1 (best τ): F1 at the one threshold that maximises it on the same test patches, found with their "
             "labels; an upper bound, free of the choice of the threshold. AUPRC: average precision of the same "
             "patches over every threshold, from the raw probabilities (before the closing).")


def best_tau(m) -> Cell:
    """F1 of a patch-level result at the best threshold (``res.patch(run, ORACLE)``)."""
    return num(get(m, "f1"))


# --------------------------------------------------------------------------- #
# The tables of the paper
# --------------------------------------------------------------------------- #
def patch_size_table(res: Results, model: str, sizes: Sequence[int], main: int) -> Table:
    rows = []
    for aux, suffix in (("with", "_aux"), ("without", "")):
        for i, p in enumerate(sizes):
            run = f"{model}_{p}{suffix}"
            first = Cell(aux, latex=f"\\multirow{{{len(sizes)}}}{{*}}{{{aux}}}" if i == 0 else "")
            rows.append([first, Cell(f"{p} × {p}", latex=f"${p} \\times {p}$")]
                        + scores(res.patch(run)) + [best_tau(res.patch(run, ORACLE)), num(res.auprc(run))])
        rows.append(None)
    diffs = {"F1": [], BEST_TAU: [], "AUPRC": []}
    for p in sizes:
        with_aux, without = f"{model}_{p}_aux", f"{model}_{p}"
        for label, k in (("F1", "F1"), (BEST_TAU, ORACLE)):
            a, b = res.patch(with_aux, k), res.patch(without, k)
            if a and b:
                diffs[label].append(f"{p} px {a['f1'] - b['f1']:+.4f}")
        a, b = res.auprc(with_aux), res.auprc(without)
        if a is not None and b is not None:
            diffs["AUPRC"].append(f"{p} px {a - b:+.4f}")
    return Table("Table 4. Patch size, with and without the terrain encoder (test patches, τF1)",
                 ["Aux.", "Patch size", "Rec.", "Prec.", "F1", "IoU", BEST_TAU, "AUPRC"], rows[:-1], bold=(4, 5, 6, 7),
                 align="llcccccc", label="tab:patch-comparison",
                 note="With minus without the terrain encoder, trainings paired by seed. "
                      + " ".join(f"{k}: {', '.join(v) or MISSING}." for k, v in diffs.items()) + " " + FREE_NOTE)


def sar_threshold(res: Results):
    """Band of the backscatter-difference baseline with the best validation AUPRC, and its table."""
    df = res.analysis("sar_baseline", "sar_baseline")
    p = res.results / "sar_baseline" / "sar_baseline_thresholds.json"
    if df is None or not p.exists():
        return None, None, {}
    info = json.loads(p.read_text())
    return max(info, key=lambda b: info[b]["val_auprc"]), df, info


def band_name(band: str) -> str:
    return "VH + VV" if band == "sum" else band


def baseline_table(res: Results, model: str, main: int) -> Table:
    rows = []
    band, df, info = sar_threshold(res)
    if band:
        sel = df[(df["band"] == band) & (df["set"] == "test patches")]
        m, o = (sel[sel["threshold"] == k] for k in ("F1", ORACLE))
        m, o = (r.iloc[0] if len(r) else None for r in (m, o))
        rows += [[f"Backscatter-difference threshold ({band_name(band)})", MISSING, num(get(m, "f1")), num(get(m, "iou")),
                  best_tau(o), num(info[band].get("test_auprc"))], None]
    best, best_o, best_a = None, None, None
    for name, label, cite in BASELINES:
        run = f"{name}_{main}"
        m, o, a = res.patch(run), res.patch(run, ORACLE), res.auprc(run)
        rows.append([Cell(label, latex=f"{label}~\\citep{{{cite}}}"), res.params(run), num(get(m, "f1")), num(get(m, "iou")),
                     best_tau(o), num(a)])
        if m and (best is None or m["f1"] > best[1]["f1"]):
            best = (label, m)
        if o and (best_o is None or o["f1"] > best_o[1]["f1"]):
            best_o = (label, o)
        if a is not None and (best_a is None or a > best_a[1]):
            best_a = (label, a)
    run = f"{model}_{main}"
    m, o, a = res.patch(run), res.patch(run, ORACLE), res.auprc(run)
    rows.append(["Proposed (this work)", res.params(run), num(get(m, "f1")), num(get(m, "iou")), best_tau(o), num(a)])
    note = ""
    if best and m:
        note = (f"Proposed minus the strongest baseline by mean F1 ({best[0]}), trainings paired by seed: "
                f"F1 {m['f1'] - best[1]['f1']:+.4f}, IoU {m['iou'] - best[1]['iou']:+.4f}.")
    if best_o and o:
        note += (f" At the best τ, proposed minus the strongest baseline there ({best_o[0]}): "
                 f"F1 {o['f1'] - best_o[1]['f1']:+.4f}.")
    if best_a and a is not None:
        note += f" By AUPRC, proposed minus the strongest baseline there ({best_a[0]}): {a - best_a[1]:+.4f}."
    if band:
        note += (f" The {band_name(band)} band of the threshold baseline has the best validation AUPRC of the three "
                 "band choices.")
    return Table(f"Table 5. Change-detection models ({main} × {main} test patches, τF1)",
                 ["Model", "Params (M)", "F1", "IoU", BEST_TAU, "AUPRC"], rows, bold=(2, 3, 4, 5),
                 label="tab:baseline-comparison", note=(note + " " + FREE_NOTE).strip())


def fusion_table(res: Results, base: str) -> Table:
    rows = [["none (SAR only)", MISSING, base], None,
            ["LIA and slope", "difference and concatenation", f"{base}_aux"],
            ["LIA and slope", "attention-gated", f"{base}_aux_agm"],
            ["LIA and slope", "cross-attention", f"{base}_aux_cross"], None,
            ["LIA only", "difference and concatenation", f"{base}_aux-lia"],
            ["slope only", "difference and concatenation", f"{base}_aux-slope"]]
    rows = [r if r is None else r[:2] + [res.params(r[2])] + scores(res.patch(r[2]))
            + [best_tau(res.patch(r[2], ORACLE)), num(res.auprc(r[2]))] for r in rows]
    return Table("New table. Terrain inputs and fusion mechanisms (test patches, τF1)",
                 ["Terrain input", "Fusion", "Params (M)", "Rec.", "Prec.", "F1", "IoU", BEST_TAU, "AUPRC"], rows,
                 bold=(5, 6, 7, 8), align="llccccccc", note=FREE_NOTE)


def blending_table(res: Results, run: str) -> Table:
    rows, f1 = [], []
    for mode, label in BLENDING:
        r = res.scene(run, mode, "F1")
        rows.append([label] + scores(r) + [hits(r)])
        if r:
            f1.append(r["f1"])
    return Table("Table 7. Blending rules over the full Tromsø scene (τF1)",
                 ["Mode", "Rec.", "Prec.", "F1", "IoU", "Hit %"], rows, bold=(1, 2, 3, 4, 5),
                 label="tab:blending-comparison", note=rule_spread(f1))


def rule_spread(f1: list) -> str:
    """F1 spread over the blending rules: between the highest and the lowest mean, and within each
    training (which can be larger, as the best and worst rules differ between trainings)."""
    if not f1:
        return ""
    note = f"F1 spread over the blending rules: {float(max(f1)) - float(min(f1)):.4f} between the highest and the lowest mean"
    seeds = set.intersection(*(set(v.values) for v in f1)) if all(isinstance(v, Mean) for v in f1) else set()
    if len(seeds) > 1:
        within = [max(v.values[s] for v in f1) - min(v.values[s] for v in f1) for s in sorted(seeds)]
        note += f"; within one training, {min(within):.4f} to {max(within):.4f}"
    return note + "."


def operating_point_table(res: Results, run: str) -> Table:
    rows = []
    for mode, thr, label in POINTS:
        r = res.scene(run, mode, thr)
        rows.append([label] + scores(r, ("recall", "precision", "f1", "f2", "iou")) + [hits(r, "{p:.2f}% ({h})")])
    return Table("Table 8. F1- and F2-optimised thresholds over the full Tromsø scene",
                 ["Mode", "Rec.", "Prec.", "F1", "F2", "IoU", "Hit %"], rows, bold=(1, 2, 3, 4, 5, 6),
                 label="tab:blend-f1f2")


def size_table(res: Results, run: str) -> Table:
    rows = []
    for mode, thr, label in POINTS:
        r = res.scene(run, mode, thr)
        rows.append([label] + [hits(r, "{p:.2f} ({h}/{n})", f"_size{s}") for s in HIT_SIZES])
    return Table("Table 9. Hit rates by EAWS size over the full Tromsø scene",
                 ["Mode"] + [f"Hit-Size {s} (%)" for s in HIT_SIZES], rows, bold=range(1, len(HIT_SIZES) + 1),
                 label="tab:hitrates-by-size-short")


def ablation_table(res: Results, base: str) -> Table:
    spec = [("Final model", "two encoder stages, both dates, two sentinels", base), None,
            ("Encoder depth", "four stages (full backbone)", f"{base}_stages4"),
            ("Temporal design", "post-event image only", f"{base}_postonly"),
            ("Invalid backscatter", "mask channels", f"{base}_mask"),
            ("Invalid backscatter", "clipping to the valid range", f"{base}_clip")]
    rows = []
    for s in spec:
        if s is None:
            rows.append(None)
            continue
        g, m = res.scene(s[2], "gaussian", "F1"), res.scene(s[2], "max", "F2")
        rows.append([s[0], s[1], res.params(s[2])] + scores(res.patch(s[2]))
                    + [best_tau(res.patch(s[2], ORACLE)), num(res.auprc(s[2])), num(get(g, "f1")), hits(m)])
    return Table("New table, for Table 10. Encoder depth, temporal design and encoding of invalid backscatter",
                 ["Component", "Variant", "Params (M)", "Rec.", "Prec.", "F1", "IoU", BEST_TAU, "AUPRC", "Scene F1",
                  "Scene hit %"], rows, align="llccccccccc",
                 note="Rec. to IoU: test patches, τF1. Scene F1: full Tromsø scene, Gaussian blending, τF1. Scene hit %: "
                      "full scene, max blending, τF2. " + FREE_NOTE)


def heldout_table(res: Results, base: str) -> Table:
    rows = []
    for label, run in (("SAR only", f"{base}_noNuuk"), ("with LIA and slope", f"{base}_aux_noNuuk")):
        files = sorted((res.exp_root / run).glob("test_Nuuk*.json"))
        tag = files[0].stem[5:] if files else "Nuuk"
        events = [e for e in tag.split("-") if e != "Nuuk"] or ["Nuuk_20160413", "Nuuk_20210411"]
        nuuk = num(res.auprc(run, events=tag))  # one AUPRC for the Nuuk events together
        for i, ev in enumerate(events + [res.event]):
            p, o = ((res.patch(run, k) if ev == res.event else res.patch(run, k, events=tag, event=ev))
                    for k in ("F1", ORACLE))
            a = num(res.auprc(run)) if ev == res.event else Cell(
                nuuk.text, nuuk.value, f"\\multirow{{{len(events)}}}{{*}}{{{tex(nuuk.text)}}}" if i == 0 else "")
            g, m = res.scene(run, "gaussian", "F1", ev), res.scene(run, "max", "F2", ev)
            rows.append([label, ev, "HH–HV" if ev.startswith("Nuuk") else "VV–VH"] + scores(p) + [best_tau(o), a]
                        + [num(get(g, "f1")), hits(g), num(get(m, "f2")), hits(m)])
        rows.append(None)
    for label, run in (("SAR only, trained with Nuuk", base), ("with LIA and slope, trained with Nuuk", f"{base}_aux")):
        g, m = res.scene(run, "gaussian", "F1"), res.scene(run, "max", "F2")
        rows.append([label, res.event, "VV–VH"] + scores(res.patch(run))
                    + [best_tau(res.patch(run, ORACLE)), num(res.auprc(run))]
                    + [num(get(g, "f1")), hits(g), num(get(m, "f2")), hits(m)])
    return Table("New table. Nuuk held out: trained on Livigno and Pish only",
                 ["Model", "Test event", "Pol.", "Rec.", "Prec.", "F1", "IoU", BEST_TAU, "AUPRC", "Scene F1",
                  "Hit % (F1-opt)", "Scene F2", "Hit % (F2-opt)"], rows, align="lllcccccccccc",
                 note="Rec. to IoU: patches, τF1. Scene F1 and its hit rate: Gaussian blending, τF1. Scene F2 and its hit "
                      "rate: max blending, τF2. Hit rates need polygons with an EAWS size. " + FREE_NOTE
                      + " On the Nuuk rows, the best τ is the one threshold that is best for both events together, and "
                        "the AUPRC is that of both events together: their test gives none per event.")


def validation_tables(res: Results) -> List[Table]:
    out = []
    df = res.analysis("validation_set", "validation_size")
    if df is not None:
        rows = []
        for _, r in df[(df["event"] == "(all)") | (df["region"] == "Total")].iterrows():
            if r["region"] == "Total":
                rows.append(None)
            rows.append([r["region"], MISSING if pd.isna(r["polarisation"]) else str(r["polarisation"]).replace("-", "–")]
                        + [num(r[c], f) for s in ("val", "train") for c, f in
                           ((f"{s}_area_km2", "{:.0f}"), (f"{s}_patches", "{:.0f}"), (f"{s}_positive", "{:.0f}"),
                            (f"{s}_polygons", "{:.0f}"))])
        out.append(Table("For Table 1 or 2. Size of the validation set (and of the training set)",
                         ["Region", "Pol.", "Val. area (km²)", "Val. patches", "with avalanches", "Val. polygons",
                          "Train. area (km²)", "Train. patches", "with avalanches", "Train. polygons"], rows,
                         align="llcccccccc",
                         note="Area: ground covered by the patches, counted once for the events of a region. Polygons: "
                              "all events together."))
    df = res.analysis("validation_set", "validation_scores")
    if df is not None:
        rows = []
        for (region, event), g in df.fillna({"event": ""}).groupby(["region", "event"], sort=False):
            m = {r["threshold"]: r for _, r in g.iterrows()}
            if region == "Overall":
                rows.append(None)
            pol = g["polarisation"].iloc[0]
            rows.append([region, {"(all)": "all", "": "all"}.get(event, event),
                         MISSING if pd.isna(pol) or not pol else str(pol).replace("-", "–")]
                        + scores(m.get("F1")) + scores(m.get("F2"), ("recall", "precision", "f2")))
        out.append(Table("New table. Validation scores of the final model by region and event",
                         ["Region", "Event", "Pol.", "Rec.", "Prec.", "F1", "IoU", "Rec. (F2-opt)", "Prec. (F2-opt)",
                          "F2 (F2-opt)"], rows, align="lllccccccc", note="Rec. to IoU at τF1."))
    return out


def threshold_table(res: Results, base: str) -> Table:
    rows = []

    def add(where, score, at, best):
        rows.append([where, score, num(get(at, "tau")), num(get(at, score.lower())), num(get(best, "tau")),
                     num(get(best, score.lower()))])

    for k in ("F1", "F2"):
        t = res.json(base, f"test_{res.event}.json") or {}
        taus = dict(t.get("thresholds", {}), **t.get("oracle_thresholds", {}))
        at, best = (dict(m, tau=taus.get(n)) if m else None
                    for n, m in ((k, res.patch(base, k)), (f"{k}_oracle", res.patch(base, f"{k}_oracle"))))
        add("test patches", k, at, best)
    for mode, k, where in (("gaussian", "F1", "full scene, Gaussian"), ("max", "F2", "full scene, max")):
        add(where, k, res.scene(base, mode, k), res.scene(base, mode, f"{k}_oracle"))
    return Table("New table. Thresholds from validation against the best possible on Tromsø (final model)",
                 ["Test set", "Score", "τ from validation", "Score at it", "Best τ on Tromsø", "Score at it"], rows,
                 align="llcccc",
                 note="The thresholds chosen on Tromsø are an upper bound, not an operating point.")


def mask_label(label: str) -> str:
    if label == "none":
        return "no mask"
    out = []
    for t in label.split("+"):
        m = re.fullmatch(r"(slope|object)(<|>=|>)(\d+(?:\.\d+)?)", t)
        if m is None:
            out.append(t)
        elif m[1] == "slope":
            out.append(f"slope {m[2]} {m[3]}°")
        else:
            out.append(f"no ground ≥ {m[3]}° in or above the object")
    return " + ".join(out)


def mask_table(res: Results) -> Optional[Table]:
    df = res.analysis("terrain_masks", "terrain_masks")
    if df is None:
        return None
    rows = []
    for i, (name, g) in enumerate(df.groupby("map", sort=False)):
        if i:
            rows.append(None)
        for _, r in g.iterrows():
            base = r["mask"] == "none"
            rows.append([name, mask_label(r["mask"])] + scores(r, ("recall", "precision", "f1", "f2", "iou"))
                        + [hits(r)] + ([MISSING] * 3 if base else [
                            pct(r["fp_px_removed"] / max(r["fp_px_before"], 1)),
                            pct(r["fp_objects_removed"] / max(r["fp_objects_before"], 1)),
                            pct(r["tp_px_lost"] / max(r["tp_px_before"], 1))]))
    return Table("New table. Terrain and water masks after inference (full Tromsø scene)",
                 ["Map", "Mask", "Rec.", "Prec.", "F1", "F2", "IoU", "Hit %", "FP area removed", "FP objects removed",
                  "TP area lost"], rows, align="llccccccccc")


def error_tables(res: Results) -> List[Table]:
    out = []
    df = res.analysis("error_breakdown", "boundary_vs_isolated")
    if df is not None:
        rows = []
        for _, r in df.iterrows():
            other = (r["fn_size1_px"] + r["fn_other_px"]) / max(r["fn_px"], 1)
            rows.append([r["map"], pct(r["fp_boundary_share"]), pct(r["fp_isolated_share"]),
                         pct(r["fn_in_detected_share"]), pct(r["fn_in_missed_share"]), pct(other),
                         f"{count(r['missed_polygons'])} of {count(r['scored_polygons'])}"])
        out.append(Table("New table. Where the errors are (full Tromsø scene, share of the error pixels)",
                         ["Map", "FP at a boundary", "FP isolated", "FN in detected avalanches",
                          "FN in missed avalanches", "FN other", "Missed polygons"], rows,
                         note="FN other: size 1 avalanches and pixels at the polygon edges."))
    df = res.analysis("error_breakdown", "isolated_fp_by_terrain")
    if df is not None:
        rows = []
        for i, (name, g) in enumerate(df.groupby("map", sort=False)):
            if i:
                rows.append(None)
            rows += [[name, r["class"], count(r["objects"]), pct(r["pixel_share"]), num(r["area_km2"], "{:.3f}")]
                     for _, r in g.iterrows()]
        out.append(Table("New table. Isolated false positives by terrain",
                         ["Map", "Terrain", "Objects", "Share of the area", "Area (km²)"], rows, align="llccc"))
    return out


def inventory_table(res: Results) -> Optional[Table]:
    df = res.analysis("inventory", "inventory")
    if df is None:
        return None
    rows = []
    for _, r in df.iterrows():
        if rows and not re.search(r" (TP|FP)$", r["set"]):
            rows.append(None)
        elev = (Cell(MISSING) if pd.isna(r["elev_median"])
                else Cell(f"{r['elev_median']:.0f} ({float(r['elev_q25']):.0f}–{float(r['elev_q75']):.0f})"))
        name = r["set"].replace("F2-only", "F2 additions")  # as the paper names the set
        rows.append([name, count(r["objects"]), num(r["area_km2"], "{:.2f}"), num(r["median_area_m2"], "{:.0f}"),
                     elev, num(r["slope_median"], "{:.1f}"), MISSING if pd.isna(r["aspect"]) else r["aspect"],
                     pct(r.get("in_nve")), pct(r.get("in_nve_forest"))])
    return Table("New table. Avalanches mapped over Tromsø",
                 ["Set", "Objects", "Area (km²)", "Median area (m²)", "Elevation (m)", "Slope (°)", "Aspect",
                  "In NVE zones", "In NVE zones with forest"], rows,
                 note="Elevation: median and quartiles of the object medians (over trainings: mean ± SD of the median, "
                      "mean quartiles). Aspects that differ between trainings are joined with /. TP and FP: objects "
                      "that touch the reference, or not. F2 additions: objects of the F2 map that share no pixel with "
                      "the F1 map.")


def sar_table(res: Results) -> Optional[Table]:
    band, df, info = sar_threshold(res)
    if band is None:
        return None

    def row(b, where, thr):
        r = df[(df["band"] == b) & (df["set"] == where) & (df["threshold"] == thr)]
        return r.iloc[0] if len(r) else None

    sets = [s for s in df["set"].unique() if s.startswith("full scene")]
    rows = []
    for b in info:
        p = row(b, "test patches", "F1")
        for i, s in enumerate(sets):
            mask = s[len("full scene"):].replace(res.event, "").strip(" +")
            f1, f2 = row(b, s, "F1"), row(b, s, "F2")
            rows.append([band_name(b), mask_label(mask or "none"), num(info[b]["val_auprc"]), num(get(f1, "tau_db"), "{:.2f}")]
                        + ([num(get(p, "f1")), num(get(p, "iou"))] if i == 0 else [MISSING] * 2)
                        + [num(get(f1, "f1")), hits(f1), num(get(f2, "f2")), hits(f2)])
    return Table("New table. Backscatter-difference threshold",
                 ["Band", "Mask", "Val. AUPRC", "τF1 (dB)", "Patch F1", "Patch IoU", "Scene F1", "Hit % (F1-opt)",
                  "Scene F2", "Hit % (F2-opt)"], rows, align="llcccccccc")


# --------------------------------------------------------------------------- #
# Numbers quoted in the text
# --------------------------------------------------------------------------- #
def cost(res: Results, model: str, main: int, sizes: Sequence[int]) -> List[str]:
    """Training and mapping times, with the GPU they were measured on."""
    base, lines = f"{model}_{main}", []
    done = {p.parent.name: json.loads(p.read_text()) for p in res.exp_root.glob("*/train_done.json")}
    done = {run: d for run, d in done.items() if d.get("train_hours") is not None}
    if base in done:
        d = done[base]
        others = [f"{p} px {done[f'{model}_{p}']['train_hours']:.2f} h" for p in sizes
                  if p != main and f"{model}_{p}" in done]
        lines.append(f"Training time of the final model: {d['train_hours']:.2f} h for {d['epochs_run']} epochs on {d['device']}"
                     + (f" ({', '.join(others)})" if others else ""))
        lines.append(f"Training time of the {len(done)} finished runs together: "
                     f"{sum(x['train_hours'] for x in done.values()):.1f} GPU-hours")
    p = res.rasters_dir / base / res.event / "metrics.json"
    run = json.loads(p.read_text()).get("runtime") if p.exists() else None
    if run and run["seconds"].get("gaussian"):
        speed = run["area_km2"] / run["seconds"]["gaussian"]
        lines.append(f"Mapping time of the final model, Gaussian blending: {run['seconds']['gaussian']:.1f} s for "
                     f"{run['area_km2']:.0f} km² on {run['device']}, {speed:.0f} km²/s; "
                     f"{ALPS_KM2:,} km² (the Alps) in {ALPS_KM2 / speed / 60:.0f} min")
    return lines


def headline(res: Results, model: str, main: int, sizes: Sequence[int]) -> str:
    base = f"{model}_{main}"
    lines = []
    m = res.patch(base)
    if m:
        lines.append(f"Final model ({res.params(base).text} M parameters), test patches: F1 {m['f1']:.4f}, IoU {m['iou']:.4f}, "
                     f"precision {m['precision']:.4f}, recall {m['recall']:.4f}")
    ranked = sorted(((b, label) for name, label, _ in BASELINES for b in [res.patch(f"{name}_{main}")] if b),
                    key=lambda x: -x[0]["f1"])
    if ranked and m:
        b, label = ranked[0]
        lines.append(f"Strongest of the {len(ranked)} baselines tested: {label}, F1 {b['f1']:.4f}, IoU {b['iou']:.4f} "
                     f"(final model {m['f1'] - b['f1']:+.4f} F1, {m['iou'] - b['iou']:+.4f} IoU)")
    a = res.patch(f"{base}_aux")
    if m and a:
        lines.append(f"With the terrain encoder, test patches: F1 {a['f1']:.4f} (with minus without, trainings paired "
                     f"by seed: {a['f1'] - m['f1']:+.4f})")
    g, x = res.scene(base, "gaussian", "F1"), res.scene(base, "max", "F2")
    if g:
        lines.append(f"Full scene, F1-opt, Gaussian: F1 {g['f1']:.4f}, IoU {g['iou']:.4f}, precision {g['precision']:.4f}, "
                     f"recall {g['recall']:.4f}, hit rate {hits(g).text}")
    if x:
        lines.append(f"Full scene, F2-opt, max: F2 {x['f2']:.4f}, F1 {x['f1']:.4f}, precision {x['precision']:.4f}, "
                     f"recall {x['recall']:.4f}, hit rate {hits(x).text}")
    a = res.scene(base, "max", "F1")
    if a and x:
        lines.append("Size 2 hit rate, max blending: "
                     f"{hits(a, suffix='_size2').text} at τF1, {hits(x, suffix='_size2').text} at τF2")
    d, c = res.patch(f"siamunet_diff_{main}"), res.patch(f"siamunet_conc_{main}")
    if d and c:
        lines.append(f"SiamUnet-diff against SiamUnet-conc: F1 {d['f1']:.4f} and {c['f1']:.4f}")
    thr = res.json(base, "thresholds.json")
    if thr:
        epoch = get(res.json(base, "train_done.json"), "best_epoch")
        lines.append(f"Thresholds of the final model: τF1 {thr['F1']['threshold']:.4f}, τF2 {thr['F2']['threshold']:.4f}; "
                     f"best epoch {MISSING if epoch is None else format(epoch, '.0f')}")
    lines += cost(res, model, main, sizes)
    return "## Numbers quoted in the text\n\n" + ("\n".join(f"- {s}" for s in lines) or f"- {MISSING}") + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp-root", type=Path, default=Path("exp"))
    ap.add_argument("--rasters-dir", type=Path, default=Path("output/test_blending"))
    ap.add_argument("--results", type=Path, default=Path("results"), help="Folder with the outputs of the analyses.")
    ap.add_argument("--event", default="Tromso_20241220", help="The test event.")
    ap.add_argument("--model", default="swinunet")
    ap.add_argument("--patch-size", type=int, default=128, help="Patch size of the final model.")
    ap.add_argument("--patch-sizes", type=int, nargs="+", default=[32, 64, 128], help="Sizes compared in Table 4.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[BASE_SEED, 1, 2], help="The trainings of every model.")
    ap.add_argument("--main", default=None, help="The model whose maps were analysed (default: the final model).")
    ap.add_argument("--out", type=Path, default=None, help="Default: the --results folder.")
    args = ap.parse_args(argv)
    out = args.out or args.results
    out.mkdir(parents=True, exist_ok=True)

    sizes = sorted(set(args.patch_sizes) | {args.patch_size})
    base = f"{args.model}_{args.patch_size}"
    res = Results(args.exp_root, args.rasters_dir, args.results, args.event, args.seeds, args.main or base)
    about = (f"Every model is trained with seeds {', '.join(map(str, args.seeds))}. A number of a trained model is "
             "the mean ± SD (sample SD) over its trainings, the analyses of the final model included; one without "
             "± comes from one training or is the same in all. The figures show the training "
             "of the final model with the highest F1 on the test patches.")
    intro = about + "\n\n" + headline(res, args.model, args.patch_size, sizes)
    tables = [patch_size_table(res, args.model, sizes, args.patch_size), fusion_table(res, base),
              baseline_table(res, args.model, args.patch_size), blending_table(res, base),
              operating_point_table(res, base), size_table(res, base), ablation_table(res, base),
              heldout_table(res, base), *validation_tables(res), threshold_table(res, base), mask_table(res),
              *error_tables(res), inventory_table(res), sar_table(res)]
    tables = [t for t in tables if t is not None]

    missing = ("## Still missing\n\n" + "\n".join(f"- {m}" for m in res.missing) + "\n") if res.missing else \
        "## Still missing\n\nNothing: every run and analysis is in.\n"
    md = "\n".join(["# Results for the paper\n", intro, *(t.markdown() for t in tables), missing])
    (out / "paper_results.md").write_text(md)
    (out / "paper_tables.tex").write_text(
        "% Written by analysis/paper_tables.py. Needs booktabs and multirow.\n% " + about + "\n\n"
        + "\n\n".join(t.latex() for t in tables))
    print(md)
    print(f"Written {out / 'paper_results.md'} and {out / 'paper_tables.tex'}")


if __name__ == "__main__":
    main()
