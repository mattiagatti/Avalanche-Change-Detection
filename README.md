# 🏔️ Large-Scale Avalanche Mapping from SAR Images with Deep Learning-based Change Detection

This repository provides the training, evaluation, and inference pipelines for large-scale snow-avalanche mapping via bi-temporal change detection on Sentinel-1 SAR imagery, together with baseline change-detection models and a Swin-UNet architecture.

> 📄 **Related paper:** *Large-Scale Avalanche Mapping from SAR Images with Deep Learning-based Change Detection.*
> Available on [arXiv](https://arxiv.org/abs/2603.22658). See [Citation](#-citation) below.

---

## ⚙️ Environment Setup

### 1. Install Python 3.11 and create a virtual environment

```bash
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt-get update
sudo apt-get install python3.11 python3.11-venv
python3.11 -m venv .venv
source .venv/bin/activate
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

> **Dataset paths:** the default `--dataset-root` and `--event-path` values point to the
> authors' environment (e.g. `/home/jovyan/nfs/mgatti/...`). Pass the path where you
> extracted the dataset (see [Dataset and Code Release](#-dataset-and-code-release)).

---

## 🧭 Protocol

The scripts follow the protocol described in the paper:

- **Inputs.** The final model sees the pre- and post-event Sentinel-1 backscatter only
  (band 1 = VH and band 2 = VV of `pre.tif` / `post.tif`; HV and HH over Nuuk). `--use-aux`
  adds the auxiliary terrain encoder, fed with the local incidence angle and the slope
  (`--aux lia_slope`, the default).
- **Invalid backscatter.** Valid values lie in [-40, 20] dB. After normalisation, values
  below -40 dB and missing values take a low sentinel (the normalised value of -50 dB) and
  values above 20 dB take a high sentinel (that of 30 dB): `--input-encoding sentinel`, the
  default (see `utils/encoding.py`).
- **Validation split.** Each training region (Livigno, Nuuk, Pish) is cut by one straight
  line, the same for all its events. Patches on one side are validation, patches on the
  other side are training, and patches that cross the line are dropped (`--split blocked`,
  the default). The validation side holds about 20 % of each region's avalanche patches
  (`--val-fraction`). When patch sizes are compared, `--split-patch-size 128` places the lines
  with the 128-pixel patches, so that every size is validated on the same ground.
- **Checkpoint.** The epoch with the highest validation AUPRC.
- **Thresholds.** τF1 and τF2 maximise F1 and F2 on the validation patches, as the mean of
  the per-region scores, so that every region weighs the same whatever its size
  (`--threshold-rule macro`, the default). Both are stored in the checkpoint and in
  `thresholds.json`. A binary map is `prob >= τ` followed by a 3 × 3 morphological
  closing (one iteration).
- **Test.** Tromsø (`Tromso_20241220`) is never used for training, validation or threshold
  selection. Patch-level scores pool the pixels of all test patches. Full-scene scores add
  the polygon hit rate: a reference polygon of size 2–4 counts as detected when at least
  50 % of it is predicted.
- **Thresholds chosen on the test data.** Next to τF1 and τF2, the test scripts report the
  thresholds that maximise F1 and F2 on Tromsø itself, on the closed maps (`F1_oracle`,
  `F2_oracle`). They are an upper bound that measures what transferring the validation
  thresholds costs, not an operating point. The tables that compare models give F1 at this
  threshold, `F1 (best τ)`, next to F1 at τF1, and the test AUPRC: both rank the models
  without the choice of the threshold.
- **Terrain after inference.** Terrain can also remove detections after the threshold and
  the closing: on flat ground, on steep ground, on water, or in objects with no steep ground
  in or above them ([Terrain masks](#terrain-masks)). The default maps are unmasked;
  `analysis/terrain_masks.py` measures what each mask gains and costs.

---

## 🚀 Training

```bash
# 1. Patchify (128×128 patches, stride 64)
python preprocessing/patchify.py --patch-size 128 --stride 64

# 2. Final model (SAR only)
CUDA_VISIBLE_DEVICES=0 python train.py \
    --dataset-root "/path/to/Avalanches/patches/" \
    --model swinunet --patch-size 128 \
    --description "final model"

# 3. The same model with the auxiliary terrain encoder (LIA and slope)
CUDA_VISIBLE_DEVICES=0 python train.py \
    --dataset-root "/path/to/Avalanches/patches/" \
    --model swinunet --patch-size 128 --use-aux \
    --description "terrain encoder"
```

The main options, with their defaults:

```bash
python train.py --description "..." \
    --model swinunet --model-size tiny --fusion-type diff --patch-size 128 \
    --aux lia_slope --input-encoding sentinel \
    --split blocked --val-fraction 0.2 --val-side east --threshold-rule macro \
    --warmup-epochs 10 --epochs 100 --patience 20 --lr 1e-4 --batch-size 32 \
    --loss bce --pos-weight 3.0 --seed 42
```

`--encoder-stages` keeps 3 or 4 stages of the Swin encoder instead of the first 2.

A run is written to `exp/<name>/`, where the name is built from the options
(`swinunet_128`, `swinunet_128_aux`, ...; set it with `--exp-name`). The folder holds
`best_model.pth` (weights, configuration, normalisation statistics, τF1 and τF2),
`thresholds.json` and, once training has finished, `train_done.json` (with the training time).

All patch sizes, each on its own GPU in tmux (`scripts/patch_sizes.sh` trains them one after
the other):

```bash
./preprocessing/patchify_all.sh                # Create patches at multiple scales
./train_all_patch_sizes.sh --model=swinunet    # Train Swin-UNet models on all scales
./test_all_patch_sizes.sh --model=swinunet     # Evaluate all trained models
```

Available models: `swinunet` plus the baselines `bit`, `changeformer`, `siamunet_conc`,
`siamunet_diff`, `snunet`, `stanet`, `stnet`, and `tinycd`.

---

## 🧪 Test on patches

```bash
CUDA_VISIBLE_DEVICES=0 python test.py --model-ckpt exp/swinunet_128/best_model.pth \
    --dataset-root "/path/to/Avalanches/patches/"
python test.py --model-ckpt exp/swinunet_128/best_model.pth --subset val    # validation patches
```

Precision, recall, F1, F2 and IoU over the pooled pixels of the test patches at τF1 and
τF2 (`--thresholds` also takes numbers), after the closing (`--no-morph` removes it),
with the AUPRC and, on the test set, the thresholds chosen on the test data. The results
are written to `test_<events>.json` (or `val.json`) next to the checkpoint. Without
`--model-ckpt`, the checkpoint is `exp/<model>_<patch-size>[_aux]/best_model.pth`
(`--exp-root`, `--model`, `--patch-size`, `--use-aux`).

---

## 🗺️ Full-scene evaluation

```bash
python test_blending.py --model-ckpt exp/swinunet_128/best_model.pth \
    --event-path /path/to/Avalanches/AvalCD/Tromso_20241220 --save-prob --save-tif
```

Tiled inference over the whole scene (stride: half the patch size), with every way of
blending the overlapping tiles (`none`, `mean`, `max`, `min`, `gaussian`, `center_crop`;
choose with `--modes`), scored at τF1, τF2 and the thresholds chosen on the scene.
Outputs in `output/test_blending/<model>/<event>/`:

- `metrics.csv` / `metrics.json`: pixel scores and hit rates per blending mode and threshold
  (and the mapping time, in the JSON file);
- `confusion.gpkg`: TP, FN and FP polygons;
- with `--save-prob` / `--save-tif`: probability, binary and confusion rasters, which the
  analyses and figures below read.

With a [terrain mask](#terrain-masks), every map is scored twice, as predicted and after
the mask.

---

## 🔍 Inference

```bash
python infer.py \
  --event-path /path/to/Avalanches/AvalCD/Tromso_20241220 \
  --model-ckpt exp/swinunet_128/best_model.pth \
  --output-dir outputs/inference \
  --threshold F1 \
  --blending center_crop
```

`--threshold` takes `F1` or `F2` (the thresholds stored with the model) or a number. The
binary map is written to `<output-dir>/<parent folder>/<event>.tif` and its polygons to
`<event>.gpkg` next to it; `--save-prob` adds `<event>_prob.tif`.

If your base directory contains subfolders organized by acquisition date, you can process
them all at once by running:
```bash
./infer_timeseries.sh /path/to/Avalanches/sar_avalanche_timeseries/Livigno_ron15
./infer_timeseries.sh /path/to/Avalanches/sar_avalanche_timeseries/Livigno_ron168
./infer_timeseries.sh /path/to/Avalanches/sar_avalanche_timeseries/Marche_A01
./infer_timeseries.sh /path/to/Avalanches/sar_avalanche_timeseries/Marche_A02
./infer_timeseries.sh /path/to/Avalanches/sar_avalanche_timeseries/Marche_A03
./infer_timeseries.sh /path/to/Avalanches/sar_avalanche_timeseries/Marche_A04
./infer_timeseries.sh /path/to/Avalanches/sar_avalanche_timeseries/Nuuk
```

Options after the folder are passed to `infer.py`.

### Terrain masks

`infer.py`, `test_blending.py` and `analysis/sar_baseline.py` can remove detections, after
the threshold and the closing, where the terrain rules out an avalanche deposit
(`utils/terrain_mask.py`). `analysis/terrain_masks.py` measures each mask on Tromsø under the
label shown.

| Option | Label | Removes |
|---|---|---|
| `--min-slope 10` | `slope<10` | detections on ground flatter than 10° (valley floors, frozen lakes) |
| `--max-slope 50` | `slope>50` | detections on ground steeper than 50°, where deposits do not rest and slopes facing the sensor are strongly foreshortened |
| `--water-mask external` | `water` | detections on the Copernicus GLO-30 water-body mask (tiles from `analysis/fetch_external.py --layers wbm`) |
| `--object-steep 25` | `object>=25` | whole detected objects with no slope of 25° or more in them or within 500 m uphill (`--uphill-radius`, `--min-steep-px`); runouts that stop on flat ground below a slope are kept |

Masks can be combined:

```bash
python infer.py --event-path /path/to/Avalanches/AvalCD/Tromso_20241220 \
    --model-ckpt exp/swinunet_128/best_model.pth --max-slope 50 --object-steep 25 --water-mask external
```

Slope and elevation come from the event's `*_SLP.tif` and `*_DEM.tif`.

- `infer.py` writes `<event>_mask-<mask>.tif` and `.gpkg` (here
  `Tromso_20241220_mask-steep50-water-object25.tif`); the mask is in the GeoTIFF tags.
- `test_blending.py` adds the masked rows (column `mask`) and rasters (`..._mask-<mask>.tif`),
  and chooses their oracle thresholds on the masked maps.
- τF1 and τF2 are always chosen without a mask.

---

## 📊 Paper experiments

One command trains every model of the paper, each three times (72 runs), runs the analyses,
draws the figures and writes the paper's tables:

```bash
DATASET_ROOT=/path/to/Avalanches/patches/ CUDA_VISIBLE_DEVICES=0 scripts/run_all.sh
```

It needs the patch folders `128/`, `64/` and `32/` (stride: half the patch size) in
`DATASET_ROOT`, the AvalCD event folders (`AVALCD`) and, for the analyses, an internet
connection. It checks the data and the run folders before the first training. Its steps are
scripts that can also be run alone:

| Script | Runs | What it trains or computes |
|---|---|---|
| `scripts/train_main.sh` | 6 | the final model (SAR only) and the model with the terrain encoder |
| `scripts/analyses.sh` | | the [analyses](#analyses) of each training of the final model, then `scripts/figures.sh` |
| `scripts/figures.sh` | | the [figures](#figures), from what the analyses wrote |
| `scripts/patch_sizes.sh` | 12 | 64- and 32-pixel patches, with and without the terrain encoder |
| `scripts/baselines.sh` | 24 | the change-detection baselines |
| `scripts/fusion.sh` | 6 | the terrain encoder with the `agm` and `cross` fusions |
| `scripts/terrain_layers.sh` | 6 | the terrain encoder with the local incidence angle only, and with the slope only |
| `scripts/encoder_depth.sh` | 3 | the final model with all four encoder stages |
| `scripts/nuuk_heldout.sh` | 6 | the two main models trained without Nuuk, tested on the two Nuuk events and on Tromsø |
| `scripts/single_date.sh` | 3 | the final model on the post-event image only |
| `scripts/encoding.sh` | 6 | the final model with the `mask` and `clip` encodings of invalid backscatter |
| `scripts/paper_results.sh` | | the [results for the paper](#results-for-the-paper) |

Every model is trained once per seed in `SEEDS` (42, 1 and 2). The training with seed 42,
`train.py`'s default, has the plain run name (`swinunet_128`); the others end in `_s1` and `_s2`.
The seed changes the initial weights, the patches sampled in each epoch and the augmentations;
the split is the same.

Every training is followed by its evaluation: test and validation patches, full Tromsø scene.
A run that fails does not stop the next ones; the failures are listed at the end. After an
interruption, remove the folder of the interrupted run (it has no `train_done.json`) and start
the script again: finished trainings are skipped (their evaluation runs again).

`STEPS` picks some of the steps, for example to share them between two GPUs, in two terminals (the
one that finishes last writes the complete tables):

```bash
CUDA_VISIBLE_DEVICES=0 STEPS="train_main analyses patch_sizes fusion" scripts/run_all.sh
CUDA_VISIBLE_DEVICES=1 STEPS="baselines terrain_layers encoder_depth nuuk_heldout single_date encoding" scripts/run_all.sh
```

The settings are environment variables:

| Variable | Default |
|---|---|
| `DATASET_ROOT` | patch root (the folder that holds `128/`) |
| `AVALCD` | the AvalCD event folders, next to the patch root |
| `EXP_ROOT`, `RASTERS_DIR` | `exp`, `output/test_blending` |
| `RESULTS`, `FIGS`, `EXTERNAL` | `results`, `figures/out`, `external` (downloaded layers) |
| `MODEL`, `PATCH_SIZE`, `PATCH_SIZES` | `swinunet`, `128`, `64 32` (the sizes compared with `PATCH_SIZE`) |
| `BASELINES` | the eight baselines |
| `SEEDS` | `42 1 2`: every model is trained once per seed |
| `MAIN` | the model that `analyses.sh` analyses, by default the final model |
| `TRAIN_ARGS` | extra `train.py` options for every run |
| `FIG3_ARGS`, `FIG5_ARGS`, `FIG6_ARGS` | extra options of the figure scripts |
| `NUM_WORKERS`, `PY` | `4`, `python` |
| `DRY_RUN=1` | print the commands without running them |

### Results for the paper

```bash
scripts/paper_results.sh
```

`run_all.sh` ends with this script. It can also be run on its own at any time: it trains
nothing, shows the results that are not there yet as `--` and lists them. A number of a trained
model is the mean ± SD (sample SD) over its trainings, those of the analyses too; a number
without ± comes from one training, or is the same in all. It writes in `results/`:

- `paper_results.md`: the numbers quoted in the text and every table, to read;
- `paper_tables.tex`: the same tables in the paper's LaTeX layout, to paste;
- `run_summary/`: one row per run (`runs`) and mean ± SD over seeds (`seeds`);
- `paper_results.tar.gz`: all of the above with the tables of the analyses, the figures and the
  scores of every run (no weights, no rasters).

### Analyses

`scripts/analyses.sh` runs them on the Tromsø maps of each training of the final model: the
training with seed 42 writes to the folders below, the others to the same names with `_s1` and
`_s2` (`terrain_masks_s1/`, ...). The backscatter-difference threshold is not a trained model,
so it runs once.

| Script | Output in `results/` |
|---|---|
| `analysis/terrain_masks.py` | `terrain_masks/`: what removing detections on flat ground (slope < 5° or 10°), on steep ground (slope > 45° or 50°), on water, or with no steep ground in or above them (≥ 25° or 30°) gains and costs, alone and combined |
| `analysis/error_breakdown.py` | `error_breakdown/`: boundary errors against isolated false alarms and missed avalanches; isolated false alarms on water, flat ground, forest or steep ground |
| `analysis/inventory.py` | `inventory/`: inventories of the F1 and F2 maps and of the reference (counts, areas, elevation, slope, aspect, share inside the NVE susceptibility zones), and the objects only the F2 map finds |
| `analysis/validation_set.py` | `validation_set/`: size of the validation set and scores at τF1 and τF2 per region and event |
| `analysis/sar_baseline.py` | `sar_baseline/`: a backscatter-difference threshold (VH, VV or their sum) with the same threshold rule, on the test patches and the full scene, there also after the slope < 10° mask |

Every table is written as `.csv` and `.md`.

The analyses use public layers, downloaded once by `scripts/analyses.sh` into `external/`
(only the window over the event):

```bash
python analysis/fetch_external.py --event-path /path/to/AvalCD/Tromso_20241220 \
    --layers wbm worldcover nve --out external
python analysis/fetch_external.py --layers naturalearth --out external
python analysis/fetch_context.py --event-path /path/to/AvalCD/Tromso_20241220 \
    --start 2024-12-08 --end 2024-12-20 --region 3011 --out external/context
```

Sources: the Copernicus GLO-30 DEM water-body mask and ESA WorldCover 2021 (AWS open
data), the NVE snow-avalanche susceptibility zones (Geonorge WFS), Natural Earth
countries, the Varsom avalanche forecasts and regObs observations (NVE APIs), and the
ERA5-Land and ERA5 reanalyses through the Open-Meteo archive API. Each source keeps its
own terms of use.

### Figures

| Script | Figure |
|---|---|
| `figures/study_areas.py` | study areas (Fig. 2) |
| `figures/input_patch.py` | Livigno patch 299 (Fig. 3; `--patch-id` picks another, `--list` shows candidates) |
| `figures/qualitative.py` | Tromsø patches 134, 143 and 175 (Fig. 5) |
| `figures/confusion_maps.py` | full-scene confusion maps with two enlarged boxes (Fig. 6) |
| `figures/tromso_activity.py` | the activity mapped over Tromsø: map, elevation, aspect and the weather between the two acquisitions |

Figures 5 and 6 and the Tromsø activity show the training of the final model with the highest F1
on the test patches. `scripts/figures.sh` draws every figure again from what the analyses wrote. Each
figure is written as PDF and 300 dpi PNG to `figures/out/`, with LaTeX fonts when there is a
working LaTeX installation (`--no-tex` to skip it).

### Smoke test

```bash
tests/smoke_test.sh /tmp/aval_smoke
```

Builds a small synthetic dataset (not real data: the layout, band order and value ranges of
AvalCD only), then runs `run_all.sh` on it with two-epoch trainings on the CPU, two seeds per
model, and checks the splits, the analyses of each training, the figures and the paper's tables.
STANet is left out, because it needs patches of 128 pixels.

---

## 📦 Dataset and Code Release

The annotated avalanche inventory is available at:

[Zenodo DOI: 10.5281/zenodo.15863589](https://doi.org/10.5281/zenodo.15863589)

> **Note:** Use the `patchify.py` script provided within the Zenodo dataset.
> The version in this repository performs additional resampling, which is unnecessary since
> the Zenodo images are already pre-resampled.

---

## 📖 Citation

If you use this work, please cite the paper:

```bibtex
@article{gatti2026avalanche,
  title   = {Large-Scale Avalanche Mapping from SAR Images with Deep Learning-based Change Detection},
  author  = {Gatti, Mattia and Mariani, Alberto and Gallo, Ignazio and Monti, Fabiano},
  journal = {arXiv preprint arXiv:2603.22658},
  year    = {2026}
}
```

If you use the dataset, please cite:

```bibtex
@dataset{avalcd_dataset,
  author       = {Gatti, Mattia},
  title        = {AvalCD},
  month        = jul,
  year         = 2025,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.15863589},
  url          = {https://doi.org/10.5281/zenodo.15863589},
}
```

---

## 📜 License

This software and any model weights published by Alpsolut S.r.l. are released under the **[Alpsolut Research-Only License 1.0](LICENSE)**: they may be used, modified and shared **only for non-commercial scientific research and teaching**. Use by or on behalf of for-profit companies is not covered, even for research.

Operational uses are not permitted either: for example, avalanche monitoring, mapping or warning services, using results in bulletins, hazard maps or civil-protection and emergency decisions, and pilots or evaluations carried out for these purposes. This applies to everyone, including public authorities, universities and non-profit organizations, and to work commissioned by them, regardless of how it is funded. The same restrictions cover models trained with this code and the outputs it produces (detections, maps, inventories). Openly published scientific research on these topics remains permitted.

Commercial and operational uses require a separate agreement with [Alpsolut S.r.l.](https://www.alpsolut.eu/), which you can also contact if you are unsure whether your use is permitted.

Exceptions:

- The baseline models in `models/baselines/` adapted from other projects keep the licenses of their original repositories (linked at the top of each file).
- The [AvalCD dataset](https://doi.org/10.5281/zenodo.15863589) is released separately on Zenodo under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
