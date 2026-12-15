#!/usr/bin/env bash
# The analyses of the final model's Tromsø maps (run train_main.sh first), the context data
# they need and, through figures.sh, every data figure of the paper. The analyses run once per
# training of the model (each seed in SEEDS): seed 42 writes to $RESULTS/<analysis>/, the others
# to $RESULTS/<analysis>_s<seed>/. One that fails (a download, for instance) does not stop the
# others.
# MAIN names the model whose maps are analysed (default: the final model, SAR only).
source "$(dirname "$0")/_lib.sh"
EXTERNAL=${EXTERNAL:-external}
EVENT="$AVALCD/$TEST_EVENT"
TRAINING=""

# try SCRIPT args...: a failure is noted under the script's name, and the training's in the loop
try() { attempt "$1${TRAINING:+[$TRAINING]}" run "$PY" "$@"; }

# External layers and context (cropped to the scene; skipped when present)
[[ -f "$EXTERNAL/nve_snoskred_aktsomhet.gpkg" ]] || \
  try analysis/fetch_external.py --event-path "$EVENT" --layers wbm worldcover nve --out "$EXTERNAL"
[[ -f "$EXTERNAL/ne_countries.gpkg" ]] || try analysis/fetch_external.py --layers naturalearth --out "$EXTERNAL"
[[ -f "$EXTERNAL/context/weather_hourly.csv" ]] || \
  try analysis/fetch_context.py --event-path "$EVENT" --start 2024-12-08 --end 2024-12-20 \
      --region 3011 --out "$EXTERNAL/context"

for s in $SEEDS; do
  TRAINING=$(seeded "$MAIN" "$s")
  out=${TRAINING#"$MAIN"}   # empty for seed 42, _s<seed> for the others
  RUN="$RASTERS_DIR/$TRAINING/$TEST_EVENT"
  CKPT="$EXP_ROOT/$TRAINING/best_model.pth"
  # Probability, binary and confusion maps of Tromsø (skipped when present)
  if [[ ! -f "$RUN/binary_gaussian_F1.tif" || ! -f "$RUN/binary_max_F2.tif" ]]; then
    try test_blending.py --model-ckpt "$CKPT" --event-path "$EVENT" --rasters-dir "$RASTERS_DIR" \
        --save-prob --save-tif
  fi
  try analysis/terrain_masks.py --run-dir "$RUN" --event-path "$EVENT" --wbm "$EXTERNAL" \
      --out "$RESULTS/terrain_masks$out"
  try analysis/error_breakdown.py --run-dir "$RUN" --event-path "$EVENT" --wbm "$EXTERNAL" \
      --worldcover "$EXTERNAL" --out "$RESULTS/error_breakdown$out"
  try analysis/inventory.py --run-dir "$RUN" --event-path "$EVENT" \
      --nve "$EXTERNAL/nve_snoskred_aktsomhet.gpkg" --out "$RESULTS/inventory$out"
  try analysis/validation_set.py --model-ckpt "$CKPT" \
      --dataset-root "$DATASET_ROOT" --avalcd-root "$AVALCD" --num-workers "$NUM_WORKERS" \
      --out "$RESULTS/validation_set$out"
done
TRAINING=""

# The backscatter-difference threshold is not a trained model: once (the checkpoint gives the split)
try analysis/sar_baseline.py --model-ckpt "$EXP_ROOT/$MAIN/best_model.pth" --dataset-root "$DATASET_ROOT" \
    --avalcd-root "$AVALCD" --min-slope 10 --save-tif --rasters-dir "$RASTERS_DIR" \
    --num-workers "$NUM_WORKERS" --out "$RESULTS/sar_baseline"

# The figures (figures.sh, which can also be run alone)
attempt figures scripts/figures.sh
finish
