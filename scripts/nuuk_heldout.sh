#!/usr/bin/env bash
# Nuuk held out: the two main models, each with every seed, trained on Livigno and Pish only,
# tested on both Nuuk events (HH-HV, 5 m) at patch level and on the full scenes, and on Tromsø
# as usual.
source "$(dirname "$0")/_lib.sh"
TRAIN_EVENTS="Livigno_20240403 Livigno_20250129 Livigno_20250318 Pish_20230221"
NUUK="Nuuk_20160413 Nuuk_20210411"

# heldout NAME [train.py args...]
heldout() {
  local ckpt="$EXP_ROOT/$1/best_model.pth"
  # shellcheck disable=SC2086
  train_and_evaluate "$@" --events $TRAIN_EVENTS &&
  run "$PY" test.py --model-ckpt "$ckpt" --dataset-root "$DATASET_ROOT" --num-workers "$NUM_WORKERS" --events $NUUK &&
  run "$PY" test_blending.py --model-ckpt "$ckpt" --rasters-dir "$RASTERS_DIR" \
      --event-path "$AVALCD/Nuuk_20160413" "$AVALCD/Nuuk_20210411"
}

each_seed "${BASE}_noNuuk" heldout
each_seed "${BASE}_aux_noNuuk" heldout --use-aux
finish
