#!/usr/bin/env bash
# Settings and helpers shared by the experiment scripts.
# Every variable can be overridden from the environment, e.g.
#   DATASET_ROOT=/data/Avalanches/patches/ CUDA_VISIBLE_DEVICES=1 scripts/fusion.sh
# DRY_RUN=1 prints the commands without running them.
set -euo pipefail
trap 'exit 130' INT   # Ctrl-C stops everything, not only the current run

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=${PY:-python}
MODEL=${MODEL:-swinunet}
PATCH_SIZE=${PATCH_SIZE:-128}
PATCH_SIZES=${PATCH_SIZES:-"64 32"}   # the sizes compared with PATCH_SIZE (patch_sizes.sh)
EXP_ROOT=${EXP_ROOT:-exp}
DATASET_ROOT=${DATASET_ROOT:-/home/jovyan/nfs/mgatti/datasets/Avalanches/patches/}
DATASET_ROOT=${DATASET_ROOT%/}
AVALCD=${AVALCD:-$(dirname "$DATASET_ROOT")/AvalCD}
RASTERS_DIR=${RASTERS_DIR:-output/test_blending}
RESULTS=${RESULTS:-results}
FIGS=${FIGS:-figures/out}
TEST_EVENT=${TEST_EVENT:-Tromso_20241220}
NUM_WORKERS=${NUM_WORKERS:-4}
TRAIN_ARGS=${TRAIN_ARGS:-}      # extra train.py arguments for every run
SEEDS=${SEEDS:-"42 1 2"}        # every model is trained once per seed (each_seed below)
DRY_RUN=${DRY_RUN:-0}
BASE="${MODEL}_${PATCH_SIZE}"
MAIN=${MAIN:-$BASE}             # the model whose Tromsø maps analyses.sh analyses

run() {
  echo "+ $*"
  if [[ "$DRY_RUN" != 1 ]]; then "$@"; fi
}

# train NAME [train.py args...]: train into $EXP_ROOT/NAME unless it is already finished.
train() {
  local name=$1; shift
  local dir="$EXP_ROOT/$name"
  if [[ -f "$dir/train_done.json" ]]; then
    echo "= $name already trained, skipping"
    return 0
  fi
  if [[ -d "$dir" && "$DRY_RUN" != 1 ]]; then
    echo "! $dir exists but has no train_done.json (interrupted run?). Remove or rename it, then rerun." >&2
    return 1
  fi
  # shellcheck disable=SC2086
  run "$PY" train.py --model "$MODEL" --patch-size "$PATCH_SIZE" --dataset-root "$DATASET_ROOT" \
      --exp-root "$EXP_ROOT" --exp-name "$name" --num-workers "$NUM_WORKERS" \
      --description "$name" "$@" $TRAIN_ARGS
}

# evaluate NAME [extra test_blending.py args...]: patch-level test and validation scores,
# full-scene scores on the test event (all blending modes, τF1 and τF2).
evaluate() {
  local name=$1; shift
  local ckpt="$EXP_ROOT/$name/best_model.pth"
  run "$PY" test.py --model-ckpt "$ckpt" --dataset-root "$DATASET_ROOT" --num-workers "$NUM_WORKERS" &&
  run "$PY" test.py --model-ckpt "$ckpt" --dataset-root "$DATASET_ROOT" --num-workers "$NUM_WORKERS" --subset val &&
  run "$PY" test_blending.py --model-ckpt "$ckpt" --event-path "$AVALCD/$TEST_EVENT" --rasters-dir "$RASTERS_DIR" "$@"
}

# attempt NAME command...: run a command; if it fails, note it and go on.
# finish, the last line of a script, lists the failures and returns an error if there are any.
FAILED=()
attempt() {
  local name=$1; shift
  "$@" || { echo "! $name failed" >&2; FAILED+=("$name"); }
}
finish() {
  if (( ${#FAILED[@]} )); then
    echo "! failed: ${FAILED[*]}" >&2
    exit 1
  fi
}

# Seeds. Every model is trained once per seed in SEEDS. The training with seed 42, train.py's
# default, has the plain run name; the others add _s<seed>, as train.py names them itself.
seeded() { if [[ "$2" == 42 ]]; then echo "$1"; else echo "$1_s$2"; fi; }   # seeded NAME SEED
seed_args() { if [[ "$1" != 42 ]]; then echo "--seed $1"; fi; }             # seed_args SEED
# each_seed NAME FUNCTION [args...]: FUNCTION RUN [args...] once per seed, RUN being the run
# name for that seed (and --seed added); a failure does not stop the next ones.
each_seed() {
  local name=$1 fn=$2 s r; shift 2
  for s in $SEEDS; do
    r=$(seeded "$name" "$s")
    # shellcheck disable=SC2046
    attempt "$r" "$fn" "$r" "$@" $(seed_args "$s")
  done
}

# experiment NAME [train.py args...]: train and evaluate NAME with every seed.
train_and_evaluate() { train "$@" && evaluate "$1"; }
experiment() { each_seed "$1" train_and_evaluate "${@:2}"; }
