#!/usr/bin/env bash
# Every data figure of the paper, into $FIGS (figures/out by default). The figures of the final
# model (Fig. 5, Fig. 6 and the Tromsø activity) show its training with the highest F1 on the test
# patches. It reads what analyses.sh wrote and downloaded, and analyses.sh runs it at the end; run it
# alone to draw the figures again. One that fails does not stop the others.
# MAIN names the model whose maps are shown (default: the final model, SAR only).
source "$(dirname "$0")/_lib.sh"
EXTERNAL=${EXTERNAL:-external}
EVENT="$AVALCD/$TEST_EVENT"

# try SCRIPT args...: a failure is noted under the script's name
try() { attempt "$1" run "$PY" "$@"; }

# best_training NAME: the training of NAME (one per seed in SEEDS) with the highest F1 on the test
# patches of TEST_EVENT; the first one when none has been tested.
best_training() {
  local runs=() s
  for s in $SEEDS; do runs+=("$(seeded "$1" "$s")"); done
  "$PY" - "$EXP_ROOT" "test_$TEST_EVENT.json" "${runs[@]}" <<'EOF'
import json, sys
from pathlib import Path
root, name, runs = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
def f1(run):
    p = root / run / name
    return json.loads(p.read_text())["overall"]["F1"]["f1"] if p.exists() else float("-inf")
print(max(runs, key=f1))
EOF
}
FIG=$(best_training "$MAIN")   # if the test scores cannot be read, stop rather than draw another training
echo "Figures of $MAIN from its training $FIG"

try figures/study_areas.py --avalcd-root "$AVALCD" --countries "$EXTERNAL/ne_countries.gpkg" --out "$FIGS"
# FIG3_ARGS, FIG5_ARGS, FIG6_ARGS: extra options of the figure scripts (e.g. FIG3_ARGS="--patch-id 123")
# shellcheck disable=SC2086
try figures/input_patch.py --dataset-root "$DATASET_ROOT" --patch-size "$PATCH_SIZE" --out "$FIGS" ${FIG3_ARGS:-}
# shellcheck disable=SC2086
try figures/qualitative.py --model-ckpt "$EXP_ROOT/$FIG/best_model.pth" --dataset-root "$DATASET_ROOT" \
    --out "$FIGS" ${FIG5_ARGS:-}
# shellcheck disable=SC2086
try figures/confusion_maps.py --run-dir "$RASTERS_DIR/$FIG/$TEST_EVENT" --event-path "$EVENT" --out "$FIGS" \
    ${FIG6_ARGS:-}
# the inventory analysis of that training: $RESULTS/inventory for seed 42, inventory_s<seed> for the others
try figures/tromso_activity.py --inventory "$RESULTS/inventory${FIG#"$MAIN"}" --event-path "$EVENT" \
    --context "$EXTERNAL/context" --nve "$EXTERNAL/nve_snoskred_aktsomhet.gpkg" --out "$FIGS"
finish
