#!/usr/bin/env bash
# End-to-end test on synthetic data (no downloads, CPU, about 40 minutes): synthetic events,
# then scripts/run_all.sh (every training with two or three epochs, two seeds per model, the
# analyses, the figures and the paper's tables) and checks on what it wrote.
# STANet is left out: it needs patches of 128 pixels.
# Usage: tests/smoke_test.sh [work dir]   (PY=/path/to/python to pick the interpreter)
set -euo pipefail
cd "$(dirname "$0")/.."
WORK=${1:-$(mktemp -d -t aval_smoke.XXXXXX)}
PY=${PY:-python}
mkdir -p "$WORK"
echo "Work dir: $WORK"
"$PY" tests/make_synthetic_data.py --out "$WORK/data" --patch-size 32 --stride 16 > "$WORK/make_data.log"
"$PY" tests/make_synthetic_data.py --out "$WORK/data" --patch-size 16 --stride 16 >> "$WORK/make_data.log"

export PY PATCH_SIZE=32 PATCH_SIZES=16 NUM_WORKERS=0 SEEDS="42 1"
export BASELINES="siamunet_diff siamunet_conc bit snunet changeformer tinycd stnet"
export DATASET_ROOT="$WORK/data/patches/" AVALCD="$WORK/data/AvalCD" EXTERNAL="$WORK/data/external"
export EXP_ROOT="$WORK/exp" RASTERS_DIR="$WORK/out" RESULTS="$WORK/results" FIGS="$WORK/figures"
export TRAIN_ARGS="--warmup-epochs 1 --epochs 2 --batch-size 16"
export FIG3_ARGS="--scale-m 100" FIG5_ARGS="--scale-m 100"
export FIG6_ARGS="--box1 0.45 0.4 700 --box2 0.6 0.8 400 --zoom-scales 200 100 --scale-km 0 0.5 1"

step() { echo; echo "=== $*"; }
fail() { echo "! $*" >&2; exit 1; }

step "run_all.sh"
scripts/run_all.sh > "$WORK/run_all.log" 2>&1 || fail "run_all.sh failed, see $WORK/run_all.log"
tail -2 "$WORK/run_all.log"

step "finished runs are skipped"
RUNS=$(ls "$EXP_ROOT"/*/train_done.json | wc -l | tr -d ' ')
DRY_RUN=1 scripts/run_all.sh > "$WORK/rerun.log" 2>&1
[[ $(grep -c "already trained" "$WORK/rerun.log") == "$RUNS" ]] || fail "a finished run would be trained again"
echo "$RUNS runs"

step "the held-out region stays out, and every patch size validates on the same ground"
"$PY" - "$EXP_ROOT" <<'PYEOF'
import json, re, sys
from pathlib import Path
exp = Path(sys.argv[1])
split = {d.name: json.loads((d / "split.json").read_text()) for d in exp.iterdir() if (d / "split.json").exists()}
for run, s in split.items():
    model = re.sub(r"_s\d+$", "", run)  # the run name without the seed
    used = {p.split("/")[0].split("_")[0] for p in s["train_patches"] + s["val_patches"]}
    want = {"Livigno", "Pish"} if model.endswith("_noNuuk") else {"Livigno", "Nuuk", "Pish"}
    assert used == want, (run, used)
    if model != run:  # the seed changes the training, not the data
        base = split[model]
        assert (s["train_patches"], s["val_patches"]) == (base["train_patches"], base["val_patches"]), run
cuts = {run: {k: v["cut"] for k, v in s["info"].items()} for run, s in split.items()}
assert cuts["swinunet_16"] == cuts["swinunet_16_aux"] == cuts["swinunet_32"], cuts
print(f"ok ({len(split)} runs)")
PYEOF

step "terrain masks"
CKPT="$EXP_ROOT/swinunet_$PATCH_SIZE/best_model.pth"
MASKS=(--min-slope 10 --max-slope 50 --object-steep 25 --water-mask "$EXTERNAL")
"$PY" test_blending.py --model-ckpt "$CKPT" --event-path "$AVALCD/Tromso_20241220" --rasters-dir "$WORK/masked" \
    --modes gaussian max --save-tif "${MASKS[@]}" > "$WORK/masks.log" 2>&1
grep -c "slope<10+slope>50+water+object>=25" "$WORK/masked/swinunet_$PATCH_SIZE/Tromso_20241220/metrics.csv"
"$PY" infer.py --event-path "$AVALCD/Tromso_20241220" --model-ckpt "$CKPT" --output-dir "$WORK/infer" \
    "${MASKS[@]}" >> "$WORK/masks.log" 2>&1
test -s "$WORK/infer/AvalCD/Tromso_20241220_mask-flat10-steep50-water-object25.tif"

step "outputs"
ls "$RESULTS" "$RESULTS"/*/ "$FIGS"
for f in study_areas input_patch qualitative confusion_maps tromso_activity; do
  test -s "$FIGS/$f.pdf" || fail "missing figure $f"
done
for f in paper_results.md paper_tables.tex paper_results.tar.gz; do
  test -s "$RESULTS/$f" || fail "missing $f"
done
for a in terrain_masks error_breakdown inventory validation_set; do   # the analyses of each training
  for d in "$a" "${a}_s1"; do test -n "$(ls "$RESULTS/$d"/*.csv 2>/dev/null)" || fail "no tables in $RESULTS/$d"; done
done
grep -q "±" "$RESULTS/paper_tables.tex" || fail "no mean ± SD in the paper's tables"
MISSING=$(sed -n '/^## Still missing/,$p' "$RESULTS/paper_results.md" | grep '^- ' || true)
[[ "$MISSING" == $'- training run `stanet_32`\n- training run `stanet_32_s1`' ]] || \
  fail "unexpected gaps in the paper's tables: $MISSING"
echo; echo "Smoke test passed ($WORK)"
