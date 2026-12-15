#!/usr/bin/env bash
# Every training of the paper (each model once per seed in SEEDS), the analyses, the figures
# and the paper's tables (paper_results.sh). The analyses need the trainings of the final model
# only, so they run right after them.
# Finished trainings are skipped, so the script can be started again after an interruption. A
# run or step that fails does not stop the next ones; the failures are listed at the end.
# STEPS runs some of the steps only.
source "$(dirname "$0")/_lib.sh"
STEPS=${STEPS:-"train_main analyses patch_sizes baselines fusion terrain_layers encoder_depth nuuk_heldout single_date encoding"}

# Before the first training: are the data there, and are the run folders free?
problems=()
sizes=$PATCH_SIZE
if [[ " $STEPS " == *" patch_sizes "* ]]; then sizes="$PATCH_SIZE $PATCH_SIZES"; fi
for p in $sizes; do
  [[ -d "$DATASET_ROOT/$p" ]] || problems+=("no patches in $DATASET_ROOT/$p (set DATASET_ROOT, or extract them with stride $((p / 2)))")
done
[[ -d "$AVALCD/$TEST_EVENT" ]] || problems+=("no event folder $AVALCD/$TEST_EVENT (set AVALCD)")
for s in $STEPS; do
  for name in $(DRY_RUN=1 "scripts/$s.sh" | sed -n 's/.* --exp-name \([^ ]*\) .*/\1/p'); do
    [[ ! -d "$EXP_ROOT/$name" ]] || problems+=("$EXP_ROOT/$name: an unfinished run, or one of the earlier code; remove or rename it")
  done
done
if (( ${#problems[@]} )); then
  printf '! %s\n' "${problems[@]}" >&2
  if [[ "$DRY_RUN" != 1 ]]; then exit 1; fi
fi
run "$PY" -c "import torch; print('Device:', torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu')"

for s in $STEPS paper_results; do
  echo; echo "=== $s ($(date '+%Y-%m-%d %H:%M'))"
  attempt "$s" "scripts/$s.sh"
done

echo
finish
echo "All steps finished ($(date '+%Y-%m-%d %H:%M'))"
