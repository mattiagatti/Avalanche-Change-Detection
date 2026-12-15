#!/usr/bin/env bash
# All the results of the paper, from the runs and analyses that have finished. It prints every
# table, lists what is still missing, and writes in $RESULTS (results/ by default):
#   paper_results.md      every table, to read
#   paper_tables.tex      the same tables in the paper's LaTeX layout, to paste
#   paper_results.tar.gz  both files, the tables of the analyses, the figures and the scores of
#                         every run (no weights, no rasters)
# It trains nothing and takes seconds. run_all.sh calls it at the end.
source "$(dirname "$0")/_lib.sh"

run "$PY" analysis/run_summary.py --exp-root "$EXP_ROOT" --rasters-dir "$RASTERS_DIR" --event "$TEST_EVENT" \
    --out "$RESULTS/run_summary" > /dev/null
# shellcheck disable=SC2086
run "$PY" analysis/paper_tables.py --exp-root "$EXP_ROOT" --rasters-dir "$RASTERS_DIR" --results "$RESULTS" \
    --event "$TEST_EVENT" --model "$MODEL" --patch-size "$PATCH_SIZE" --patch-sizes $PATCH_SIZES \
    --seeds $SEEDS --main "$MAIN"
if [[ "$DRY_RUN" == 1 ]]; then exit 0; fi

ARCHIVE="$RESULTS/paper_results.tar.gz"
mkdir -p "$FIGS" "$RASTERS_DIR"
{
  find "$RESULTS" -type f ! -name "$(basename "$ARCHIVE")"
  find "$FIGS" -type f -name '*.pdf'
  find "$EXP_ROOT" -maxdepth 2 -type f \( -name '*.json' -o -name '*.csv' -o -name 'val_pr_curve.png' \)
  find "$RASTERS_DIR" -type f \( -name 'metrics.csv' -o -name 'metrics.json' \)
} | tar -czf "$ARCHIVE" -T -
echo "Everything in one file: $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1 | tr -d ' '))"
