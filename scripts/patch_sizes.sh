#!/usr/bin/env bash
# Patch sizes (Table 4): 64 and 32 pixels, with and without the terrain encoder; 128 is
# trained by train_main.sh. The validation areas are those of the 128-pixel patches, so
# only the patch size changes. Needs the patch folders 64/ and 32/ next to 128/.
source "$(dirname "$0")/_lib.sh"

for p in $PATCH_SIZES; do
  if [[ "$DRY_RUN" != 1 && ! -d "$DATASET_ROOT/$p" ]]; then
    echo "! no folder $DATASET_ROOT/$p: extract the $p-pixel patches first (stride $((p / 2)))" >&2
    FAILED+=("$p-pixel patches")
    continue
  fi
  PATCH_SIZE=$p experiment "${MODEL}_${p}" --split-patch-size "$PATCH_SIZE"
  PATCH_SIZE=$p experiment "${MODEL}_${p}_aux" --use-aux --split-patch-size "$PATCH_SIZE"
done
finish
