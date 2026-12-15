#!/usr/bin/env bash
# The change-detection baselines (Table 5), trained from scratch with the same data, split,
# encoding and threshold rule as the final model. BASELINES picks some of them.
source "$(dirname "$0")/_lib.sh"
BASELINES=${BASELINES:-"siamunet_diff siamunet_conc stanet bit snunet changeformer tinycd stnet"}

for m in $BASELINES; do
  MODEL=$m experiment "${m}_${PATCH_SIZE}"
done
finish
